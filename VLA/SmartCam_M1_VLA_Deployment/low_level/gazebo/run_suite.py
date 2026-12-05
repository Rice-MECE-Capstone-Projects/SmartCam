"""Measured holonomic proxy control in a private Gazebo Classic instance."""
import argparse
from collections import deque
import csv
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import rclpy
from geometry_msgs.msg import TwistStamped
from gazebo_msgs.msg import ContactsState
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image, Imu, LaserScan
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
import yaml

KIT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(KIT))
from low_level.mecanum_kinematics import Mecanum
from low_level.pose_pid_controller import Limits, PosePID, ZERO, limit, rotate
from low_level.sim_gate import guard
from low_level.state_estimator import PlanarEKF, State, wrap
from low_level.velocity_tracking_controller import VelocityPI

NS="/smartcam_lowlevel_sim"
CASES={
    "forward_02": [( .2,0,0)], "forward_05":[(.5,0,0)], "back_02":[(-.2,0,0)],
    "left_02":[(0,.2,0)], "left_05":[(0,.5,0)], "yaw_30":[(0,0,math.pi/6)],
    "yaw_90":[(0,0,math.pi/2)],
    "rectangle":[(.4,0,0),(.4,.3,0),(0,.3,0),(0,0,0)],
    "pose_stop":[(.35,-.25,.6)], "disturbance":[(.35,.12,.2)],
}
STRESS=("friction","slip","imu_noise","delay","dropout")
QUALIFICATION_GOALS={**CASES,"right_02":[(0,-.2,0)],"yaw_right_30":[(0,0,-math.pi/6)]}
SCOPE="Gazebo body-wrench holonomic proxy. Independent simulated pose/twist feedback; no measured wheel encoders."


def ns(stamp):
    return stamp.sec*10**9+stamp.nanosec


def world(case, stress, camera=False):
    spawn="-.10 .12 .051 0 0 -.27" if case=="disturbance" else "0 0 .051 0 0 0"
    mu=.035 if stress=="friction" else .012
    traction=.73 if stress=="friction" else 1.
    gain=.62 if stress=="slip" else 1.
    delay=100 if stress=="delay" else 0
    noise=.08 if stress=="imu_noise" else .001
    walls=[]
    for n,(x,y,l,w) in enumerate([(2,0,.1,4),(-2,0,.1,4),(0,2,4,.1),(0,-2,4,.1)]):
        box=f"<geometry><box><size>{l} {w} .4</size></box></geometry>"
        walls.append(f"<model name='wall_{n}'><static>true</static><pose>{x} {y} .2 0 0 0</pose>"
          f"<link name='wall'><collision name='wall'>{box}</collision><visual name='wall'>{box}"
          "<material><ambient>.21 .35 .45 1</ambient><diffuse>.25 .46 .58 1</diffuse></material></visual></link></model>")
    overhead=f"""<model name="experiment_overhead"><static>true</static><pose>0 0 2.35 0 1.5708 0</pose>
       <link name="camera_mount"><sensor name="review_camera" type="camera"><always_on>true</always_on>
         <update_rate>15</update_rate><camera><horizontal_fov>1.025</horizontal_fov>
         <image><width>640</width><height>480</height><format>R8G8B8</format></image>
         <clip><near>.02</near><far>10</far></clip></camera>
         <plugin name="overhead_recording" filename="libgazebo_ros_camera.so">
         <ros><namespace>{NS}</namespace></ros>
         <camera_name>overhead</camera_name><frame_name>recording_camera</frame_name>
         </plugin></sensor></link></model>""" if camera else ""
    return f'''<sdf version="1.6"><world name="low_level">
  <gui><camera name="user_camera"><pose>0 -2.3 4.4 0 1.30 1.57</pose></camera></gui>
  <physics type="ode"><max_step_size>.002</max_step_size><real_time_update_rate>900</real_time_update_rate></physics>
  <light name="sun" type="directional"><direction>0 .3 -1</direction><diffuse>.9 .9 .9 1</diffuse></light>
  <model name="ground"><static>true</static><link name="ground">
    <collision name="floor"><geometry><plane><normal>0 0 1</normal><size>12 12</size></plane></geometry></collision>
    <visual name="floor"><geometry><plane><normal>0 0 1</normal><size>9 9</size></plane></geometry>
      <material><script><uri>file://media/materials/scripts/gazebo.material</uri><name>Gazebo/Grey</name></script></material>
    </visual></link></model>
  {''.join(walls)}{overhead}
  <model name="smartcam_mecanum_proxy"><pose>{spawn}</pose>
    <link name="base_footprint">
     <inertial><mass>1.2</mass><inertia><ixx>.010</ixx><iyy>.010</iyy><izz>.018</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>
     <collision name="chassis"><geometry><cylinder><radius>.14</radius><length>.10</length></cylinder></geometry>
      <surface><friction><ode><mu>{mu}</mu><mu2>{mu}</mu2></ode></friction></surface>
     </collision>
     <visual name="body"><geometry><box><size>.21 .18 .10</size></box></geometry>
      <material><ambient>.1 .7 .37 1</ambient><diffuse>.1 .8 .4 1</diffuse></material>
     </visual>
     <visual name="front"><pose>.08 0 .065 0 0 0</pose><geometry><box><size>.05 .12 .026</size></box></geometry>
      <material><ambient>.9 .66 .12 1</ambient><diffuse>1 .7 .1 1</diffuse></material>
     </visual>
     <sensor name="scan" type="ray"><pose>0 0 .11 0 0 0</pose><always_on>true</always_on><update_rate>30</update_rate><ray>
       <scan><horizontal><samples>360</samples><min_angle>-3.14159</min_angle><max_angle>3.14159</max_angle></horizontal></scan>
       <range><min>.03</min><max>7</max><resolution>.005</resolution></range></ray>
       <plugin name="low_level_laser" filename="libgazebo_ros_ray_sensor.so">
        <ros><namespace>{NS}</namespace><remapping>~/out:=scan</remapping></ros>
        <output_type>sensor_msgs/LaserScan</output_type><frame_name>base_footprint</frame_name>
       </plugin></sensor>
     <sensor name="imu" type="imu"><always_on>true</always_on><update_rate>50</update_rate>
       <imu><angular_velocity><z><noise type="gaussian"><mean>0</mean><stddev>{noise}</stddev></noise></z></angular_velocity></imu>
       <plugin name="low_level_imu" filename="libgazebo_ros_imu_sensor.so">
        <ros><namespace>{NS}</namespace><remapping>~/out:=imu</remapping></ros><initial_orientation_as_reference>false</initial_orientation_as_reference>
       </plugin></sensor>
     <sensor name="contacts" type="contact"><always_on>true</always_on><update_rate>50</update_rate>
      <contact><collision>chassis</collision></contact>
      <plugin name="low_level_contacts" filename="libgazebo_ros_bumper.so">
       <ros><namespace>{NS}</namespace><remapping>bumper_states:=contacts</remapping></ros>
       <frame_name>base_footprint</frame_name>
      </plugin></sensor>
    </link>
    <plugin name="low_level_drive" filename="libsmartcam_low_level.so">
      <ros><namespace>{NS}</namespace></ros>
      <traction>{traction}</traction><lateral_gain>{gain}</lateral_gain><delay_ms>{delay}</delay_ms>
    </plugin>
  </model></world></sdf>'''


def point_segment(p,a,b):
    dx,dy=b[0]-a[0], b[1]-a[1]
    d=dx*dx+dy*dy
    t=max(0.,min(1.,((p[0]-a[0])*dx+(p[1]-a[1])*dy)/d)) if d else 0.
    return math.hypot(p[0]-a[0]-t*dx,p[1]-a[1]-t*dy)


class Harness:
    def __init__(self, camera=False):
        self.node=rclpy.create_node("experiment_driver",namespace=NS,
                                   enable_rosout=False,start_parameter_services=False)
        self.now=0
        self.odom=self.scan=self.imu=self.camera=None
        self.history={key:deque(maxlen=36) for key in ("odom","scan")}
        self.collisions=0
        self.contacts_frames=0
        for t,typ,fn in [("/clock",Clock,lambda msg:setattr(self,"now",ns(msg.clock))),
                         (NS+"/independent_odometry",Odometry,lambda msg:self.receive("odom",msg)),
                         (NS+"/scan",LaserScan,lambda msg:self.receive("scan",msg)),
                         (NS+"/imu",Imu,lambda msg:setattr(self,"imu",(msg,time.monotonic_ns()))),
                         (NS+"/contacts",ContactsState,self.contact)]:
            # Keep the latest clock and sensor packet when camera rendering adds load.
            qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT) if camera else qos_profile_sensor_data
            self.node.create_subscription(typ,t,fn,qos)
        if camera:
            self.node.create_subscription(Image,NS+"/overhead/image_raw",
                lambda msg:setattr(self,"camera",msg),QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT))
        self.pub=None

    def receive(self,key,msg):
        stamped=(msg,time.monotonic_ns())
        setattr(self,key,stamped)
        self.history[key].append(stamped)

    def coherent(self,key):
        return next((row for row in reversed(self.history[key])
                     if ns(row[0].header.stamp)<=self.now),None)

    def contact(self,msg):
        self.contacts_frames+=1
        self.collisions+=sum("ground" not in (r.collision1_name+" "+r.collision2_name) for r in msg.states)

    def endpoint(self):
        topic=NS+"/drive"
        subscribers=self.node.get_subscriptions_info_by_topic(topic)
        publishers=self.node.get_publishers_info_by_topic(topic)
        return ([(s.node_namespace,s.node_name) for s in subscribers],
                [(s.node_namespace,s.node_name) for s in publishers])

    def measure(self,sample=None):
        msg,_=sample or self.odom
        p,q=msg.pose.pose.position,msg.pose.pose.orientation
        t=msg.twist.twist
        yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.z*q.z+q.y*q.y))
        return State(ns(msg.header.stamp),(p.x,p.y,yaw),(t.linear.x,t.linear.y,t.angular.z),"SIM_MEASURED")

    def apply(self,command):
        msg=TwistStamped()
        msg.header.stamp.sec= self.now//10**9
        msg.header.stamp.nanosec=self.now%10**9
        msg.header.frame_id="base_footprint"
        msg.twist.linear.x,msg.twist.linear.y,msg.twist.angular.z=map(float,command)
        self.pub.publish(msg)


def open_step(measured,target,elapsed,start):
    dx,dy=target[0]-start[0],target[1]-start[1]
    yaw=wrap(target[2]-start[2])
    time_pos=math.hypot(dx,dy)/.15
    w=math.copysign(.48,yaw) if elapsed<abs(yaw)/.48 else 0.
    if elapsed>=time_pos or not time_pos:
        return (0.,0.,w)
    return (*rotate((dx/time_pos,dy/time_pos),-start[2]),w)


def trial(case,method,stress,directory,lib,video,estimator_feedback=False,verified_stop=False,
          camera_recording=False,qualification=False):
    directory.mkdir()
    sdf=directory/"room.world"
    sdf.write_text(world(case,stress,camera_recording))
    env=dict(os.environ,GAZEBO_PLUGIN_PATH=f"{lib.parent}:/opt/ros/humble/lib",
             GAZEBO_MASTER_URI="http://127.0.0.1:11477",GAZEBO_IP="127.0.0.1")
    h=Harness(camera_recording)
    log=(directory/"gazebo.log").open("w")
    server=subprocess.Popen(["gzserver","--seed","6973","-s","libgazebo_ros_init.so",str(sdf)],env=env,
                            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    gui=rec=None
    try:
        timeout=time.monotonic()+24
        while (h.odom is None or h.scan is None or h.imu is None or not h.contacts_frames
               or h.endpoint()!=([(NS,"low_level_drive")],[])):
            rclpy.spin_once(h.node,timeout_sec=.05)
            if time.monotonic()>timeout or server.poll() is not None:
                raise RuntimeError(f"Gazebo sensors or uniquely scoped drive endpoint unavailable {h.endpoint()}")
        if camera_recording:
            import cv2
            import numpy as np
            frames=directory/"camera_frames"
            frames.mkdir()
            timeout=time.monotonic()+25
            while h.camera is None and time.monotonic()<timeout:
                rclpy.spin_once(h.node,timeout_sec=.02)
            if (h.camera is None or h.camera.encoding!="rgb8" or h.camera.width!=640
                    or h.camera.height!=480 or h.camera.step!=1920
                    or np.std(np.frombuffer(bytes(h.camera.data),dtype=np.uint8))<2):
                if h.camera is None:
                    why=h.node.get_topic_names_and_types()
                else:
                    why=(h.camera.encoding,h.camera.width,h.camera.height,h.camera.step,
                         float(np.std(np.frombuffer(bytes(h.camera.data),dtype=np.uint8))))
                raise RuntimeError(f"rendered Gazebo overhead camera not ready: {why}")
        if video:
            gui=subprocess.Popen(["gzclient"],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            stream=time.monotonic()
            deadline=stream+24
            display=os.environ["DISPLAY"]
            transfer=KIT.parent/"src"
            sys.path.append(str(transfer))
            from screenshot import find_gazebo_window
            import cv2
            target=directory/"recording_preroll.png"
            previous_window=None
            since=0.
            while time.monotonic()<deadline:
                for _ in range(10):
                    rclpy.spin_once(h.node,timeout_sec=.025)
                window=find_gazebo_window(gui.pid,display)
                if not window or window!=previous_window:
                    previous_window=window
                    since=time.monotonic()
                if window and time.monotonic()-since>=.6:
                    check=subprocess.run(["ffmpeg","-nostdin","-y","-loglevel","error","-f","x11grab",
                       "-window_id",str(int(window,16)),"-i",display,"-frames:v","1","-threads","1",str(target)],
                       stdout=log,stderr=subprocess.STDOUT,check=False)
                    pixels=cv2.imread(str(target)) if check.returncode==0 else None
                    if (pixels is not None and pixels.shape[1]>=700 and pixels.shape[0]>=400
                            and pixels.std()>18 and pixels.mean()>22):
                        break
                time.sleep(.12)
            else:
                raise RuntimeError("Gazebo window had no rendered preview")
            recording_monotonic=time.monotonic_ns()
            rec=subprocess.Popen(["ffmpeg","-nostdin","-y","-loglevel","error","-f","x11grab","-framerate","20",
                                  "-window_id",str(int(window,16)),"-i",display,"-vf","scale=1280:720",
                                  "-c:v","libx264","-threads","2","-preset","veryfast","-pix_fmt","yuv420p",
                                  str(directory/"gazebo.mp4")],
                                 stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            for _ in range(20):
                rclpy.spin_once(h.node,timeout_sec=.025)
                time.sleep(.012)
            if rec.poll() is not None:
                raise RuntimeError("Gazebo capture did not stay running")
            (directory/"video_clock.json").write_text(json.dumps(dict(
                window=window,recording_start_ns=recording_monotonic,control_release_ns=time.monotonic_ns(),
                preroll="rendered, non-black"),indent=2)+"\n")
        config=yaml.safe_load((KIT/"configs/motion_controller.yaml").read_text())
        wheels=Mecanum(**config["vendor_geometry_m"])
        bounds=Limits(**config["mock_sim_speed"])
        if qualification:
            bounds=Limits(speed=.08, yaw_rate=.25)
        tuning=config["pose_pid"]
        pid=PosePID(tuning["kp"], tuning["ki"] if method=="PID" else ZERO,tuning["kd"],bounds)
        estimator=PlanarEKF("sim_imu")
        speed_comparison=method in ("direct_velocity","PI_velocity")
        speed_pi=VelocityPI(bounds)
        requested_speed=ZERO
        prior_tick=h.now
        if h.odom[0].header.frame_id!="odom" or h.odom[0].child_frame_id!="base_footprint":
            raise RuntimeError("unqualified simulation odometry frame")
        if h.imu[0].header.frame_id!="base_footprint" or h.scan[0].header.frame_id!="base_footprint":
            raise RuntimeError("unqualified simulation IMU/scan frame")
        original=h.measure().pose
        begin=h.now
        goals=(QUALIFICATION_GOALS if qualification else CASES)[case]
        seg=0
        segment_start=original
        segment_time=begin
        pid.set_goal(goals[seg],begin,20 if qualification else 11,dwell=2. if len(goals)==1 else .20,
                     relative_to=original if qualification else None)
        if qualification:
            goals=[pid.goal]
        h.pub=h.node.create_publisher(TwistStamped,NS+"/drive",1)
        next_tick=h.now+50_000_000
        prior=ZERO
        measurements=[]
        interventions=0
        reason=None
        settled=None
        wall_end=time.monotonic()+42
        observed_open_done=False
        imu_values=[]
        publisher_verified=False
        while time.monotonic()<wall_end:
            rclpy.spin_once(h.node,timeout_sec=.025)
            if h.now<next_tick:
                continue
            odometry, scan_input=h.coherent("odom"),h.coherent("scan")
            if odometry is None or scan_input is None:
                continue
            state=h.measure(odometry)
            next_tick=h.now+50_000_000
            elapsed=(h.now-begin)/1e9
            since=(h.now-segment_time)/1e9
            if h.endpoint()==([(NS,"low_level_drive")],[(NS,"experiment_driver")]):
                publisher_verified=True
            else:
                reason="unexpected_actuator_graph"
                h.apply(ZERO)
                break
            if h.collisions:
                reason="contact"
                h.apply(ZERO)
                break
            goal=goals[seg]
            stamp, wall=time.monotonic_ns(),odometry[1]
            scan,receipt=scan_input
            if stress=="dropout" and .9<=elapsed<2.1:
                wall=wall-600_000_000
            if max(stamp-wall,h.now-state.stamp)>500_000_000:
                reason="stale_measured_pose"
                pid.cancel()
                h.apply(ZERO)
                interventions+=1
                break
            heading=wrap(goal[2]-state.pose[2])
            error=math.dist(goal[:2],state.pose[:2])
            estimator.pose("sim_world_pose",state.stamp,h.now,state.pose,(.0001,)*3,"odom") if state.stamp>estimator.stamp else None
            imu=h.imu[0]
            imu_stamp=ns(imu.header.stamp)
            variance=imu.angular_velocity_covariance[-1]
            if max(variance,0)>0 and estimator.stamp<=imu_stamp<=h.now and imu_stamp>estimator.used.get("sim_imu",0):
                estimator.gyro(imu_stamp,h.now,imu.angular_velocity.z,variance,0,"sim_imu","base_footprint")
                imu_values.append(imu.angular_velocity.z)
            estimate=estimator.state(h.now)
            if speed_comparison:
                requested_speed=((.13,0,0) if elapsed<1.5 else (0.,.11,0.) if elapsed<3.
                                  else (0.,0.,.36) if elapsed<4.5 else ZERO)
                dt=max(.025,min(.25,(h.now-prior_tick)/1e9))
                prior_tick=h.now
                requested=(speed_pi.step(requested_speed,state.velocity,dt) if method=="PI_velocity"
                           else limit(requested_speed,prior,dt,bounds) if any(requested_speed) else ZERO)
                done=elapsed>=6.7
            elif method=="open":
                requested=open_step(state,goal,since,segment_start)
                nominal_time=max(math.dist(goal[:2],segment_start[:2])/.15,abs(wrap(goal[2]-segment_start[2]))/.48)
                done=since>=nominal_time+2.
                requested=limit(requested,prior,.05,bounds)
            else:
                try:
                    requested=pid.step(estimate if estimator_feedback else state,h.now,
                                       settling_velocity=state.velocity if verified_stop else None)
                except ValueError as exc:
                    requested=ZERO
                    reason=str(exc)
                done=pid.settled
            rps=wheels.inverse(requested,max_rps=1.4)
            command=wheels.forward(rps)
            particles=[(r*math.cos(scan.angle_min+i*scan.angle_increment),r*math.sin(scan.angle_min+i*scan.angle_increment))
                       for i,r in enumerate(scan.ranges) if math.isfinite(r) and scan.range_min<=r<=scan.range_max]
            rejected=guard(command,particles,h.now-ns(scan.header.stamp),stamp-receipt,stamp-wall)
            if rejected:
                reason=rejected
                command=ZERO
                interventions+=1
                pid.cancel()
            h.apply(command)
            prior=command
            angle=math.degrees(heading)
            measurements.append(dict(t_s=elapsed,x=state.pose[0],y=state.pose[1],yaw=state.pose[2],
              vx=state.velocity[0],vy=state.velocity[1],omega=state.velocity[2],
              ref_vx=command[0],ref_vy=command[1],ref_omega=command[2],
              requested_vx=requested_speed[0],requested_vy=requested_speed[1],requested_omega=requested_speed[2],
              goal_x=goal[0],goal_y=goal[1],
              goal_yaw=goal[2],goal_error_m=error,heading_error_deg=angle,
              cross_track_m=point_segment(state.pose,segment_start,goal),estimator_mode=estimate.mode,
              ekf_x=estimate.pose[0],ekf_y=estimate.pose[1],ekf_yaw=estimate.pose[2],
              sim_gyro_z=imu.angular_velocity.z,phase=seg,wall_ns=stamp))
            if camera_recording and h.camera is not None:
                bgr=cv2.cvtColor(np.frombuffer(bytes(h.camera.data),dtype=np.uint8).reshape(480,640,3),
                                 cv2.COLOR_RGB2BGR)
                screenshot=np.full((720,1280,3),(24,28,35),dtype=np.uint8)
                screenshot[103:583,31:671]=bgr
                caption=[
                  ("SmartCam M1 | Gazebo low-level control",45,61,1.0),
                  ("Overhead simulator camera",31,613,.6),
                  (f"RECTANGLE | PID | simulated time {elapsed:.2f} s",708,142,.60),
                  (f"Waypoint {seg+1}/{len(goals)}  x={goal[0]:.2f}  y={goal[1]:.2f} m",708,221,.60),
                  (f"Measured xy {state.pose[0]:+.3f}, {state.pose[1]:+.3f} m",708,290,.60),
                  (f"Measured vx, vy {state.velocity[0]:+.3f}, {state.velocity[1]:+.3f} m/s",708,359,.58),
                  (f"Endpoint error {error*100:.1f} cm   yaw {angle:.1f} deg",708,428,.60),
                  ("Safety gate " + (rejected or "allowed"),708,505,.60),
                  ("Simulated feedback | physical motion disabled",708,613,.52),
                ]
                for line,x,y,scale in caption:
                    cv2.putText(screenshot,line,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,(233,240,245),1,cv2.LINE_AA)
                if not cv2.imwrite(str(frames/f"{len(measurements)-1:04d}.jpg"),screenshot):
                    raise OSError("Failed to record simulator image")
            stopped=math.hypot(*state.velocity[:2])<=.015 and abs(state.velocity[2])<=.04
            if ((speed_comparison and not any(requested_speed)) or
                 (not speed_comparison and seg==len(goals)-1 and error<=.05 and abs(angle)<=5)) and stopped:
                if settled is None:
                    settled=elapsed
            else:
                settled=None
            if reason:
                break
            if done and seg<len(goals)-1:
                seg+=1
                segment_time=h.now
                segment_start=goals[seg-1]
                pid.set_goal(goals[seg],h.now,11,dwell=2. if seg==len(goals)-1 else .20)
            elif done and (method!="open" or since>=nominal_time+2.5):
                observed_open_done=True
                break
        h.apply(ZERO)
        # Continue measuring actual feedback with explicit zero while the process winds down.
        hold_until=time.monotonic()+1
        while time.monotonic()<hold_until:
            rclpy.spin_once(h.node,timeout_sec=.025)
        if not measurements or not publisher_verified:
            raise RuntimeError(f"Motion never released: {reason}")
        with (directory/"trajectory.csv").open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(measurements[0]))
            writer.writeheader()
            writer.writerows(measurements)
        final=measurements[-1]
        if reason is None and not observed_open_done:
            reason="wall_deadline"
        dwell=round(final["t_s"]-settled,9) if settled is not None else 0.
        a,b=original,goals[-1]
        length=math.dist(a[:2],b[:2])
        overshoot=max((max(0,((row["x"]-b[0])*(b[0]-a[0])+(row["y"]-b[1])*(b[1]-a[1]))/length)
                       for row in measurements),default=0.) if length and len(goals)==1 else None
        result=dict(case=case,method=method,stress=stress,reason=reason,scope=SCOPE,
              feedback="six_state_EKF" if estimator_feedback else "direct_simulated_odometry",
              settling_feedback="sim_measured_twist" if verified_stop else "controller_state",
              command_limits=dict(planar_m_s=bounds.speed,yaw_rad_s=bounds.yaw_rate),
              imu_frame=h.imu[0].header.frame_id,scan_frame=h.scan[0].header.frame_id,
              feedback_samples=len(measurements),
              final_error_m=final["goal_error_m"],final_heading_error_deg=abs(final["heading_error_deg"]),
              stable_stop_s=dwell, position_goal_rmse_m=math.sqrt(sum(x["goal_error_m"]**2 for x in measurements)/len(measurements)),
              cross_track_rmse_m=math.sqrt(sum(x["cross_track_m"]**2 for x in measurements)/len(measurements)),
              linear_tracking_rmse_m_s=math.sqrt(sum((x["ref_vx"]-x["vx"])**2+(x["ref_vy"]-x["vy"])**2 for x in measurements)/len(measurements)),
              angular_tracking_rmse_rad_s=math.sqrt(sum((x["ref_omega"]-x["omega"])**2 for x in measurements)/len(measurements)),
              overshoot_m=overshoot, settling_start_s=settled, simulator_imu_updates=len(imu_values),collisions=h.collisions,
              safety_interventions=interventions, accepted=reason is None and dwell>=2 and h.collisions==0,
              final_measured_speed=list(h.measure().velocity), stop_confirmed=math.hypot(*h.measure().velocity[:2])<=.02
                 and abs(h.measure().velocity[2])<=.05)
        if speed_comparison:
            result["velocity_reference_linear_rmse_m_s"]=math.sqrt(
                sum((r["requested_vx"]-r["vx"])**2+(r["requested_vy"]-r["vy"])**2 for r in measurements)/len(measurements))
            result["velocity_reference_yaw_rmse_rad_s"]=math.sqrt(
                sum((r["requested_omega"]-r["omega"])**2 for r in measurements)/len(measurements))
            result["scope"]="Measured speed profile in the holonomic Gazebo proxy, with no pose goal scoring"
        if camera_recording:
            if len(measurements)<3:
                raise RuntimeError("Insufficient real simulator camera frames")
            ff=["ffmpeg","-nostdin","-y","-loglevel","error","-framerate","10","-i",str(frames/"%04d.jpg"),
                "-c:v","libx264","-threads","2","-pix_fmt","yuv420p","-movflags","+faststart",str(directory/"control_response.mp4")]
            subprocess.run(ff,check=True)
            result["video_source"]="Gazebo overhead camera sensor, sampled at the 10 Hz public simulation clock"
        (directory/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        print(json.dumps(result),flush=True)
    finally:
        if h.pub is not None and h.now:
            h.apply(ZERO)
        for child in (rec,gui,server):
            if child is not None and child.poll() is None:
                os.killpg(child.pid,signal.SIGINT)
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid,signal.SIGKILL)
                    child.wait()
        h.node.destroy_node()
        log.close()



def watchdog_probe(directory,lib):
    """Remove the ROS command stream and check the plugin's own latch."""
    directory.mkdir()
    sdf=directory/"room.world"
    sdf.write_text(world("forward_02","nominal"))
    env=dict(os.environ,GAZEBO_PLUGIN_PATH=f"{lib.parent}:/opt/ros/humble/lib",
             GAZEBO_MASTER_URI="http://127.0.0.1:11477",GAZEBO_IP="127.0.0.1")
    h=Harness()
    with (directory/"gazebo.log").open("w") as log:
        server=subprocess.Popen(["gzserver","-s","libgazebo_ros_init.so",str(sdf)],env=env,
                                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            until=time.monotonic()+15
            while (h.odom is None or h.scan is None or h.endpoint()!=([(NS,"low_level_drive")],[])):
                rclpy.spin_once(h.node,timeout_sec=.05)
                if time.monotonic()>until:
                    raise RuntimeError("watchdog preflight failed")
            h.pub=h.node.create_publisher(TwistStamped,NS+"/drive",1)
            rows=[]
            start=h.now
            until=time.monotonic()+8
            last=-1
            while time.monotonic()<until and h.now-start<2_300_000_000:
                rclpy.spin_once(h.node,timeout_sec=.01)
                if h.now-last<50_000_000:
                    continue
                last=h.now
                elapsed=(h.now-start)/1e9
                phase="drive" if elapsed<.65 else "silence" if elapsed<1.65 else "resend"
                if h.endpoint()!=([(NS,"low_level_drive")],[(NS,"experiment_driver")]):
                    raise RuntimeError("unexpected watchdog test participant")
                scan,receipt=h.scan
                wall=time.monotonic_ns()
                scan_xy=[(r*math.cos(scan.angle_min+i*scan.angle_increment),r*math.sin(scan.angle_min+i*scan.angle_increment))
                         for i,r in enumerate(scan.ranges) if math.isfinite(r) and scan.range_min<=r<=scan.range_max]
                now_state=h.measure()
                cmd=(min(.08,.4*elapsed),0.,0.)
                if guard(cmd,scan_xy,h.now-ns(scan.header.stamp),wall-receipt,wall-h.odom[1]) or h.collisions:
                    raise RuntimeError("watchdog test safety rejection")
                if phase!="silence":
                    h.apply(cmd)
                rows.append(dict(sim_s=elapsed,phase=phase,vx=now_state.velocity[0],
                                 vy=now_state.velocity[1],w=now_state.velocity[2]))
            phases={key:[z for z in rows if z["phase"]==key] for key in ("drive","silence","resend")}
            maxima={key:max(abs(r["vx"]) for r in phases[key]) for key in phases}
            # Queued commands are deliberately withheld. A genuine resend is then
            # offered under the same existing mock authority and must remain inhibited.
            assert maxima["drive"]>.03 and phases["silence"][-1]["vx"]<.02 and maxima["resend"]<.02
            with (directory/"watchdog.csv").open("w",newline="") as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            (directory/"watchdog.json").write_text(json.dumps(dict(status="PASS",max_vx=maxima,
                    independent_deadline_ms=500,non_ground_contacts=h.collisions),indent=2)+"\n")
        finally:
            if h.pub is not None:
                h.apply(ZERO)
            os.killpg(server.pid,signal.SIGINT)
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid,signal.SIGKILL)
                server.wait()
            h.node.destroy_node()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plugin",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--quick",action="store_true")
    p.add_argument("--watchdog-only",action="store_true")
    p.add_argument("--velocity-only",action="store_true")
    p.add_argument("--estimator-only",action="store_true")
    p.add_argument("--verify-stop-with-twist",action="store_true")
    p.add_argument("--video",action="store_true")
    p.add_argument("--video-only",action="store_true")
    p.add_argument("--camera-video",action="store_true")
    p.add_argument("--qualification-pid",action="store_true")
    p.add_argument("--recorded-vla",type=Path)
    p.add_argument("--replay-method",choices=("PID","direct"),default="PID")
    args=p.parse_args()
    if (os.environ.get("ROS_DOMAIN_ID")!="86" or os.environ.get("ROS_LOCALHOST_ONLY")!="1"
        or os.environ.get("SMARTCAM_INDOOR_NETNS")!=os.readlink("/proc/self/ns/net")
        or os.environ.get("SMARTCAM_INDOOR_HOST_NETNS")==os.readlink("/proc/self/ns/net")
        or any(subprocess.run(["ip","route","get",address],capture_output=True).returncode==0
               for address in ("203.0.113.1","198.51.100.1"))):
        p.error("private loopback-only Gazebo environment required")
    rclpy.init()
    args.output.mkdir(parents=True,exist_ok=True)
    try:
        if args.recorded_vla:
            from replay_vla import run_replay
            if not run_replay(args.recorded_vla,args.output/f"recorded_vla_{args.replay_method}",
                              args.plugin,args.replay_method):
                raise SystemExit("Constrained reference replay was incomplete. See result.json.")
            return
        if args.watchdog_only:
            watchdog_probe(args.output/"watchdog",args.plugin)
            return
        runs=([("pose_stop","PID",stress) for stress in ("nominal","imu_noise")]
              if args.estimator_only else [("rectangle","PID","nominal")] if args.video_only or args.camera_video
              else [("left_02","PID","nominal")] if args.quick else [
          *[(case,method,"nominal") for case in CASES for method in ("open","PD","PID")],
          *[("pose_stop","PID",stress) for stress in STRESS]])
        if args.velocity_only:
            runs=[("pose_stop",method,"friction") for method in ("direct_velocity","PI_velocity")]
        if args.qualification_pid:
            runs=[(case,"PID","nominal") for case in
                  ("forward_02","back_02","left_02","right_02","yaw_30","yaw_right_30","pose_stop")]
        for case,method,stress in runs:
            name=f"{case}_{method}_{stress}"
            target=args.output/name
            if not (target/"result.json").is_file():
                if target.exists():
                    target.rename(target.with_name(f"{name}.attempt_{time.monotonic_ns()}"))
                trial(case,method,stress,target,args.plugin,
                      (args.video or args.video_only) and (case,method,stress)==("rectangle","PID","nominal"),
                      args.estimator_only,args.verify_stop_with_twist or args.qualification_pid,
                      args.camera_video,args.qualification_pid)
        if args.qualification_pid and any(
            not json.loads((args.output/f"{case}_{method}_{stress}"/"result.json").read_text())["accepted"]
            for case,method,stress in runs
        ):
            raise SystemExit("An isolated qualification fixture did not pass. See result.json.")
    finally:
        rclpy.try_shutdown()


if __name__=="__main__":
    main()
