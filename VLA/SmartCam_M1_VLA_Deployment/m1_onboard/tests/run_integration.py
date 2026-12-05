#!/usr/bin/python3
"""Actual multi-process production ROS integration with labeled sensor/chassis fixtures."""
import argparse
import ast
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
import uuid

import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, Imu, LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist,TransformStamped
from std_msgs.msg import String
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster
import yaml

from smartcam_m1.authorization import CHECKS
from smartcam_m1.common import PREFIX,digest,emit

KIT=Path(__file__).resolve().parents[2]
assert os.readlink('/proc/self/ns/net')==os.environ['SMARTCAM_INDOOR_NETNS']
assert os.environ['SMARTCAM_INDOOR_NETNS']!=os.environ['SMARTCAM_INDOOR_HOST_NETNS']

class Fixture(Node):
    def __init__(self,task):
        super().__init__('odom_publisher')
        self.command_log=[];self.status=None;self.sensor_status=None;self.guardian=None
        self.camera=self.create_publisher(Image,'/ascamera/camera_publisher/rgb0/image',qos_profile_sensor_data)
        self.scan=self.create_publisher(LaserScan,'/scan_raw',qos_profile_sensor_data)
        self.estimator=rclpy.create_node('smartcam_m1_rf2o')
        self.odom=self.estimator.create_publisher(Odometry,'/odom_rf2o',qos_profile_sensor_data)
        self.imu=self.create_publisher(Imu,'/ros_robot_controller/imu_raw',qos_profile_sensor_data)
        self.create_subscription(String,PREFIX+'/status',lambda m:setattr(self,'status',json.loads(m.data)),1)
        self.create_subscription(String,PREFIX+'/guardian',lambda m:setattr(self,'guardian',json.loads(m.data)),1)
        self.create_subscription(String,PREFIX+'/sensors',lambda m:setattr(self,'sensor_status',json.loads(m.data)),1)
        self.stop=self.create_publisher(String,PREFIX+'/stop',1)
        self.goal=self.create_publisher(String,PREFIX+'/goal',1)
        from ros_robot_controller_msgs.msg import MotorsState
        self.motor=self.create_publisher(MotorsState,'/ros_robot_controller/set_motor',1)
        self.driver=rclpy.create_node('ros_robot_controller')
        self.motor_log=[]
        self.driver.create_subscription(MotorsState,'/ros_robot_controller/set_motor',self.motor_log.append,1)
        vendor=Path(os.environ["SMARTCAM_VENDOR_WS"]) / "src/driver/controller/controller"
        spec=importlib.util.spec_from_file_location('stock_mecanum',vendor/'mecanum.py')
        stock=importlib.util.module_from_spec(spec);spec.loader.exec_module(stock)
        callback=next(n for n in ast.walk(ast.parse((vendor/'odom_publisher_node.py').read_text())) if isinstance(n,ast.FunctionDef) and n.name=='cmd_vel_callback')
        scope={};exec(compile(ast.fix_missing_locations(ast.Module(body=[callback],type_ignores=[])),str(vendor),'exec'),scope)
        self.controller=SimpleNamespace(machine_type='MentorPi_Mecanum',mecanum=stock.MecanumChassis(wheelbase=.1368,track_width=.1446,wheel_diameter=.065),motor_pub=self.motor)
        def accept(msg):
            self.command_log.append((time.monotonic(),msg.linear.x,msg.linear.y,msg.angular.z))
            scope['cmd_vel_callback'](self.controller,msg)
        self.sub=self.create_subscription(Twist,'/controller/cmd_vel',accept,1)
        self.tf=StaticTransformBroadcaster(self)
        transforms=[]
        for child in ('lidar_frame','imu_link','ascamera_color_0'):
            t=TransformStamped();t.header.frame_id='base_footprint';t.child_frame_id=child;t.transform.rotation.w=1.
            transforms.append(t)
        self.tf.sendTransform(transforms)
        image=cv2.imread(str(KIT.parent/'results/m1_operator_runs/chair-readonly-20261204T043601Z-1724583/rgb/00002.png'))
        self.image=cv2.cvtColor(cv2.resize(image,(640,480)),cv2.COLOR_BGR2RGB).tobytes()
        self.task=task
        from rclpy.executors import SingleThreadedExecutor
        self.fixture_executor=SingleThreadedExecutor();self.fixture_executor.add_node(self);self.fixture_executor.add_node(self.driver);self.fixture_executor.add_node(self.estimator)
    def publish(self,*,rgb=True,rf2o=True):
        header=self.get_clock().now().to_msg()
        if rgb:
            msg=Image();msg.header.stamp=header;msg.header.frame_id='ascamera_color_0'
            msg.width=640;msg.height=480;msg.step=1920;msg.encoding='rgb8';msg.data=self.image;self.camera.publish(msg)
        scan=LaserScan();scan.header.stamp=header;scan.header.frame_id='lidar_frame'
        scan.angle_min=-math.pi;scan.angle_increment=math.pi/180;scan.range_min=.05;scan.range_max=10.;scan.ranges=[2.]*361
        self.scan.publish(scan)
        if rf2o:
            msg=Odometry();msg.header.stamp=header;msg.header.frame_id='odom';msg.child_frame_id='base_footprint';msg.pose.pose.orientation.w=1.
            self.odom.publish(msg)
        imu=Imu();imu.header.stamp=header;imu.header.frame_id='imu_link';imu.orientation.w=1.;self.imu.publish(imu)
    def spin(self):
        for _ in range(6):self.fixture_executor.spin_once(timeout_sec=0)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--case',choices=('fresh20','rgb_gap','rf2o_lost','gateway_exit','watchdog_exit','dds_lost','operator_stop','real_cuda','launch_lifecycle','model_exit','model_timeout','recording_exit'),required=True)
    parser.add_argument('--task',choices=('door','chair'),default='door')
    parser.add_argument('--project',action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();root=args.output.resolve();root.mkdir(parents=True,exist_ok=False)
    cfg=yaml.safe_load((KIT/'m1_onboard/config/runtime.yaml').read_text());cfg['active_task']=args.task
    cfg['imu']['bias_verified']=True;cfg['runtime']['directory']=str(root/'onboard')
    duration=20. if args.case=='fresh20' or args.project else 4.
    if args.project:cfg['action_processing']['limit_strategy']='project'
    cfg['experiment']['duration_s']=duration
    config=root/'runtime.yaml';config.write_text(yaml.safe_dump(cfg))
    session=uuid.uuid4().hex
    approval=dict(session=session,experiment_id=root.name,task=args.task,config_sha256=digest(cfg),
        checks={key:'PASS' for key in (*CHECKS,'continuous_motion_range','action_projection')},operator='ISOLATED_TEST_HARNESS',
        isolated_test=True,boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        created_mono_ns=time.monotonic_ns(),max_duration_s=duration)
    release=root/'authorization.json';release.write_text(json.dumps(approval))
    plan=root/'plan.json';plan.write_text(json.dumps(dict(session=session,experiment_id=root.name,config_sha256=digest(cfg))))
    processes={};streams=[];fixture=None;result=dict(case=args.case,task=args.task,status='FAIL')
    try:
        rclpy.init();fixture=Fixture(args.task)
        for executable in ('guardian','camera_relay','sensors','gateway','watchdog'):
            if args.case=='launch_lifecycle':continue
            log=(root/(executable+'.log')).open('w');streams.append(log)
            command=['ros2','run','smartcam_m1',executable,'--ros-args','-p',f'config_path:={config}']
            if executable=='watchdog':command+=['-p',f'authorization:={release}']
            processes[executable]=subprocess.Popen(command,stdout=log,stderr=log,start_new_session=True)
        if args.case=='launch_lifecycle':
            log=(root/'launch.log').open('w');streams.append(log)
            processes['launch']=subprocess.Popen(['ros2','launch','smartcam_m1','runtime.launch.py',
                f'config_path:={config}',f'authorization:={release}'],stdout=log,stderr=log,start_new_session=True)
        log=(root/'workstation.log').open('w');streams.append(log)
        command=['/usr/bin/python3','-B',str(KIT/'scripts/run_production.py'),'--config',str(config),
            '--output',str(root/'experiment'),'--mode','isolated','--plan',str(plan),'--headless']
        if args.case not in ('real_cuda','model_exit','model_timeout'):command+=['--test-policy']
        processes['workstation']=subprocess.Popen(command,stdout=log,stderr=log,start_new_session=True)
        if args.case=='fresh20':
            log=(root/'diagnostics.log').open('w');streams.append(log)
            processes['diagnostics']=subprocess.Popen(['ros2','run','smartcam_m1','diagnostics',
                '--config',str(config),'--duration','4','--output',str(root/'sensor-diagnostics.json')],
                stdout=log,stderr=log,start_new_session=True)
        observed_gap=0.
        if args.case=='rgb_gap':
            records=[json.loads(s) for s in (KIT.parent/'results/m1_operator_runs/chair-readonly-20261204T043601Z-1724583/observations.jsonl').read_text().splitlines()]
            observed_gap=max((b['native_headers_ns'][0]-a['native_headers_ns'][0])/1e9 for a,b in zip(records,records[1:]))
        begin=time.monotonic();first=None;injected=None;next_publish=0.;stopped_at=None
        while time.monotonic()-begin<95:
            now=time.monotonic()
            if now>=next_publish:
                pause=injected is not None and args.case=='rgb_gap'
                fixture.publish(rgb=not pause,rf2o=not(injected and args.case=='rf2o_lost'));next_publish=now+.05
            fixture.spin()
            nonzero=[v for v in fixture.command_log if abs(v[1])+abs(v[3])>0]
            if nonzero and first is None:first=nonzero[0][0]
            inject_after=.02 if args.case in ('model_exit','model_timeout') else 1.
            if first and injected is None and now-first>=inject_after and args.case not in ('fresh20','real_cuda'):
                injected=now
                if args.case=='gateway_exit':os.killpg(processes['gateway'].pid,signal.SIGKILL)
                elif args.case=='watchdog_exit':os.killpg(processes['watchdog'].pid,signal.SIGKILL)
                elif args.case=='launch_lifecycle':os.kill(json.loads((root/'onboard/watchdog.pid').read_text())['pid'],signal.SIGKILL)
                elif args.case=='dds_lost':fixture.destroy_subscription(fixture.sub)
                elif args.case=='operator_stop':emit(fixture.stop,dict(reason='test_operator_stop'))
                elif args.case in ('model_exit','model_timeout','recording_exit'):
                    children=Path(f'/proc/{processes["workstation"].pid}/task/{processes["workstation"].pid}/children').read_text().split()
                    target='ffmpeg' if args.case=='recording_exit' else 'production_model.py'
                    for pid in children:
                        cmdline=Path('/proc',pid,'cmdline').read_bytes().decode()
                        if target in cmdline:os.kill(int(pid),signal.SIGSTOP if args.case=='model_timeout' else signal.SIGKILL);break
                    else:raise AssertionError('Expected actual child process was not found')
            if fixture.guardian and args.case in ('watchdog_exit','launch_lifecycle'):fixture.status=fixture.guardian
            if fixture.status and fixture.status['mode']=='STOPPED':
                stopped_at=now
                if args.case=='dds_lost':
                    # Reconnect only the passive subscriber; stop must stay latched.
                    fixture.sub=fixture.create_subscription(Twist,'/controller/cmd_vel',lambda m:fixture.command_log.append((time.monotonic(),m.linear.x,m.linear.y,m.angular.z)),1)
                if injected and args.case=='rgb_gap':
                    while time.monotonic()-injected<observed_gap:
                        fixture.publish(rgb=False);fixture.spin();time.sleep(.02)
                until=time.monotonic()+4.5
                while time.monotonic()<until:fixture.publish();fixture.spin();time.sleep(.01)
                break
            if processes['workstation'].poll() is not None:
                # Continue briefly to observe independent onboard stop after a host fault.
                until=time.monotonic()+4.5
                while time.monotonic()<until:fixture.publish();fixture.spin();time.sleep(.01)
                break
            time.sleep(.002)
        nonzero=[v for v in fixture.command_log if abs(v[1])+abs(v[3])>0]
        result.update(nonzero_commands=len(nonzero),stock_motor_messages=len(fixture.motor_log),
            final_status=fixture.status,sensor_status=fixture.sensor_status,
            active_span_s=(nonzero[-1][0]-nonzero[0][0] if nonzero else 0),injection_to_stop_s=(stopped_at-injected if injected and stopped_at else None),
            hardware_messages=0,measured_motion='ISOLATED_STATIC_SENSOR_FIXTURE_NOT_PHYSICAL_MOTION')
        if args.case=='rgb_gap':
            source=KIT.parent/'results/m1_operator_runs/chair-readonly-20261204T043601Z-1724583/observations.jsonl'
            records=[json.loads(s) for s in source.read_text().splitlines()]
            a,b=max(zip(records,records[1:]),key=lambda pair:pair[1]['native_headers_ns'][0]-pair[0]['native_headers_ns'][0])
            result['recorded_gap_source']=dict(file=str(source),original_native_rgb_pair=[a['native_headers_ns'][0],b['native_headers_ns'][0]],
                observed_input_gap_ms=(b['native_headers_ns'][0]-a['native_headers_ns'][0])/1e6,
                method='Fresh producer pauses RGB for at least the recorded observed-input gap; no original timestamp edits')
        assert fixture.status and fixture.status['mode']=='STOPPED',result
        assert nonzero,result
        assert all(abs(v[1])<=.08 and v[2]==0 and abs(v[3])<=.25 for v in fixture.command_log)
        assert all(v[1:]==(0.,0.,0.) for v in fixture.command_log if stopped_at and v[0]>stopped_at+.1)
        if args.case=='fresh20' or args.project:
            assert result['active_span_s']>=19.4,result
            assert fixture.status['reason']=='duration_complete',result
        if args.case=='fresh20':
            diagnostic=json.loads((root/'sensor-diagnostics.json').read_text())
            assert all(diagnostic['topics'][k]['messages']>10 for k in ('camera','rf2o','imu','lidar'))
            result['readonly_diagnostics']='PASS'
        elif args.case not in ('real_cuda',):
            assert injected is not None and stopped_at is not None
            assert result['injection_to_stop_s']<.8,result
        result['status']='PASS'
    finally:
        for p in processes.values():
            if p.poll() is None:os.killpg(p.pid,signal.SIGINT)
        for p in processes.values():
            try:p.wait(timeout=4)
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
        for stream in streams:stream.close()
        if fixture:
            (root/'published_commands.json').write_text(json.dumps(fixture.command_log)+'\n')
            fixture.destroy_node();fixture.driver.destroy_node();fixture.estimator.destroy_node();rclpy.shutdown()
        (root/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
