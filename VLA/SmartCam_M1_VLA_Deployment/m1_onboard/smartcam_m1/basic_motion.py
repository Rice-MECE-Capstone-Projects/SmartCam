"""Explicit basic-chassis commissioning; no VLA/camera contract is changed.

Reuses the production final publisher/guardian and the existing chassis PIDs.
Only RF2O, base-aligned calibrated IMU and LiDAR are control prerequisites.
An onsite basic-motion release is separate from a VLA release.
"""
import json
import math
from types import SimpleNamespace
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from .authorization import consume_basic
from .common import PREFIX, append, digest, emit, finite, fresh, setup_node
from .watchdog import Watchdog
from .low_level.pose_pid_controller import Limits, PosePID, ZERO
from .low_level.velocity_tracking_controller import VelocityPI


def feedback_check(data, cfg, now):
    """Validate actual independent feedback without inventing an RGB sample."""
    if not isinstance(data,dict) or data.get('config_sha256')!=digest(cfg):raise ValueError('sensor_config_mismatch')
    if not data.get('motion_feedback_valid'):raise ValueError(data.get('reason','independent_feedback_missing'))
    budget=round(cfg['safety']['freshness_ms']*1e6)
    for key in ('epoch_ns','odom_ns','odom_scan_ns','scan_ns','imu_ns'):fresh(data[key],now,budget)
    if data['odom_ns']!=data['odom_scan_ns']:raise ValueError('rf2o_native_scan_mismatch')
    if not finite(data['pose']+data['velocity']+data['gyro_base_rad_s']+[data['clearance_m']]):raise ValueError('nonfinite_feedback')
    if not cfg['imu']['bias_verified'] or not data['imu_bias_verified']:raise ValueError('imu_axis_bias_unverified')
    if data['clearance_m']<cfg['safety']['min_clearance_m']:raise ValueError('lidar_clearance')


def validate_basic(cfg):
    b=cfg['basic_motion']
    if b['mode'] not in ('velocity','position','heading','stop_acceptance'):raise ValueError('basic_mode')
    if type(b['duration_s']) not in (int,float) or not math.isfinite(b['duration_s']) or not .05<=b['duration_s']<=20:raise ValueError('basic_duration')
    if len(b['reference_si'])!=3 or not finite(b['reference_si']):raise ValueError('basic_reference')
    x,y,w=b['reference_si']
    if not 0<=x<=cfg['limits']['forward_m_s'] or y!=0 or abs(w)>cfg['limits']['yaw_rad_s']:raise ValueError('basic_reference_limits')
    for key,upper in [('velocity_kp',5.),('velocity_ki',1.)]:
        v=b[key]
        if type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=upper:raise ValueError(key)
    pose=b['relative_goal_m_rad']
    if len(pose)!=3 or not finite(pose) or not 0<=pose[0]<=.10 or pose[1]!=0 or abs(pose[2])>.25:raise ValueError('basic_relative_goal')
    if b['mode']=='heading' and pose[:2]!=[0.,0.]:raise ValueError('heading_translation')
    if b['mode']=='stop_acceptance' and (b['duration_s']>.25 or b['reference_si'][1:]!=[0.,0.] or not 0<b['reference_si'][0]<=.03 or cfg['limits']['forward_m_s']>.03):raise ValueError('stop_acceptance_reduced_envelope')
    return b


class BasicWatchdog(Watchdog):
    validate_sensor=staticmethod(feedback_check)
    consume_release=staticmethod(consume_basic)
    lease_owner='smartcam_m1_basic_pid'


class BasicPID(Node):
    """Native control with original stamps; WS clock offset cannot extend a lease."""
    def __init__(self):
        super().__init__('smartcam_m1_basic_pid')
        self.cfg,self.directory=setup_node(self,'basic_pid');self.basic=validate_basic(self.cfg)
        self.sensor=None;self.status=None;self.heartbeat=0;self.recording_ros_ns=0
        self.started=None;self.last=time.monotonic_ns();self.sequence=0;self.stopped=False
        self.bounds=Limits(**dict(speed=self.cfg['limits']['forward_m_s'],yaw_rate=self.cfg['limits']['yaw_rad_s'],
                                 acceleration=self.cfg['limits']['acceleration_m_s2'],yaw_acceleration=self.cfg['limits']['yaw_acceleration_rad_s2']))
        self.velocity=VelocityPI(self.bounds,self.basic['velocity_kp'],self.basic['velocity_ki'])
        self.pose=PosePID(**self.cfg['pid'],bounds=self.bounds)
        self.lease=self.create_publisher(String,PREFIX+'/lease',1)
        self.stop_pub=self.create_publisher(String,PREFIX+'/stop',1)
        self.telemetry=self.create_publisher(String,PREFIX+'/basic_telemetry',1)
        self.create_subscription(String,PREFIX+'/sensors',self.receive_sensor,1)
        self.create_subscription(String,PREFIX+'/status',self.receive_status,1)
        self.create_subscription(String,PREFIX+'/basic_operator',self.receive_operator,1)
        self.create_timer(1/self.cfg['experiment']['control_hz'],self.tick)

    def receive_sensor(self,msg):self.sensor=json.loads(msg.data)
    def receive_status(self,msg):self.status=json.loads(msg.data)
    def receive_operator(self,msg):
        try:
            data=json.loads(msg.data)
            if data.get('stop'):return self.stop('operator_stop')
            if not self.status or data.get('session')!=self.status.get('session'):return
            if data.get('recording_ready') is True:
                self.heartbeat=time.monotonic_ns()
                self.recording_ros_ns=self.get_clock().now().nanoseconds
        except (ValueError,TypeError):self.stop('invalid_operator_message')

    def stop(self,reason):
        if not self.stopped:emit(self.stop_pub,dict(reason=reason))
        self.stopped=True;self.velocity.reset();self.pose.cancel()

    def tick(self):
        mono=time.monotonic_ns();now=self.get_clock().now().nanoseconds
        dt=(mono-self.last)/1e9;self.last=mono
        reference=ZERO;output=ZERO;reason='waiting_authorized_watchdog'
        try:
            if self.stopped:return
            if not self.status or not self.status.get('session'):return
            if self.status['mode']=='STOPPED':return self.stop(self.status['reason'])
            fresh(self.status['epoch_ns'],now,250_000_000)
            feedback_check(self.sensor,self.cfg,now)
            if not self.status['motion_owner_valid']:return
            if self.status['prestart_still_s']<2 and self.started is None:return
            if mono-self.heartbeat>250_000_000:raise ValueError('operator_or_recording_heartbeat_lost')
            if self.started is None:
                self.started=mono
                self.pose.set_goal(self.basic['relative_goal_m_rad'],now-1_000_000,
                                   self.basic['duration_s'],relative_to=self.sensor['pose'])
            if mono-self.started>=self.basic['duration_s']*1e9:return self.stop('basic_duration_complete')
            state=SimpleNamespace(pose=self.sensor['pose'],velocity=self.sensor['velocity'],stamp=self.sensor['odom_ns'])
            if self.basic['mode'] in ('velocity','stop_acceptance'):
                reference=tuple(self.basic['reference_si'])
                output=self.velocity.step(reference,state.velocity,dt)
            else:
                output=self.pose.step(state,now)
                if self.pose.settled:return self.stop('basic_goal_reached')
            # Retain the existing forward-only physical envelope. Do not reinterpret
            # negative/lateral PID values as a separately authorized manoeuvre.
            output=(max(0.,output[0]),0.,output[2])
            if self.basic['mode']=='stop_acceptance':output=(output[0],0.,0.)
            self.sequence+=1
            emit(self.lease,dict(protocol='smartcam_m1.lease.v1',session=self.status['session'],
                task=self.cfg['active_task'],config_sha256=digest(self.cfg),experiment_id=self.status['experiment_id'],
                seq=self.sequence,command_si=output,capture_ros_ns=self.sensor['odom_ns'],
                recording_ros_ns=self.recording_ros_ns,expires_ros_ns=now+round(self.cfg['safety']['lease_ms']*1e6),
                observation_id='basic-'+str(self.sensor['odom_ns']),observation_seq=self.sequence))
            reason='BASIC_PID'
        except (ValueError,TypeError,KeyError) as e:
            reason=str(e)
            if self.started:self.stop(reason)
        finally:
            row=dict(native_ros_ns=now,native_mono_ns=mono,mode=self.basic['mode'],reason=reason,
                     reference_si=reference,pid_output_si=output,feedback=self.sensor,status=self.status,
                     elapsed_s=(mono-self.started)/1e9 if self.started else 0.,scope='REAL_BASIC_CHASSIS_NOT_VLA')
            emit(self.telemetry,row);append(self.directory/'basic_control.jsonl',row)


def main():
    import argparse,signal
    from rclpy.signals import SignalHandlerOptions
    p=argparse.ArgumentParser();p.add_argument('role',choices=('pid','watchdog'));args,ros=p.parse_known_args()
    rclpy.init(args=ros,signal_handler_options=SignalHandlerOptions.NO)
    node=BasicPID() if args.role=='pid' else BasicWatchdog()
    def end(*_):raise KeyboardInterrupt
    signal.signal(signal.SIGINT,end);signal.signal(signal.SIGTERM,end)
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        node.stop('basic_node_termination')
        if isinstance(node,Watchdog):node.tick()
        node.destroy_node();rclpy.shutdown()

if __name__=='__main__':main()
