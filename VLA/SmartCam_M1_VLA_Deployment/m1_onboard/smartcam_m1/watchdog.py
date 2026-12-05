"""Independent final publisher. Monotonic lease expiry and latched stop on M1."""
import json
import time
from collections import Counter

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from std_msgs.msg import String

from .authorization import consume
from .common import PREFIX, append, digest, emit, finite, fresh, sensor_check, setup_node
from .low_level.pose_pid_controller import Limits,limit

class Watchdog(Node):
    validate_sensor = staticmethod(sensor_check)
    consume_release = staticmethod(consume)
    lease_owner = 'smartcam_m1_gateway'

    def __init__(self):
        super().__init__('smartcam_m1_watchdog')
        self.cfg,self.directory=setup_node(self,'watchdog')
        self.declare_parameter('authorization','')
        self.release=self.consume_release(self.get_parameter('authorization').value,self.cfg)
        self.sensor=None;self.command=(0.,0.,0.);self.sequence=-1
        self.idle_since=None;self.idle_last=0
        bounds=self.cfg['limits'];self.bounds=Limits(bounds['forward_m_s'],bounds['yaw_rad_s'],bounds['acceleration_m_s2'],bounds['yaw_acceleration_rad_s2'])
        self.applied_previous=(0.,0.,0.);self.applied_last=time.monotonic_ns()
        self.expiry=0;self.started=None;self.stopped_ns=None;self.latched=False;self.reason='DISARMED'
        self.publisher=self.create_publisher(Twist,self.cfg['topics']['command'],1)
        self.status=self.create_publisher(String,PREFIX+'/status',1)
        self.create_subscription(String,PREFIX+'/sensors',self.sensor_message,1)
        self.create_subscription(String,PREFIX+'/lease',self.accept,1)
        self.create_subscription(String,PREFIX+'/stop',self.stop_message,1)
        self.create_timer(.02,self.tick)
        self.graph_ok=False;self.graph_after=time.monotonic()+1.
        self.graph_signature=None;self.pinned_signature=None;self.stable_graphs=0
        self.observation_id=None;self.observation_seq=None
        self.create_timer(.1,self.graph)

    def stop(self,reason):
        self.command=(0.,0.,0.)
        if not self.latched:self.reason=reason;self.stopped_ns=time.monotonic_ns()
        self.latched=True

    def stop_message(self,message):
        try:
            data=json.loads(message.data)
            reason=data.get('reason','operator_stop') if isinstance(data,dict) else 'operator_stop'
        except (ValueError,TypeError):reason='operator_stop'
        self.stop(reason[:256] if isinstance(reason,str) and reason else 'operator_stop')

    def sensor_message(self,message):
        self.sensor=json.loads(message.data)
        if self.started:return
        try:
            self.validate_sensor(self.sensor,self.cfg,self.get_clock().now().nanoseconds)
            native=self.sensor['odom_ns'];vx,vy,w=self.sensor['velocity']
            if native<=self.idle_last:return
            if native-self.idle_last>500_000_000:self.idle_since=None
            self.idle_last=native
            if (vx*vx+vy*vy)**.5>.015 or abs(w)>.04:self.idle_since=None
            elif self.idle_since is None:self.idle_since=native
        except (ValueError,KeyError,TypeError):self.idle_since=None

    def graph(self):
        if time.monotonic()<self.graph_after:return
        def publishers(topic):return Counter(p.node_name for p in self.get_publishers_info_by_topic(topic))
        def subscribers(topic):return Counter(p.node_name for p in self.get_subscriptions_info_by_topic(topic))
        cmd_readers=self.get_subscriptions_info_by_topic(self.cfg['topics']['command'])
        signature=tuple(sorted((p.node_name,bytes(p.endpoint_gid).hex()) for topic,method in
            ((self.cfg['topics']['command'],self.get_subscriptions_info_by_topic),
             ('/ros_robot_controller/set_motor',self.get_publishers_info_by_topic),
             ('/ros_robot_controller/set_motor',self.get_subscriptions_info_by_topic),
             (PREFIX+'/lease',self.get_publishers_info_by_topic)) for p in method(topic)))
        self.stable_graphs=self.stable_graphs+1 if signature==self.graph_signature else 1
        self.graph_signature=signature
        self.graph_ok=(self.stable_graphs>=3 and self.publisher.get_subscription_count()==1 and
            all(p.topic_type=='geometry_msgs/msg/Twist' for p in cmd_readers) and
            publishers('/cmd_vel')==Counter() and
            publishers(self.cfg['topics']['command'])==Counter({'smartcam_m1_watchdog':1}) and
            publishers('/ros_robot_controller/set_motor')==Counter({'odom_publisher':1}) and
            subscribers(self.cfg['topics']['command'])==Counter({'odom_publisher':1}) and
            subscribers('/ros_robot_controller/set_motor')==Counter({'ros_robot_controller':1}) and
            publishers(PREFIX+'/lease')==Counter({self.lease_owner:1}))
        if self.started and signature!=self.pinned_signature:self.graph_ok=False
        if self.started and not self.graph_ok:self.stop('motion_ownership_or_dds_lost')

    def accept(self,message):
        if not self.release or self.latched:return
        now=self.get_clock().now().nanoseconds;mono=time.monotonic_ns()
        try:
            data=json.loads(message.data)
            if not self.graph_ok:raise ValueError('ownership_not_qualified')
            if data['protocol']!='smartcam_m1.lease.v1':raise ValueError('lease_protocol')
            if data['session']!=self.release['session'] or data['task']!=self.release['task'] or data['config_sha256']!=digest(self.cfg):raise ValueError('lease_session_task_or_config')
            if data.get('experiment_id')!=self.release['experiment_id']:raise ValueError('experiment_id_mismatch')
            if type(data['seq']) is not int or data['seq']<=self.sequence:raise ValueError('lease_replay')
            if not self.sensor:raise ValueError('sensors_missing')
            self.validate_sensor(self.sensor,self.cfg,now)
            fresh(data['capture_ros_ns'],now,round(self.cfg['safety']['freshness_ms']*1e6))
            fresh(data['recording_ros_ns'],now,round(self.cfg['safety']['freshness_ms']*1e6))
            lifetime=data['expires_ros_ns']-now
            if not 0<lifetime<=round(self.cfg['safety']['lease_ms']*1e6):raise ValueError('lease_expired')
            values=data['command_si']
            if len(values)!=3 or not finite(values):raise ValueError('lease_command_shape')
            vx,vy,w=values;cfg=self.cfg['limits']
            if not 0<=vx<=cfg['forward_m_s'] or vy!=0 or abs(w)>cfg['yaw_rad_s']:raise ValueError('lease_limits')
            if self.started is None:
                if mono-self.release['created_mono_ns']>60_000_000_000:raise ValueError('authorization_wait_expired')
                if self.idle_since is None or self.sensor['odom_ns']-self.idle_since<2_000_000_000:
                    raise ValueError('measured_stationary_start_not_confirmed')
                self.started=mono
                self.pinned_signature=self.graph_signature
            self.expiry=mono+lifetime;self.sequence=data['seq'];self.command=values;self.reason='RUNNING'
            self.observation_id=data.get('observation_id');self.observation_seq=data['observation_seq']
        except (ValueError,KeyError,TypeError) as error:
            # Before initial discovery, remain disarmed; never extend a command.
            if self.started:self.stop(str(error))
            else:self.reason='WAITING: '+str(error)

    def tick(self):
        mono=time.monotonic_ns();now=self.get_clock().now().nanoseconds
        if self.started and not self.latched:
            if mono>=self.expiry:self.stop('command_lease_expired')
            elif mono-self.started>=min(self.cfg['experiment']['duration_s'],self.release['max_duration_s'])*1e9:self.stop('duration_complete')
            else:
                try:self.validate_sensor(self.sensor,self.cfg,now)
                except (ValueError,KeyError,TypeError) as error:self.stop(str(error))
        message=Twist()
        if self.started and not self.latched:
            command=limit(self.command,self.applied_previous,max(1e-6,min(.1,(mono-self.applied_last)/1e9)),self.bounds)
            message.linear.x,message.linear.y,message.angular.z=command
        self.applied_previous=(message.linear.x,message.linear.y,message.angular.z);self.applied_last=mono
        if self.release or self.latched:self.publisher.publish(message)
        result=dict(epoch_ns=now,monotonic_ns=mono,session=(self.release or {}).get('session'),
            experiment_id=(self.release or {}).get('experiment_id'),mode='STOPPED' if self.latched else 'RUNNING' if self.started else 'DISARMED',
            observation_id=self.observation_id,observation_seq=self.observation_seq,
            reason=self.reason,applied_published_si=[message.linear.x,message.linear.y,message.angular.z],
            applied_scope='published_command_not_measured_motion',motion_owner_valid=self.graph_ok,
            prestart_still_s=(self.idle_last-self.idle_since)/1e9 if self.idle_since else 0.,
            elapsed_s=((self.stopped_ns or mono)-self.started)/1e9 if self.started else 0.,
            physical_stop_confirmed=False,config_sha256=digest(self.cfg))
        emit(self.status,result);append(self.directory/'applied.jsonl',result)

def main():
    from rclpy.signals import SignalHandlerOptions
    import signal
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO);node=Watchdog()
    def terminate(*_):raise KeyboardInterrupt
    signal.signal(signal.SIGINT,terminate);signal.signal(signal.SIGTERM,terminate)
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        node.stop('node_termination');node.tick();node.destroy_node();rclpy.shutdown()
