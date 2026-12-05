"""Production onboard action → reference → position/heading PID → expiring lease.

Only the independent watchdog publishes the stock controller's Twist interface.
"""
import json
import math
import time
import uuid

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from .common import PREFIX, append, digest, emit, finite, fresh, sensor_check, setup_node
from .action_processing import constrain
from .low_level.pose_pid_controller import Limits, PosePID, ZERO
from .low_level.state_estimator import State, wrap
from .low_level.vla_reference_generator import VLAReference

class Gateway(Node):
    def __init__(self):
        super().__init__('smartcam_m1_gateway')
        self.cfg,self.directory=setup_node(self,'gateway')
        self.sensor=None;self.action=None;self.goal=None;self.sequence=-1;self.reason='DISARMED'
        self.reference=VLAReference()
        bounds=self.cfg['limits'];g=self.cfg['pid']
        self.pid=PosePID(g['kp'],g['ki'],g['kd'],Limits(bounds['forward_m_s'],bounds['yaw_rad_s'],
            bounds['acceleration_m_s2'],bounds['yaw_acceleration_rad_s2']))
        self.publisher=self.create_publisher(String,PREFIX+'/lease',1)
        self.telemetry=self.create_publisher(String,PREFIX+'/control',1)
        self.stop_pub=self.create_publisher(String,PREFIX+'/stop',1)
        self.create_subscription(String,PREFIX+'/sensors',lambda m:setattr(self,'sensor',json.loads(m.data)),1)
        self.create_subscription(String,PREFIX+'/action',self.accept,1)
        self.create_subscription(String,PREFIX+'/goal',lambda m:setattr(self,'goal',json.loads(m.data)),1)
        self.create_subscription(String,PREFIX+'/stop',self.stop_message,1)
        self.create_timer(1/self.cfg['experiment']['control_hz'],self.tick)
        self.lease_seq=0;self.goal_since=None;self.last_goal_ns=None;self.fault=False

    def cancel(self,reason):
        self.reference.cancel();self.pid.cancel();self.action=None;self.reason=reason

    def stop_message(self,message):
        self.fault=True
        self.cancel('operator_stop')

    def accept(self,message):
        now=self.get_clock().now().nanoseconds
        try:
            action=json.loads(message.data)
            if self.fault:raise ValueError('gateway_latched')
            if action['config_sha256']!=digest(self.cfg) or action['task']!=self.cfg['active_task']:raise ValueError('task_or_config_mismatch')
            if type(action['seq']) is not int or action['seq']<=self.sequence:raise ValueError('action_sequence')
            self.sequence=action['seq']
            if self.action and self.action['session']!=action['session']:raise ValueError('action_session_changed')
            fresh(action['capture_ros_ns'],now,round(self.cfg['safety']['freshness_ms']*1e6))
            stamps=action['observation_stamps_ros_ns']
            if len(stamps)!=4 or not all(type(v) is int for v in stamps) or min(stamps)!=action['capture_ros_ns'] or max(stamps)-min(stamps)>round(self.cfg['safety']['pair_skew_ms']*1e6):
                raise ValueError('observation_pair_skew')
            if action['expires_ros_ns']!=action['capture_ros_ns']+round(self.cfg['safety']['freshness_ms']*1e6):raise ValueError('action_expiry_contract')
            if not self.sensor:raise ValueError('missing_sensor_status')
            sensor_check(self.sensor,self.cfg,now)
            if not finite(action['action']) or len(action['action'])!=2:raise ValueError('action_shape')
            vx,w=constrain(action['action'],self.cfg)
            action['constrained_reference_si']=[vx,w]
            fresh(action['recording_ros_ns'],now,round(self.cfg['safety']['freshness_ms']*1e6))
            # A new valid target can only reduce VLA speed, never generate steering.
            goal=self.qualified_goal(now)
            if goal:self.last_goal_ns=goal['capture_ros_ns']
            if goal:
                cfg=self.cfg['goal'];factor=max(0.,min(1.,(goal['distance_m']-cfg['distance_m'])/(cfg['slow_distance_m']-cfg['distance_m'])))
                vx*=factor
            reference=self.reference.update([vx,w],self.sensor['pose'],action['capture_ros_ns'],now,action['seq'],
                slot=min(.25,1/self.cfg['experiment']['inference_hz']))
            self.action=action;self.reason='tracking'
            if reference:
                # Preserve bounded PID state across renewals while replacing the goal.
                if self.pid.goal is None:
                    self.pid.set_goal(reference[0],now-1_000_000,.5,tolerance=(0.,0.))
                else:
                    self.pid.goal=reference[0];self.pid.until=min(now+500_000_000,self.reference.expiry)
            else:self.pid.cancel();self.reason='model_stop'
            # Renew the *new* reference immediately. Waiting for the next 20 Hz
            # tick can expire the old capture-based lease even after a timely
            # GPU reply arrived. PID acceleration bounds use the actual dt.
            self.tick()
        except (ValueError,KeyError,TypeError) as error:
            self.fault=True
            self.cancel(str(error))
            emit(self.stop_pub,dict(reason=str(error)))

    def qualified_goal(self,now):
        if not self.goal:return None
        g=self.goal
        if (g.get('qualified') is True and g.get('task')==self.cfg['active_task']
                and type(g.get('capture_ros_ns')) is int and 0<=now-g['capture_ros_ns']<=500_000_000
                and finite([g.get('distance_m'),g.get('bearing_rad')])):return g
        return None

    def tick(self):
        now=self.get_clock().now().nanoseconds;output=ZERO
        try:
            if not self.sensor:raise ValueError('missing_sensors')
            sensor_check(self.sensor,self.cfg,now)
            if self.action:
                fresh(self.action['recording_ros_ns'],now,round(self.cfg['safety']['freshness_ms']*1e6))
                fresh(self.action['capture_ros_ns'],now,round(self.cfg['safety']['freshness_ms']*1e6))
                state=State(self.sensor['odom_ns'],self.sensor['pose'],self.sensor['velocity'],'rf2o_imu')
                ref=self.reference.active(now)
                if ref and self.pid.goal is not None:
                    output=self.pid.step(state,now,feedforward=ref[1])
                    output=(max(0.,output[0]),0.,output[2])
                else:self.pid.cancel();self.reason='reference_expired'
            goal=self.qualified_goal(now)
            if self.last_goal_ns and not goal and now-self.last_goal_ns>500_000_000:
                raise ValueError('target_lost_after_lock')
            if goal and self.action:
                close=(goal['distance_m']<=self.cfg['goal']['distance_m'] and abs(goal['bearing_rad'])<=self.cfg['goal']['yaw_tolerance_rad'])
                still=math.hypot(*self.sensor['velocity'][:2])<=.015 and abs(self.sensor['velocity'][2])<=.04
                if close:
                    output=ZERO
                    self.goal_since=(self.goal_since or time.monotonic()) if still else None
                    if self.goal_since and time.monotonic()-self.goal_since>=self.cfg['goal']['dwell_s']:
                        self.cancel('goal_reached');self.fault=True
                else:self.goal_since=None
        except (ValueError,KeyError,TypeError) as error:
            if self.action:
                self.fault=True
                emit(self.stop_pub,dict(reason=str(error)))
            self.cancel(str(error))
        self.lease_seq+=1
        if self.action:
            emit(self.publisher,dict(protocol='smartcam_m1.lease.v1',session=self.action['session'],seq=self.lease_seq,
                experiment_id=self.action.get('experiment_id'),observation_id=self.action.get('observation_id'),
                observation_seq=self.action['seq'],task=self.cfg['active_task'],config_sha256=digest(self.cfg),
                capture_ros_ns=self.action['capture_ros_ns'],expires_ros_ns=min(self.action['expires_ros_ns'],now+round(self.cfg['safety']['lease_ms']*1e6)),
                recording_ros_ns=self.action['recording_ros_ns'],command_si=list(output)))
        state=self.sensor or {}
        error=None
        if self.pid.goal and state.get('pose'):
            error=[self.pid.goal[0]-state['pose'][0],self.pid.goal[1]-state['pose'][1],wrap(self.pid.goal[2]-state['pose'][2])]
        data=dict(epoch_ns=now,observation_seq=(self.action or {}).get('seq'),reason=self.reason,
            session=(self.action or {}).get('session'),experiment_id=(self.action or {}).get('experiment_id'),
            observation_id=(self.action or {}).get('observation_id'),feedback_odom_ros_ns=state.get('odom_ns'),
            action_capture_ros_ns=(self.action or {}).get('capture_ros_ns'),
            raw_vla_action=(self.action or {}).get('model_decoded_action'),canonical_vla_action=(self.action or {}).get('action'),
            raw_normalized_action=(self.action or {}).get('model_normalized_action'),reference=self.pid.goal,pid_command_si=output,
            constrained_reference_si=(self.action or {}).get('constrained_reference_si'),
            measured_pose=state.get('pose'),measured_velocity_si=state.get('velocity'),tracking_error_m_rad=error,
            goal_distance_m=(self.qualified_goal(now) or {}).get('distance_m'),
            goal_bearing_rad=(self.qualified_goal(now) or {}).get('bearing_rad'),
            goal_source=(self.qualified_goal(now) or {}).get('source'),
            config_sha256=digest(self.cfg),navigation_success=self.reason=='goal_reached')
        emit(self.telemetry,data);append(self.directory/'control.jsonl',data)
        if self.reason=='goal_reached':
            emit(self.stop_pub,dict(reason='goal_reached'))

def main():
    from rclpy.signals import SignalHandlerOptions
    import signal
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO);node=Gateway()
    def terminate(*_):raise KeyboardInterrupt
    signal.signal(signal.SIGINT,terminate);signal.signal(signal.SIGTERM,terminate)
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:node.destroy_node();rclpy.shutdown()
