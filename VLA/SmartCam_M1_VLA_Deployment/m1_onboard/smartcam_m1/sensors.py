"""Independent, bounded sensor ingestion. RGB callback never encodes an image."""
from collections import deque
import math
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.time import Time
from sensor_msgs.msg import Image, Imu, LaserScan
from nav_msgs.msg import Odometry
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener, TransformException

from .common import PREFIX, append, digest, emit, finite, fresh, setup_node, stamp

class Sensors(Node):
    def __init__(self):
        super().__init__('smartcam_m1_sensors')
        self.cfg,self.directory=setup_node(self,'sensors')
        self.last={};self.times={};self.scan_stamps=deque(maxlen=40);self.odometry=deque(maxlen=40)
        self.tf=Buffer();self.listener=TransformListener(self.tf,self)
        self.publisher=self.create_publisher(String,PREFIX+'/sensors',1)
        qos=QoSProfile(depth=1,history=HistoryPolicy.KEEP_LAST,reliability=ReliabilityPolicy.BEST_EFFORT)
        for key,cls in [('camera',Image),('rf2o',Odometry),('imu',Imu),('lidar',LaserScan)]:
            self.create_subscription(cls,self.cfg['topics'][key],lambda msg,k=key:self.accept(k,msg),qos)
        self.create_timer(1/self.cfg['experiment']['control_hz'],self.tick)

    def accept(self,key,msg):
        try:
            n=stamp(msg.header)
            if key in self.times and n<=self.times[key][0]:return
            self.times[key]=(n,time.monotonic_ns())
            self.last[key]=msg
            if key=='lidar':self.scan_stamps.append(n)
            if key=='rf2o':self.odometry.append(msg)
        except ValueError:return

    def tick(self):
        now=self.get_clock().now().nanoseconds
        result=dict(epoch_ns=now,config_sha256=digest(self.cfg),valid=False,motion_feedback_valid=False,reason='waiting_sensors',
                    receipt_mono_ns={k:v[1] for k,v in self.times.items()})
        try:
            for key in ('rf2o','imu','lidar'):
                if key not in self.last:raise ValueError('missing_'+key)
                fresh(self.times[key][0],now,round(self.cfg['safety']['freshness_ms']*1e6))
            publishers=self.get_publishers_info_by_topic(self.cfg['topics']['rf2o'])
            if len(publishers)!=1 or publishers[0].node_name not in ('rf2o_laser_odometry','rf2o_laser_odometry_node','smartcam_m1_rf2o'):
                raise ValueError('independent_rf2o_publisher_unqualified')
            odom,imu,scan=(self.last[k] for k in ('rf2o','imu','lidar'))
            odom=next((o for o in reversed(self.odometry) if stamp(o.header) in self.scan_stamps),None)
            if odom is None:raise ValueError('rf2o_native_scan_missing')
            odom_ns=stamp(odom.header)
            fresh(odom_ns,now,round(self.cfg['safety']['freshness_ms']*1e6))
            if odom.header.frame_id!=self.cfg['frames']['odom'] or odom.child_frame_id!=self.cfg['frames']['base']:raise ValueError('rf2o_frame')
            if scan.header.frame_id!=self.cfg['frames']['lidar']:raise ValueError('lidar_frame')
            self.tf.lookup_transform(self.cfg['frames']['base'],scan.header.frame_id,Time())
            transform=self.tf.lookup_transform(self.cfg['frames']['base'],imu.header.frame_id,Time.from_msg(imu.header.stamp)).transform
            q=odom.pose.pose.orientation
            if abs(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w-1)>.01 or math.hypot(q.x,q.y)>.03:raise ValueError('rf2o_quaternion')
            yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
            rotation=transform.rotation
            if abs(sum(x*x for x in (rotation.x,rotation.y,rotation.z,rotation.w))-1)>.01:raise ValueError('imu_tf_quaternion')
            # Rotate the actual gyro vector into base. Do not treat raw z as aligned.
            import numpy as np
            axis=np.array([rotation.x,rotation.y,rotation.z]);v=np.array([imu.angular_velocity.x,imu.angular_velocity.y,imu.angular_velocity.z])
            gyro=v+2*rotation.w*np.cross(axis,v)+2*np.cross(axis,np.cross(axis,v))
            forward=math.radians(self.cfg['runtime']['lidar_forward_deg'])
            clear=[float(v) for i,v in enumerate(scan.ranges) if math.isfinite(v) and scan.range_min<=v<=scan.range_max
                   and abs(math.remainder(scan.angle_min+i*scan.angle_increment-forward,math.tau))<=math.pi/6]
            if not clear:raise ValueError('no_forward_scan')
            pose=[odom.pose.pose.position.x,odom.pose.pose.position.y,yaw]
            velocity=[odom.twist.twist.linear.x,odom.twist.twist.linear.y,float(gyro[2])-self.cfg['imu']['bias_rad_s']]
            if not self.cfg['imu']['bias_verified']:velocity[2]=odom.twist.twist.angular.z
            if not finite(pose+velocity+clear):raise ValueError('nonfinite_sensor')
            result.update(motion_feedback_valid=True,rgb_ns=self.times.get('camera',(0,0))[0],odom_ns=odom_ns,
                odom_scan_ns=odom_ns,scan_ns=self.times['lidar'][0],imu_ns=self.times['imu'][0],
                pose=pose,velocity=velocity,rf2o_velocity=[odom.twist.twist.linear.x,odom.twist.twist.linear.y,odom.twist.twist.angular.z],
                heading_source='independent_rf2o',gyro_base_rad_s=gyro.tolist(),clearance_m=min(clear),
                imu_bias_verified=self.cfg['imu']['bias_verified'])
            camera=self.last.get('camera')
            if camera is None:raise ValueError('missing_camera')
            fresh(self.times['camera'][0],now,round(self.cfg['safety']['freshness_ms']*1e6))
            if camera.encoding not in ('rgb8','bgr8') or (camera.width,camera.height)!=(640,480):raise ValueError('camera_contract')
            result.update(valid=True,reason='qualified')
        except (ValueError,TransformException) as error:result.update(reason=str(error))
        emit(self.publisher,result)

def main():
    from rclpy.signals import SignalHandlerOptions
    import signal
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO);node=Sensors()
    def terminate(*_):raise KeyboardInterrupt
    signal.signal(signal.SIGINT,terminate);signal.signal(signal.SIGTERM,terminate)
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:node.destroy_node();rclpy.shutdown()
