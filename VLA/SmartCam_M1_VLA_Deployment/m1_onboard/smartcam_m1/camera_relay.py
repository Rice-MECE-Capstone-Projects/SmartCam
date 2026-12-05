"""Newest-frame lossless PNG relay. Encoding is outside the ROS callback thread."""
from concurrent.futures import ThreadPoolExecutor
import time
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data,QoSProfile,ReliabilityPolicy,HistoryPolicy
from sensor_msgs.msg import Image,CompressedImage
from std_msgs.msg import String
from .common import setup_node,stamp,emit

class CameraRelay(Node):
    def __init__(self):
        super().__init__('smartcam_m1_camera_relay')
        self.cfg,self.directory=setup_node(self,'camera_relay')
        cv2.setNumThreads(1)
        self.latest=None;self.last=-1;self.pending=None;self.pool=ThreadPoolExecutor(max_workers=1)
        self.latest_receipt=0
        self.pub=self.create_publisher(CompressedImage,'/smartcam/m1/rgb',qos_profile_sensor_data)
        self.timing=self.create_publisher(String,'/smartcam/m1/rgb_timing',1)
        qos=QoSProfile(depth=1,history=HistoryPolicy.KEEP_LAST,reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Image,self.cfg['topics']['camera'],self.receive,qos)
        self.create_timer(1/15,self.tick)
        self.create_timer(.005,self.flush)
    @staticmethod
    def encode(msg):
        if msg.encoding not in ('rgb8','bgr8') or msg.step<msg.width*3:raise ValueError('camera encoding')
        array=np.ndarray((msg.height,msg.width,3),np.uint8,buffer=msg.data,strides=(msg.step,3,1))
        bgr=array[:,:,::-1] if msg.encoding=='rgb8' else array
        small=cv2.resize(bgr,(320,240),interpolation=cv2.INTER_AREA)
        okay,data=cv2.imencode('.png',small,[cv2.IMWRITE_PNG_COMPRESSION,1])
        if not okay:raise RuntimeError('lossless relay encoding failed')
        result=CompressedImage();result.header=msg.header;result.format='rgb8; png compressed bgr8';result.data=data.tobytes()
        return result
    def flush(self):
        if self.pending and self.pending.done():
            result,timing=self.pending.result()
            self.pub.publish(result)
            timing.update(published_ros_ns=self.get_clock().now().nanoseconds,published_mono_ns=time.monotonic_ns(),bytes=len(result.data))
            emit(self.timing,timing);self.pending=None
    def receive(self,msg):
        self.latest=msg;self.latest_receipt=time.monotonic_ns()
    def encode_job(self,msg,receipt):
        started=time.monotonic_ns();result=self.encode(msg);finished=time.monotonic_ns()
        return result,dict(capture_ros_ns=stamp(msg.header),callback_mono_ns=receipt,encode_start_mono_ns=started,
            encode_end_mono_ns=finished,encode_ms=(finished-started)/1e6,callback_to_encode_ms=(started-receipt)/1e6)
    def tick(self):
        if self.pending is None and self.latest and stamp(self.latest.header)>self.last:
            self.last=stamp(self.latest.header);self.pending=self.pool.submit(self.encode_job,self.latest,self.latest_receipt)

def main():
    rclpy.init();node=CameraRelay()
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        node.pool.shutdown(wait=True,cancel_futures=True);node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
