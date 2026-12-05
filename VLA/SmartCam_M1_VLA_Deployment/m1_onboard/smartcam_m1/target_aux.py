"""Auxiliary Chair YOLO / explicitly confirmed Door ROI with registered RGB-D.

This node never creates a motion decision. Its output may reduce VLA speed or
verify a stop. Door has no qualified automatic classifier in the saved assets.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import time
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image,CameraInfo
from std_msgs.msg import String
from tf2_ros import Buffer,TransformListener,TransformException
from .common import PREFIX,emit,setup_node,stamp

def locate(rgb,depth,info,box,transform,depth_info):
    if abs(stamp(rgb.header)-stamp(depth.header))>80_000_000:raise ValueError('rgb_depth_time_skew')
    if depth.encoding!='16UC1' or (depth.width,depth.height)!=(rgb.width,rgb.height):raise ValueError('depth_registration_unqualified')
    if depth.header.frame_id!=rgb.header.frame_id or info.header.frame_id!=rgb.header.frame_id:raise ValueError('aligned_depth_frame_required')
    if (info.width,info.height)!=(rgb.width,rgb.height) or min(info.k[0],info.k[4])<=0:raise ValueError('camera_intrinsics_invalid')
    if depth_info is None or (depth_info.width,depth_info.height)!=(depth.width,depth.height) or depth_info.header.frame_id!=depth.header.frame_id or not np.allclose(info.k,depth_info.k,atol=.02):
        raise ValueError('depth_camera_registration_not_verified')
    x0,y0,x1,y1=box
    if not(0<=x0<x1<=rgb.width and 0<=y0<y1<=rgb.height):raise ValueError('bbox_outside_image')
    grid=np.ndarray((depth.height,depth.width),dtype='>u2' if depth.is_bigendian else '<u2',buffer=depth.data,strides=(depth.step,2))
    patch=grid[int(y0+.32*(y1-y0)):int(y1-.32*(y1-y0))+1,int(x0+.32*(x1-x0)):int(x1-.32*(x1-x0))+1]
    values=patch[(patch>=150)&(patch<=6000)]
    if len(values)<12 or len(values)<.35*patch.size:raise ValueError('insufficient_registered_depth')
    q1,z,q3=np.percentile(values,[25,50,75])/1000.
    if q3-q1>.30:raise ValueError('ambiguous_target_depth')
    u,v=(x0+x1)/2,(y0+y1)/2
    point=np.array([(u-info.k[2])*z/info.k[0],(v-info.k[5])*z/info.k[4],z])
    q=transform.rotation;axis=np.array([q.x,q.y,q.z])
    if abs(sum(n*n for n in (q.x,q.y,q.z,q.w))-1)>.01:raise ValueError('invalid_camera_base_tf')
    rotated=point+2*q.w*np.cross(axis,point)+2*np.cross(axis,np.cross(axis,point))
    t=transform.translation;x,y,h=rotated+np.array([t.x,t.y,t.z])
    return dict(distance_m=math.hypot(x,y),bearing_rad=math.atan2(y,x),base_xyz_m=[float(x),float(y),float(h)])

class TargetAux(Node):
    def __init__(self):
        super().__init__('smartcam_m1_target_aux')
        self.cfg,self.directory=setup_node(self,'target_aux');self.rgb=None;self.depth=deque(maxlen=10);self.info=None;self.depth_info=None;self.roi=None
        self.tf=Buffer();self.listener=TransformListener(self.tf,self);self.pending=None;self.pool=ThreadPoolExecutor(max_workers=1)
        self.model=None;self.last=-1
        self.pub=self.create_publisher(String,PREFIX+'/goal',1)
        for name,cls,accept in [('camera',Image,lambda m:setattr(self,'rgb',m)),('depth',Image,self.depth.append),('camera_info',CameraInfo,lambda m:setattr(self,'info',m)),('depth_info',CameraInfo,lambda m:setattr(self,'depth_info',m))]:
            self.create_subscription(cls,self.cfg['topics'][name],accept,qos_profile_sensor_data)
        self.create_subscription(String,PREFIX+'/confirmed_roi',lambda m:setattr(self,'roi',json.loads(m.data)),1)
        self.create_timer(.1,self.tick)
    def tick(self):
        if self.pending and self.pending.done():emit(self.pub,self.pending.result());self.pending=None
        if self.rgb and self.pending is None and stamp(self.rgb.header)>self.last:
            self.last=stamp(self.rgb.header);rgb=self.rgb
            depth=min(self.depth,key=lambda m:abs(stamp(m.header)-self.last),default=None)
            transform=None
            try:transform=self.tf.lookup_transform(self.cfg['frames']['base'],rgb.header.frame_id,Time.from_msg(rgb.header.stamp)).transform
            except TransformException:pass
            self.pending=self.pool.submit(self.process,rgb,depth,self.info,transform,self.roi,self.depth_info)
    def process(self,rgb,depth,info,transform,roi,depth_info):
        task=self.cfg['active_task'];data=dict(task=task,capture_ros_ns=stamp(rgb.header),qualified=False,status='target_missing')
        try:
            if task=='chair':
                weights=Path('/home/ubuntu/ros2_ws/src/yolov5_ros2/config/yolov5s.pt')
                if not weights.is_file():raise ValueError('BLOCKED_existing_stock_yolov5s_weights_missing')
                if self.model is None:
                    from yolov5 import YOLOv5
                    self.model=YOLOv5(str(weights),device='cpu')
                array=np.ndarray((rgb.height,rgb.width,3),np.uint8,buffer=rgb.data,strides=(rgb.step,3,1))
                image=np.ascontiguousarray(array if rgb.encoding=='rgb8' else array[:,:,::-1])
                found=self.model.predict(image,size=640)
                chairs=[r for r in found.pred[0].tolist() if found.names[int(r[5])]=='chair' and r[4]>=.25]
                if len(chairs)!=1:raise ValueError('chair_missing_or_ambiguous')
                box=chairs[0][:4];data['source']='stock_yolov5s_chair'
            else:
                if not roi or roi.get('confirmed') is not True or roi.get('task')!='door':raise ValueError('BLOCKED_no_automatic_door_classifier_confirm_ROI_onsite')
                if not 0<=stamp(rgb.header)-roi['capture_ros_ns']<=500_000_000:raise ValueError('door_ROI_expired')
                box=roi['box'];data['source']='operator_confirmed_door_ROI'
            if depth is None or info is None or transform is None:raise ValueError('waiting_registered_depth_intrinsics_and_base_TF')
            data.update(locate(rgb,depth,info,box,transform,depth_info),box=box,qualified=True,status='located')
        except Exception as error:data['status']=str(error)
        return data

def main():
    rclpy.init();node=TargetAux()
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        node.pool.shutdown(wait=True,cancel_futures=True);node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
