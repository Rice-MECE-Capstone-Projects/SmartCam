"""Read-only YOLOv5s and registered RGB-D Chair grounding on the MentorPi."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import math

import numpy as np


class ChairGrounding:
    def __init__(self, node, qos):
        from sensor_msgs.msg import CameraInfo, Image
        from tf2_ros import Buffer, TransformListener

        base = "/ascamera/camera_publisher"
        self.depth = deque(maxlen=8)
        self.calibration = {}
        self.node = node
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, node, spin_thread=False)
        self.subscriptions = [
            node.create_subscription(Image, f"{base}/depth0/image_raw", self.depth.append, qos),
            node.create_subscription(CameraInfo, f"{base}/rgb0/camera_info",
                                     lambda msg: self.calibration.update(rgb=msg), qos),
            node.create_subscription(CameraInfo, f"{base}/depth0/camera_info",
                                     lambda msg: self.calibration.update(depth=msg), qos),
        ]
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self.model = None

    @staticmethod
    def stamp(image):
        return image.header.stamp.sec * 10**9 + image.header.stamp.nanosec

    def offer(self, rgb):
        from rclpy.time import Time
        from tf2_ros import TransformException

        if self.pending is not None:
            return
        depth = min(self.depth, key=lambda msg: abs(self.stamp(msg) - self.stamp(rgb)), default=None)
        calibration = self.calibration.copy()
        transform = None
        try:
            transform = self.tf.lookup_transform("base_footprint", rgb.header.frame_id, Time()).transform
        except TransformException:
            pass
        self.pending = self.worker.submit(self.detect, rgb, depth, calibration, transform)

    def take(self):
        if self.pending is None or not self.pending.done():
            return None
        work, self.pending = self.pending, None
        return work.result()

    def close(self):
        self.worker.shutdown(wait=True, cancel_futures=True)

    def detect(self, rgb, depth, calibration, transform):
        if self.model is None:
            import torch
            from yolov5 import YOLOv5

            torch.set_num_threads(2)
            self.model = YOLOv5("/home/ubuntu/ros2_ws/src/yolov5_ros2/config/yolov5s.pt", device="cpu")
        result = dict(rgb_stamp_ns=self.stamp(rgb), detector="stock YOLOv5s", status="no Chair detection")
        if rgb.encoding not in ("rgb8", "bgr8"):
            return dict(result, status="unsupported RGB encoding")
        array = np.ndarray((rgb.height, rgb.width, 3), dtype=np.uint8,
                           buffer=bytes(rgb.data), strides=(rgb.step, 3, 1))
        image = np.ascontiguousarray(array if rgb.encoding == "rgb8" else array[:, :, ::-1])
        found = self.model.predict(image, size=640)
        chairs = [row for row in found.pred[0].tolist() if found.names[int(row[5])] == "chair"]
        if not chairs:
            return result
        x0, y0, x1, y1, score, _ = max(chairs, key=lambda row: row[4])
        u, v = (x0+x1)/2, (y0+y1)/2
        result.update(box=[x0,y0,x1,y1], center=[u,v], score=score,
                      alternatives=len(chairs), clipped=min(x0,y0,rgb.width-x1,rgb.height-y1) < 3)

        info, depth_info = calibration.get("rgb"), calibration.get("depth")
        if depth is None or info is None or depth_info is None:
            return dict(result, status="waiting for RGB-D calibration")
        age = abs(self.stamp(rgb) - self.stamp(depth))
        result.update(depth_stamp_ns=self.stamp(depth), rgb_depth_skew_ms=age/1e6)
        if (age > 80_000_000 or depth.encoding != "16UC1"
                or not rgb.header.frame_id == depth.header.frame_id == info.header.frame_id == depth_info.header.frame_id
                or any((m.width,m.height) != (rgb.width,rgb.height) for m in (depth,info,depth_info))
                or not np.allclose(info.k, depth_info.k, atol=.02)):
            return dict(result, status="RGB/depth registration or timing unqualified")
        x_pad, y_pad = .32*(x1-x0), .32*(y1-y0)
        left, right = max(0,int(x0+x_pad)), min(rgb.width, int(x1-x_pad)+1)
        top, bottom = max(0,int(y0+y_pad)), min(rgb.height, int(y1-y_pad)+1)
        grid = np.ndarray((depth.height, depth.width), dtype=">u2" if depth.is_bigendian else "<u2",
                          buffer=bytes(depth.data), strides=(depth.step, 2))
        region = grid[top:bottom, left:right]
        values = region[(region >= 150) & (region <= 6000)]
        if len(values) < 12 or len(values) < .35*region.size:
            return dict(result, status="insufficient valid center depth")
        q1, median, q3 = np.percentile(values, [25,50,75]) / 1000.
        result.update(depth_samples=len(values), depth_iqr_m=float(q3-q1))
        if q3-q1 > .30 or min(info.k[0],info.k[4]) <= 0:
            return dict(result, status="ambiguous center depth")
        z = float(median)
        point = np.array([(u-info.k[2])*z/info.k[0], (v-info.k[5])*z/info.k[4], z])
        result.update(optical_xyz_m=point.tolist(), distance_m=math.hypot(point[0],z),
                      bearing_deg=math.degrees(math.atan2(-point[0],z)), direction_frame="camera")
        if transform is None:
            return dict(result, status="located in camera; base TF unavailable")
        q = transform.rotation
        axis = np.array([q.x,q.y,q.z])
        t = transform.translation
        rotated = point + 2*q.w*np.cross(axis,point) + 2*np.cross(axis,np.cross(axis,point))
        x,y,height = rotated + np.array([t.x,t.y,t.z])
        result.update(base_xyz_m=[float(x),float(y),float(height)], distance_m=math.hypot(x,y),
                      bearing_deg=math.degrees(math.atan2(y,x)), direction_frame="base_footprint", status="located")
        return result
