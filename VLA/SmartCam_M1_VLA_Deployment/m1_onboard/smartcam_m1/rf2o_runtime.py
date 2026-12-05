"""Reuse existing RF2O, or start the already installed original RF2O binary."""
import json
from pathlib import Path
import signal
import subprocess
import sys
import time
import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from .common import setup_node

class RF2ORuntime(Node):
    def __init__(self):
        super().__init__('smartcam_m1_rf2o_supervisor')
        self.cfg,self.directory=setup_node(self,'rf2o_runtime');self.child=None
        until=time.monotonic()+2.
        while time.monotonic()<until:rclpy.spin_once(self,timeout_sec=.02)
        publishers=self.get_publishers_info_by_topic(self.cfg['topics']['rf2o'])
        if publishers:
            if len(publishers)!=1 or publishers[0].node_name not in ('rf2o_laser_odometry','rf2o_laser_odometry_node','smartcam_m1_rf2o'):
                raise RuntimeError('Existing odometry is not one qualified RF2O source')
        else:
            executable=Path('/home/ubuntu/third_party_ros2/third_party_ws/install/rf2o_laser_odometry/lib/rf2o_laser_odometry/rf2o_laser_odometry_node')
            if not executable.is_file():raise RuntimeError('BLOCKED: install the existing RF2O workspace; no replacement algorithm is used')
            params={'smartcam_m1_rf2o':{'ros__parameters':dict(laser_scan_topic=self.cfg['topics']['lidar'],
                odom_topic=self.cfg['topics']['rf2o'],base_frame_id=self.cfg['frames']['base'],
                odom_frame_id=self.cfg['frames']['odom'],publish_tf=False,init_pose_from_topic='',freq=10.)}}
            file=self.directory/'rf2o_parameters.yaml';file.write_text(json.dumps(params))
            self.child=subprocess.Popen([str(executable),'--ros-args','-r','__node:=smartcam_m1_rf2o','--params-file',str(file)],stdout=sys.stderr)
        self.create_timer(.2,self.check)
    def check(self):
        if self.child and self.child.poll() is not None:raise RuntimeError('RF2O process exited')

def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO);node=RF2ORuntime()
    def terminate(*_):raise KeyboardInterrupt
    signal.signal(signal.SIGINT,terminate);signal.signal(signal.SIGTERM,terminate)
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        if node.child and node.child.poll() is None:
            node.child.terminate()
            try:node.child.wait(timeout=2)
            except subprocess.TimeoutExpired:node.child.kill();node.child.wait()
        node.destroy_node();rclpy.shutdown()
