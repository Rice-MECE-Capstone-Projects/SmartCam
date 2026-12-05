"""Zero-only fallback for a final-publisher process failure. No motor algorithms."""
import json
import signal
import time
import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from geometry_msgs.msg import Twist
from std_msgs.msg import String
from .common import PREFIX,emit,setup_node

class Guardian(Node):
    def __init__(self):
        super().__init__('smartcam_m1_stop_guardian')
        self.cfg,self.directory=setup_node(self,'guardian')
        self.active=False;self.last=0.;self.publisher=None
        self.status=self.create_publisher(String,PREFIX+'/guardian',1)
        self.create_subscription(String,PREFIX+'/status',self.receive,1)
        self.create_timer(.02,self.tick)
    def receive(self,message):
        data=json.loads(message.data);self.last=time.monotonic()
        if self.publisher is None:self.active=data['mode']=='RUNNING'
    def zero(self,reason):
        if self.publisher is None:self.publisher=self.create_publisher(Twist,self.cfg['topics']['command'],1)
        self.publisher.publish(Twist())
        emit(self.status,dict(mode='STOPPED',reason=reason,epoch_ns=self.get_clock().now().nanoseconds,
                             applied_published_si=[0.,0.,0.],scope='zero_only_fallback'))
    def tick(self):
        if self.active and time.monotonic()-self.last>.20:self.zero('watchdog_heartbeat_lost')

def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO);node=Guardian()
    def terminate(*_):raise KeyboardInterrupt
    signal.signal(signal.SIGINT,terminate);signal.signal(signal.SIGTERM,terminate)
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        if node.active:
            until=time.monotonic()+.15
            while time.monotonic()<until:node.zero('lifecycle_shutdown');rclpy.spin_once(node,timeout_sec=.01)
        node.destroy_node();rclpy.shutdown()
