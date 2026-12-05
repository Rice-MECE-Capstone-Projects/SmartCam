"""Offline acceptance of the staged M1 lease watchdog, using stock Twist output.

This version deliberately requires the private acceptance namespace. Installing
an onboard transport requires onsite ownership and motor-stop acceptance first.
"""
import json
import os
from pathlib import Path
import signal
import sys
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import String

KIT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(KIT),str(KIT/'deployment')]
from continuous_control import StopLease


def main():
    assert os.readlink('/proc/self/ns/net')==os.environ['SMARTCAM_INDOOR_NETNS']
    assert os.environ['SMARTCAM_INDOOR_NETNS']!=os.environ['SMARTCAM_INDOOR_HOST_NETNS']
    rclpy.init(args=[],signal_handler_options=SignalHandlerOptions.NO)
    node=rclpy.create_node('isolated_m1_onboard_watchdog')
    lease=StopLease()
    started=False
    stop=False
    def stopping(*_):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGTERM,stopping);signal.signal(signal.SIGINT,stopping)
    publisher=node.create_publisher(Twist,'/controller/cmd_vel',1)
    def receive(message):
        nonlocal started
        try:
            data=json.loads(message.data)
            lease.renew(data['seq'],data['command_si'],time.monotonic_ns())
            started=True
        except (ValueError,KeyError,TypeError):
            lease.output(time.monotonic_ns(),healthy=False)
    node.create_subscription(String,'/smartcam/offline_lease',receive,1)
    def tick():
        values=lease.output(time.monotonic_ns()) if started else (0.,0.,0.)
        message=Twist();message.linear.x,message.linear.y,message.angular.z=values
        publisher.publish(message)
    node.create_timer(.02,tick)
    try:
        while not stop:rclpy.spin_once(node,timeout_sec=.02)
    finally:
        publisher.publish(Twist())
        node.destroy_node();rclpy.shutdown()

if __name__=='__main__':main()
