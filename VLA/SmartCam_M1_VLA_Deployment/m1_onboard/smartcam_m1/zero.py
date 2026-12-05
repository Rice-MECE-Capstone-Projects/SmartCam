"""Explicit lifecycle fallback. Publish only zero via the original Twist interface."""
import time
import rclpy
from geometry_msgs.msg import Twist

def main():
    rclpy.init();node=rclpy.create_node('smartcam_m1_shutdown_zero')
    publisher=node.create_publisher(Twist,'/controller/cmd_vel',1)
    try:
        until=time.monotonic()+.8
        while time.monotonic()<until:
            publisher.publish(Twist());rclpy.spin_once(node,timeout_sec=.02)
    finally:node.destroy_node();rclpy.shutdown()
