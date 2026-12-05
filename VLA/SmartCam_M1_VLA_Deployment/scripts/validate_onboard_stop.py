"""Run a separate watchdog process and withdraw its DDS input in private ROS."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import rclpy
from geometry_msgs.msg import Twist
from std_msgs.msg import String

kit=Path(__file__).resolve().parents[1]
assert os.readlink('/proc/self/ns/net')==os.environ['SMARTCAM_INDOOR_NETNS']
child=subprocess.Popen([sys.executable,'-B',str(kit/'deployment/onboard_stop.py')])
rclpy.init();node=rclpy.create_node('isolated_watchdog_observer')
received=[]
node.create_subscription(Twist,'/controller/cmd_vel',lambda m:received.append((time.monotonic_ns(),m.linear.x,m.angular.z)),1)
pub=node.create_publisher(String,'/smartcam/offline_lease',1)
def spin(seconds):
    end=time.monotonic()+seconds
    while time.monotonic()<end:rclpy.spin_once(node,timeout_sec=.01)
try:
    end=time.monotonic()+5
    while pub.get_subscription_count()!=1 and time.monotonic()<end:spin(.03)
    assert pub.get_subscription_count()==1
    for i in range(10):
        msg=String();msg.data=json.dumps(dict(seq=i,command_si=[.03,0.,.1]));pub.publish(msg);spin(.05)
    assert any(v>0 for _,v,_ in received)
    lost=time.monotonic_ns();node.destroy_publisher(pub)
    spin(.55)
    zeros=[t for t,v,w in received if t>lost+100_000_000 and v==0. and w==0.]
    assert zeros and (zeros[0]-lost)/1e9<=.5
    # A new writer and newer sequence must not revive the stopped lease.
    pub=node.create_publisher(String,'/smartcam/offline_lease',1);spin(.2)
    msg=String();msg.data=json.dumps(dict(seq=100,command_si=[.03,0.,.1]));pub.publish(msg);spin(.25)
    assert all(v==0. and w==0. for t,v,w in received if t>zeros[0])
    print(json.dumps(dict(status='PASS',separate_process=True,input_publisher_disappeared=True,
                         stop_delay_s=(zeros[0]-lost)/1e9,automatic_motion_recovery=False,
                         hardware_messages=0,physical_installation='PHYSICAL_VALIDATION_PENDING')))
finally:
    child.terminate();child.wait(timeout=3)
    node.destroy_node();rclpy.shutdown()
