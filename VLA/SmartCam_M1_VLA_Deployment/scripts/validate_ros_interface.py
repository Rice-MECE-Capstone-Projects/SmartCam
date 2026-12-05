"""Exercise actual Humble DDS, Twist and stock Mecanum code in a private netns."""
import ast
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import rclpy
from geometry_msgs.msg import Twist
from rclpy.serialization import serialize_message, deserialize_message

KIT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KIT), str(KIT / "deployment")]
from hiwonder_chassis import COMMAND_TOPIC

assert os.readlink("/proc/self/ns/net") == os.environ["SMARTCAM_INDOOR_NETNS"]
assert os.environ["SMARTCAM_INDOOR_NETNS"] != os.environ["SMARTCAM_INDOOR_HOST_NETNS"]
vendor = Path(os.environ["SMARTCAM_VENDOR_WS"]) / "src/driver/controller/controller"
spec = importlib.util.spec_from_file_location('stock_mecanum', vendor / 'mecanum.py')
stock = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stock)
syntax = ast.parse((vendor / 'odom_publisher_node.py').read_text())
callback = next(n for n in ast.walk(syntax) if isinstance(n, ast.FunctionDef) and n.name == 'cmd_vel_callback')
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[callback], type_ignores=[])), str(vendor), 'exec'), scope)
motors = []
controller = SimpleNamespace(machine_type='MentorPi_Mecanum',
    mecanum=stock.MecanumChassis(wheelbase=.1368, track_width=.1446, wheel_diameter=.065),
    motor_pub=SimpleNamespace(publish=motors.append))
rclpy.init()
node = rclpy.create_node('overnight_isolated_stock_interface')
received = []
def receive(message):
    scope['cmd_vel_callback'](controller, message)
    received.append(message)
sub = node.create_subscription(Twist, COMMAND_TOPIC, receive, 1)
pub = node.create_publisher(Twist, COMMAND_TOPIC, 1)
end = time.monotonic() + 5
while pub.get_subscription_count() != 1 and time.monotonic() < end:
    rclpy.spin_once(node, timeout_sec=.05)
assert pub.get_subscription_count() == 1
for vx, vy, omega in ((.03,0.,0.), (0.,.03,0.), (0.,0.,.1), (0.,0.,0.)):
    message = Twist()
    message.linear.x, message.linear.y, message.angular.z = vx,vy,omega
    assert deserialize_message(serialize_message(message), Twist) == message
    before = len(received)
    pub.publish(message)
    until = time.monotonic() + 2
    while len(received) == before and time.monotonic() < until:
        rclpy.spin_once(node, timeout_sec=.02)
    assert len(received) == before + 1
signs = [[(m.rps > 0) - (m.rps < 0) for m in row.data] for row in motors]
assert signs == [[-1,-1,1,1],[1,-1,1,-1],[1,1,1,1],[0,0,0,0]], signs
node.destroy_subscription(sub)
until = time.monotonic() + 3
while pub.get_subscription_count() and time.monotonic() < until:
    rclpy.spin_once(node, timeout_sec=.03)
assert pub.get_subscription_count() == 0
node.destroy_node()
rclpy.shutdown()
print(json.dumps(dict(status='PASS', interface=COMMAND_TOPIC, type='geometry_msgs/msg/Twist',
                     stock_motor_signs=signs, subscriber_loss_detected=True,
                     isolated_network=True, hardware_messages=0)))
