"""Stream original sensor data to an authenticated reader. RF2O publishes only a run-scoped diagnostic topic."""
import json, os, signal, struct, subprocess, sys, tempfile, time, uuid
from pathlib import Path
import zlib

import rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from rclpy.serialization import serialize_message
from sensor_msgs.msg import Image, Imu, LaserScan

duration = float(sys.argv[1])
assert 2 <= duration <= 600
topic = "/smartcam_1705_diagnostics/record_" + uuid.uuid4().hex[:10]
estimator = "smartcam_1705_record_rf2o"
exe = "/home/ubuntu/third_party_ros2/third_party_ws/install/rf2o_laser_odometry/lib/rf2o_laser_odometry/rf2o_laser_odometry_node"
wire = struct.Struct("!cI")
stream = sys.stdout.buffer
last = {}
transport = None
if "--udp-only" in sys.argv[2:]:
    # This profile is inherited only by the diagnostic RF2O child.
    transport = tempfile.TemporaryDirectory(prefix="m1-dds-udp.")
    profile = Path(transport.name) / "udp.xml"
    profile.write_text("""<?xml version="1.0" encoding="UTF-8"?>
<profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
  <transport_descriptors>
    <transport_descriptor><transport_id>m1_udp</transport_id><type>UDPv4</type></transport_descriptor>
  </transport_descriptors>
  <participant profile_name="m1_udp" is_default_profile="true">
    <rtps><userTransports><transport_id>m1_udp</transport_id></userTransports><useBuiltinTransports>false</useBuiltinTransports></rtps>
  </participant>
</profiles>
""")
    os.environ["FASTRTPS_DEFAULT_PROFILES_FILE"] = str(profile)
rclpy.init()
node = rclpy.create_node("smartcam_1705_read_only_capture", enable_rosout=False, start_parameter_services=False)
grounding = ChairGrounding(node, qos_profile_sensor_data) if "--chair-grounding" in sys.argv[2:] else None
last_grounding = 0.

def write_packet(kind, payload):
    stream.write(wire.pack(kind, len(payload)))
    stream.write(payload)
    stream.flush()


def accept(msg, kind, period):
    global last_grounding
    now = time.monotonic()
    if now - last.get(kind, 0.) < period:
        return
    raw = serialize_message(msg)
    if kind == b"R":
        smaller = zlib.compress(raw, level=1)
        if len(smaller) < len(raw):
            kind, raw = b"Z", smaller
    write_packet(kind, raw)
    last[b"R" if kind == b"Z" else kind] = now
    if grounding is not None and kind in (b"R", b"Z") and now-last_grounding >= .45:
        grounding.offer(msg)
        last_grounding = now

child = None
try:
    if node.count_subscribers(topic) or node.count_publishers(topic):
        raise RuntimeError("The diagnostic odometry topic must be unused.")
    mapping = (("/ascamera/camera_publisher/rgb0/image", Image, b"R", .16),
               ("/scan_raw", LaserScan, b"L", 0.),
               ("/ros_robot_controller/imu_raw", Imu, b"I", .05),
               (topic, Odometry, b"O", 0.))
    for endpoint, cls, kind, period in mapping:
        node.create_subscription(cls, endpoint, lambda msg, k=kind, d=period: accept(msg, k, d),
                                 qos_profile_sensor_data)
    with tempfile.TemporaryDirectory(prefix="m1-quick-rf2o.") as directory:
        params = Path(directory) / "parameters.yaml"
        params.write_text(json.dumps({estimator:{"ros__parameters":{"laser_scan_topic":"/scan_raw",
                     "odom_topic":topic,"base_frame_id":"base_footprint","odom_frame_id":"odom",
                     "publish_tf":False,"init_pose_from_topic":"","freq":10.0}}}))
        child = subprocess.Popen([exe,"--ros-args", "-r", f"__node:={estimator}",
                                  "--params-file", str(params), "--log-level","ERROR"],
                                 stdout=sys.stderr, stderr=sys.stderr)
        try:
            deadline = time.monotonic() + duration
            verify_at = 0.
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=.05)
                if grounding is not None and (located := grounding.take()) is not None:
                    write_packet(b"G", json.dumps(located, allow_nan=False).encode("utf-8"))
                if child.poll() is not None:
                    raise RuntimeError("Temporary RF2O stopped early.")
                now = time.monotonic()
                if now - verify_at >= 1:
                    consumers = node.get_subscriptions_info_by_topic(topic)
                    if any(item.node_name != node.get_name() for item in consumers):
                        raise RuntimeError("Unexpected consumer on the unconnected diagnostic topic.")
                    monitored = ("/cmd_vel", "/controller/cmd_vel", "/ros_robot_controller/set_motor")
                    graph = {name: sorted(p.node_namespace.rstrip("/") + "/" + p.node_name
                                          for p in node.get_publishers_info_by_topic(name))
                             for name in monitored}
                    status = dict(motion_publishers=graph, rf2o_diagnostic_topic=topic,
                                  robot_epoch_ns=time.time_ns())
                    write_packet(b"M", json.dumps(status).encode("utf-8"))
                    verify_at = now
        finally:
            if child.poll() is None:
                child.send_signal(signal.SIGINT)
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
finally:
    if grounding is not None:
        grounding.close()
    node.destroy_node()
    rclpy.shutdown()
    if transport is not None:
        transport.cleanup()
