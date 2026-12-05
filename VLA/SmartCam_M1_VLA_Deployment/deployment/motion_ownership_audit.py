"""Inspect the stock M1 motion graph without creating any actuator endpoint."""
import argparse
from collections import Counter
import json
import re
import time

import rclpy

VELOCITY_TOPICS = ("/cmd_vel", "/controller/cmd_vel")
MOTOR_TOPIC = "/ros_robot_controller/set_motor"
STOCK_BRIDGE = "/odom_publisher"
STOCK_DRIVER = "/ros_robot_controller"


def endpoints(items):
    return sorted(
        (dict(node=f"{item.node_namespace.rstrip('/')}/{item.node_name}", type=item.topic_type,
              gid="".join(f"{byte:02x}" for byte in item.endpoint_gid)) for item in items),
        key=lambda item: (item["node"], item["gid"]),
    )


def audit(graph, owner, command_topic):
    """Check the documented velocity → stock bridge → controller path."""
    reasons = []
    for topic in (*VELOCITY_TOPICS, MOTOR_TOPIC):
        publishers = Counter(row["node"] for row in graph[topic]["publishers"])
        expected = Counter({STOCK_BRIDGE: 1}) if topic == MOTOR_TOPIC else Counter()
        if topic == command_topic and owner:
            expected[owner] = 1
        if publishers != expected:
            reasons.append(dict(topic=topic, publishers=dict(publishers), expected=dict(expected)))
    for topic, subscriber in ((command_topic, STOCK_BRIDGE), (MOTOR_TOPIC, STOCK_DRIVER)):
        subscribers = Counter(row["node"] for row in graph[topic]["subscribers"])
        if subscribers[subscriber] != 1:
            reasons.append(dict(topic=topic, expected_single_subscriber=subscriber,
                                subscribers=dict(subscribers)))
    return reasons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", help="Fully qualified name of the onsite selected velocity owner")
    parser.add_argument("--topic", choices=VELOCITY_TOPICS, default="/controller/cmd_vel")
    args = parser.parse_args()
    if args.owner and not re.fullmatch(r"(?:/[A-Za-z_][A-Za-z0-9_]*)+", args.owner):
        parser.error("use a fully qualified ROS node name")
    rclpy.init()
    node = rclpy.create_node("smartcam_m1_motion_ownership_audit", enable_rosout=False,
                            start_parameter_services=False)
    try:
        topics = (*VELOCITY_TOPICS, MOTOR_TOPIC)
        # Let UDP discovery converge before requiring three identical snapshots.
        discovery_until = time.monotonic() + 5
        while time.monotonic() < discovery_until:
            rclpy.spin_once(node, timeout_sec=.1)
        graphs = []
        for _ in range(3):
            until = time.monotonic() + 2
            while time.monotonic() < until:
                rclpy.spin_once(node, timeout_sec=.1)
            graphs.append({
                topic: dict(publishers=endpoints(node.get_publishers_info_by_topic(topic)),
                            subscribers=endpoints(node.get_subscriptions_info_by_topic(topic)))
                for topic in topics
            })
        reasons = audit(graphs[-1], args.owner, args.topic)
        stable = all(graph == graphs[0] for graph in graphs)
        passed = bool(args.owner and not reasons and stable)
        print(json.dumps(dict(scope="read-only ROS graph snapshot", expected_owner=args.owner,
                              command_topic=args.topic, status="MATCH" if passed else "BLOCKED",
                              stable=stable, reasons=reasons, snapshots=graphs,
                              allow_closed_loop=False, physical_motion="DISARMED"), indent=2))
        return 0 if passed or args.owner is None else 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
