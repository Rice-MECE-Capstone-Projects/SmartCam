"""Check the loopback master and ROS DDS domain before starting project services."""
import errno
import os
import platform
import shutil
import socket
import subprocess
from pathlib import Path

from common import CFG, DRIVE, NS


def ports(domain, master):
    if not 1 <= domain <= 101 or not 1024 <= master <= 65535:
        raise ValueError("domain/master outside experiment range")
    base = 7400 + 250 * domain
    return [(socket.SOCK_STREAM, master)] + [
        (socket.SOCK_DGRAM, p) for p in (base, base + 1, *range(base + 10, base + 42))
    ]


def check_ports(domain, master):
    checks = []
    for kind, port in ports(domain, master):
        call = "socket"
        try:
            with socket.socket(socket.AF_INET, kind) as sock:
                call = "bind"
                sock.bind(("127.0.0.1", port))
        except OSError as exc:
            checks.append({"port": port, "ok": False, "failed_call": call, "errno": exc.errno, "error": str(exc),
                           "kind": "tcp" if kind == socket.SOCK_STREAM else "udp"})
        else:
            checks.append({"port": port, "ok": True, "kind": "tcp" if kind == socket.SOCK_STREAM else "udp"})
    return checks


def select_environment():
    for domain in range(CFG["domain"], 102):
        master = CFG["master_port"] + domain - CFG["domain"]
        result = check_ports(domain, master)
        if all(entry["ok"] for entry in result):
            return domain, master, result
        for entry in result:
            if not entry["ok"] and entry["errno"] != errno.EADDRINUSE:
                raise RuntimeError(f"loopback isolation failed: {entry}")
    raise RuntimeError("all configured DDS/master candidates in use")


def check_graph(node, armed=False):
    found = sorted((name, space) for name, space in node.get_node_names_and_namespaces())
    expected = [("door_nav_supervisor", NS)]
    if armed:
        expected.extend((name, NS) for name in ("door_nav_drive", "gazebo_ros_laser", "smartcam_m1_rgb_plugin", "m1_frames"))
        expected += [("gazebo", "/")]
    unknown = [entry for entry in found if entry not in expected]
    endpoints = lambda infos: [(e.node_name, e.node_namespace, e.topic_type) for e in infos]
    subs = endpoints(node.get_subscriptions_info_by_topic(DRIVE))
    pubs = endpoints(node.get_publishers_info_by_topic(DRIVE))
    allowed_drive = [("door_nav_drive", NS, "geometry_msgs/msg/Twist")]
    allowed_guard = [("door_nav_supervisor", NS, "geometry_msgs/msg/Twist")]
    if (unknown or len(found) != len(set(found)) or any(p not in allowed_guard for p in pubs) or len(pubs) > 1
            or (not armed and (pubs or subs)) or (armed and subs != allowed_drive)):
        raise RuntimeError(f"unexpected ROS graph {found}, drive subscribers={subs}, publishers={pubs}")
    return {"nodes": found, "drive_subscriptions": subs, "drive_publishers": pubs}


def command_result(*command):
    try:
        p = subprocess.run(command, capture_output=True, text=True, timeout=20, check=False)
        return dict(exit=p.returncode, stdout=p.stdout.strip(), stderr=p.stderr.strip())
    except (OSError, subprocess.TimeoutExpired) as exc:
        return dict(exit=None, error=str(exc))


def inventory(probe_gpu=True):
    out = {
        "platform": platform.platform(), "os_release": platform.freedesktop_os_release(),
        "ros_distro": os.environ.get("ROS_DISTRO"), "ros_python": platform.python_version(),
        "gazebo": command_result("pkg-config", "--modversion", "gazebo"),
        "gazebo_ros_pkgs": command_result("dpkg-query", "-W", "ros-humble-gazebo-ros-pkgs"),
        "free_disk_bytes": shutil.disk_usage(Path(__file__).parent).free,
        "pci": command_result("lspci", "-d", "10de:"),
        "nvidia_devices": [str(p) for p in sorted(Path("/dev").glob("nvidia*"))],
        "loopback": check_ports(CFG["domain"], CFG["master_port"]),
    }
    if probe_gpu:
        out["nvidia_smi"] = command_result("nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free",
                                           "--format=csv,noheader,nounits")
    return out
