"""Run inside the existing MentorPi container; read-only restart snapshot.

No kill, launch, serial access or ROS publisher. Capture current boot's actual
arguments and parameter contents because /tmp/launch_params_* changes at boot.
"""
import hashlib
import json
from pathlib import Path
import socket
import fcntl
import struct
import time

paths={
    'ros_robot_controller':'/home/ubuntu/ros2_ws/install/ros_robot_controller/lib/ros_robot_controller/ros_robot_controller',
    'odom_publisher':'/home/ubuntu/ros2_ws/install/controller/lib/controller/odom_publisher',
}
records=[]
for proc in Path('/proc').glob('[0-9]*'):
    try:
        argv=proc.joinpath('cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
        if not any(path in argv[:2] for path in paths.values()): continue
        name=next(n for n,p in paths.items() if p in argv[:2])
        parameters={}
        for i,arg in enumerate(argv[:-1]):
            if arg=='--params-file':
                file=Path(argv[i+1]);data=file.read_bytes()
                parameters[str(file)]=dict(sha256=hashlib.sha256(data).hexdigest(),contents=data.decode())
        env=dict(s.split('=',1) for s in proc.joinpath('environ').read_bytes().decode().split('\0') if '=' in s)
        groups=next(line.split(':',1)[1].split() for line in proc.joinpath('status').read_text().splitlines() if line.startswith('Groups:'))
        owner=proc.stat()
        records.append(dict(node=name,pid=int(proc.name),argv=argv,parameters=parameters,
            uid=owner.st_uid,gid=owner.st_gid,groups=[int(g) for g in groups],cwd=str(proc.joinpath('cwd').resolve()),
            environment={k:v for k,v in env.items() if k in ('ROS_DOMAIN_ID','ROS_LOCALHOST_ONLY','RMW_IMPLEMENTATION',
                'FASTRTPS_DEFAULT_PROFILES_FILE','HOME','USER','LOGNAME','MACHINE_TYPE','LIDAR_TYPE','DEPTH_CAMERA_TYPE',
                'PATH','PYTHONPATH','LD_LIBRARY_PATH','AMENT_PREFIX_PATH','COLCON_PREFIX_PATH','CMAKE_PREFIX_PATH')}))
    except (OSError,UnicodeError): continue
assert sorted(r['node'] for r in records)==sorted(paths),'Expected exactly one of each original controller'
with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
    address=socket.inet_ntoa(fcntl.ioctl(sock.fileno(),0x8915,struct.pack('256s',b'wlan0'))[20:24])
print(json.dumps(dict(status='READ_ONLY_SNAPSHOT',wifi_address=address,controllers=records,
    boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(), captured_epoch_ns=time.time_ns(),
    recovery='With motor power independently inhibited, restart only these exact processes with current parameters and a UDPv4-only profile on this address. Re-audit exclusive ownership, discovery and QoS before authorization.',
    actuator_authority='DISARMED'),indent=2))
