#!/usr/bin/python3
"""Generate UDP-only participant profile for the current robot wireless address."""
import fcntl
import json
import os
from pathlib import Path
import socket
import struct
import sys

root=Path(sys.argv[1] if len(sys.argv)>1 else '/home/ubuntu/smartcam-m1')
with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
    address=socket.inet_ntoa(fcntl.ioctl(sock.fileno(),0x8915,struct.pack('256s',b'wlan0'))[20:24])
domains=[]
for proc in Path('/proc').glob('[0-9]*'):
    try:
        argv=proc.joinpath('cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
        if '/home/ubuntu/ros2_ws/install/controller/lib/controller/odom_publisher' not in argv[:2]:continue
        env=dict(s.split('=',1) for s in proc.joinpath('environ').read_bytes().decode().split('\0') if '=' in s)
        domains.append(env.get('ROS_DOMAIN_ID','0'))
    except OSError:continue
if len(domains)!=1 or not domains[0].isdecimal() or not 0<=int(domains[0])<=232:raise RuntimeError('Exactly one stock controller/domain required')
xml=f'''<?xml version="1.0" encoding="UTF-8"?>
<profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
<transport_descriptors><transport_descriptor><transport_id>m1_udp</transport_id><type>UDPv4</type>
<interfaceWhiteList><address>127.0.0.1</address><address>{address}</address></interfaceWhiteList></transport_descriptor></transport_descriptors>
<participant profile_name="m1_udp" is_default_profile="true"><rtps><userTransports><transport_id>m1_udp</transport_id></userTransports>
<useBuiltinTransports>false</useBuiltinTransports></rtps></participant></profiles>'''
(root/'config/udp.xml').write_text(xml)
(root/'config/ros_domain').write_text(domains[0]+'\n')
print(json.dumps(dict(address=address,interfaces=['127.0.0.1',address],domain=int(domains[0]),transport='UDPv4 only')))
