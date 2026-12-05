"""Explicit onsite, motor-inhibited restoration of stock process DDS settings.

No ROS motion publisher or serial driver implementation. Never called on connect.
Current boot arguments/parameters are preserved and exact process identity checked.
"""
import argparse
import base64
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import signal
import subprocess
import time

EXPECTED={
    'ros_robot_controller':'/home/ubuntu/ros2_ws/install/ros_robot_controller/lib/ros_robot_controller/ros_robot_controller',
    'odom_publisher':'/home/ubuntu/ros2_ws/install/controller/lib/controller/odom_publisher',
}


def build_plan(snapshot):
    address=ipaddress.ip_address(snapshot['wifi_address'])
    if not address.is_private or address.is_loopback:raise ValueError('Invalid robot interface')
    controllers=snapshot['controllers']
    if sorted(c['node'] for c in controllers)!=sorted(EXPECTED):raise ValueError('Duplicate or missing original process')
    for c in controllers:
        if not all(key in c for key in ('uid','gid','groups','cwd')):
            raise ValueError('Missing original user/group/cwd; resnapshot before recovery')
        if c['node']=='odom_publisher' and c['environment'].get('MACHINE_TYPE')!='MentorPi_Mecanum':
            raise ValueError('Original chassis environment is not verified Mecanum')
        if EXPECTED[c['node']] not in c['argv'][:2]:raise ValueError('Original executable mismatch')
        for name,param in c['parameters'].items():
            if hashlib.sha256(param['contents'].encode()).hexdigest()!=param['sha256']:
                raise ValueError('Parameter checksum mismatch')
    xml=f'''<?xml version="1.0" encoding="UTF-8"?>
<profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
<transport_descriptors><transport_descriptor><transport_id>stock_udp</transport_id><type>UDPv4</type>
<interfaceWhiteList><address>127.0.0.1</address><address>{address}</address></interfaceWhiteList></transport_descriptor></transport_descriptors>
<participant profile_name="stock_udp" is_default_profile="true"><rtps>
<userTransports><transport_id>stock_udp</transport_id></userTransports><useBuiltinTransports>false</useBuiltinTransports>
</rtps></participant></profiles>'''
    return xml,sorted(controllers,key=lambda c:c['node']!='ros_robot_controller')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--confirm-motors-inhibited',action='store_true',required=True)
    parser.add_argument('snapshot_base64')
    args=parser.parse_args()
    snapshot=json.loads(base64.b64decode(args.snapshot_base64,validate=True))
    xml,controllers=build_plan(snapshot)
    if (snapshot['boot_id']!=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
            or not 0<=time.time_ns()-snapshot['captured_epoch_ns']<30_000_000_000):
        raise ValueError('Use a fresh current-boot snapshot')
    for c in controllers:
        argv=Path(f"/proc/{c['pid']}/cmdline").read_bytes().rstrip(b'\0').decode().split('\0')
        if argv!=c['argv']:raise ValueError('Process identity changed')
        for name,param in c['parameters'].items():
            if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=param['sha256']:
                raise ValueError('Runtime parameters changed')
    import rclpy
    rclpy.init();node=rclpy.create_node('motor_inhibited_dds_recovery_audit',enable_rosout=False)
    try:
        until=time.monotonic()+5
        while time.monotonic()<until:rclpy.spin_once(node,timeout_sec=.05)
        for topic in ('/cmd_vel','/controller/cmd_vel'):
            if node.get_publishers_info_by_topic(topic):raise ValueError('Isolate all velocity publishers first')
        motor=node.get_publishers_info_by_topic('/ros_robot_controller/set_motor')
        if any(p.node_name!='odom_publisher' for p in motor):raise ValueError('External motor publisher remains')
    finally:node.destroy_node();rclpy.shutdown()
    directory=Path('/tmp/smartcam-dds-readonly');directory.mkdir(mode=0o700,exist_ok=True)
    if len({(c['uid'],c['gid']) for c in controllers})!=1:
        raise ValueError('Original processes do not share the expected container account')
    os.chown(directory,controllers[0]['uid'],controllers[0]['gid'])
    (directory/'pre-recovery.json').write_text(json.dumps(snapshot,indent=2))
    profile=directory/'stock-udp.xml';profile.write_text(xml)
    profile.chmod(0o644)
    # Stop the bridge before its serial consumer, using the identities checked above.
    for c in reversed(controllers):
        os.kill(c['pid'],signal.SIGTERM)
        until=time.monotonic()+3
        while time.monotonic()<until:
            try:
                if Path(f"/proc/{c['pid']}/stat").read_text().split()[2]=='Z':break
            except FileNotFoundError:break
            time.sleep(.05)
        else:raise RuntimeError('Original process did not exit; do not force-kill the serial driver')
    launched=[]
    for c in controllers:
        env=dict(os.environ,**c['environment'])
        for key in ('ROS_DISCOVERY_SERVER','ROS_SUPER_CLIENT','FASTDDS_DEFAULT_PROFILES_FILE','CYCLONEDDS_URI'):env.pop(key,None)
        env.update(ROS_LOCALHOST_ONLY='0',RMW_IMPLEMENTATION='rmw_fastrtps_cpp',FASTRTPS_DEFAULT_PROFILES_FILE=str(profile))
        with (directory/(c['node']+'.log')).open('ab') as log:
            child=subprocess.Popen(c['argv'],env=env,cwd=c['cwd'],user=c['uid'],group=c['gid'],extra_groups=c['groups'],
                stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        time.sleep(.5)
        if child.poll() is not None:raise RuntimeError('Stock process failed to restart; remain inhibited and inspect log')
        launched.append(dict(node=c['node'],pid=child.pid,argv=c['argv']))
    for name,path in EXPECTED.items():
        matches=[]
        for proc in Path('/proc').glob('[0-9]*'):
            try:
                if proc.joinpath('stat').read_text().split()[2]=='Z':continue
                args=proc.joinpath('cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
                if path in args[:2]:matches.append(int(proc.name))
            except (OSError,UnicodeError):continue
        if matches!=[next(c['pid'] for c in launched if c['node']==name)]:
            raise RuntimeError('Original launch restarted another process; remain motor-inhibited')
    print(json.dumps(dict(status='DDS_RESTARTED_DISARMED',launched=launched,profile=str(profile),
        next='Wait 5 s, repeat ownership/QoS/sensor checks; no motion authorization granted'),indent=2))

if __name__=='__main__':main()
