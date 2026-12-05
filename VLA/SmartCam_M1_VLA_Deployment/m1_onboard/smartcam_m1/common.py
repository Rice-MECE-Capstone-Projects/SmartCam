import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time

PREFIX='/smartcam/m1'
def stamp(header):
    s=header.stamp
    if s.sec<0 or not 0<=s.nanosec<10**9:raise ValueError('invalid_header')
    n=s.sec*10**9+s.nanosec
    if n<=0:raise ValueError('zero_header')
    return n

def finite(values):
    return all(type(v) in (int,float) and math.isfinite(v) for v in values)

def fresh(stamp_ns, now, maximum):
    if type(stamp_ns) is not int or not 0<=now-stamp_ns<=maximum:raise ValueError('sensor_or_command_expired')

def digest(config):
    return hashlib.sha256(json.dumps(config,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def emit(publisher, data):
    from std_msgs.msg import String
    msg=String();msg.data=json.dumps(data,allow_nan=False,separators=(',',':'));publisher.publish(msg)

def append(path, data):
    with Path(path).open('a') as stream:stream.write(json.dumps(data,allow_nan=False)+'\n')

def setup_node(node, name):
    from .configuration import load
    node.declare_parameter('config_path','')
    config=load(node.get_parameter('config_path').value)
    directory=Path(config['runtime']['directory']);directory.mkdir(mode=0o700,parents=True,exist_ok=True)
    node._runtime_lock=(directory/(name+'.lock')).open('a')
    fcntl.flock(node._runtime_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (directory/(name+'.pid')).write_text(json.dumps(dict(pid=os.getpid(),argv=Path('/proc/self/cmdline').read_bytes().decode().split('\0'))))
    return config,directory

def sensor_check(data, config, now, *, motion=True):
    budget=round(config['safety']['freshness_ms']*1e6)
    if data.get('config_sha256')!=digest(config):raise ValueError('sensor_config_mismatch')
    if not data.get('valid'):raise ValueError(data.get('reason','sensors_unqualified'))
    for key in ('rgb_ns','odom_ns','scan_ns','imu_ns'):fresh(data[key],now,budget)
    if data['odom_ns']!=data['odom_scan_ns']:raise ValueError('rf2o_not_paired_to_raw_scan')
    if not finite(data['pose']+data['velocity']+[data['clearance_m']]):raise ValueError('nonfinite_sensor')
    if motion and not config['imu']['bias_verified']:raise ValueError('imu_bias_unverified')
    if motion and data['clearance_m']<config['safety']['min_clearance_m']:raise ValueError('lidar_clearance')
    return True
