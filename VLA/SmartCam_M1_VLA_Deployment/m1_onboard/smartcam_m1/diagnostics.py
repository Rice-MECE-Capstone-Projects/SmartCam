"""Read-only native capture/receipt, QoS and host-load diagnostics; no publishers."""
import argparse
import json
from pathlib import Path
import statistics
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image,Imu,LaserScan,CameraInfo
from nav_msgs.msg import Odometry

from .configuration import load
from .common import stamp

def network():
    base=Path('/sys/class/net/wlan0/statistics')
    return {key:int((base/key).read_text()) for key in ('rx_bytes','tx_bytes','rx_dropped','tx_dropped') if (base/key).is_file()}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True,type=Path)
    parser.add_argument('--duration',type=float,default=10.)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not 1<=args.duration<=60:parser.error('Duration must be 1–60 seconds')
    cfg=load(args.config);rclpy.init();node=Node('smartcam_m1_sensor_diagnostics')
    rows={};definitions={'camera':Image,'depth':Image,'camera_info':CameraInfo,'depth_info':CameraInfo,'rf2o':Odometry,'imu':Imu,'lidar':LaserScan}
    def receive(key,msg):
        rows[key].append(dict(capture_ros_ns=stamp(msg.header),receipt_ros_ns=node.get_clock().now().nanoseconds,
            receipt_mono_ns=time.monotonic_ns(),frame_id=msg.header.frame_id))
    for key,kind in definitions.items():
        rows[key]=[]
        node.create_subscription(kind,cfg['topics'][key],lambda msg,k=key:receive(k,msg),qos_profile_sensor_data)
    before=network();begin=time.monotonic();topics={}
    try:
        while time.monotonic()-begin<args.duration:rclpy.spin_once(node,timeout_sec=.02)
        now=node.get_clock().now().nanoseconds
        for key,samples in rows.items():
            captures=[r['capture_ros_ns'] for r in samples]
            gaps=[(b-a)/1e6 for a,b in zip(captures,captures[1:])]
            age=(now-captures[-1])/1e6 if captures else None
            endpoints=node.get_publishers_info_by_topic(cfg['topics'][key])
            topics[key]=dict(topic=cfg['topics'][key],messages=len(samples),
                status='MISSING' if not samples else 'STALE_OR_CLOCK_INVALID' if not 0<=age<=500 else 'FRESH',
                acquisition_hz=(len(captures)-1)*1e9/(captures[-1]-captures[0]) if len(captures)>1 and captures[-1]>captures[0] else None,
                last_age_ms=age,max_native_gap_ms=max(gaps) if gaps else None,
                gaps_over_500ms=sum(gap>500 for gap in gaps),nonincreasing_stamps=sum(gap<=0 for gap in gaps),
                receipt_age_p50_ms=statistics.median((r['receipt_ros_ns']-r['capture_ros_ns'])/1e6 for r in samples) if samples else None,
                publishers=[dict(node=p.node_name,type=p.topic_type,reliability=str(p.qos_profile.reliability),depth=p.qos_profile.depth) for p in endpoints])
        after=network();elapsed=time.monotonic()-begin
        report=dict(scope='READ_ONLY_ACQUISITION_DIAGNOSTICS',duration_s=elapsed,topics=topics,native_timing=rows,
            loadavg=Path('/proc/loadavg').read_text().strip(),network_delta={k:after[k]-before.get(k,0) for k in after},
            note='Capture stamps are unchanged. Low-rate CameraInfo may be static; qualify RGB/depth/RF2O/IMU/LiDAR separately. No physical motion qualification.')
        encoded=json.dumps(report,indent=2)+'\n'
        if args.output:args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(encoded)
        print(encoded)
    finally:node.destroy_node();rclpy.shutdown()

if __name__=='__main__':main()
