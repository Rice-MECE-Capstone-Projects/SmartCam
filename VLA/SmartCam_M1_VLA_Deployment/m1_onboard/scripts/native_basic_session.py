#!/usr/bin/env python3
"""Foreground M1 session; observation is the default, motion needs an existing release."""
import argparse
import json
import os
from pathlib import Path
from queue import SimpleQueue,Empty
import signal
import subprocess
import sys
from threading import Thread
import time

import rclpy
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import String
import yaml
from smartcam_m1.basic_motion import validate_basic
from smartcam_m1.common import PREFIX,emit,digest
from smartcam_m1.configuration import load


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config');p.add_argument('--basic-config',required=True)
    p.add_argument('--authorization',default='');p.add_argument('--zero-services',action='store_true')
    p.add_argument('--seconds',type=float,default=30.)
    args=p.parse_args()
    root=Path('/home/ubuntu/smartcam-m1')
    if args.config:
        config=Path(args.config);cfg=load(config)
    else:
        if args.authorization:p.error('Motion requires an existing prepared config snapshot')
        cfg=load(root/'config/runtime.yaml');cfg.update(yaml.safe_load(Path(args.basic_config).read_text()))
        directory=root/'runtime'/('basic-'+str(time.time_ns()));directory.mkdir(parents=True)
        cfg['runtime']['directory']=str(directory);config=directory/'parameters.yaml';config.write_text(yaml.safe_dump(cfg))
    validate_basic(cfg);directory=Path(cfg['runtime']['directory']);directory.mkdir(parents=True,exist_ok=True)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    n=rclpy.create_node('smartcam_basic_session_transport');queue=SimpleQueue();processes=[];files=[];stop=False
    status={};started=time.monotonic();rows=(directory/'session_telemetry.jsonl').open('a',buffering=1)
    def record(kind,data):
        item=dict(kind=kind,native_transport_mono_ns=time.monotonic_ns(),data=data)
        line=json.dumps(item,allow_nan=False);rows.write(line+'\n');print(line,flush=True)
    def receive(kind,msg):
        nonlocal status
        data=json.loads(msg.data)
        if kind=='status':status=data
        record(kind,data)
    for kind,topic in [('sensors',PREFIX+'/sensors'),('status',PREFIX+'/status'),('control',PREFIX+'/basic_telemetry'),('guardian',PREFIX+'/guardian')]:
        n.create_subscription(String,topic,lambda m,k=kind:receive(k,m),1)
    operator=n.create_publisher(String,PREFIX+'/basic_operator',1)
    stop_pub=n.create_publisher(String,PREFIX+'/stop',1)
    def input_loop():
        try:
            for line in sys.stdin:
                queue.put(json.loads(line))
        except Exception:pass
        finally:queue.put({'stop':True,'reason':'workstation_stream_closed'})
    Thread(target=input_loop,daemon=True).start()
    def terminate(*_):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGINT,terminate);signal.signal(signal.SIGTERM,terminate)
    def launch(role,argv):
        f=(directory/(role+'.log')).open('a');files.append(f)
        processes.append(subprocess.Popen(argv,stdout=f,stderr=f,start_new_session=True))
    ros=['--ros-args','-p',f'config_path:={config}']
    try:
        discovery=time.monotonic()+3
        while time.monotonic()<discovery:rclpy.spin_once(n,timeout_sec=.05)
        if n.get_publishers_info_by_topic(PREFIX+'/sensors'):raise RuntimeError('Sensors already running; refusing duplicate')
        if n.get_publishers_info_by_topic(PREFIX+'/status'):raise RuntimeError('A final publisher already exists')
        if not n.get_publishers_info_by_topic(cfg['topics']['rf2o']):
            launch('rf2o',[sys.executable,'-c','from smartcam_m1.rf2o_runtime import main; main()',*ros])
        launch('sensors',[sys.executable,'-c','from smartcam_m1.sensors import main; main()',*ros])
        if args.authorization or args.zero_services:
            launch('guardian',[sys.executable,'-c','from smartcam_m1.guardian import main; main()',*ros])
            approval=['-p',f'authorization:={args.authorization}'] if args.authorization else []
            launch('watchdog',[sys.executable,'-m','smartcam_m1.basic_motion','watchdog',*ros,*approval])
            launch('pid',[sys.executable,'-m','smartcam_m1.basic_motion','pid',*ros])
        record('prepared',dict(config_path=str(config),config_sha256=digest(cfg),config_snapshot=cfg,directory=str(directory),
            motion_release_requested=bool(args.authorization),scope='REAL_M1_BASIC_CHASSIS'))
        while not stop and time.monotonic()-started<args.seconds:
            rclpy.spin_once(n,timeout_sec=.02)
            try:
                while True:
                    item=queue.get_nowait()
                    if item.get('stop'):
                        emit(stop_pub,dict(reason=item.get('reason','operator_stop')));stop=True
                    elif item.get('recording_ready') is True and status.get('session'):
                        emit(operator,dict(recording_ready=True,session=status['session']))
            except Empty:pass
            if any(child.poll() is not None for child in processes):raise RuntimeError('Native child process exited')
        emit(stop_pub,dict(reason='basic_session_end'))
    finally:
        emit(stop_pub,dict(reason='basic_session_teardown'))
        until=time.monotonic()+.5
        while time.monotonic()<until:rclpy.spin_once(n,timeout_sec=.02)
        # PID first, final publisher next, guardian last. RF2O/sensors outlive stop.
        for child in reversed(processes):
            if child.poll() is None:os.killpg(child.pid,signal.SIGINT)
            try:child.wait(timeout=3)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
        for f in files:f.close()
        record('closed',dict(children_cleaned=all(c.poll() is not None for c in processes),physical_stop_confirmed=False))
        rows.close();n.destroy_node();rclpy.shutdown()

if __name__=='__main__':main()
