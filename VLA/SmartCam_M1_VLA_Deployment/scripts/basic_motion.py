#!/usr/bin/env python3
"""Basic M1 commissioning, actual telemetry curves/video, and stopped-only parameters.

Default observe mode creates no nonzero command. Run requires a separately
accepted, single-use native release; this tool never invents onsite PASS checks.
"""
import argparse
from collections import deque
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
from queue import SimpleQueue, Empty
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
from threading import Thread
import time

import cv2
import numpy as np
import yaml

KIT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(KIT/'deployment'))
from async_recording import LatestRecorder


def remote_args():
    from deployment_cli import connection
    return connection()



def candidate(remote):
    """Pure Python overlay, no rebuild/restart of the installed native release."""
    files={}
    for folder,prefix in [(KIT/'m1_onboard/smartcam_m1','smartcam_m1'),(KIT/'low_level','smartcam_m1/low_level')]:
        for f in folder.glob('*.py'):files[prefix+'/'+f.name]=f.read_bytes()
    for f in [KIT/'m1_onboard/scripts/native_basic_session.py',KIT/'m1_onboard/config/basic_motion.yaml']:
        files[f.name]=f.read_bytes()
    sha=hashlib.sha256(b''.join(k.encode()+b'\0'+v for k,v in sorted(files.items()))).hexdigest()
    target='/home/ubuntu/smartcam-m1/tools/basic-'+sha[:16]
    archive=io.BytesIO()
    with tarfile.open(fileobj=archive,mode='w:gz') as tar:
        for name,data in sorted(files.items()):
            entry=tarfile.TarInfo(name);entry.size=len(data);entry.mode=0o644
            tar.addfile(entry,io.BytesIO(data))
    shell=f'mkdir -p {shlex.quote(target)} && tar -xz -C {shlex.quote(target)}'
    subprocess.run(remote+[shlex.join(['docker','exec','-i','-u','ubuntu','MentorPi','bash','-c',shell])],input=archive.getvalue(),check=True,timeout=30)
    return target,sha


def render(item):
    history,physical,experiment_id=item
    canvas=np.full((720,1180,3),24,np.uint8)
    def text(s,x,y,color=(220,225,230),scale=.58):cv2.putText(canvas,str(s),(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
    text('M1 Basic Motion / '+('SUPERVISED RELEASE' if physical else 'REAL READ-ONLY'),25,35,scale=.85)
    text(experiment_id,25,64);text('RGB independent; phone footage records chassis motion',25,91)
    colors=[(80,210,245),(110,220,100),(235,145,100),(210,130,230)]
    labels=['Target reference','PID output','Published command','RF2O / base IMU estimate']
    for i,(label,c) in enumerate(zip(labels,colors)):text(label,25+290*i,125,c,.48)
    if not history:return canvas
    last=history[-1];end=last['t'];start=max(0,end-20)
    for index,(field,ylim,title) in enumerate([('vx',.10,'Body forward velocity (m/s)'),('w',.30,'Yaw rate (rad/s)')]):
        y0=180+index*225;x0=80;width=1060;height=165
        text(title,x0,y0-18)
        for value in [-ylim,0.,ylim]:
            y=round(y0+height/2-value/ylim*height/2)
            cv2.line(canvas,(x0,y),(x0+width,y),(65,65,65),1);text(f'{value:+.2f}',18,y+5,scale=.42)
        for series,c in zip(('target','pid','published','measured'),colors):
            points=[]
            for row in history:
                value=row.get(series+'_'+field)
                if value is None or row['t']<start:continue
                points.append((round(x0+(row['t']-start)/20*width),round(y0+height/2-value/ylim*height/2)))
            if len(points)>1:cv2.polylines(canvas,[np.array(points,np.int32)],False,c,1,cv2.LINE_AA)
    text(f"Elapsed {end:.2f} s | state: {last.get('reason')} | clearance: {last.get('clearance_m')}",25,645)
    error=last.get('error_vx');text(f'Forward tracking error: {error:+.4f} m/s' if error is not None else 'Forward tracking error: unavailable',25,675)
    text('Commands are not measured wheel speed. No wheel encoder feedback is available.',25,703,(150,180,240),.50)
    return canvas


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('observe','run','parameters'))
    parser.add_argument('--seconds',type=float,default=25)
    parser.add_argument('--native-config');parser.add_argument('--authorization')
    parser.add_argument('--zero-services',action='store_true')
    parser.add_argument('--output',type=Path);parser.add_argument('--headless',action='store_true')
    parser.add_argument('--field');parser.add_argument('--value');parser.add_argument('--config',type=Path,default=KIT/'m1_onboard/config/basic_motion.yaml')
    args=parser.parse_args()
    if args.mode=='parameters':
        data=yaml.safe_load(args.config.read_text())
        if args.field:
            if not args.value or args.field not in data['basic_motion']:parser.error('Existing basic field and YAML value required')
            # Apply bounds using the actual native validator without ROS imports.
            field=args.field;value=yaml.safe_load(args.value)
            ranges={'duration_s':(.05,20),'velocity_kp':(0,5),'velocity_ki':(0,1)}
            if field in ranges:
                lo,hi=ranges[field]
                if type(value) not in (int,float) or not math.isfinite(value) or not lo<=value<=hi:parser.error('Parameter outside allowed range')
            elif field=='mode':
                if value not in ('velocity','position','heading','stop_acceptance'):parser.error('Invalid basic mode')
            else:
                hi=[.08,0.,.25] if field=='reference_si' else [.10,0.,.25]
                if not isinstance(value,list) or len(value)!=3 or any(type(v) not in (int,float) or not math.isfinite(v) for v in value) or not 0<=value[0]<=hi[0] or value[1]!=0 or abs(value[2])>hi[2]:parser.error('SI vector outside retained envelope')
            data['basic_motion'][field]=value
            backup=args.config.with_name(args.config.name+'.before-'+str(time.time_ns()));shutil.copy2(args.config,backup)
            args.config.write_text(yaml.safe_dump(data))
        print(yaml.safe_dump(data));return
    if not .1<=args.seconds<=120:parser.error('Session observation length requires 0.1..120 s')
    if args.mode=='run' and not (args.native_config and args.authorization):parser.error('Existing native config snapshot and onsite release required')
    if args.mode=='observe' and args.authorization:parser.error('Observation cannot accept a motion release')
    output=args.output or KIT.parent/'results/m1_basic_motion'/time.strftime('basic_%Y%m%d_%H%M%S')
    output.mkdir(parents=True,exist_ok=False)
    if shutil.disk_usage(output).free<20*1024**3:raise RuntimeError('Workstation recording requires >=20 GiB free')
    remote=remote_args();target,sha=candidate(remote)
    command=['/usr/bin/python3',target+'/native_basic_session.py','--basic-config',target+'/basic_motion.yaml','--seconds',str(args.seconds)]
    if args.native_config:command+=['--config',args.native_config]
    if args.authorization:command+=['--authorization',args.authorization]
    if args.zero_services:command+=['--zero-services']
    shell=f'source /opt/ros/humble/setup.bash; source /home/ubuntu/ros2_ws/install/setup.bash; source /home/ubuntu/third_party_ros2/third_party_ws/install/setup.bash; source /home/ubuntu/smartcam-m1/current/install/local_setup.bash; export ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp FASTRTPS_DEFAULT_PROFILES_FILE=/home/ubuntu/smartcam-m1/config/udp.xml PYTHONPATH={shlex.quote(target)}:"${{PYTHONPATH:-}}"; unset FASTDDS_DEFAULT_PROFILES_FILE CYCLONEDDS_URI ROS_DISCOVERY_SERVER ROS_SUPER_CLIENT; exec '+shlex.join(command)
    err=(output/'native.stderr.log').open('w');raw=(output/'telemetry.jsonl').open('w',buffering=1)
    child=subprocess.Popen(remote+[shlex.join(['docker','exec','-i','-u','ubuntu','MentorPi','bash','-c',shell])],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,bufsize=1)
    queue=SimpleQueue()
    def read():
        try:
            for line in child.stdout:
                raw.write(line)
                try:queue.put(json.loads(line))
                except ValueError:pass
        finally:queue.put({'kind':'eof','data':{}})
    Thread(target=read,daemon=True).start()
    writer=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','1180x720','-r','8','-i','-','-an','-c:v','libx264','-preset','ultrafast','-crf','23','-pix_fmt','yuv420p',str(output/'experiment_video.mp4')],stdin=subprocess.PIPE,stderr=(output/'ffmpeg.log').open('w'))
    recorder=LatestRecorder(writer,render,2)
    history=deque(maxlen=1000);rows=[];status={};sensor=None;control={};prepared={};start=time.monotonic();last_frame=0;last_heartbeat=0;stop=False;failure=None
    reference=yaml.safe_load(args.config.read_text())['basic_motion']['reference_si']
    def terminate(*_):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGINT,terminate);signal.signal(signal.SIGTERM,terminate)
    try:
        while not stop:
            try:
                while True:
                    item=queue.get_nowait();kind=item['kind'];data=item['data']
                    if kind=='sensors':sensor=data
                    elif kind=='status':status=data
                    elif kind=='control':control=data
                    elif kind=='prepared':prepared=data;print(json.dumps(data),flush=True)
                    elif kind=='eof':stop=True
            except Empty:pass
            now=time.monotonic()
            if recorder.error:raise RuntimeError(recorder.error)
            if now-last_heartbeat>=.1 and child.poll() is None:
                healthy=recorder.frames>0 and time.time_ns()-recorder.last_frame_ros_ns<=250_000_000
                child.stdin.write(json.dumps(dict(recording_ready=healthy))+'\n');child.stdin.flush();last_heartbeat=now
            if now-last_frame>=.125:
                row=dict(t=now-start,workstation_epoch_ns=time.time_ns(),reason=status.get('reason') or (sensor or {}).get('reason','preparing'),clearance_m=(sensor or {}).get('clearance_m'))
                for prefix,vector in [('target',control.get('reference_si',reference)),('pid',control.get('pid_output_si')),('published',status.get('applied_published_si')),('measured',(sensor or {}).get('velocity'))]:
                    for suffix,i in [('vx',0),('w',2)]:row[prefix+'_'+suffix]=vector[i] if vector is not None else None
                row['error_vx']=row['target_vx']-row['measured_vx'] if row['measured_vx'] is not None else None
                row['native_odom_ns']=(sensor or {}).get('odom_ns');row['native_imu_ns']=(sensor or {}).get('imu_ns')
                row['imu_base_z_rad_s']=((sensor or {}).get('gyro_base_rad_s') or [None,None,None])[2]
                rows.append(row);history.append(row);recorder.offer((list(history),args.mode=='run',output.name));last_frame=now
                if not args.headless and os.environ.get('DISPLAY') and recorder.canvas is not None:
                    cv2.imshow('M1 Basic Motion - Q/ESC STOP',recorder.canvas)
                    if cv2.waitKey(1)&255 in (ord('q'),27):stop=True
            if now-start>args.seconds+15:raise RuntimeError('Native session exceeded bounded duration')
            time.sleep(.01)
    except Exception as e:failure=str(e)
    finally:
        try:child.stdin.write('{"stop":true,"reason":"workstation_stop"}\n');child.stdin.flush();child.stdin.close()
        except (BrokenPipeError,ValueError):pass
        try:child.wait(timeout=15)
        except subprocess.TimeoutExpired:child.terminate();child.wait(timeout=3)
        recorder.close();raw.close();err.close();cv2.destroyAllWindows()
        if rows:
            with (output/'velocity_tracking.csv').open('w') as stream:
                csvwriter=csv.DictWriter(stream,fieldnames=list(rows[0]));csvwriter.writeheader();csvwriter.writerows(rows)
        summary=dict(scope='REAL_M1_BASIC_CHASSIS',mode=args.mode,physical_motion_executed=any(any(abs(r.get('published_'+x) or 0)>0 for x in ('vx','w')) for r in rows),
                     physical_stop_confirmed=False,video_frames=recorder.frames,recording_error=recorder.error,native_exit_code=child.returncode,
                     failure=failure or ('native_program_exit' if child.returncode else None),prepared=prepared,source_sha256=sha,source_candidate=target,elapsed_s=time.monotonic()-start,
                     native_clock_stamps_preserved=True,wheel_encoder_feedback_available=False)
        (output/'experiment_summary.json').write_text(json.dumps(summary,indent=2))
        (output/'parameters.yaml').write_text(args.config.read_text())
        if prepared.get('config_snapshot'):
            (output/'native_parameters.yaml').write_text(yaml.safe_dump(prepared['config_snapshot']))
        (output/'english_subtitles.srt').write_text('1\n00:00:00,000 --> 00:02:00,000\nReal M1 '+args.mode+' telemetry. RF2O is chassis estimation; commands are not measured wheel speeds.\n')
        print(json.dumps(summary,indent=2));print('Results:',output)
    if failure or child.returncode or recorder.error:raise SystemExit(1)

if __name__=='__main__':main()
