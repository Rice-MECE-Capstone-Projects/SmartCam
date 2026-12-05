#!/usr/bin/python3
"""Actual workstation ROS → GPU → onboard gateway entry. Default mode is Shadow.

The isolated fixture option cannot operate outside a private network namespace.
Physical motion remains dependent on the onboard one-use onsite authorization.
"""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import select
import shutil
import signal
import subprocess
import sys
import time
import uuid

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image,CompressedImage
from std_msgs.msg import String

KIT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(KIT/'m1_onboard'),str(KIT/'deployment'),str(KIT)]
from smartcam_m1.configuration import load
from smartcam_m1.common import PREFIX, append, digest, emit, sensor_check, stamp, fresh
from async_recording import LatestRecorder
from stop_observation import StopObservation
from monitor import monitor

ISOLATE=KIT.parent/'scripts/indoor-isolate'

def encoder(path,fps):
    return subprocess.Popen(['ffmpeg','-v','error','-nostdin','-y','-f','rawvideo','-pixel_format','bgr24',
        '-video_size','1180x720','-framerate',str(fps),'-i','pipe:0','-c:v','libx264','-preset','ultrafast',
        '-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)

class Workstation(Node):
    def __init__(self,cfg,root):
        super().__init__('smartcam_m1_workstation')
        self.cfg,self.root=cfg,root;self.rgb=None;self.sensors=None;self.status=None;self.control=None;self.guardian=None
        self.last_rgb_receipt_ns=0;self.images=0
        qos=QoSProfile(depth=1,history=HistoryPolicy.KEEP_LAST,reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(CompressedImage,PREFIX+'/rgb',self.image,qos)
        for name in ('sensors','control','status','guardian'):
            self.create_subscription(String,PREFIX+'/'+name,lambda m,k=name:self.receive(k,m),1)
        self.action_pub=self.create_publisher(String,PREFIX+'/action',1)
        self.stop_pub=self.create_publisher(String,PREFIX+'/stop',1)
    def image(self,msg):
        self.rgb=msg;self.last_rgb_receipt_ns=time.monotonic_ns();self.images+=1
        append(self.root/'sensor_timing.jsonl',dict(kind='rgb',capture_ros_ns=stamp(msg.header),receipt_mono_ns=self.last_rgb_receipt_ns))
    def receive(self,key,message):
        data=json.loads(message.data);setattr(self,key,data)
        append(self.root/(key+'.jsonl'),data)

def pixels(msg):
    if isinstance(msg,CompressedImage):
        bgr=cv2.imdecode(np.frombuffer(msg.data,np.uint8),cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape!=(240,320,3):raise ValueError('Compressed camera contract mismatch')
        return cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    if msg.encoding not in ('rgb8','bgr8') or (msg.width,msg.height)!=(640,480) or msg.step<msg.width*3:raise ValueError('RGB contract mismatch')
    array=np.ndarray((msg.height,msg.width,3),dtype=np.uint8,buffer=msg.data,strides=(msg.step,3,1))
    rgb=array if msg.encoding=='rgb8' else array[:,:,::-1]
    return cv2.resize(rgb,(320,240),interpolation=cv2.INTER_AREA)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--mode',choices=('shadow','physical','isolated'),default='shadow')
    parser.add_argument('--plan',type=Path);parser.add_argument('--headless',action='store_true')
    parser.add_argument('--test-policy',action='store_true')
    args=parser.parse_args();cfg=load(args.config);cv2.setNumThreads(1)
    private=(os.environ.get('SMARTCAM_INDOOR_NETNS')==os.readlink('/proc/self/ns/net') and
             os.environ.get('SMARTCAM_INDOOR_NETNS')!=os.environ.get('SMARTCAM_INDOOR_HOST_NETNS'))
    if (args.test_policy or args.mode=='isolated') and not private:parser.error('Isolated test policy/mode cannot run on the physical host namespace')
    plan=json.loads(args.plan.read_text()) if args.plan else dict(session=uuid.uuid4().hex)
    plan.setdefault('experiment_id',args.output.name)
    if args.mode=='physical' and (plan.get('physical_authorized') is not True or plan.get('config_sha256')!=digest(cfg)):
        parser.error('A matching per-run onsite authorization/plan is required')
    if shutil.disk_usage(args.output.parent).free<cfg['recording']['minimum_free_gib']*1024**3:raise RuntimeError('disk_below_recording_limit')
    args.output.mkdir(parents=True,exist_ok=False);root=args.output
    (root/'parameters.yaml').write_bytes(args.config.read_bytes())
    (root/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    from rclpy.signals import SignalHandlerOptions
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO);node=Workstation(cfg,root)
    stopped=False;worker=None;recorder=None;pool=ThreadPoolExecutor(max_workers=1);inflight=None
    latest_prediction={};requests=[];responses=[];sequence=0;last_submitted=-1
    start=None;reason='startup_failure';worker_log=(root/'model.log').open('w');stop_observation=StopObservation()
    def stopping(*_):
        nonlocal stopped
        stopped=True
    signal.signal(signal.SIGINT,stopping);signal.signal(signal.SIGTERM,stopping)
    try:
        recorder=LatestRecorder(encoder(root/'monitor_source.mp4',cfg['recording']['fps']),
            lambda item:monitor(item[0],item[1]),cfg['recording']['queue_frames'],
            on_frame=lambda item,index,wall:append(root/'video_sync.jsonl',dict(frame=index,
                video_time_s=index/cfg['recording']['fps'],utc_epoch_ns=wall,
                source_rgb_ros_ns=item[1].get('frame_capture_ros_ns'),observation_id=item[1].get('observation_id'))))
        if not args.test_policy:
            worker=subprocess.Popen([str(ISOLATE),str(KIT.parent/'scripts/model-env'),str(KIT/'deployment/production_model.py'),cfg['active_task'],
                *([cfg['task_profiles'][cfg['active_task']]['checkpoint']] if cfg['task_profiles'][cfg['active_task']]['checkpoint'] else [])],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=worker_log,text=True,bufsize=1)
            if not select.select([worker.stdout],[],[],60)[0]:raise RuntimeError('model_load_timeout')
            health=json.loads(worker.stdout.readline());assert health['ready']
        else:health=dict(ready=True,source='ISOLATED_FIXTURE_NOT_VLA',task=cfg['active_task'])
        (root/'model_health.json').write_text(json.dumps(health,indent=2)+'\n')
        startup_deadline=time.monotonic()+15;next_inference=next_video=0.;qualified_since=None
        def infer(msg,state,seq):
            rgb=pixels(msg)
            if args.test_policy:return dict(seq=seq,action=[.02,.02],normalized_action=None,inverse_error=None,inference_ms=0.,fixture=True)
            payload=dict(seq=seq,rgb=base64.b64encode(rgb.tobytes()).decode(),state=state)
            worker.stdin.write(json.dumps(payload)+'\n');worker.stdin.flush()
            line=worker.stdout.readline()
            if not line:raise RuntimeError('GPU_process_exited')
            return json.loads(line)
        while not stopped:
            rclpy.spin_once(node,timeout_sec=.005);now_ros=node.get_clock().now().nanoseconds;now=time.monotonic()
            if recorder.error:raise RuntimeError('recording_failed: '+recorder.error)
            if worker and worker.poll() is not None:raise RuntimeError('GPU_process_exited')
            if node.status and node.status.get('mode')=='STOPPED' and args.mode!='shadow':
                reason=node.status['reason'];break
            if node.guardian and args.mode!='shadow':reason=node.guardian['reason'];break
            if start is None and args.mode!='shadow' and node.status and node.status.get('mode')=='RUNNING':start=now
            if start and args.mode!='shadow' and node.status:
                fresh(node.status['epoch_ns'],now_ros,500_000_000)
            if start and now-start>=cfg['experiment']['duration_s']:
                reason='duration_complete';break
            qualified=False
            if node.rgb and node.sensors:
                try:
                    sensor_check(node.sensors,cfg,now_ros,motion=args.mode!='shadow')
                    fresh(stamp(node.rgb.header),now_ros,round(cfg['safety']['freshness_ms']*1e6))
                    stamps=[stamp(node.rgb.header),node.sensors['odom_ns'],node.sensors['scan_ns'],node.sensors['imu_ns']]
                    qualified=max(stamps)-min(stamps)<=round(cfg['safety']['pair_skew_ms']*1e6)
                except ValueError as error:
                    if start:raise RuntimeError(str(error))
            if not qualified and now>startup_deadline and start is None:raise RuntimeError('sensor_prepare_timeout')
            if args.mode!='shadow':
                qualified=qualified and bool(node.status and node.status.get('motion_owner_valid') and node.status.get('session')==plan['session'])
            if inflight:
                future,request=inflight
                if now_ros-request['capture_ros_ns']>round(cfg['safety']['freshness_ms']*1e6):raise RuntimeError('inference_capture_expired')
                if future.done():
                    response=future.result();assert response['seq']==request['seq']
                    response.update(capture_ros_ns=request['capture_ros_ns'],observation_id=request['observation_id'],completed_ros_ns=now_ros)
                    responses.append(response);append(root/'predictions.jsonl',response);latest_prediction=response
                    action=dict(protocol='smartcam_m1.action.v1',session=plan['session'],seq=response['seq'],
                        experiment_id=plan['experiment_id'],observation_id=request['observation_id'],
                        observation_stamps_ros_ns=request['observation_stamps_ros_ns'],
                        model_decoded_action=response.get('decoded_action',response['action']),
                        model_normalized_action=response.get('normalized_action'),
                        task=cfg['active_task'],config_sha256=digest(cfg),capture_ros_ns=request['capture_ros_ns'],
                        expires_ros_ns=request['capture_ros_ns']+round(cfg['safety']['freshness_ms']*1e6),
                        recording_ros_ns=recorder.last_frame_ros_ns,action=response['action'])
                    if args.mode!='shadow':emit(node.action_pub,action)
                    if start is None and args.mode=='shadow':start=now
                    inflight=None
            if qualified and inflight is None and now>=next_inference and stamp(node.rgb.header)>last_submitted:
                if recorder.last_frame_ros_ns:
                    sequence+=1;msg=node.rgb;sensor=node.sensors
                    native=[stamp(msg.header),sensor['odom_ns'],sensor['scan_ns'],sensor['imu_ns']]
                    capture=min(native)
                    request=dict(seq=sequence,observation_id=f'{plan["session"]}:{stamp(msg.header)}',
                        capture_ros_ns=capture,observation_stamps_ros_ns=native,rgb_ros_ns=stamp(msg.header),odom_ros_ns=sensor['odom_ns'],
                        scan_ros_ns=sensor['scan_ns'],imu_ros_ns=sensor['imu_ns'],receipt_mono_ns=node.last_rgb_receipt_ns,submitted_mono_ns=time.monotonic_ns())
                    requests.append(request);append(root/'observations.jsonl',request)
                    future=pool.submit(infer,msg,[sensor['velocity'][0],sensor['velocity'][2]],sequence)
                    inflight=(future,request);last_submitted=stamp(msg.header)
                    next_inference=max(next_inference,now)+1/cfg['experiment']['inference_hz']
            if node.rgb and now>=next_video:
                sensor=node.sensors or {};control=node.control or {};status=node.status or {}
                fields=dict(mode='Recorded Replay' if args.mode=='isolated' else 'Live Read-only Recording' if args.mode=='shadow' else 'Supervised M1 telemetry',
                    instruction=cfg['task_profiles'][cfg['active_task']]['instruction'],model=cfg['active_task'],
                    predicted=latest_prediction.get('decoded_action',latest_prediction.get('action')),pid_reference=control.get('reference'),pid_output=control.get('pid_command_si'),
                    applied=[status.get('applied_published_si',[0,0,0])[i] for i in (0,2)],measured_pose=sensor.get('pose'),
                    latency_ms=latest_prediction.get('inference_ms'),age_ms=(now_ros-stamp(node.rgb.header))/1e6,
                    clearance_m=sensor.get('clearance_m'),imu='Base-aligned measured gyro',rf2o='Independent scan matching',
                    safety=status.get('reason','DISARMED'),connection=args.mode.upper(),elapsed=now-start if start else 0,
                    recording='REC',sync_marker=('ISOLATED TEST / ' if private else '')+root.name)
                fields.update(frame_capture_ros_ns=stamp(node.rgb.header),observation_id=latest_prediction.get('observation_id'))
                recorder.offer((pixels(node.rgb),fields));next_video=now+1/cfg['recording']['fps']
            if not args.headless and recorder.canvas is not None:
                cv2.imshow('SmartCam M1 production monitor',recorder.canvas)
                if cv2.waitKey(1)&255 in (27,ord('q')):stopped=True
        if stopped:reason='operator_stop'
    except Exception as error:reason=f'{type(error).__name__}: {error}';raise
    finally:
        control_end=time.monotonic()
        if args.mode!='shadow':
            for _ in range(3):emit(node.stop_pub,dict(reason=reason));rclpy.spin_once(node,timeout_sec=.02)
        if worker:
            worker.terminate()
            try:worker.wait(timeout=.2)
            except subprocess.TimeoutExpired:worker.kill();worker.wait()
        pool.shutdown(wait=True,cancel_futures=True)
        if start and args.mode!='shadow':
            tail_end=time.monotonic()+4.;next_tail_frame=0.
            while rclpy.ok() and time.monotonic()<tail_end:
                rclpy.spin_once(node,timeout_sec=.01)
                now_ros=node.get_clock().now().nanoseconds;current=node.sensors or {}
                confirmed=stop_observation.offer(current,now_ros)
                append(root/'stop_measurements.jsonl',dict(epoch_ns=now_ros,odom_ns=current.get('odom_ns'),
                    measured_velocity_si=current.get('velocity'),feedback_valid=current.get('motion_feedback_valid',False),
                    measured_still_confirmed=confirmed,scope='ISOLATED_FIXTURE' if private else 'INDEPENDENT_RF2O_IMU'))
                if recorder and not recorder.error and time.monotonic()>=next_tail_frame:
                    rgb=pixels(node.rgb) if node.rgb and 0<=now_ros-stamp(node.rgb.header)<=500_000_000 else None
                    fields=dict(mode='Recorded Replay' if private else 'Supervised M1 telemetry',
                        instruction=cfg['task_profiles'][cfg['active_task']]['instruction'],model=cfg['active_task'],
                        predicted=None,pid_output=None,applied=[(node.status or {}).get('applied_published_si',[None,None,None])[i] for i in (0,2)],measured_pose=current.get('pose'),
                        safety='MEASURED STOP: confirmed' if confirmed else 'Verifying measured stop',
                        imu='RF2O + aligned gyro',rf2o='Independent feedback',elapsed=time.monotonic()-start,
                        recording='STOP TAIL',sync_marker=('ISOLATED TEST / ' if private else '')+root.name,
                        frame_capture_ros_ns=stamp(node.rgb.header) if rgb is not None else None)
                    recorder.offer((rgb,fields));next_tail_frame=time.monotonic()+1/cfg['recording']['fps']
                if confirmed:break
        if recorder:recorder.close()
        worker_log.close();node.destroy_node();rclpy.shutdown()
        if not args.headless:cv2.destroyAllWindows()
        summary=dict(experiment_id=plan['experiment_id'],task=cfg['active_task'],mode=args.mode,stop_reason=reason,
            duration_s=control_end-start if start else 0,capture_wall_s=time.monotonic()-start if start else 0,
            requests=len(requests),responses=len(responses),measured_still_confirmed=stop_observation.confirmed,
            measured_stop_samples=stop_observation.samples,physical_stop_confirmed=False,
            parking_status='MEASURED_STILL' if stop_observation.confirmed else 'UNCONFIRMED',
            config_sha256=digest(cfg),recording_frames=recorder.frames if recorder else 0,
            recording_drops=recorder.dropped if recorder else 0,recording_error=recorder.error if recorder else None,
            physical_validation='PHYSICAL_VALIDATION_PENDING',model_source=health.get('source','REAL_FROZEN_CUDA') if 'health' in locals() else None)
        (root/'experiment_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        if args.mode=='physical' and start and not stop_observation.confirmed:
            raise RuntimeError('Measured stop unconfirmed; use independent onsite motor stop and inspect feedback')

if __name__=='__main__':main()
