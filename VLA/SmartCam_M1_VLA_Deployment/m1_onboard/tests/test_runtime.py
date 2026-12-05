import copy
import json
import math
import os
from pathlib import Path
import tempfile
import time
import unittest
import uuid

import cv2
import numpy as np
from sensor_msgs.msg import Image,CameraInfo
from geometry_msgs.msg import Transform

from smartcam_m1.authorization import CHECKS,consume
from smartcam_m1.common import digest
from smartcam_m1.configuration import load,update
from smartcam_m1.camera_relay import CameraRelay
from smartcam_m1.target_aux import locate
from smartcam_m1.low_level.pose_pid_controller import PosePID,Limits
from smartcam_m1.low_level.state_estimator import State

KIT=Path(__file__).resolve().parents[2]

class RuntimeTests(unittest.TestCase):
    def setUp(self):self.config=load(KIT/'m1_onboard/config/runtime.yaml')
    def test_reject_expanded_or_invalid_limits(self):
        for key,value in [('limits.forward_m_s',.081),('limits.yaw_rad_s',.251),('safety.freshness_ms',501.),
                          ('safety.lease_ms',251.),('pid.kp',[float('nan'),1.,1.]),('topics.rf2o','/odom_raw'),
                          ('experiment.duration_s',20.1),('recording.enabled',False)]:
            with self.subTest(key=key),self.assertRaises(ValueError):update(self.config,key,value)
    def test_initial_gains_match_verified_gazebo_config(self):
        import yaml
        saved=yaml.safe_load((KIT/'configs/motion_controller.yaml').read_text())['pose_pid']
        self.assertEqual(self.config['pid'],saved)
    def test_optional_projection_preserves_curvature_and_rejects_invalid_contract(self):
        from smartcam_m1.action_processing import constrain
        with self.assertRaises(ValueError):constrain([.1,.5],self.config)
        cfg=update(self.config,'action_processing.limit_strategy','project')
        vx,w=constrain([.1,.5],cfg)
        self.assertEqual([vx,w],[.05,.25]);self.assertAlmostEqual(vx/w,.1/.5)
        for pair in ([.151,0.],[.03,.61],[float('nan'),0.],[-.01,0.]):
            with self.assertRaises(ValueError):constrain(pair,cfg)
    def test_heading_wrap_and_acceleration(self):
        pid=PosePID(bounds=Limits(speed=.08,yaw_rate=.25,acceleration=.55,yaw_acceleration=2.))
        start=10_000_000_000;pid.set_goal((1.,0.,-math.pi+.01),start,timeout=2.)
        previous=(0.,0.,0.)
        for i in range(1,21):
            now=start+i*50_000_000;state=State(now,(0.,0.,math.pi-.01),(0.,0.,0.),'rf2o_imu')
            output=pid.step(state,now)
            self.assertLessEqual(math.hypot(*output[:2]),.080000001);self.assertLessEqual(abs(output[2]),.250000001)
            self.assertLessEqual(math.hypot(output[0]-previous[0],output[1]-previous[1]),.55*.05+1e-8)
            self.assertLessEqual(abs(output[2]-previous[2]),2*.05+1e-8)
            self.assertTrue(all(abs(x)<=.25 for x in pid.integral));self.assertGreaterEqual(output[2],0)
            previous=output
    def test_single_use_release_restart_and_range_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg=copy.deepcopy(self.config);cfg['runtime']['directory']=directory
            file=Path(directory)/'approval.json'
            data=dict(boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),config_sha256=digest(cfg),
                task=cfg['active_task'],checks={k:'PASS' for k in CHECKS},operator='ISOLATED TEST',session=uuid.uuid4().hex,
                experiment_id='test',created_mono_ns=time.monotonic_ns(),max_duration_s=20.,isolated_test=True)
            file.write_text(json.dumps(data))
            with self.assertRaises(ValueError):consume(file,cfg)
            data['checks']['continuous_motion_range']='PASS';file.write_text(json.dumps(data))
            approved=consume(file,cfg);self.assertEqual(approved['session'],data['session'])
            self.assertIsNone(consume(file,cfg)) # Restart is DISARMED.
            file.write_text(json.dumps(data))
            with self.assertRaises((ValueError,FileExistsError)):consume(file,cfg)
            # The same staged filename must accept a new, separately approved run.
            data['session']=uuid.uuid4().hex;data['experiment_id']='second-run'
            file.write_text(json.dumps(data))
            self.assertEqual(consume(file,cfg)['experiment_id'],'second-run')
            self.assertEqual(len(list(Path(directory).glob('approval.json.consumed.*'))),2)
    def test_lossless_relay_preserves_native_header_and_rgb(self):
        rng=np.random.default_rng(3);rgb=rng.integers(0,256,(480,640,3),dtype=np.uint8)
        msg=Image();msg.width=640;msg.height=480;msg.step=1920;msg.encoding='rgb8';msg.data=rgb.tobytes();msg.header.stamp.sec=123
        compressed=CameraRelay.encode(msg)
        decoded=cv2.cvtColor(cv2.imdecode(np.frombuffer(compressed.data,np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
        self.assertTrue(np.array_equal(decoded,cv2.resize(rgb,(320,240),interpolation=cv2.INTER_AREA)))
        self.assertEqual(compressed.header,msg.header)
    def test_blocked_recording_never_blocks_latest_frame_offer(self):
        import sys
        from threading import Event
        sys.path.insert(0,str(KIT/'deployment'))
        from async_recording import LatestRecorder
        entered,released=Event(),Event()
        class Pipe:
            def write(self,_):entered.set();released.wait(timeout=2)
            def close(self):pass
        class Writer:
            stdin=Pipe()
            def poll(self):return None
            def wait(self,timeout):return 0
            def kill(self):released.set()
        recorder=LatestRecorder(Writer(),lambda item:np.zeros((2,2,3),np.uint8),2)
        recorder.offer(0);self.assertTrue(entered.wait(timeout=1))
        start=time.monotonic()
        for i in range(100):recorder.offer(i)
        self.assertLess(time.monotonic()-start,.1)
        self.assertLessEqual(recorder.queue.qsize(),2);self.assertGreater(recorder.dropped,90)
        released.set();recorder.close();self.assertIsNone(recorder.error)
    def test_registered_depth_distance_and_rejection(self):
        rgb=Image();rgb.width=640;rgb.height=480;rgb.header.frame_id='optical';rgb.header.stamp.sec=123
        depth=Image();depth.width=640;depth.height=480;depth.header=copy.deepcopy(rgb.header);depth.encoding='16UC1';depth.step=1280
        depth.data=np.full((480,640),1000,dtype='<u2').tobytes()
        info=CameraInfo();info.width=640;info.height=480;info.header=copy.deepcopy(rgb.header);info.k=[500.,0.,320.,0.,500.,240.,0.,0.,1.]
        tf=Transform();tf.rotation.w=.5;tf.rotation.x=-.5;tf.rotation.y=.5;tf.rotation.z=-.5
        point=locate(rgb,depth,info,[280,200,360,280],tf,info)
        self.assertAlmostEqual(point['distance_m'],1.);self.assertAlmostEqual(point['bearing_rad'],0.)
        depth.header.stamp.sec=124
        with self.assertRaises(ValueError):locate(rgb,depth,info,[280,200,360,280],tf,info)
    def test_measured_stop_requires_new_fresh_feedback_and_two_second_dwell(self):
        import sys
        sys.path.insert(0,str(KIT/'deployment'))
        from stop_observation import StopObservation
        observer=StopObservation();base=10_000_000_000
        # RGB may be invalid while independent motion feedback is still valid.
        for i in range(21):
            n=base+i*100_000_000
            result=observer.offer(dict(valid=False,motion_feedback_valid=True,odom_ns=n,imu_ns=n,velocity=[0.,0.,0.]),n)
            self.assertEqual(result,i==20)
        self.assertFalse(observer.offer(dict(motion_feedback_valid=True,odom_ns=n+1,imu_ns=n+1,velocity=[.02,0.,0.]),n+1))
        self.assertFalse(observer.offer(None,n+2))

if __name__=='__main__':unittest.main(verbosity=2)
