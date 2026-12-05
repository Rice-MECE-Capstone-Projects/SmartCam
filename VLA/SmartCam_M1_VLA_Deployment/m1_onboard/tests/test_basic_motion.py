"""Only the new basic-mode contract and changed release dispatch are exercised."""
import copy,json,os
from pathlib import Path
import sys,tempfile,time,unittest,uuid

if os.environ.get('SMARTCAM_BASIC_TEST_OVERLAY'):
    sys.path.insert(0,os.environ['SMARTCAM_BASIC_TEST_OVERLAY'])
from smartcam_m1.authorization import CHECKS,consume,consume_basic
from smartcam_m1.basic_motion import feedback_check,validate_basic
from smartcam_m1.common import digest,sensor_check
from smartcam_m1.configuration import load
import yaml

KIT=Path(__file__).resolve().parents[2]

class BasicTests(unittest.TestCase):
    def setUp(self):
        self.cfg=load(KIT/'m1_onboard/config/runtime.yaml')
        self.cfg.update(yaml.safe_load((KIT/'m1_onboard/config/basic_motion.yaml').read_text()))
        self.cfg['imu']['bias_verified']=True
        self.now=10_000_000_000
        self.sensor=dict(config_sha256=digest(self.cfg),motion_feedback_valid=True,valid=False,reason='missing_camera',
            epoch_ns=self.now,odom_ns=self.now,odom_scan_ns=self.now,scan_ns=self.now,imu_ns=self.now,
            pose=[0.,0.,0.],velocity=[0.,0.,0.],gyro_base_rad_s=[0.,0.,0.],imu_bias_verified=True,clearance_m=1.)
    def test_basic_independent_feedback_does_not_relax_vla_rgb(self):
        feedback_check(self.sensor,self.cfg,self.now)
        with self.assertRaises(ValueError):sensor_check(self.sensor,self.cfg,self.now)
    def test_expired_rf2o_imu_and_invalid_bias_stop(self):
        for field in ('epoch_ns','odom_ns','scan_ns','imu_ns'):
            data=copy.deepcopy(self.sensor);data[field]-=500_000_001
            with self.subTest(field=field),self.assertRaises(ValueError):feedback_check(data,self.cfg,self.now)
        data=copy.deepcopy(self.sensor);data['imu_bias_verified']=False
        with self.assertRaises(ValueError):feedback_check(data,self.cfg,self.now)
        data=copy.deepcopy(self.sensor);data['motion_feedback_valid']=False
        with self.assertRaises(ValueError):feedback_check(data,self.cfg,self.now)
    def test_retained_basic_limits(self):
        validate_basic(self.cfg)
        for field,value in [('reference_si',[.081,0.,0.]),('reference_si',[0.,.01,0.]),('duration_s',20.1),('velocity_kp',float('nan')),('relative_goal_m_rad',[.2,0.,0.])]:
            cfg=copy.deepcopy(self.cfg);cfg['basic_motion'][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):validate_basic(cfg)
    def test_basic_release_cannot_authorize_vla_or_replay(self):
        with tempfile.TemporaryDirectory() as d:
            cfg=copy.deepcopy(self.cfg);cfg['runtime']['directory']=d
            checks={k:'PASS' for k in CHECKS if k!='basic_pid'};checks['onsite_operator']='PASS'
            data=dict(purpose='basic_motion',boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                config_sha256=digest(cfg),task=cfg['active_task'],checks=checks,operator='PRIVATE TEST',
                session=uuid.uuid4().hex,experiment_id='basic-test',created_mono_ns=time.monotonic_ns(),
                max_duration_s=.25,isolated_test=True)
            file=Path(d)/'release.json';file.write_text(json.dumps(data))
            with self.assertRaises(ValueError):consume(file,cfg)
            self.assertEqual(consume_basic(file,cfg)['purpose'],'basic_motion')
            file.write_text(json.dumps(data))
            with self.assertRaises((ValueError,FileExistsError)):consume_basic(file,cfg)
    def test_missing_native_stop_acceptance_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            cfg=copy.deepcopy(self.cfg);cfg['runtime']['directory']=d
            checks={k:'PASS' for k in CHECKS if k not in ('basic_pid','onboard_disconnect_stop')};checks['onsite_operator']='PASS'
            data=dict(purpose='basic_motion',boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),config_sha256=digest(cfg),task=cfg['active_task'],checks=checks)
            file=Path(d)/'release.json';file.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'physical_acceptance_incomplete'):consume_basic(file,cfg)

if __name__=='__main__':unittest.main(verbosity=2)
