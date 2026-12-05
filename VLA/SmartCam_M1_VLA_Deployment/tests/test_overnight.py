"""Only the new task/continuous-control/recovery paths, not the historical suite."""
import copy
import json
from pathlib import Path
import subprocess
import os
import socket
import tempfile
import sys
import time
import unittest

KIT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(KIT),str(KIT/'deployment'),str(KIT/'scripts')]
from continuous_control import ContinuousControl, StopLease
from gateway import TTL_NS, FRAME, UNITS
from low_level.state_estimator import State
from task_registry import resolve_task
from recover_factory_dds import build_plan

class NewControlTests(unittest.TestCase):
    def setUp(self):
        self.now=10_000_000_000
        self.state=State(self.now-10_000_000,(0.,0.,0.),(0.,0.,0.),'rf2o_only')
        self.candidate=dict(protocol='doornav_candidate.v1',session='new',clock_domain='local',seq=1,
            capture_ns=self.now-20_000_000, generated_ns=self.now-1_000_000,
            expires_ns=self.now-20_000_000+TTL_NS, action=[.03,.1], units=UNITS,frame=FRAME,
            allow_closed_loop=False,executed=False)
        self.control=ContinuousControl()
        self.assertTrue(self.control.accept(self.candidate,self.state,1.,self.now))
    def tick(self,**kwargs):
        return self.control.tick(self.state,self.now+1_000_000,clearance=1.,scan_stamp=self.state.stamp,rgb_stamp=self.state.stamp,**kwargs)
    def test_reference_updates_and_expiry(self):
        self.assertNotEqual(self.tick(),(0.,0.,0.))
        self.assertEqual(self.control.tick(self.state,self.now+260_000_000,clearance=1.,scan_stamp=self.state.stamp,rgb_stamp=self.state.stamp),(0.,0.,0.))
        changed=dict(self.candidate,seq=2,action=[.02,-.1])
        self.assertTrue(self.control.accept(changed,self.state,1.,self.now+1_000_000))
        self.assertLess(self.control.reference.reference[0][2],0)
    def test_connection_and_dds_loss(self):
        for field in ('connected','subscriber','model_alive','recording'):
            self.setUp()
            self.assertEqual(self.tick(**{field:False}),(0.,0.,0.))
            self.assertTrue(self.control.fault)
            self.assertEqual(self.tick(),(0.,0.,0.))
    def test_stale_rgb_missing_feedback_and_timeout(self):
        self.assertEqual(self.control.tick(self.state,self.now,clearance=1.,rgb_stamp=self.now-TTL_NS-1),(0.,0.,0.))
        self.assertTrue(self.control.fault)
        self.control.reset()
        self.assertEqual(self.control.tick(None,self.now,clearance=1.,rgb_stamp=self.now),(0.,0.,0.))
        self.control.reset()
        self.assertFalse(self.control.accept(self.candidate,self.state,1.,self.now+TTL_NS))
    def test_task_switch_flushes_everything(self):
        self.tick(); self.control.reset()
        self.assertIsNone(self.control.reference.reference)
        self.assertIsNone(self.control.pid.goal)
        self.assertIsNone(self.control.gate)
        self.assertEqual(self.control.pid.integral,(0.,0.,0.))
    def test_new_bad_action_never_keeps_old_reference(self):
        self.assertFalse(self.control.accept(dict(self.candidate,seq=2,action=[.09,0.]),self.state,1.,self.now))
        self.assertIsNone(self.control.reference.reference)
        self.assertEqual(self.tick(),(0.,0.,0.))
    def test_onboard_lease_latches_zero_after_source_process_dies(self):
        worker=subprocess.Popen([sys.executable,'-c','import time; time.sleep(10)'])
        lease=StopLease(); start=time.monotonic_ns()
        lease.renew(1,(.03,0.,.1),start,ttl_ns=50_000_000)
        self.assertNotEqual(lease.output(start),(0.,0.,0.))
        worker.kill(); worker.wait(timeout=2)
        time.sleep(.06)
        self.assertEqual(lease.output(time.monotonic_ns()),(0.,0.,0.))
        with self.assertRaises(ValueError): lease.renew(2,(.03,0.,0.),time.monotonic_ns())
        lease.prepare(); lease.renew(1,(0.,0.,0.),time.monotonic_ns())
    def test_tasks_are_pinned_and_distinct(self):
        door,chair=(resolve_task(n,verify=False) for n in ('door','chair'))
        self.assertEqual(door['instruction'],'Move to the door.')
        self.assertEqual(chair['instruction'],'Move to the chair.')
        self.assertNotEqual(door['manifest'],chair['manifest'])
    def test_reboot_address_and_dead_controlmaster(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            (root/'nmcli').write_text('#!/bin/sh\nprintf "%s\\n" "*:HW-00000001:02:00:00:00:00:01"\n')
            (root/'ip').write_text('#!/bin/sh\nprintf \'[{"gateway":"192.168.200.1"}]\\n\'\n')
            (root/'ssh').write_text('#!/bin/sh\nexit 255\n')
            for f in root.iterdir():f.chmod(0o755)
            profile=dict(wifi_interface='wlan0',campus_interface='eth0',host_key_alias='test-m1',
                         host_key_ed25519='SHA256:'+'A'*43,hostname='test-m1',board_serial_suffix=None,lidar_forward_deg=0)
            profile.update(ssid='HW-00000001',ap_mac='02:00:00:00:00:01',address='192.168.200.2')
            (root/'profile.json').write_text(json.dumps(profile))
            sock=socket.socket(socket.AF_UNIX);sock.bind(str(root/'dead.sock'))
            try:
                result=subprocess.run(['bash','-ec',
                    'source "$1"; read_robot_profile "$2"; test "$robot" = 192.168.200.1; '
                    'verify_robot_key() { return 0; }; ! verify_robot_master "$3"',
                    'smartcam',str(KIT/'scripts/m1_transport.sh'),str(root/'profile.json'),str(root/'dead.sock')],
                    env=dict(os.environ,PATH=str(root)+':'+os.environ['PATH']),capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stderr)
            finally:sock.close()
    def test_dds_recovery_preserves_factory_argument_fixture(self):
        from recover_factory_dds import EXPECTED
        history={'started': [{'node': node, 'argv': ['/usr/bin/python3', path, '--ros-args']}
                             for node, path in EXPECTED.items()]}
        snapshot=dict(wifi_address='192.168.200.1',controllers=[dict(node=c['node'].lstrip('/'),
            argv=c['argv'],parameters={},uid=1000,gid=1000,groups=[1000],cwd='/home/ubuntu',
            environment={'ROS_DOMAIN_ID':'0','MACHINE_TYPE':'MentorPi_Mecanum'}) for c in history['started']])
        before=copy.deepcopy(snapshot)
        xml,plan=build_plan(snapshot)
        self.assertEqual(snapshot,before)
        self.assertIn('<address>192.168.200.1</address>',xml)
        self.assertIn('<useBuiltinTransports>false</useBuiltinTransports>',xml)
        self.assertEqual(plan[0]['node'],'ros_robot_controller')
        invalid=copy.deepcopy(snapshot)
        invalid['controllers'][1]['environment'].pop('MACHINE_TYPE')
        with self.assertRaises(ValueError):build_plan(invalid)
        snapshot['controllers'].append(copy.deepcopy(snapshot['controllers'][0]))
        with self.assertRaises(ValueError):build_plan(snapshot)

if __name__=='__main__': unittest.main(verbosity=2)
