"""Transport-free control regressions for the simulator-only interfaces."""
import math
import unittest

from low_level.mecanum_kinematics import Mecanum
from low_level.pose_pid_controller import PosePID
from low_level.state_estimator import PlanarEKF, State, stationary_gyro_bias
from low_level.velocity_tracking_controller import VelocityPI
from low_level.vla_reference_generator import VLAReference
from low_level.vla_experiment import DifferentialComparisonAdapter
from low_level.sim_gate import guard


class LowLevel(unittest.TestCase):
    def setUp(self):
        self.wheels=Mecanum(.1368,.1446,.065)

    def test_vendor_signs_and_round_trip(self):
        for twist,signs in [((.2,0,0),(-1,-1,1,1)),((0,.2,0),(1,-1,1,-1)),
                            ((0,0,.3),(1,1,1,1)),((.1,-.2,.35),None)]:
            with self.subTest(twist=twist):
                ports=self.wheels.inverse(twist)
                if signs:
                    self.assertEqual(tuple(math.copysign(1,v) for v in ports),signs)
                for got,want in zip(self.wheels.forward(ports),twist):
                    self.assertAlmostEqual(got,want)
        raw=self.wheels.inverse((.7,.3,1.2))
        sat=self.wheels.inverse((.7,.3,1.2),max_rps=.8)
        self.assertAlmostEqual(max(map(abs,sat)),.8)
        for a,b in zip(raw,sat):
            self.assertAlmostEqual(a/b,max(map(abs,raw))/.8)

    def test_estimator_provenance_and_expiry(self):
        ekf=PlanarEKF()
        ekf.pose("rf2o",100,100,(1,2,3),(.01,.01,.01),"odom",scan_stamp=100)
        self.assertEqual(ekf.state(100).mode,"DEGRADED_NO_IMU")
        with self.assertRaises(ValueError):
            ekf.gyro(110,110,.1,.02,0,"imu_raw","base_footprint")
        ekf.gyro(110,110,.1,.02,.1,"imu_corrected","base_footprint")
        self.assertEqual(ekf.state(110).mode,"FUSED_IMU")
        self.assertAlmostEqual(ekf.state(110).velocity[-1],0)
        for source,scan in [("odom_raw",120),("rf2o",119),("sim_world_pose",120)]:
            with self.assertRaises(ValueError):
                ekf.pose(source,120,120,(0,0,0),(.01,.01,.01),"odom",scan_stamp=scan)
        with self.assertRaises(ValueError):
            ekf.state(500_000_101)

    def test_measured_wheels(self):
        ekf=PlanarEKF()
        ekf.wheels(100,100,self.wheels,self.wheels.inverse((.1,-.05,.2)),(.002,)*3,
                   "base_footprint","verified_encoder")
        with self.assertRaises(ValueError):
            ekf.wheels(101,101,self.wheels,(0.,)*4,(.1,)*3,"base_footprint","cmd_vel")

    def test_pose_errors_rotate_and_cancel(self):
        pid=PosePID()
        pid.set_goal((0,1,math.pi/2),1_000_000_000,5)
        c=pid.step(State(1_010_000_000,(0,0,math.pi/2),(0,0,0),"SIM"),1_010_000_000)
        self.assertGreater(c[0],0)
        self.assertAlmostEqual(c[1],0)
        self.assertEqual(pid.integral,(0,0,0))
        with self.assertRaises(ValueError):
            pid.step(State(1_010_000_000,(0,0,0),(0,0,0),"SIM"),2_000_000_000)
        self.assertIsNone(pid.goal)
        self.assertEqual(pid.command,(0,0,0))

    def test_dwell_and_wrap(self):
        pid=PosePID()
        now=1_000_000_000
        pid.set_goal((0,0,math.pi-.005),now,5)
        for i in range(1,43):
            stamp=now+i*50_000_000
            self.assertEqual(pid.step(State(stamp,(0,0,-math.pi+.005),(0,0,0),"SIM"),stamp),(0,0,0))
        self.assertTrue(pid.settled)

    def test_reference_epoch_and_stop(self):
        r=VLAReference()
        self.assertIsNotNone(r.update((.08,.4),(1,1,1),900_000_000,1_000_000_000,1))
        self.assertIsNone(r.active(1_250_000_000))
        r.update((.08,.4),(1,1,1),1_200_000_000,1_300_000_000,2)
        self.assertIsNone(r.update((0.,0.),(1,1,1),1_300_000_000,1_310_000_000,3))
        with self.assertRaises(ValueError):
            r.update((.05,0),(1,1,1),1_300_000_000,1_320_000_000,3)
        self.assertIsNone(r.reference)

    def test_velocity_pi_zero_resets_and_nonfinite_rejected(self):
        pi=VelocityPI()
        self.assertGreater(pi.step((.1,0,0),(.04,0,0),.2)[0],0)
        self.assertEqual(pi.step((0,0,0),(.08,0,0),.04),(0,0,0))
        self.assertEqual(pi.integral,(0,0,0))
        with self.assertRaises(ValueError):
            pi.step((.1,0,0),(math.nan,0,0),.04)


    def test_stationary_calibration_requires_independent_confirmation(self):
        data=[(i*20_000_000,.011,True) for i in range(25)]
        bias,var=stationary_gyro_bias(data)
        self.assertAlmostEqual(bias,.011)
        self.assertGreater(var,0)
        data[10]=(data[10][0],.011,False)
        with self.assertRaises(ValueError):
            stationary_gyro_bias(data)

    def test_lateral_sweep_and_missing_coverage(self):
        horizon=[(2., -2.)]*200
        self.assertIsNone(guard((0.,.18,0.),horizon,0,0,0))
        self.assertEqual(guard((0.,.18,0.),horizon+[(0.,.29)],0,0,0),"swept_clearance")
        self.assertEqual(guard((0.,0.,0.),[],0,0,0),"invalid_scan_coverage")
        self.assertEqual(guard((0.,0.,0.),horizon,0,500_000_001,0),"stale_scan_or_state")

    def test_model_zero_cancels_both_controllers(self):
        for mode in ("velocity_pi","short_pose"):
            with self.subTest(mode=mode):
                adapter=DifferentialComparisonAdapter(mode)
                now=1_000_000_000
                state=State(now,(0,0,0),(0,0,0),"SIM")
                self.assertGreater(adapter.step((.08,.4),state,now-100_000_000,now)[0],0)
                self.assertTrue(adapter.expired(now+250_000_000))
                self.assertEqual(adapter.step((0,0),state,now,now+50_000_000),[0,0])
                self.assertFalse(adapter.deadline)
                self.assertIsNone(adapter.pose.goal)


    def test_nonfinite_feedback_cancels_before_any_restart(self):
        pid=PosePID()
        now=1_000_000_000
        pid.set_goal((.15,0,0),now,10)
        stamp=now+100_000_000
        pid.step(State(stamp,(0,0,0),(0,0,0),"SIM"),stamp)
        stamp+=20_000_000
        with self.assertRaises(ValueError):
            pid.step(State(stamp,(math.inf,0,0),(0,0,0),"SIM"),stamp)
        self.assertIsNone(pid.goal)
        self.assertEqual(pid.command,(0,0,0))
        self.assertEqual(pid.integral,(0,0,0))
