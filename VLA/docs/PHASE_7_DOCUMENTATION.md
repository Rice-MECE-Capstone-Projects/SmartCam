# Phase 7: Documentation

## Vision–Language–Action (VLA) subsystem

Chenghao Xiang (Steve) | ELEC 594 | Fall 2026

### Implementation and reproduction

1. **Set up the workstation and isolate Gazebo.** Use Ubuntu 22.04, ROS 2 Humble, Fast DDS and Gazebo Classic 11. Use system Python for ROS and a separate Python 3.12 CUDA environment for SmolVLA. Verify Mecanum assets, the stock message workspace and the two frozen model manifests. Build with `scripts/build` and check the private simulation environment with `launch_simulation.sh --inspect`.

2. **Collect and convert demonstrations.** AutoTeacher planned routes in synthetic Gazebo rooms and recorded RGB, English task text, measured simulated odometry, LiDAR, applied commands and terminal conditions. Convert eligible episodes to LeRobot at 4 Hz. Check original timestamps, scene-disjoint partitions and action-window padding. The recovery dataset contained 200 training trajectories (9,945 frames) and 20 validation trajectories (977 frames) across chair, table, sofa and trash bin.

3. **Fine-tune and select a checkpoint.** The RTX 3070 run used BF16, 320 × 240 RGB, and a two-dimensional body state and action (forward speed in m/s and yaw rate in rad/s). SmolVLA predicts 16 actions per chunk. The control path uses the leading action from a fresh observation. At 1,000, 3,000 and 6,000 updates, closed-loop validation yielded 1/8, 3/8 and 2/8 successes. Freeze Indoor at 3,000 updates and keep DoorNav 6,000 as its separate task profile.

4. **Bring up the control path.** SmolVLA supplies a short-horizon reference, position and heading PID track it using RF2O and IMU, and the onboard watchdog qualifies the command before Hiwonder’s stock chassis controller executes it. Use the deploy dry-run, build and verify the onboard package, then collect sensor and Shadow data with actuation inhibited. The approved candidate bounds are 0.08 m/s forward, zero lateral command and 0.25 rad/s maximum yaw magnitude.

### Debugging and corrective checks

5. **DDS discovery and command ownership.** A wireless-only onboard DDS profile missed local sensor publishers. Advertising loopback and the verified wireless interface restored discovery. Two supervised Chair attempts stopped before sending commands, first because the stock controller was not the exclusive DDS peer, and later because a fresh action within the motion limits was unavailable. A zero-only ownership check after isolating competing applications left the stock odometry-to-motor path in place.

6. **Camera and timestamp continuity.** The original camera stopped publishing raw RGB after SDK stream errors. Restarting only that camera under its existing launch restored frames. The first retest still showed an 886 ms maximum gap. A separate 20 s run with a temporary 4 MiB receive buffer logged 248 RGB frames at 12.40 Hz, a 91.05 ms maximum RGB gap, and 400/400 valid RF2O, IMU and LiDAR checks. The 500 ms freshness limit and original timestamps were retained. UDP receive-buffer errors still occurred. The workstation and M1 clocks remained about 9.4 h apart, so cross-host control timing still needs onsite qualification.

7. **Validate feedback and release behavior.** The stock `MotorState.rps` field reports commanded wheel setpoints. The SDK path did not expose independent wheel-speed readback. RF2O and IMU provided independent chassis feedback, with visible RF2O noise while stationary. Use separate fields for model predictions, PID commands, published commands and measured feedback. Zero-command and isolated watchdog tests verified software behavior. A moving-stop test remains an onsite requirement.

### Acceptance results

8. **Gazebo and isolated control.** The frozen Indoor checkpoint completed 3/40 held-out trials (two sofa and one trash-bin), with 32 timeouts, five safety interventions and zero contacts. The privileged AutoTeacher completed 40/40. Model round-trip latency on the RTX 3070 was 117.1 ms at P50 and 129.1 ms at P95. The separate nominal Gazebo chassis benchmark passed 10/10 PID trials, with worst terminal errors of 1.97 cm and 2.22°. Door and Chair each exercised the isolated production chain for about 20 s with fixture feedback.

9. **Physical M1 and remaining acceptance.** Chair Shadow delivered 221/227 timely predictions at 123.9 ms GPU P95 while the applied command stayed zero. The native 20 s sensor check and zero-command recording passed their software checks. Real wheel response, PID tuning, moving-stop acceptance and physical closed-loop navigation remain pending. The public delivery passed 104 unit tests, both builds, the isolated stock ROS interface test and the deployment dry-run.

### Deliverables

- [VLA source and English reproduction guide](../README.md)

- [MentorPi setup and commissioning](MENTORPI.md)

- [Verified results and presentation reconciliation](RESULTS.md)

- [Frozen repository commit 11d8e477](https://github.com/Rice-MECE-Capstone-Projects/SmartCam/commit/11d8e4773117078356d76b27fea540d2a87fd118)

- [Final ELEC 594 report on Overleaf](https://www.overleaf.com/project/6b125a2bfc0222d77e037cfc)
