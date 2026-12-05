# MentorPi M1 deployment

Use the original MentorPi Docker and ROS 2 Humble configuration. The [onboard package](../SmartCam_M1_VLA_Deployment/m1_onboard/) retains the stock serial and Mecanum controller.

On the workstation, copy SmartCam_M1_VLA_Deployment/configs/robot.example.json to the local XDG smartcam-m1/robot.json. Fill it with the independently verified AP details and SSH host fingerprint. Provision the verified ED25519 key in the local known-hosts store under the configured alias. Save a unique NetworkManager connection with IPv4 and IPv6 default routes disabled. Store authentication in the normal workstation credential manager.

```bash
K=SmartCam_M1_VLA_Deployment
"$K/scripts/deploy_m1.sh" --dry-run
"$K/scripts/connect_m1.sh"
"$K/scripts/deploy_m1.sh" --online-check
```

With an operator onsite, use deploy_m1.sh --apply to stage the package and verify_m1_deployment.sh --apply to verify it. Installation does not start the service. With the motors independently inhibited, use disarmed start, clock inspection and the sensor diagnostics. Confirm native RGB, LiDAR, RF2O, calibrated IMU and exclusive command ownership. Native DDS uses loopback and the verified wireless interface. Keep original sensor timestamps. Qualify cross-host clock alignment and repeat the diagnostic if the camera or receiver settings change.

Use prepare_experiment.sh --task chair --output NEW_RUN with the pinned checkpoint. For a disarmed capture, use start_readonly_recording.sh with the verified SSH session. The separate basic_motion.sh parameters entry lists chassis tuning settings. The operator must verify hardware stop, disconnect response, feedback axes, stationary detection and clearance before issuing a scoped release. A 20-second isolated result does not qualify physical motion. Use the onboard stop path and physical stop under operator supervision. Export traces with the experiment export scripts. Roll back with rollback_m1.sh after onsite inhibition.

The stock MotorState.rps field is a speed setpoint. RF2O reports scan-matched motion, IMU supplies body angular-rate feedback after bias qualification, and independent wheel-speed readback is unavailable through the VLA interface. The candidate envelope is 0–0.08 m/s forward, zero lateral command, and at most 0.25 rad/s yaw magnitude. The freshness, acceleration, clearance, lease and authorization gates remain active. Physical PID tuning and moving-stop validation remain open.
