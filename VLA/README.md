# SmartCam VLA for MentorPi M1

Chenghao Xiang (Steve), Rice University ELEC 594, Fall 2026.

This package contains the training, simulation, evaluation and MentorPi deployment code for SmartCam's vision-language-action subsystem. AutoTeacher records Gazebo RGB, odometry, LiDAR, instructions and commands. The converter aligns these signals into LeRobot episodes. SmolVLA predicts forward speed and yaw rate from RGB, text and observed motion. For deployment, a short-horizon generator anchors the action in odometry, a position and heading PID tracks the reference, and the onboard watchdog controls command publication to Hiwonder's original chassis controller. RF2O scan matching and IMU supply independent motion feedback. The formal Gazebo navigation test used bounded direct model actions, with PID assessed in a separate benchmark.

| Path | Contents |
| --- | --- |
| [src/](src/) and [worlds/](worlds/) | Gazebo Classic audit plugin, synthetic worlds, AutoTeacher, LeRobot conversion, training, inference and swept safety gate |
| [scripts/](scripts/) | Simulator build, private network isolation, collection and evaluation workflows |
| [tools/](tools/) | Dataset integrity, ablations, scoring, plotting and synchronized media export |
| [SmartCam_M1_VLA_Deployment/](SmartCam_M1_VLA_Deployment/) | Workstation and onboard ROS 2 software, task profiles, reference generation, PID and commissioning |
| [configs/](configs/) and [tests/](tests/) | Runtime contracts and safety, timing, tracking and geometry tests |
| [docs/](docs/) | [Deployment guide](docs/MENTORPI.md), [results](docs/RESULTS.md), [dataset card](docs/DATASET_CARD.md), and [Phase 7 documentation](docs/PHASE_7_DOCUMENTATION.md) |

## Environment

Use Ubuntu 22.04 x86-64, ROS 2 Humble with Fast DDS, and Gazebo Classic 11. ROS programs use system Python 3.10. The RTX 3070 experiments ran SmolVLA in a separate Python 3.12, CUDA 12.8 environment. See the [recorded dependency versions](SmartCam_M1_VLA_Deployment/requirements.lock).

Install ROS 2 Humble with Gazebo ROS packages, robot state publisher, TF2, rclpy and the geometry, sensor, navigation and standard message packages. Install Gazebo 11 development headers, g++, CMake, colcon, NumPy, OpenCV, PyYAML, Matplotlib, FFmpeg, iproute2, util-linux and Xvfb. The simulator launcher uses Linux user, network, mount and IPC namespaces, the ROS Humble setup and the Gazebo setup script. Match the Hiwonder assets and message package to the hardware. The [team vendor sources](../HiWonder_MentorPi_M1/) and official MentorPi release supply those dependencies.

Create and populate the separate model environment. Cache the base model and tokenizer before using the offline model launcher.

```bash
cd VLA
python3.12 -m venv .venv-model
.venv-model/bin/pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.venv-model/bin/pip install lerobot==0.6.1 transformers==5.5.4 numpy==2.2.6 \
  safetensors==0.8.0 pillow==12.3.0 opencv-python
export SMARTCAM_MODEL_PYTHON="$PWD/.venv-model/bin/python"
export SMARTCAM_M1_MESH_DIR=/path/to/mentorpi_description/meshes/mecanum
export SMARTCAM_VENDOR_WS=/path/to/built/vendor/ros2_ws
./scripts/build
./SmartCam_M1_VLA_Deployment/scripts/launch_simulation.sh --inspect
```

The mesh path supplies the Mecanum STL files for the historical robot geometry. When the matching mentorpi_description package is already discoverable, the URDF defaults to its package URIs. The ROS workspace is also used for optional isolated tests of the stock motor-message interface.

## Models

The public [LeRobot SmolVLA base model](https://huggingface.co/lerobot/smolvla_base) is the upstream starting point. This navigation pipeline requires a compatible initializer with the image and action contract described below. To reproduce the frozen results, request the full trained model and saved processing directories from the capstone team through the authorized archive.

| Checkpoint | Local directory under VLA | Weights SHA-256 |
| --- | --- | --- |
| Formal Indoor 3,000 updates, including Chair deployment | checkpoints/indoor-3000 | 6655a7ef196c54ac9f087bd2d16006983ccbc6d1bac5e5d7946de3f0715e324d |
| DoorNav 6,000 updates | checkpoints/door-6000 | 534c00164c632e14f1cd973708ab52baa7794ef956541f898a9ccdc06dc447d2 |
| Separate transfer candidate, 600 updates | checkpoints/transfer-600 | [Manifest](SmartCam_M1_VLA_Deployment/CHECKPOINT_MANIFEST.json) |

```bash
K=SmartCam_M1_VLA_Deployment
"$K/scripts/verify_checkpoint.sh" --manifest "$K/CHECKPOINT_MANIFEST_FORMAL_3000.json"
"$K/scripts/verify_checkpoint.sh" --manifest "$K/CHECKPOINT_MANIFEST_DOOR_6000.json"
```

## Simulation, data and training

Run from VLA. The recovery collection expects reusable, audited first-round teacher episodes and a compatible first-round indoor checkpoint where the workflow requires them. The included synthetic geometry and selectors preserve the original course. A new collection should be reported as an independent reproduction.

```bash
export SMARTCAM_INDOOR_RESULTS="$PWD/runs/indoor"
mkdir -p "$SMARTCAM_INDOOR_RESULTS"
./scripts/indoor-isolate ./scripts/ros-env /usr/bin/python3 src/indoor_round2.py collect
./scripts/model-env src/dataset.py convert worlds/indoor_recovery \
  "$SMARTCAM_INDOOR_RESULTS/teacher_recovery" "$SMARTCAM_INDOOR_RESULTS/dataset"
./scripts/model-env src/train.py --data "$SMARTCAM_INDOOR_RESULTS/dataset" \
  --initialize /path/to/compatible/first-round-indoor-model \
  --output "$SMARTCAM_INDOOR_RESULTS/checkpoints" \
  --steps 3000 --save-every 1000 --sampling object_actions
```

LeRobot uses 4 Hz samples, a 320×240 RGB frame, English text, body forward speed and yaw rate, and a two-element action in m/s and rad/s. SmolVLA generates 16-step chunks. The control path takes one action from a fresh observation and uses the stored normalization. Dataset conversion checks timestamps, split integrity, decoded images, padding and episode termination. The DoorNav workflow is listed by ./door-nav --help. The model worker CLI is available through ./scripts/model-env src/policy.py --help.

## Evaluation and reproducibility

Use a new output workspace for each reproduction. Source dependencies and a pinned checkpoint enable the held-out test.

```bash
./scripts/indoor-isolate ./scripts/ros-env /usr/bin/python3 src/indoor_round2.py \
  test --count 40 --checkpoint "$PWD/checkpoints/indoor-3000" --group student_round2
./scripts/indoor-isolate ./scripts/ros-env /usr/bin/python3 src/indoor_round2.py \
  oracle --count 40 --group oracle_round2
PYTHONPATH=src:tools /usr/bin/python3 tools/indoor_round2_report.py report
```

The formally accepted stop requires the requested nearest facing object, 0.30–0.60 m surface clearance, at most 20 degrees heading error, and a two-second autonomous stop without contact or intervention. The privileged AutoTeacher baseline uses the same test geometry. The separate simulated chassis benchmark is run_low_level_gazebo.sh NEW_DIR in the deployment scripts. Use assess_low_level.py and analyze_experiment.py for trajectory and comparison exports. Analysis tools that read recorded episodes expect an authorized local archive or newly generated evidence.

## MentorPi and verification

Follow the [deployment guide](docs/MENTORPI.md) and the [onboard package guide](SmartCam_M1_VLA_Deployment/m1_onboard/). The default deploy check validates the source package without a robot.

```bash
K=SmartCam_M1_VLA_Deployment
"$K/scripts/deploy_m1.sh" --dry-run
PYTHONPATH=src:tools /usr/bin/python3 -B -m unittest discover -s tests
(cd "$K" && PYTHONPATH=.:deployment /usr/bin/python3 -B -m unittest discover -s tests)
```

The frozen Indoor model reached **3 of 40** held-out Gazebo goals with zero contacts. The real M1 was used for disarmed inference, sensor acquisition and zero-command telemetry. The [results record](docs/RESULTS.md) reconciles these outcomes with the final manuscript and presentation. Real PID tuning and moving-stop tests remain open.

References include [SmolVLA](https://arxiv.org/abs/2506.01844), [Hiwonder motion control](https://docs.hiwonder.com/projects/MentorPi/en/latest/docs/4.motion_control_lesson.html), [RF2O](https://doi.org/10.1109/ICRA.2016.7487647), and [ROS 2 Humble](https://docs.ros.org/en/humble/). The [MPL 2.0 notice](models/HiWonder-MPL-2.0.txt) accompanies the adapted MentorPi URDFs.
