#!/usr/bin/env python3
"""Controlled PPO/SAC/TD3 comparison in the 30D Stage 2 MentorPi environment.

Defaults: from-scratch training on randomized one-obstacle scenes (task=blocked),
30,720 Gazebo transitions initially per algorithm with training seed 42,
checkpoints every 5,120 transitions, and extension to 61,440 if the usability
gate is missed. Terminal assistance is disabled
for both training and evaluation so all outcomes come from the learned policy.
All study outputs are written below my_work/new_work/algorithm_ablation/runs.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import threading

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
RUNS = HERE / "runs"


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--algorithms", default="PPO,SAC,TD3", help="Comma-separated subset of PPO,SAC,TD3")
    p.add_argument("--seeds", default="42", help="Matched training seed(s); start with one seed to limit Gazebo time")
    p.add_argument("--timesteps", type=int, default=30720, help="Initial transitions per algorithm/seed")
    p.add_argument("--max-total-timesteps", type=int, default=61440, help="Extend policies that miss the usability gate")
    p.add_argument("--checkpoint-every", type=int, default=5120, help="Save a recoverable model checkpoint every N transitions")
    p.add_argument("--eval-every", type=int, default=10240, help="Validation interval in transitions")
    p.add_argument("--eval-episodes", type=int, default=5, help="Episodes for intermediate validation checks")
    p.add_argument("--final-eval-episodes", type=int, default=10, help="Episodes for usability and held-out evaluation")
    p.add_argument("--max-steps", type=int, default=500)
    p.add_argument("--task", choices=("blocked", "double"), default="blocked",
                   help="blocked is the one-obstacle comparison; double is an optional follow-up")
    p.add_argument("--output-dir", type=Path, help="New output directory, under this study folder only")
    p.add_argument("--domain", type=int, default=93)
    p.add_argument("--port", type=int, default=11393)
    p.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--_sim-worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--_ros-overlay", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--_run-dir", type=Path, help=argparse.SUPPRESS)
    return p


def parse_args(argv=None):
    p = parser()
    a = p.parse_args(argv)
    a.algorithms = [x.strip().upper() for x in a.algorithms.split(",") if x.strip()]
    a.seeds = [int(x.strip()) for x in a.seeds.split(",") if x.strip()]
    if not a.algorithms or len(set(a.algorithms)) != len(a.algorithms) or set(a.algorithms) - {"PPO", "SAC", "TD3"}:
        p.error("--algorithms must be a unique subset of PPO,SAC,TD3")
    if not a.seeds or len(set(a.seeds)) != len(a.seeds):
        p.error("--seeds must contain unique integer seeds")
    for name in ("timesteps", "max_total_timesteps", "checkpoint_every", "eval_every",
                 "eval_episodes", "final_eval_episodes", "max_steps"):
        if getattr(a, name) < 1:
            p.error(f"--{name.replace('_', '-')} must be positive")
    if a.max_total_timesteps < a.timesteps:
        p.error("--max-total-timesteps must be at least --timesteps")
    if a.timesteps % a.checkpoint_every or a.max_total_timesteps % a.checkpoint_every:
        p.error("initial and maximum budgets must be multiples of --checkpoint-every")
    if a.eval_every % a.checkpoint_every:
        p.error("--eval-every must be a multiple of --checkpoint-every")
    if a.task == "blocked" and a.max_steps < 10:
        p.error("--max-steps is too small for navigation")
    if a.output_dir:
        a.output_dir = a.output_dir.expanduser().resolve()
        if not a.output_dir.is_relative_to(HERE.resolve()):
            p.error(f"Outputs must stay inside {HERE}")
    return a


def unique_run_dir(requested=None):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    path = requested or (RUNS / f"{stamp}_ppo_sac_td3")
    path.mkdir(parents=True, exist_ok=False)
    return path


def source_ros_environment(overlay: Path | None = None):
    """Source this WSL's ROS overlay without relying on the stale old PC path."""
    candidates = [overlay] if overlay else [
        Path.home() / "mentorpi_rl_ws/install/setup.bash",
        Path.home() / "HiWonder_MentorPi/ros2_ws/install/setup.bash",
    ]
    overlay = next((Path(p).expanduser().resolve() for p in candidates if p and Path(p).is_file()), None)
    if overlay is None:
        raise FileNotFoundError("No ROS workspace setup found; pass --_ros-overlay to select one")
    script = """set -e
source /opt/ros/humble/setup.bash
source "$1"
exec /usr/bin/python3 -c 'import json, os; print(json.dumps(dict(os.environ)))'
"""
    result = subprocess.run(["bash", "--noprofile", "--norc", "-c", script,
                             "algorithm-ablation-ros-env", str(overlay)],
                            check=True, capture_output=True, text=True)
    env = json.loads(result.stdout.splitlines()[-1])
    env["MACHINE_TYPE"] = "MentorPi_Mecanum"
    return env, overlay


def terminate_owned(process, timeout=15):
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)


def local_robot_urdf(batch: Path):
    """Relink the checked-in robot URDF to this WSL's meshes in the study directory."""
    source = ROOT / "artifacts/stage1_robot/mentorpi.urdf"
    text = source.read_text()
    old = "/home/smartcam/HiWonder_MentorPi/ros2_ws/src/simulations/mentorpi_description/meshes/mecanum/"
    mesh_dirs = [Path.home() / "mentorpi_official/simulations/mentorpi_description/meshes/mecanum",
                 Path.home() / "HiWonder_MentorPi/ros2_ws/src/simulations/mentorpi_description/meshes/mecanum"]
    mesh_dir = next((x.resolve() for x in mesh_dirs if (x / "base_link.STL").is_file()), None)
    if mesh_dir is None:
        raise FileNotFoundError("MentorPi mesh directory not found in this WSL")
    if old in text:
        text = text.replace(old, str(mesh_dir) + "/")
    if old in text or "/home/smartcam/" in text:
        raise ValueError("Robot URDF still contains a mesh path from the source PC")
    import re
    paths = re.findall(r'<mesh filename="([^"]+)"', text)
    if not paths or any(not Path(x).is_file() for x in paths):
        missing = [x for x in paths if not Path(x).is_file()]
        raise FileNotFoundError(f"Robot meshes are unavailable: {missing[:3]}")
    target = batch / "robot/mentorpi.urdf"
    target.parent.mkdir(parents=True, exist_ok=False)
    target.write_text(text)
    return target


def local_stage2_world(batch: Path):
    """Copy Stage 2 world and replace the source-PC absolute step-plugin path."""
    source = ROOT / "worlds/stage2_static_world.world"
    text = source.read_text()
    stale = "/home/smartcam/rl/artifacts/gazebo_step_plugin/libstage1_step_world.so"
    local = ROOT / "artifacts/gazebo_step_plugin/libstage1_step_world.so"
    if not local.is_file():
        raise FileNotFoundError(f"Gazebo step plugin is missing: {local}")
    if stale not in text:
        raise ValueError("Stage 2 world no longer has the expected source-PC plugin path")
    text = text.replace(stale, str(local))
    target = batch / "worlds/stage2_static_world.world"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    return target


def simulator_worker(args):
    """Run the repository's validated simulator launcher with local ROS/mesh paths."""
    ros_env, _ = source_ros_environment(args._ros_overlay)
    sys.path.insert(0, str(ROOT / "tools"))
    import prepare_stage1_robot as prepare_module
    import run_stage1_sim as sim_module
    prepare_module.ros_environment = lambda: ros_env
    sim_module.ros_environment = lambda: ros_env
    batch = args._run_dir.resolve()
    urdf = batch / "robot/mentorpi.urdf"
    if not urdf.is_file():
        urdf = local_robot_urdf(batch)
    world = batch / "worlds/stage2_static_world.world"
    if not world.is_file():
        world = local_stage2_world(batch)
    sys.argv = [str(ROOT / "tools/run_stage1_sim.py"),
                "--domain", str(args.domain), "--port", str(args.port),
                "--world", str(world),
                "--urdf", str(urdf), "--log-dir", str(batch / "simulator")]
    sim_module.main()
    return 0


def start_sim_and_worker(args):
    """Start isolated classic Gazebo, then run the matched algorithm trials."""
    batch = unique_run_dir(args.output_dir)
    urdf = local_robot_urdf(batch)
    world = local_stage2_world(batch)
    try:
        ros_env, overlay = source_ros_environment(args._ros_overlay)
        cache_dirs = {
            "TMPDIR": batch / "tmp", "TEMP": batch / "tmp",
            "XDG_CACHE_HOME": batch / "cache/xdg",
            "TORCH_HOME": batch / "cache/torch",
            "TORCHINDUCTOR_CACHE_DIR": batch / "cache/torch_inductor",
            "MPLCONFIGDIR": batch / "cache/matplotlib",
        }
        for directory in cache_dirs.values():
            directory.mkdir(parents=True, exist_ok=True)
        ros_env.update({key: str(value) for key, value in cache_dirs.items()})
        config = {"algorithms": args.algorithms, "seeds": args.seeds, "task": args.task,
                  "timesteps": args.timesteps, "max_total_timesteps": args.max_total_timesteps,
                  "checkpoint_every": args.checkpoint_every, "eval_every": args.eval_every,
                  "evaluation_episodes": args.eval_episodes,
                  "final_eval_episodes": args.final_eval_episodes,
                  "max_episode_steps": args.max_steps, "domain": args.domain, "port": args.port,
                  "ros_overlay": str(overlay), "robot_urdf": str(urdf), "world": str(world),
                  "study_dir": str(batch), "terminal_assistance": False,
                  "local_urdf_sha256": sha256(urdf), "local_world_sha256": sha256(world)}
        write_json(batch / "launcher_config.json", config)
        sim_cmd = [sys.executable, str(Path(__file__).resolve()), "--_sim-worker",
                   "--_run-dir", str(batch), "--domain", str(args.domain),
                   "--port", str(args.port), "--_ros-overlay", str(overlay)]
        sim = worker = None
        log_thread = None
        try:
            sim = subprocess.Popen(sim_cmd, cwd=ROOT, env=ros_env, start_new_session=True)
            manifest = batch / "simulator/runtime.json"
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                if sim.poll() is not None:
                    raise RuntimeError(f"Gazebo launcher exited ({sim.returncode}); inspect {batch / 'simulator'}")
                try:
                    if json.loads(manifest.read_text()).get("ready"):
                        break
                except (FileNotFoundError, json.JSONDecodeError):
                    pass
                time.sleep(.25)
            else:
                raise TimeoutError(f"Gazebo did not become ready; inspect {batch / 'simulator'}")

            ros_env.update(ROS_DOMAIN_ID=str(args.domain), ROS_LOCALHOST_ONLY="1",
                           GAZEBO_MASTER_URI=f"http://127.0.0.1:{args.port}",
                           ROS_LOG_DIR=str(batch / "ros"),
                           STAGE0_SIM_MANIFEST=str(manifest))
            plugin = str(ROOT / "artifacts/gazebo_step_plugin")
            ros_env["GAZEBO_PLUGIN_PATH"] = os.pathsep.join(
                x for x in (plugin, ros_env.get("GAZEBO_PLUGIN_PATH", "")) if x)
            command = [sys.executable, str(Path(__file__).resolve()), "--_worker",
                       "--_run-dir", str(batch), "--algorithms", ",".join(args.algorithms),
                       "--seeds", ",".join(map(str, args.seeds)), "--timesteps", str(args.timesteps),
                       "--max-total-timesteps", str(args.max_total_timesteps),
                       "--checkpoint-every", str(args.checkpoint_every), "--eval-every", str(args.eval_every),
                       "--eval-episodes", str(args.eval_episodes),
                       "--final-eval-episodes", str(args.final_eval_episodes),
                       "--max-steps", str(args.max_steps), "--task", args.task]
            worker = subprocess.Popen(command, cwd=ROOT, env=ros_env, start_new_session=True,
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, bufsize=1)
            def relay_training_log():
                with (batch / "training.log").open("w", buffering=1) as log:
                    for line in worker.stdout:
                        log.write(line)
                        try:
                            sys.stdout.write(line); sys.stdout.flush()
                        except (BrokenPipeError, OSError):
                            pass
            log_thread = threading.Thread(target=relay_training_log, daemon=True)
            log_thread.start()
            while worker.poll() is None:
                if sim.poll() is not None:
                    raise RuntimeError("Gazebo exited during the comparison")
                time.sleep(.5)
            return worker.returncode
        except KeyboardInterrupt:
            if worker is not None and worker.poll() is None:
                os.killpg(worker.pid, signal.SIGINT)
                try:
                    worker.wait(timeout=40)
                except subprocess.TimeoutExpired:
                    pass
            return 130
        finally:
            terminate_owned(worker, timeout=40)
            if log_thread is not None:
                log_thread.join(timeout=5)
            terminate_owned(sim, timeout=40)
    except BaseException as exc:
        write_json(batch / "launcher_failure.json", {"error": f"{type(exc).__name__}: {exc}"})
        raise

def env_factory(task, max_steps):
    from car_env_stage2 import make_env
    return make_env(task=task, max_episode_steps=max_steps, terminal_assistance=False,
                    path_cost_per_meter=.5)


def make_model(name, env, seed):
    from stable_baselines3 import PPO, SAC, TD3
    from stable_baselines3.common.noise import NormalActionNoise
    common = dict(policy="MlpPolicy", env=env, seed=seed, device="cpu", verbose=0,
                  policy_kwargs={"net_arch": [64, 64]}, gamma=.99, learning_rate=3e-4)
    if name == "PPO":
        return PPO(**common, n_steps=512, batch_size=64, n_epochs=10,
                   gae_lambda=.95, ent_coef=.005, clip_range=.2)
    if name == "SAC":
        return SAC(**common, buffer_size=100_000, learning_starts=1_000,
                   batch_size=64, tau=.005, train_freq=1, gradient_steps=1,
                   ent_coef="auto")
    if name == "TD3":
        noise = NormalActionNoise(mean=[0., 0.], sigma=[.1, .1])
        return TD3(**common, buffer_size=100_000, learning_starts=1_000,
                   batch_size=64, tau=.005, train_freq=1, gradient_steps=1,
                   action_noise=noise, policy_delay=2, target_policy_noise=.2, target_noise_clip=.5)
    raise ValueError(name)


def evaluate(model, *, task, max_steps, episodes, base_seed, out_dir):
    from stable_baselines3.common.monitor import Monitor
    out_dir.mkdir(parents=True, exist_ok=False)
    env = Monitor(env_factory(task, max_steps))
    rows = []
    try:
        for i in range(episodes):
            seed = base_seed + i
            obs, initial = env.reset(seed=seed)
            total_reward = 0.
            with (out_dir / f"episode_{i+1:03d}.jsonl").open("w") as trace:
                trace.write(json.dumps({"step": 0, "info": initial}, allow_nan=False) + "\n")
                for step in range(max_steps):
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, info = env.step(action)
                    total_reward += float(reward)
                    trace.write(json.dumps({"step": step+1, "action": action.tolist(),
                        "reward": float(reward), "terminated": bool(terminated),
                        "truncated": bool(truncated), "info": info}, allow_nan=False) + "\n")
                    if terminated or truncated:
                        break
                else:
                    raise RuntimeError("Environment exceeded max episode steps without ending")
            row = {"seed": seed, "reward": total_reward,
                   "success": bool(info.get("is_success", info.get("reset_reason") == "GOAL")),
                   "reset_reason": info.get("reset_reason"),
                   "episode_steps": info.get("episode_steps", step + 1),
                   "final_distance": info.get("distance_to_goal"),
                   "path_length": info.get("path_length"),
                   "min_clearance": info.get("episode_min_body_clearance", info.get("min_body_clearance")),
                   "assisted_steps": info.get("assisted_steps", 0)}
            rows.append(row)
            print(f"EVAL {out_dir.name} episode {i+1}/{episodes}: {row['reset_reason']} "
                  f"success={row['success']} steps={row['episode_steps']}", flush=True)
    finally:
        env.close()
    n = len(rows)
    summary = {"episodes": rows, "success_rate": sum(r["success"] for r in rows)/n,
               "collision_rate": sum(r["reset_reason"] == "COLLISION" for r in rows)/n,
               "timeout_rate": sum(r["reset_reason"] in ("TIME LIMIT", "STUCK") for r in rows)/n,
               "mean_reward": sum(r["reward"] for r in rows)/n,
               "mean_steps": sum(r["episode_steps"] for r in rows)/n,
               "mean_final_distance": sum(float(r["final_distance"] or 0) for r in rows)/n,
               "mean_success_path": _mean([r["path_length"] for r in rows if r["success"]]),
               "mean_min_clearance": _mean([r["min_clearance"] for r in rows if r["min_clearance"] is not None]),
               "terminal_assistance_steps": sum(r["assisted_steps"] for r in rows),
               "deterministic": True, "evaluation_seed_start": base_seed}
    write_json(out_dir / "summary.json", summary)
    return summary


def _mean(values):
    values = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    return sum(values)/len(values) if values else None


def train_worker(args):
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor

    batch = args._run_dir.resolve()
    (batch / "models").mkdir(exist_ok=True)
    (batch / "evaluations").mkdir(exist_ok=True)
    usability_gate = {"minimum_success_rate": .8, "maximum_collision_rate": .1,
                      "evaluation_episodes": args.final_eval_episodes,
                      "terminal_assistance": False}
    config = {"algorithms": args.algorithms, "seeds": args.seeds, "task": args.task,
              "observation_contract": "Stage2 DirectionObservation 30D: 24 LiDAR, relative goal x/y, measured velocity, goal direction",
              "action_contract": "continuous Box(2,), normalized forward and angular velocity commands",
              "terminal_assistance": False, "path_cost_per_meter": .5,
              "initial_timesteps_per_run": args.timesteps,
              "maximum_timesteps_per_run": args.max_total_timesteps,
              "checkpoint_every": args.checkpoint_every, "validation_every": args.eval_every,
              "validation_episodes": args.eval_episodes,
              "usability_gate": usability_gate,
              "max_episode_steps": args.max_steps, "training_device": "CPU",
              "hyperparameters": {"mlp": [64, 64], "gamma": .99, "learning_rate": 3e-4,
                "SAC/TD3": {"buffer_size": 100000, "learning_starts": 1000, "batch_size": 64,
                            "tau": .005, "train_freq": 1, "gradient_steps": 1},
                "PPO": {"n_steps": 512, "batch_size": 64, "n_epochs": 10,
                        "gae_lambda": .95, "ent_coef": .005, "clip_range": .2}},
              "python": sys.version, "command": sys.argv,
              "package_versions": {name: importlib.metadata.version(name) for name in
                                   ("stable-baselines3", "gymnasium", "numpy", "torch")},
              "started_at_utc": datetime.now(timezone.utc).isoformat()}
    write_json(batch / "protocol.json", config)
    sources = ["car_env_stage0_front.py", "car_env_stage1_28.py", "car_env_stage2.py",
               "stage1_navigation.py", "stage1_28_tasks.py", "goal_direction.py",
               "stage2_tasks.py", "terminal_controller.py", "stage0_front_training.py",
               "stage2_training.py", "tools/gazebo_step_plugin/rl_step_world.cpp",
               "artifacts/gazebo_step_plugin/build_manifest.json",
               "worlds/stage2_static_world.world",
               "my_work/new_work/algorithm_ablation/compare_algorithms.py"]
    write_json(batch / "source_sha256.json", {f: sha256(ROOT/f) for f in sources if (ROOT/f).is_file()})
    all_rows = []

    class EpisodeLog(BaseCallback):
        def _on_step(self):
            for done, info in zip(self.locals.get("dones", []), self.locals.get("infos", [])):
                if done and self.num_timesteps % 1000 < 2:
                    print(f"TRAIN {self.num_timesteps}: {info.get('reset_reason')} "
                          f"d={info.get('distance_to_goal', float('nan')):.3f}", flush=True)
            return True

    for algorithm in args.algorithms:
        for seed in args.seeds:
            name = f"{algorithm.lower()}_seed{seed}"
            out = batch / "models" / name
            out.mkdir()
            checkpoint_dir = out / "checkpoints"
            checkpoint_dir.mkdir()
            model = None
            training_wall_seconds = 0.0
            evaluation_wall_seconds = 0.0
            validation_rows = []
            usable = False
            next_target = args.timesteps
            while True:
                chunk = min(args.checkpoint_every, next_target - (int(model.num_timesteps) if model else 0))
                if chunk <= 0:
                    raise RuntimeError("Invalid training chunk boundary")
                chunk_start = int(model.num_timesteps) if model else 0
                chunk_end = chunk_start + chunk
                env = Monitor(env_factory(args.task, args.max_steps),
                              filename=str(out / f"monitor_{chunk_start:06d}_{chunk_end:06d}.monitor.csv"))
                chunk_started = time.monotonic()
                try:
                    if model is None:
                        model = make_model(algorithm, env, seed)
                    else:
                        model.set_env(env, force_reset=True)
                    print(f"TRAIN {name}: transitions {chunk_start} -> {chunk_end}", flush=True)
                    model.learn(total_timesteps=chunk, reset_num_timesteps=False,
                                callback=EpisodeLog(), progress_bar=False)
                except KeyboardInterrupt:
                    if model is not None:
                        model.save(str(out / f"interrupted_{int(model.num_timesteps):06d}"))
                    raise
                finally:
                    env.close()
                    training_wall_seconds += time.monotonic() - chunk_started

                trained = int(model.num_timesteps)
                if trained % args.checkpoint_every == 0:
                    checkpoint = checkpoint_dir / f"step_{trained:06d}"
                    model.save(str(checkpoint))
                    write_json(checkpoint_dir / f"step_{trained:06d}.json", {
                        "algorithm": algorithm, "seed": seed, "timesteps": trained,
                        "model_file": checkpoint.with_suffix(".zip").name,
                        "created_at_utc": datetime.now(timezone.utc).isoformat(),
                    })
                    print(f"CHECKPOINT {name}: {checkpoint}.zip", flush=True)

                should_validate = trained % args.eval_every == 0 or trained == next_target
                if should_validate:
                    is_gate = trained >= args.timesteps and (trained == args.timesteps or trained >= args.max_total_timesteps)
                    episodes = args.final_eval_episodes if is_gate else args.eval_episodes
                    val_seed = 2_000_000 + seed * 10_000
                    eval_started = time.monotonic()
                    summary = evaluate(model, task=args.task, max_steps=args.max_steps,
                                       episodes=episodes, base_seed=val_seed,
                                       out_dir=batch / "evaluations" / name / f"validation_{trained:06d}")
                    evaluation_wall_seconds += time.monotonic() - eval_started
                    validation_row = {"algorithm": algorithm, "seed": seed,
                                      "timesteps": trained, "episodes": episodes,
                                      **{k:v for k,v in summary.items() if k != "episodes"}}
                    validation_rows.append(validation_row)
                    write_json(out / "validation_progress.json", validation_rows)
                    print(f"VALIDATION {name} @ {trained}: success={summary['success_rate']:.2f}, "
                          f"collision={summary['collision_rate']:.2f}, timeout={summary['timeout_rate']:.2f}", flush=True)
                    if trained >= args.timesteps:
                        usable = (summary["success_rate"] >= usability_gate["minimum_success_rate"] and
                                  summary["collision_rate"] <= usability_gate["maximum_collision_rate"])
                        if usable:
                            print(f"USABILITY GATE PASSED: {name} at {trained} transitions", flush=True)
                            break
                        if trained >= args.max_total_timesteps:
                            print(f"USABILITY GATE NOT MET: {name} at {trained} transitions", flush=True)
                            break
                        next_target = args.max_total_timesteps
                        print(f"Extending {name} to {next_target} transitions", flush=True)

            final_steps = int(model.num_timesteps)
            final_checkpoint = out / "final"
            model.save(str(final_checkpoint))
            test_seed = 4_000_000 + seed * 10_000
            test_started = time.monotonic()
            test_summary = evaluate(model, task=args.task, max_steps=args.max_steps,
                                    episodes=args.final_eval_episodes, base_seed=test_seed,
                                    out_dir=batch / "evaluations" / name / "held_out_test")
            evaluation_wall_seconds += time.monotonic() - test_started
            row = {"algorithm": algorithm, "seed": seed, "train_timesteps": final_steps,
                   "training_wall_seconds": training_wall_seconds,
                   "evaluation_wall_seconds": evaluation_wall_seconds,
                   "usability_gate_passed_on_validation": usable,
                   "validation_history": validation_rows,
                   "held_out_test": {k:v for k,v in test_summary.items() if k != "episodes"}}
            write_json(out / "run_summary.json", row)
            all_rows.append(row)
            print(f"RUN COMPLETE {name}: steps={final_steps}, validation_gate={usable}, "
                  f"held-out success={test_summary['success_rate']:.2f}, "
                  f"collision={test_summary['collision_rate']:.2f}", flush=True)
            del model
            write_json(batch / "all_results.json", all_rows)

    flat_rows = []
    for row in all_rows:
        flat_rows.append({"algorithm": row["algorithm"], "seed": row["seed"],
                          "train_timesteps": row["train_timesteps"],
                          "training_wall_seconds": row["training_wall_seconds"],
                          "evaluation_wall_seconds": row["evaluation_wall_seconds"],
                          "usability_gate_passed_on_validation": row["usability_gate_passed_on_validation"],
                          **row["held_out_test"]})
    columns = ["algorithm", "seed", "train_timesteps", "training_wall_seconds", "evaluation_wall_seconds",
               "usability_gate_passed_on_validation", "success_rate", "collision_rate", "timeout_rate",
               "mean_reward", "mean_steps", "mean_final_distance", "mean_success_path",
               "mean_min_clearance", "terminal_assistance_steps", "deterministic", "evaluation_seed_start"]
    with (batch / "all_results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns); w.writeheader()
        for row in flat_rows: w.writerow({k: row.get(k) for k in columns})
    grouped = {}
    for alg in args.algorithms:
        rows = [r for r in flat_rows if r["algorithm"] == alg]
        grouped[alg] = {metric: {"mean": _mean([r.get(metric) for r in rows]),
                                  "per_seed": [r.get(metric) for r in rows]}
                        for metric in ("train_timesteps", "training_wall_seconds", "evaluation_wall_seconds", "success_rate",
                                       "collision_rate", "timeout_rate", "mean_reward", "mean_steps",
                                       "mean_final_distance", "mean_success_path", "mean_min_clearance")}
    write_json(batch / "aggregate.json", grouped)
    print(f"RESULTS: {batch}", flush=True)
    return 0

def main(argv=None):
    args = parse_args(argv)
    if args._sim_worker:
        return simulator_worker(args)
    if args._worker:
        return train_worker(args)
    return start_sim_and_worker(args)


if __name__ == "__main__":
    raise SystemExit(main())
