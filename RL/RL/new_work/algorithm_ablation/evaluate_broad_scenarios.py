#!/usr/bin/env python3
"""Matched broad-scenario evaluation of saved PPO, SAC, and TD3 policies."""
from __future__ import annotations
import argparse, json, os, signal, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from compare_algorithms import source_ros_environment, terminate_owned, write_json, sha256

RUNS = HERE / "runs"
MODELS = {
    "PPO": ROOT / "runs/20261004T033030_755046Z_stage3_mixed_train/final.zip",
    "SAC": RUNS / "sac_td3_priority_20261116/models/sac_seed42/final.zip",
    "TD3": RUNS / "sac_td3_priority_20261116/models/td3_seed42/final.zip",
}
TASKS = ("blocked", "double", "triple", "clear_path", "wide_gate", "staggered", "dynamic")


def local_world(run):
    text = (ROOT / "worlds/stage3_mixed_world.world").read_text()
    mapping = {
        "/home/smartcam/rl/artifacts/gazebo_step_plugin/libstage1_step_world.so":
            ROOT / "artifacts/gazebo_step_plugin/libstage1_step_world.so",
        "/home/smartcam/rl/artifacts/gazebo_motion_plugin/libstage3_motion_world.so":
            ROOT / "artifacts/gazebo_motion_plugin/libstage3_motion_world.so",
    }
    for old, new in mapping.items():
        if old not in text or not new.is_file():
            raise RuntimeError(f"Cannot resolve Stage 3 Gazebo plugin: {old} -> {new}")
        text = text.replace(old, str(new.resolve()))
    target = run / "worlds/stage3_mixed_world.world"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    return target


def simulator_worker(run, overlay, domain, port, sim_log_dir):
    from compare_algorithms import local_robot_urdf
    ros_env, _ = source_ros_environment(overlay)
    sys.path.insert(0, str(ROOT / "tools"))
    import prepare_stage1_robot as prep
    import run_stage1_sim as sim
    prep.ros_environment = lambda: ros_env
    sim.ros_environment = lambda: ros_env
    urdf = run / "robot/mentorpi.urdf"
    if not urdf.is_file():
        urdf = local_robot_urdf(run)
    world = local_world(run)
    sys.argv = [str(ROOT / "tools/run_stage1_sim.py"), "--domain", str(domain),
                "--port", str(port), "--world", str(world), "--urdf", str(urdf),
                "--log-dir", str(sim_log_dir)]
    sim.main()


def evaluate(run, overlay, episodes, base_seed, domain, port):
    ros_env, overlay = source_ros_environment(overlay)
    os.environ.update(ros_env)
    for entry in ros_env.get("PYTHONPATH", "").split(os.pathsep):
        if entry and entry not in sys.path:
            sys.path.insert(0, entry)
    from stable_baselines3 import PPO, SAC, TD3
    from stage3_tasks import EVAL_TASKS
    from stage3_training import evaluate_stage3
    from car_env_stage3 import make_env
    classes = {"PPO": PPO, "SAC": SAC, "TD3": TD3}
    models = {}
    for name, path in MODELS.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        sidecar = path.with_suffix(".json")
        metadata = json.loads(sidecar.read_text()) if sidecar.is_file() else {}
        if metadata.get("observation_dim", 30) != 30:
            raise ValueError(f"{name} does not use the 30D observation: {metadata}")
        model = classes[name].load(str(path), device="cpu")
        if model.observation_space.shape != (30,) or model.action_space.shape != (2,):
            raise ValueError(f"{name} has incompatible spaces: {model.observation_space}, {model.action_space}")
        models[name] = model
    cfg = {"models": {n: {"path": str(p), "sha256": sha256(p)} for n, p in MODELS.items()},
           "tasks": list(TASKS), "episodes_per_task": episodes, "base_seed": base_seed,
           "same_seed_set_for_all_algorithms": True, "max_steps": 500,
           "terminal_assistance": False, "deterministic": True,
           "observation_dim": 30, "action_dim": 2}
    write_json(run / "evaluation_config.json", cfg)

    ros_env, overlay = source_ros_environment(overlay)
    sim_log_dir = run / "simulator"
    index = 2
    while sim_log_dir.exists():
        sim_log_dir = run / f"simulator_{index:02d}"
        index += 1
    manifest = sim_log_dir / "runtime.json"
    sim_env = dict(ros_env, ROS_DOMAIN_ID=str(domain), ROS_LOCALHOST_ONLY="1",
                   GAZEBO_MASTER_URI=f"http://127.0.0.1:{port}",
                   ROS_LOG_DIR=str(sim_log_dir / "ros"), STAGE0_SIM_MANIFEST=str(manifest))
    plugin = str(ROOT / "artifacts/gazebo_step_plugin")
    sim_env["GAZEBO_PLUGIN_PATH"] = os.pathsep.join(
        x for x in (plugin, sim_env.get("GAZEBO_PLUGIN_PATH", "")) if x)
    sim = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--sim-worker",
                            "--run-dir", str(run), "--overlay", str(overlay),
                            "--domain", str(domain), "--port", str(port),
                            "--sim-log-dir", str(sim_log_dir)],
                           cwd=ROOT, env=sim_env, start_new_session=True)
    try:
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if sim.poll() is not None:
                raise RuntimeError(f"Gazebo launcher exited ({sim.returncode}); inspect {sim_log_dir}")
            try:
                if json.loads(manifest.read_text()).get("ready"):
                    break
            except (FileNotFoundError, json.JSONDecodeError):
                pass
            time.sleep(.25)
        else:
            raise TimeoutError(f"Gazebo did not become ready; inspect {run/'simulator'}")
        os.environ.update(sim_env)
        from stage3_tasks import EVAL_TASKS
        summaries = {}
        for name, model in models.items():
            per_task = {}
            result_dirs = {}
            for task in TASKS:
                seed = base_seed + EVAL_TASKS.index(task) * 10000
                out = run / "evaluations" / name.lower() / task
                candidates = [out] + [out.with_name(f"{task}_retry_{i:02d}") for i in range(1, 100)]
                saved_dir = next((candidate for candidate in candidates
                                  if (candidate / "summary.json").is_file()), None)
                if saved_dir is not None:
                    out = saved_dir
                elif out.exists():
                    out = next(candidate for candidate in candidates[1:] if not candidate.exists())
                saved_summary = out / "summary.json"
                if saved_summary.is_file():
                    summary = json.loads(saved_summary.read_text())
                    if len(summary.get("episodes", [])) != episodes or summary.get("terminal_assistance") is not False:
                        raise ValueError(f"Saved task result does not match this evaluation: {saved_summary}")
                else:
                    summary = evaluate_stage3(model, task=task, max_steps=500, episodes=episodes,
                                              seed=seed, directory=out, terminal_assistance=False)
                result_dirs[task] = out
                per_task[task] = {k: summary.get(k) for k in ("success_rate", "collision_rate", "mean_steps",
                    "mean_final_distance", "mean_success_path", "mean_min_clearance", "terminal_assistance")}
                print(f"RESULT {name} {task}: {summary['success_rate']:.0%} success, "
                      f"{summary['collision_rate']:.0%} collision ({episodes} episodes)", flush=True)
            episode_rows = [e for task in TASKS for e in json.loads(
                (result_dirs[task] / "summary.json").read_text())["episodes"]]
            n = len(episode_rows)
            total = {"episodes": n, "successes": sum(bool(e["is_success"]) for e in episode_rows),
                     "collisions": sum(e["reset_reason"] == "COLLISION" for e in episode_rows),
                     "timeouts": sum(e["reset_reason"] in ("TIME LIMIT", "STUCK") for e in episode_rows)}
            total["success_rate"] = total["successes"] / n
            total["collision_rate"] = total["collisions"] / n
            summaries[name] = {"per_task": per_task, "overall": total}
            write_json(run / "aggregate.json", summaries)
            del model
        write_json(run / "aggregate.json", summaries)
        print(f"RESULTS: {run}", flush=True)
    finally:
        terminate_owned(sim, timeout=40)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--seed", type=int, default=6200000)
    p.add_argument("--domain", type=int, default=92)
    p.add_argument("--port", type=int, default=11392)
    p.add_argument("--overlay", type=Path, default=Path.home()/"mentorpi_rl_ws/install/setup.bash")
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--sim-log-dir", type=Path)
    p.add_argument("--resume", action="store_true", help="Resume completed scenario tasks from an existing run directory")
    p.add_argument("--sim-worker", action="store_true")
    a = p.parse_args()
    if a.sim_worker:
        simulator_worker(a.run_dir.resolve(), a.overlay.resolve(), a.domain, a.port, a.sim_log_dir.resolve())
        return
    if a.episodes < 1:
        p.error("--episodes must be positive")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = (a.run_dir or RUNS / f"broad_scenarios_{stamp}").expanduser().resolve()
    if not run.is_relative_to(RUNS.resolve()):
        p.error(f"Output must stay below {RUNS}")
    if run.exists():
        if not a.resume:
            p.error(f"Run directory already exists; use --resume: {run}")
    else:
        run.mkdir(parents=True, exist_ok=False)
    evaluate(run, a.overlay.resolve(), a.episodes, a.seed, a.domain, a.port)

if __name__ == "__main__":
    main()
