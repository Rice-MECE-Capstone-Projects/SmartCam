#!/usr/bin/env python3
"""Model gate followed by a fixed-seed LiDAR pooling sensitivity study."""
import csv
import json
import math
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
BASE = Path(__file__).resolve().parent
OUT = BASE / "runs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
OUT.mkdir(parents=True, exist_ok=False)
MODEL_CANDIDATES = [
    ("stage2_static", ROOT / "runs/20261002T011638_519121Z_stage2_static_train/best.zip"),
    ("stage3_mixed_20261003", ROOT / "runs/20261003T001228_795496Z_stage3_mixed_train/best_candidate.zip"),
    ("stage3_mixed_20261004", ROOT / "runs/20261004T033030_755046Z_stage3_mixed_train/best_candidate.zip"),
    ("stage4_scatter_20261017", ROOT / "runs/20261017T022334_784227Z_stage4_scatter_train/best_candidate.zip"),
]
WORLD = ROOT / "my_work/runs/classic_portability_check/stage2_local.world"
URDF = ROOT / "my_work/runs/classic_portability_check/mentorpi_local.urdf"
PARAMS = ROOT / "my_work/runs/classic_portability_check/gazebo_params.yaml"
SEEDS = [4200001, 4200002, 4200003, 4200004, 4200005]
COUNTS = [24, 12, 8, 6, 4]
MAX_STEPS = 120
PROCS = []

class SectorPooling(gym.ObservationWrapper):
    """Min-pool adjacent scan bins, then repeat to retain 30D checkpoint input."""
    def __init__(self, env, sectors):
        super().__init__(env)
        if sectors not in COUNTS:
            raise ValueError(f"unsupported LiDAR sector count: {sectors}")
        self.sectors = sectors

    def observation(self, observation):
        values = np.asarray(observation, dtype=np.float32).copy()
        group = 24 // self.sectors
        pooled = values[:24].reshape(self.sectors, group).min(axis=1)
        values[:24] = np.repeat(pooled, group)
        return values

def start(name, args):
    log = (OUT / f"{name}.log").open("w")
    proc = subprocess.Popen(args, cwd=ROOT, env=os.environ.copy(), stdout=log,
                            stderr=subprocess.STDOUT, start_new_session=True)
    PROCS.append((proc, log))
    return proc

def append_result(result):
    p = OUT / "results.json"
    items = json.loads(p.read_text()) if p.exists() else []
    items.append(result)
    p.write_text(json.dumps(items, indent=2))

def run_episode(model, model_name, sectors, seed):
    from car_env_stage2 import make_env
    env = SectorPooling(make_env(task="double", max_episode_steps=MAX_STEPS,
                                 terminal_assistance=False, path_cost_per_meter=.5), sectors)
    trace = OUT / f"{model_name}_lidar{sectors}_seed{seed}.jsonl"
    try:
        obs, reset_info = env.reset(seed=seed)
        result = {"model": model_name, "lidar_sectors": sectors, "seed": seed,
                  "initial_goal_distance_m": reset_info.get("goal_distance_initial"),
                  "terminal_assistance": False, "steps": 0, "success": False,
                  "collision": False, "reset_reason": None, "path_length_m": None,
                  "final_goal_distance_m": None, "min_clearance_m": None,
                  "total_reward": 0.0, "wall_seconds": 0.0, "trace": trace.name}
        started = time.monotonic()
        with trace.open("w") as f:
            for step in range(1, MAX_STEPS + 1):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                result["total_reward"] += float(reward)
                record = {"step": step, "action": np.asarray(action).tolist(),
                          "reward": float(reward), "terminated": bool(terminated),
                          "truncated": bool(truncated), "x": info.get("x"),
                          "y": info.get("y"), "yaw": info.get("yaw"),
                          "distance_to_goal": info.get("distance_to_goal"),
                          "reset_reason": info.get("reset_reason"),
                          "is_success": info.get("is_success"),
                          "min_body_clearance": info.get("min_body_clearance")}
                f.write(json.dumps(record) + "\n")
                if step % 30 == 0:
                    print(f"{model_name} lidar={sectors} seed={seed} step={step} "
                          f"distance={info.get('distance_to_goal', float('nan')):.3f}m", flush=True)
                if terminated or truncated:
                    break
        result.update({"steps": step, "success": bool(info.get("is_success", False)),
                       "collision": info.get("reset_reason") == "COLLISION",
                       "reset_reason": info.get("reset_reason"),
                       "path_length_m": info.get("path_length"),
                       "final_goal_distance_m": info.get("distance_to_goal"),
                       "min_clearance_m": info.get("episode_min_body_clearance"),
                       "wall_seconds": time.monotonic() - started})
        return result
    finally:
        env.close()

def save_tables(results, chosen):
    with (OUT / "all_trials.csv").open("w", newline="") as f:
        fields = ["model", "lidar_sectors", "seed", "success", "collision", "reset_reason",
                  "steps", "initial_goal_distance_m", "final_goal_distance_m", "path_length_m",
                  "min_clearance_m", "total_reward", "wall_seconds", "terminal_assistance", "trace"]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(results)
    groups = {}
    for r in results:
        if r["model"] != chosen:
            continue
        groups.setdefault(r["lidar_sectors"], []).append(r)
    lines = ["# LiDAR ablation study: two-obstacle environment", "",
             f"Selected checkpoint family: `{chosen}`.",
             f"Fixed seeds: {', '.join(map(str, SEEDS))}. Episode cap: {MAX_STEPS} steps.",
             "Terminal assistance: off. Same 30D checkpoint input width at every setting; "
             "adjacent LiDAR ranges are min-pooled and repeated to fill the original 24 scan slots.",
             "Two static obstacles (`double` task); deterministic PPO actions; no retraining.", "",
             "| LiDAR sectors | Success | Collision | Mean steps | Mean path (m) | Mean final distance (m) | Mean clearance (m) | Mean reward |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for n in COUNTS:
        rows = groups.get(n, [])
        if not rows:
            continue
        avg = lambda k: sum(float(x[k] or 0) for x in rows) / len(rows)
        lines.append(f"| {n} | {sum(x['success'] for x in rows)}/{len(rows)} | "
                     f"{sum(x['collision'] for x in rows)}/{len(rows)} | {avg('steps'):.1f} | "
                     f"{avg('path_length_m'):.3f} | {avg('final_goal_distance_m'):.3f} | "
                     f"{avg('min_clearance_m'):.3f} | {avg('total_reward'):.1f} |")
    lines += ["", "## Model gate", "", "Each candidate was evaluated with 24 sectors on the same five seeds. "
              "The first candidate with 5/5 goals was selected. Only that checkpoint was used for the LiDAR comparison.", ""]
    for group in sorted({r['model'] for r in results}):
        rows = [r for r in results if r['model'] == group and r['lidar_sectors'] == 24]
        if rows:
            lines.append(f"- `{group}`: {sum(r['success'] for r in rows)}/{len(rows)} goals; "
                         f"collisions {sum(r['collision'] for r in rows)}.")
    lines += ["", "See `all_trials.csv`, `results.json`, and per-episode JSONL traces for individual outcomes.", ""]
    (OUT / "SUMMARY.md").write_text("\n".join(lines))

def main():
    for path in [WORLD, URDF, PARAMS, *(p for _, p in MODEL_CANDIDATES)]:
        if not path.exists():
            raise FileNotFoundError(path)
    protocol = {"task": "double", "seeds": SEEDS, "candidate_order": [n for n, _ in MODEL_CANDIDATES],
                "checkpoints": {n: str(p.relative_to(ROOT)) for n, p in MODEL_CANDIDATES},
                "gate": "first checkpoint to reach goal 5/5 on 24 sectors, assistance off",
                "lidar_counts": COUNTS, "episode_step_cap": MAX_STEPS,
                "terminal_assistance": False, "deterministic_policy": True, "training": "none",
                "pooling": "minimum over contiguous equal-width groups spanning 360 degrees; repeated to 24 scan inputs",
                "observation_width": 30, "simulator": "Gazebo Classic / ROS 2 Humble"}
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2))
    print(f"OUTPUT {OUT}", flush=True)
    print("Starting Gazebo Classic", flush=True)
    server = start("gzserver", ["gzserver", "--verbose", "-s", "libgazebo_ros_init.so",
        "-s", "libgazebo_ros_factory.so", str(WORLD), "--ros-args", "--params-file", str(PARAMS), "--"])
    time.sleep(4)
    if server.poll() is not None:
        raise RuntimeError("gzserver exited; inspect gzserver.log")
    spawn = start("spawn", ["/usr/bin/python3", "/opt/ros/humble/lib/gazebo_ros/spawn_entity.py",
        "-entity", "mentorpi", "-file", str(URDF), "-z", ".15", "-timeout", "90"])
    if spawn.wait(timeout=110) != 0:
        raise RuntimeError("robot spawn failed; inspect spawn.log")
    results = []
    chosen = None
    for model_name, model_path in MODEL_CANDIDATES:
        print(f"GATE START model={model_name}", flush=True)
        model = PPO.load(str(model_path), device="cpu")
        gate = []
        for seed in SEEDS:
            print(f"GATE EPISODE model={model_name} seed={seed}", flush=True)
            r = run_episode(model, model_name, 24, seed)
            gate.append(r); results.append(r); append_result(r)
            print("RESULT " + json.dumps(r), flush=True)
        rate = sum(r["success"] for r in gate)
        print(f"GATE RESULT model={model_name}: {rate}/5", flush=True)
        if rate == 5:
            chosen = model_name
            break
        del model
    if chosen is None:
        save_tables(results, "")
        (OUT / "STATUS.txt").write_text("No available 30D checkpoint passed the 24-sector 5/5 gate. "
            "No LiDAR-count ablation was run. Review SUMMARY.md and choose whether to train a new policy or revise the gate.\n")
        print("NO_MODEL_PASSED_5_OF_5", flush=True)
        return
    print(f"SELECTED model={chosen}; running remaining LiDAR counts", flush=True)
    model_path = next(path for name, path in MODEL_CANDIDATES if name == chosen)
    model = PPO.load(str(model_path), device="cpu")
    for sectors in (12, 8, 6, 4):
        for seed in SEEDS:
            print(f"ABLATION EPISODE lidar={sectors} seed={seed}", flush=True)
            r = run_episode(model, chosen, sectors, seed)
            results.append(r); append_result(r)
            print("RESULT " + json.dumps(r), flush=True)
    save_tables(results, chosen)
    (OUT / "STATUS.txt").write_text(f"Complete. Selected {chosen}; see SUMMARY.md.\n")
    print(f"COMPLETE {OUT}", flush=True)

if __name__ == "__main__":
    try:
        main()
    finally:
        for proc, log in reversed(PROCS):
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM); proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL); proc.wait()
            log.close()
