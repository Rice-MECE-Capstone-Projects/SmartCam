"""Export a measured one-checkpoint language-switching validation suite."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import INDOOR_RESULTS, ROOT, atomic_json, digest
from indoor_report import combine
from indoor_video import encode


def main():
    out = INDOOR_RESULTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("paired", "braking", "development", "horizon"), default="paired")
    args = parser.parse_args()
    suite_name, method, description = {
        "paired": ("shared_layout_validation", "Paired-language SmolVLA validation", "配对语言"),
        "braking": ("shared_layout_braking", "Brake-focused SmolVLA validation", "针对制动的"),
        "development": ("shared_layout_development", "Recovery-snapshot SmolVLA validation", "恢复快照"),
        "horizon": ("shared_layout_horizon", "Horizon-paired SmolVLA validation", "动作序列配对"),
    }[args.variant]
    suite = out / suite_name
    record = json.loads((suite / "shared_layout_results.json").read_text())
    frozen, trials = record["frozen"], record["results"]
    if [row["task"] for row in trials] != frozen["commands"]:
        raise RuntimeError("All four frozen instructions must be measured before rendering")
    if digest(Path(frozen["checkpoint"]) / "model.safetensors") != frozen["weights_sha256"]:
        raise RuntimeError("Validation checkpoint changed")
    delivery = out / "10_final_report" / "round2" / suite_name
    delivery.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    clips, path_rows = [], []
    for number, trial in enumerate(trials, 1):
        source = suite / "paired_000100_shared" / trial["scene"]
        episode = json.loads((source / "episode.json").read_text())
        if digest(Path(episode["world"])) != frozen["world_sha256"]:
            raise RuntimeError(f"Different world for {trial['task']}")
        manifest = source / "video_preflight.json"
        if not json.loads(manifest.read_text())["passed"]:
            raise RuntimeError(f"No continuous preflight for {trial['task']}")
        filename = f"{number:02d}_{trial['target_category'].replace(' ', '_')}.mp4"
        metadata = delivery / Path(filename).with_suffix(".json")
        item = (json.loads(metadata.read_text()) if metadata.is_file()
                else encode(source, filename, method, delivery))
        if item["left_panel"] != "live Gazebo recording":
            raise RuntimeError(f"Missing live third-person recording for {trial['task']}")
        clips.append(item)
        points = [json.loads(line) for line in (source / "trajectory.jsonl").read_text().splitlines()]
        ax.plot([p["x"] for p in points], [p["y"] for p in points], label=f"{trial['task']} / {trial['outcome']}")
        ax.scatter(points[-1]["x"], points[-1]["y"], s=18)
        path_rows.extend(dict(task=trial["task"], outcome=trial["outcome"], time_s=p["elapsed_sim_s"],
                              x_m=p["x"], y_m=p["y"], yaw_rad=p["yaw"]) for p in points)
    ax.scatter(*frozen["spawn"][:2], marker="x", s=44, color="black", label="Common spawn")
    ax.set(xlabel="World x (m)", ylabel="World y (m)", title="Same Gazebo layout & checkpoint, four instructions")
    ax.set_aspect("equal")
    ax.legend(fontsize=8)
    for extension in ("png", "pdf"):
        fig.savefig(delivery / f"instruction_paths.{extension}", bbox_inches="tight", dpi=200)
    with (delivery / "instruction_paths.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(path_rows[0]))
        writer.writeheader()
        writer.writerows(path_rows)
    title = f"{suite_name}.mp4"
    combined = combine(title, clips, directory=delivery)
    if combined is None:
        combined = json.loads((delivery / Path(title).with_suffix(".json")).read_text())
    atomic_json(delivery / "VIDEO_MANIFEST.json", {**record, "videos": clips, "combined": combined})
    successful = [r["target_category"] for r in trials if r["outcome"] == "success"]
    summary = f"- 单一{description} checkpoint 的同 world、同起点、四指令验证：{len(successful)}/4 成功"
    if successful:
        summary += f"（{'、'.join(successful)}）"
    path = (delivery / "VIDEO_MANIFEST.json").relative_to(INDOOR_RESULTS)
    line = f"{summary}。正式测试集仍独立。见 [录像与验证]({path})。\n"
    with (INDOOR_RESULTS / "PROJECT_MEMORY.md").open("a") as stream:
        stream.write(line)
    with (out / "TASK_STATUS.md").open("a") as stream:
        stream.write("\n" + summary + "。验证组与正式测试分开记录。\n")


if __name__ == "__main__":
    main()
