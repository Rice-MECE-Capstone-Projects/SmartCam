#!/usr/bin/python3
"""Generate the capstone reports from local artifacts and actual exit records."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
from tempfile import NamedTemporaryFile
import time

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def json_lines(path):
    if not path.is_file():
        return []
    content = path.read_text()
    if content and not content.endswith("\n"):
        content = content[:content.rfind("\n") + 1]
    return [json.loads(line) for line in content.splitlines()]


def link(path, label=None):
    return f"[{label or path.name}]({path.relative_to(ROOT)})"


def write(name, contents):
    with NamedTemporaryFile("w", dir=ROOT, prefix=f".{name}.", delete=False) as stream:
        stream.write(contents.rstrip() + "\n")
    Path(stream.name).replace(ROOT / name)


def stage_status(run, host):
    status = {}
    for row in json_lines(run / "stages.jsonl"):
        status[row["stage"]] = row["status"]
    if host and host["returncode"] and status.get(host["last_stage"]) == "START":
        status[host["last_stage"]] = "FAIL_OR_BLOCKED"
    return status


def train_status(run, mode):
    folder = ROOT / "checkpoints" / run.name / mode
    steps = json_lines(folder / "optimizer_steps.jsonl")
    latest = steps[-1]["optimizer_steps"] if steps else 0
    finished = load(folder / "train_summary.json", {})
    available = sorted(path for path in folder.glob("[0-9]*")
                       if (path / "trainer.pt").is_file() and (path / "model/model.safetensors").is_file())
    return dict(step=latest, updates=len(steps), summary=finished,
                checkpoint=available[-1] if available else None)


def episode_files(runs):
    for run in runs:
        for path in sorted({*run.glob("*/*/episode.json"), *run.glob("failed_attempts/*/*/episode.json")}):
            if (path.parent / "reuse_provenance.json").exists():
                continue
            yield run, path, load(path)


def strict_student_success(path, report):
    if report.get("source") != "student":
        return "", ""
    if report.get("outcome") != "success":
        return False, report.get("outcome", "missing_outcome")
    if (report.get("collision") is not False or report.get("interventions") != 0
            or report.get("paused") is not True or report.get("stop_status") != "STOP_CONFIRMED"
            or report.get("goal_distance_m", float("inf")) > .30
            or report.get("goal_yaw_error_deg", float("inf")) > 20
            or report.get("stop_dwell_s", 0) < 2):
        return False, "success_evidence_incomplete"
    decisions = json_lines(path.parent / "decisions.jsonl")
    if not decisions or len(decisions) != report.get("frame_count"):
        return False, "decision_evidence_incomplete"
    for row in decisions:
        if row.get("action_source") != "student" or row.get("rejection") or row.get("raw_action") is None:
            return False, "student_action_or_rejection"
        if row["raw_action"] != row.get("applied_action"):
            return False, "supervisor_action_saturation"
    return True, ""


def results_csv(rows):
    columns = ["run", "episode", "source", "scene", "difficulty", "reachable", "outcome",
               "collision", "interventions", "goal_distance_m", "goal_yaw_error_deg", "stop_dwell_s",
               "sim_s", "wall_s", "rtf", "predictions", "stale_predictions", "paused",
               "stop_status", "intervention_reason", "error", "strict_student_success", "strict_rejection",
               "front_video", "third_person_video"]
    with NamedTemporaryFile("w", dir=ROOT, prefix=".EXPERIMENT_RESULTS.csv.", newline="", delete=False) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for run, path, report in rows:
            entry = dict(report, run=run.name, episode=str(path.parent.relative_to(run)))
            entry["strict_student_success"], entry["strict_rejection"] = strict_student_success(path, report)
            for column, filename in (("front_video", "front.mp4"), ("third_person_video", "gazebo_third_person.mp4")):
                p = path.parent / filename
                entry[column] = str(p.relative_to(ROOT)) if p.is_file() else ""
            writer.writerow(entry)
    Path(stream.name).replace(ROOT / "EXPERIMENT_RESULTS.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--reference", action="append", default=[])
    parser.add_argument("--wait-unit", help="Publish final reports after the named user service stops.")
    args = parser.parse_args()
    names = tuple(dict.fromkeys([args.run, *args.reference]))
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]+", name) for name in names):
        parser.error("invalid run ID")
    run, *references = [RESULTS / name for name in names]
    if not all(p.is_dir() for p in [run, *references]):
        parser.error("run directory missing")
    if args.wait_unit:
        if not re.fullmatch(r"smartcam-doornav-[A-Za-z0-9_-]+(?:\.service)?", args.wait_unit):
            parser.error("invalid DoorNav user service")
        while True:
            result = subprocess.run(["systemctl", "--user", "show", args.wait_unit, "-p", "ActiveState", "--value"],
                                    check=True, capture_output=True, text=True, timeout=10)
            if result.stdout.strip() in {"inactive", "failed"}:
                break
            time.sleep(30)
    host = load(run / "capstone_status.json", {})
    stages = stage_status(run, host)
    inputs = load(run / "capstone_inputs.json", {})
    training_run = run
    if inputs and not {"train", "train-refined"} & set(inputs["stages"]):
        training_run = RESULTS / inputs["source_run"]
        if training_run not in references:
            references.append(training_run)
        inherited = stage_status(training_run, {})
        for stage in ("recover-teacher", "collect-validation", "collect-hard", "validate-dataset",
                      "train-smoke", "train", "train-refined"):
            if stage not in inherited:
                continue
            stages[stage] = f"{inherited.get(stage, 'NOT_TESTED')} · {training_run.name}"
    staged = lambda phase: stages.get(phase, "NOT_TESTED")
    recovered = load(training_run / "reused_episodes.json", {}).get("episodes", [])
    admission = load(training_run / "teacher_admission.json")
    split_data = load(training_run / "dataset/dataset_validation.json")
    progress = json_lines(training_run / "validation_progress.jsonl")
    case_map = {row["scene"]: row["audit"] for row in progress if row["status"] == "PASS"}
    cases = Counter(row["difficulty"] for row in case_map.values())
    counts = admission["counts"] if admission else {
        "train": sum(row["split"] == "train" for row in recovered),
        "validation": len(case_map),
    }
    frames = admission["frames"] if admission else {
        "train": sum(row["frames"] for row in recovered if row["split"] == "train"),
        "validation": sum(row["frames"] for row in case_map.values()),
    }
    if admission:
        cases = Counter(row["difficulty"] for row in admission["episodes"]
                        if row["split"] == "validation" and row["status"] == "PASS")
    selected = load(run / "frozen_evaluation.json", {})
    model = Path(selected["model"]) if selected else None
    training = {mode: train_status(training_run, mode) for mode in ("smoke", "candidate")}
    training_plan = load(training_run / "capstone_inputs.json", {})
    if "train-refined" in training_plan.get("stages", []):
        initial_training = RESULTS / training_plan["source_run"]
        training["smoke"] = train_status(initial_training, "smoke")
        if initial_training not in references and initial_training != run:
            references.append(initial_training)
    data_rows = list(episode_files([run, *references]))
    results_csv(data_rows)

    target_lines = []
    test_cases = [(path, report) for owner, path, report in data_rows if owner == run
                  and path.parent.parent.name == "test_student" and report.get("reachable") is True
                  and report.get("paused") is True and report.get("stop_status") == "STOP_CONFIRMED"]
    strict_results = [(report["difficulty"], strict_student_success(path, report)[0]) for path, report in test_cases]
    for name, budget, target in (("easy", 20, .95), ("medium", 20, .90), ("hard", 20, .80), ("all", 60, .90)):
        results = [success for difficulty, success in strict_results if name in (difficulty, "all")]
        n, success = len(results), sum(results)
        status = ("PASS" if success / n >= target else "FAIL") if n == budget else "NOT_TESTED"
        target_lines.append(f"| {name} | {success}/{n} | {target:.0%} | {status} |")
    phases = ("preflight", "verify-safety", "recover-teacher",
              "collect-hard" if "collect-hard" in stages else "collect-validation",
              "validate-dataset", "train-smoke", "train-refined" if "train-refined" in stages else "train")
    if "screen" in stages:
        phases += ("screen",)
    phase_lines = [f"| `{name}` | {staged(name)} |" for name in (*phases, "evaluate")]
    checkpoint = link(model, "冻结选中模型") if model and model.is_dir() else "待生成"
    final = [
        "# SmartCam M1 DoorNav 验收状态", "",
        f"记录时间 {datetime.now(timezone.utc).isoformat(timespec='seconds')}，实验 `{run.name}`。", "",
        "| 阶段 | 实际状态 |", "| --- | --- |", *phase_lines, "",
        f"已审核训练数据 {counts['train']} 条、{frames['train']:,} 帧，验证数据 {counts['validation']} 条、{frames['validation']:,} 帧。",
        f"Smoke 实际 optimizer_steps 为 {training['smoke']['step']}。Candidate 为 {training['candidate']['step']}。",
        f"冻结模型 {checkpoint}。", "",
        "| 测试难度 | 学生自主成功 | 研究目标 | 状态 |", "| --- | --- | --- | --- |", *target_lines, "",
        "成功要求无碰撞、无干预、距离目标 ≤0.30 m、朝向误差 ≤20°、模型自主停稳 ≥2 s。严格复核将 Supervisor 改写候选动作计为干预，原始结果仍保留在 CSV。不可达场景单列。", "",
    ]
    if host:
        final.append(f"宿主机退出码 {host['returncode']}，清理 {host['shutdown_status']}。")
        if host.get("failure"):
            final.append(f"宿主机失败信息 `{host['failure']}`。")
    screens = load(run / "validation_screen.json")
    if screens:
        for step, sample in screens["candidates"].items():
            final.append(f"Validation {step}-step 快照无干预成功 {sample['clean_successes']}/{len(sample['episodes'])}。")
        final.append(f"Validation 初筛门槛为 {'PASS' if screens['preliminary_gate'] else 'FAIL'}。")
    final += [
        "",
        "实体 M1 现场验收 **NOT_TESTED**。离线 Shadow 和安装回滚见 [M1_DEPLOYMENT_GUIDE.md](M1_DEPLOYMENT_GUIDE.md)。",
        "Table、Chair 和 Sofa 多任务扩展 **NOT_TESTED**，等待可靠 DoorNav 验收。", "",
        f"{link(run / 'stages.jsonl', '阶段日志')} · {link(run / 'host_stage_attempts.jsonl', '退出码与资源')} · "
        "[运行说明](docs/REPRODUCE.md) · [逐回合 CSV](EXPERIMENT_RESULTS.csv) · [视频索引](VIDEO_MANIFEST.md)",
    ]
    write("FINAL_STATUS.md", "\n".join(final))

    verified = ["# DoorNav 数据卡", "",
                "| Split | 审核示范 | 帧 | 门槛 |", "| --- | --- | --- | --- |",
                f"| Train | {counts['train']} | {frames['train']:,} | 150 |",
                f"| Validation | {counts['validation']} | {frames['validation']:,} | 12 |", "",
                f"Validation 难度计数为 Easy {cases['easy']}、Medium {cases['medium']}、Hard {cases['hard']}。",
                "数据来自 Gazebo 中零干预、无碰撞的教师轨迹。恢复时逐回合核对场景、会话、动作时序、源 PNG、物理冻结、实例退出及原始文件哈希。",
                "RGB 为 320×240。输入状态为测量的二维速度，动作使用 m/s 与 rad/s，语言任务固定。正式采样目标为 4 Hz。",
                "固定 manifest 核对几何、布局族和 seed 隔离。训练归一化读取 train/meta/stats.json。", ""]
    if split_data:
        verified.append(f"转换结果 **{split_data['status']}**，归一化 SHA-256 `{split_data['normalization_sha256']}`。")
        for name, info in split_data["splits"].items():
            verified.append(f"- {name} 实际解码 {info['decoded_video_frames']:,} 帧，验证 {info['validated_action_windows']:,} 个动作窗口和 {info['validated_episode_boundaries']} 个回合边界。")
        verified.append(link(training_run / "dataset/dataset_validation.json", "转换审计"))
    else:
        verified.append("正式 LeRobot 转换验收等待数据阶段通过。")
    write("DATASET_CARD.md", "\n".join(verified))

    card = [
        "# DoorNav 模型卡", "",
        "SmolVLA 输入为前视 RGB、测量的二维速度和任务文本。模型进程只返回候选动作。独立 Supervisor 检查会话、序号、500 ms freshness 和 LiDAR，并记录安全干预。",
        "任务为走向开门并在门前自主停稳。数据与训练面向独立 Gazebo。实体 M1 推理实时性和运动试验为 **NOT_TESTED**。", "",
        "| 训练阶段 | 最新 optimizer step | 实际更新日志数 | 可恢复快照 |", "| --- | --- | --- | --- |",
    ]
    for mode, status in training.items():
        saved = link(status["checkpoint"], str(status["checkpoint"].relative_to(ROOT))) if status["checkpoint"] else "待生成"
        card.append(f"| {mode} | {status['step']} | {status['updates']} | {saved} |")
    card += ["", f"冻结模型 {checkpoint}。"]
    if selected:
        card += [f"权重 SHA-256 `{selected['weights_sha256']}`。",
                 f"Validation 选型记录见 {link(run / 'frozen_evaluation.json')}。"]
    write("MODEL_CARD.md", "\n".join(card))

    video_lines = ["# DoorNav 真实实验视频索引", "",
                   "| Run | Scene | 控制源 | 结果 | 第一视角 | 第三视角 | 动作与时间戳 |",
                   "| --- | --- | --- | --- | --- | --- | --- |"]
    video_count = 0
    for owner, path, report in data_rows:
        if report.get("source") not in {"student", "teacher"}:
            continue
        front, third = path.parent / "front.mp4", path.parent / "gazebo_third_person.mp4"
        if not front.is_file() and not third.is_file():
            continue
        if owner != run and report.get("source") != "student":
            continue
        video_count += 1
        actions = path.parent / "actions.jsonl"
        video_lines.append(f"| {owner.name} | {report['scene']} | {report['source']} | {report['outcome']} | "
                           f"{link(front) if front.is_file() else 'NOT_TESTED'} | "
                           f"{link(third) if third.is_file() else 'NOT_TESTED'} | "
                           f"{link(actions) if actions.is_file() else '缺失'} |")
    if not video_count:
        video_lines += ["", "当前轮次的学生与教师视频尚未输出。"]
    write("VIDEO_MANIFEST.md", "\n".join(video_lines))


if __name__ == "__main__":
    main()
