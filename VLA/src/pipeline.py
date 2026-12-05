import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import time

from common import BASELINE, CFG, ROOT, SAFETY_FAULTS, append_event, atomic_json, digest
from isolation import inventory, select_environment
from shutdown import STOP_CONFIRMED, STOP_UNVERIFIED, instance_state, read_instance, shutdown

WORLDS = ROOT / "worlds/course_v2"
EPISODE = [ROOT / "scripts/ros-env", "/usr/bin/python3", ROOT / "src/episode.py"]
MODEL = [ROOT / "scripts/model-env"]
ACTIVE_CHILD = None
STOP_REQUESTED = False


class CommandFailed(RuntimeError):
    pass


def retryable_teacher_timing(report, directory):
    if report.get("paused") is not True or report.get("stop_status") != STOP_CONFIRMED:
        return False
    if instance_state(read_instance(directory)) != STOP_CONFIRMED:
        return False
    if report["outcome"] == "runtime_fault":
        return report.get("error") == "RuntimeError: sim_clock_stalled"
    if report["outcome"] != "assisted_arrival":
        return False
    try:
        actions = (directory / "actions.jsonl").read_text().splitlines()
    except FileNotFoundError:
        return False
    safety_sources = {json.loads(line)["source"] for line in actions} - {"teacher", "shutdown_stop"}
    return safety_sources == {"expired_command_stop"}


def handle_stop(*_):
    global STOP_REQUESTED
    STOP_REQUESTED = True
    if ACTIVE_CHILD and ACTIVE_CHILD.poll() is None:
        ACTIVE_CHILD.send_signal(signal.SIGTERM)


class Pipeline:
    def __init__(self, run_id, worlds=WORLDS):
        if not run_id or Path(run_id).name != run_id or run_id.startswith("."):
            raise ValueError("invalid run id")
        self.out = ROOT / "results" / run_id
        self.out.mkdir(parents=True, exist_ok=True)
        self.checkpoints = ROOT / "checkpoints" / run_id
        self.data = self.out / "dataset"
        self.graph = self.out / "startup_evidence.json"
        self.worlds = worlds

    def run(self, args, log):
        global ACTIVE_CHILD
        if STOP_REQUESTED or (self.out / "STOP_PIPELINE").exists():
            raise RuntimeError("pipeline stop requested; use a new run ID or clear STOP_PIPELINE after review")
        args = [str(arg) for arg in args]
        with (self.out / "commands.log").open("a") as logfile:
            logfile.write(f"{datetime.now(timezone.utc).isoformat()} {shlex.join(args)}\n")
        log_path = self.out / log
        with log_path.open("ab") as logfile:
            child = subprocess.Popen(args, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=logfile, stderr=subprocess.STDOUT)
            ACTIVE_CHILD = child
            try:
                signalled = False
                while True:
                    try:
                        code = child.wait(timeout=.25)
                        break
                    except subprocess.TimeoutExpired:
                        if not signalled and (self.out / "STOP_PIPELINE").exists():
                            child.send_signal(signal.SIGTERM)
                            signalled = True
            finally:
                ACTIVE_CHILD = None
        append_event(self.out / "child_exits.jsonl",
                     dict(command=args, log=log, pid=child.pid, returncode=code))
        if code:
            raise CommandFailed(f"exit {code}; see {log_path}")

    def mark(self, stage, status, **details):
        append_event(self.out / "stages.jsonl", dict(stage=stage, status=status, **details))
        when = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with (ROOT / "TASK_STATUS.md").open("a") as status_file:
            status_file.write(f"\n- {when} `{self.out.name}` `{stage}` {status}。\n")

    def preflight(self):
        environment = inventory()
        atomic_json(self.out / "environment.json", environment)
        select_environment()
        self.run(MODEL + [ROOT / "src/train.py", "--probe"], "cuda_probe.log")

    def generate(self):
        self.run([ROOT / "scripts/build"], "build.log")
        manifest = self.worlds / "manifest.json"
        if not self.worlds.exists():
            if self.worlds != WORLDS:
                raise RuntimeError("extended course must already be statically audited")
            self.run(["/usr/bin/python3", ROOT / "src/world.py", self.worlds], "generation.log")
        else:
            entries = json.loads(manifest.read_text()) if manifest.exists() else []
            if not entries or any(not (self.worlds / row["scene"] / name).exists()
                                  for row in entries for name in ("scene.json", "room.world")):
                if self.worlds != WORLDS:
                    raise RuntimeError("extended course is incomplete")
                regenerated = self.worlds.with_name(f"{self.worlds.name}_rebuild_{time.monotonic_ns()}")
                self.run(["/usr/bin/python3", ROOT / "src/world.py", regenerated], "generation.log")
                if entries and entries != json.loads((regenerated / "manifest.json").read_text()):
                    raise RuntimeError("archive manifest differs from deterministic regeneration")
                self.worlds.rename(self.worlds.with_name(f"{self.worlds.name}_partial_{time.monotonic_ns()}"))
                regenerated.rename(self.worlds)
        self.run([ROOT / "build/validate_xml", ROOT / "models/door_nav_m1.urdf", *sorted(self.worlds.glob("*/room.world"))],
                 "sdformat.log")

    def episode(self, entry, source, group, checkpoint=None, fault=None, gui=False, retry=True, retry_clock=True):
        target = self.out / group / entry["scene"]
        summary = target / "episode.json"
        can_retry = (retry and source == "teacher" and group in {"demo_teacher", "pilot", "teacher"}
                     and not any((self.out / "failed_attempts" / group).glob(f"{target.name}_*/episode.json")))
        if summary.exists():
            report = json.loads(summary.read_text())
            if can_retry and (retry_clock or report["outcome"] != "runtime_fault") and retryable_teacher_timing(report, target):
                self.archive_attempt(target, group)
                return self.episode(entry, source, group, checkpoint, fault, gui, retry=False, retry_clock=retry_clock)
            if report["outcome"] == "runtime_fault" and source != "probe":
                raise RuntimeError(f"previous motion episode failed: {summary}: {report.get('error')}")
            if report.get("paused") is True and report.get("stop_status") == STOP_CONFIRMED:
                if (source == "probe" and report.get("outcome") == "scene_probe_pass"
                        and report.get("runtime_sha256") == digest(ROOT / "src/episode.py")
                        and report.get("boot_id") == Path("/proc/sys/kernel/random/boot_id").read_text().strip()
                        and (not gui or (target / "scene.png").exists())):
                    return report
                if source != "probe" and report.get("outcome") in {"timeout", "collision", "success",
                                                                  "assisted_arrival", "wall_deadline",
                                                                  "safety_intervention"}:
                    if instance_state(read_instance(target)) != STOP_CONFIRMED:
                        raise RuntimeError(f"previous episode exit is unverified: {target}")
                    self.media(target)
                    return report
        if target.exists():
            if (target / "instance.json").exists() and instance_state(read_instance(target)) == STOP_UNVERIFIED:
                raise RuntimeError(f"previous simulator exit is unverified: {target}")
            self.archive_attempt(target, group)
        command = EPISODE + [self.worlds / entry["scene"] / "room.world", target, "--source", source,
                             "--stop-marker", self.out / "STOP_PIPELINE"]
        if source != "probe":
            command += ["--simulation-only", "--startup-evidence", self.graph]
        if checkpoint:
            command += ["--checkpoint", checkpoint]
        if fault:
            command += ["--fault", fault]
        if gui:
            command += ["--gui"]
        try:
            self.run(command, f"{group}.log")
        except CommandFailed:
            if not (can_retry and retry_clock and summary.exists()
                    and retryable_teacher_timing(json.loads(summary.read_text()), target)):
                raise
            return self.episode(entry, source, group, checkpoint, fault, gui, retry=True, retry_clock=retry_clock)
        report = json.loads(summary.read_text())
        self.media(target)
        if can_retry and retryable_teacher_timing(report, target):
            return self.episode(entry, source, group, checkpoint, fault, gui, retry=True, retry_clock=retry_clock)
        return report

    def archive_attempt(self, target, group):
        stamp = time.strftime("%Y%m%d_%H%M%S")
        archive = self.out / "failed_attempts" / group
        archive.mkdir(parents=True, exist_ok=True)
        path = archive / f"{target.name}_{stamp}_{time.monotonic_ns()}"
        target.rename(path)
        if (path / "episode.json").exists():
            self.media(path)

    def media(self, directory):
        if (directory / "rgb/000000.png").exists() and not (directory / "front.mp4").exists():
            self.run(["ffmpeg", "-nostdin", "-v", "error", "-n", "-framerate", CFG["policy_hz"],
                      "-i", directory / "rgb/%06d.png", "-an", "-pix_fmt", "yuv420p",
                      "-c:v", "libx264", "-threads", 2, directory / "front.mp4"], "media.log")
        if (directory / "trajectory.jsonl").exists() and not (directory / "trajectory.svg").exists():
            rows = [json.loads(line) for line in (directory / "trajectory.jsonl").read_text().splitlines()]
            points = " ".join(f"{230 + 66 * row['x']:.1f},{230 - 66 * row['y']:.1f}" for row in rows)
            (directory / "trajectory.svg").write_text(
                '<svg xmlns="http://www.w3.org/2000/svg" width="460" height="460" viewBox="0 0 460 460">'
                '<rect x="32" y="32" width="396" height="396" fill="white" stroke="#777"/>'
                f'<polyline points="{points}" fill="none" stroke="#0c6386" stroke-width="2"/></svg>\n'
            )

    def scenarios(self, *splits):
        return [entry for entry in json.loads((self.worlds / "manifest.json").read_text()) if entry["split"] in splits]

    def safety_checks(self, gui=False):
        self.generate()
        entry = self.scenarios("demo")[0]
        probe = self.episode(entry, "probe", "demo_probe", gui=gui)
        checks = {}
        for fault, reason in SAFETY_FAULTS.items():
            report = self.episode(entry, "probe", fault, fault=fault)
            checks[fault] = (report["paused"] is True and report["stop_status"] == STOP_CONFIRMED
                             and report["motion_released"] is False and report["fault"] == fault
                             and report["watchdog_reason"] == reason)
        if not all(checks.values()):
            raise RuntimeError(f"no-motion safety checks failed: {checks}")
        atomic_json(self.graph, dict(faults=checks, boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                                     runtime_source_sha256=digest(ROOT / "src/episode.py"),
                                     audit_source_sha256=digest(ROOT / "src/audit.cc")))
        return probe

    def demo(self, gui=False):
        probe = self.safety_checks(gui=True)
        entry = self.scenarios("demo")[0]
        report = self.episode(entry, "teacher", "demo_teacher", gui=gui)
        if report["outcome"] != "success":
            raise RuntimeError(f"Easy demo teacher outcome {report['outcome']}")
        return probe

    def collect(self):
        self.demo()
        pilot = [self.episode(entry, "teacher", "pilot") for entry in self.scenarios("pilot")]
        passed = sum(entry["outcome"] == "success" for entry in pilot)
        atomic_json(self.out / "pilot_summary.json", {"successful": passed, "n": len(pilot)})
        self.run(MODEL + [ROOT / "src/dataset.py", "audit-pilot", self.worlds, self.out / "pilot",
                          self.out / "pilot_sync_audit.json"], "pilot_sync_audit.log")
        for entry in self.scenarios("train", "validation"):
            self.episode(entry, "teacher", "teacher")

    def recover_teacher(self, source):
        if not source or Path(source).name != source or source.startswith("."):
            raise ValueError("a distinct source run ID is required")
        self.run(MODEL + [ROOT / "src/reuse_teacher.py", ROOT / "results" / source, self.out,
                          "--recover-stopped-source"], "recover_teacher.log")

    def audit_teacher(self, name, *, scene=None):
        reports = self.out / "teacher_audits"
        reports.mkdir(exist_ok=True)
        output = reports / f"{name}_{time.monotonic_ns()}.json"
        command = MODEL + [ROOT / "src/dataset.py", "audit-teacher", self.worlds, self.out / "teacher", output]
        if scene:
            command += ["--scene", scene]
        self.run(command, "teacher_audit.log")
        return json.loads(output.read_text())

    def validation(self):
        initial = self.audit_teacher("initial")
        if initial["counts"]["train"] < CFG["dataset_min_train"]:
            raise RuntimeError(f"audited training floor not met: {initial['counts']}")
        demo = self.episode(self.scenarios("demo")[0], "teacher", "demo_teacher", retry_clock=False)
        if demo["outcome"] != "success":
            raise RuntimeError(f"Easy teacher verification failed: {demo['outcome']}")
        selected = {row["scene"]: row for row in initial["episodes"]
                    if row["split"] == "validation" and row["status"] == "PASS"}
        processed = set(selected)
        layouts = self.scenarios("validation")
        counts = Counter(row["difficulty"] for row in selected.values())

        def collect_one(entry):
            scene = entry["scene"]
            self.episode(entry, "teacher", "teacher", retry_clock=False)
            audit = self.audit_teacher(scene, scene=scene)["episodes"][0]
            if audit["status"] == "PASS":
                selected[scene] = audit
                counts[audit["difficulty"]] += 1
            processed.add(scene)
            append_event(self.out / "validation_progress.jsonl",
                         dict(scene=scene, status=audit["status"], audit=audit, passed=len(selected), counts=dict(counts)))

        for difficulty in ("easy", "medium"):
            for entry in layouts:
                if counts[difficulty] >= CFG["dataset_min_validation"] // 2:
                    break
                if entry["difficulty"] == difficulty and entry["scene"] not in processed:
                    collect_one(entry)
        for entry in layouts:
            if len(selected) >= CFG["dataset_min_validation"]:
                break
            if entry["scene"] not in processed:
                collect_one(entry)
        final = self.audit_teacher("final")
        if final["layout_deficits"]:
            raise RuntimeError(f"audited data gate not met: {final['layout_deficits']}")
        atomic_json(self.out / "teacher_admission.json", final)

    def collect_hard(self):
        manifest = self.worlds / "manifest.json"
        evidence = json.loads((self.worlds / "extension_evidence.json").read_text())
        if evidence["manifest_sha256"] != digest(manifest):
            raise RuntimeError("hard geometry audit differs")
        initial = self.audit_teacher("hard_initial")
        if initial["layout_deficits"]:
            raise RuntimeError(f"existing training or validation admission missing: {initial['layout_deficits']}")
        accepted = {row["scene"] for row in initial["episodes"] if row["status"] == "PASS"}
        goals = {"train": 16, "validation": 4}
        counts = Counter(row["split"] for row in initial["episodes"] if row["scene"] in accepted
                         and row["difficulty"] == "hard")
        for entry in self.scenarios("train", "validation"):
            name, split = entry["scene"], entry["split"]
            if entry["difficulty"] != "hard" or name in accepted or counts[split] >= goals[split]:
                continue
            self.episode(entry, "teacher", "teacher", retry_clock=False)
            audit = self.audit_teacher(name, scene=name)["episodes"][0]
            if audit["status"] == "PASS":
                counts[split] += 1
            append_event(self.out / "hard_progress.jsonl", dict(scene=name, audit=audit, counts=dict(counts)))
        final = self.audit_teacher("hard_final")
        if final["layout_deficits"] or any(counts[split] < minimum for split, minimum in goals.items()):
            raise RuntimeError(f"hard layout admission failed: {dict(counts)}")
        atomic_json(self.out / "hard_admission.json", dict(counts=dict(counts), required=goals))
        atomic_json(self.out / "teacher_admission.json", final)

    def dataset(self):
        target = self.data / "dataset_validation.json"
        if target.exists() and json.loads(target.read_text()).get("status") == "PASS":
            return
        if self.data.exists():
            self.data.rename(self.out / f"dataset_attempt_{time.monotonic_ns()}")
        self.run(MODEL + [ROOT / "src/dataset.py", "convert", self.worlds, self.out / "teacher", self.data],
                 "dataset.log")

    def train(self, smoke=False, *, steps=None, initialize=None):
        mode = "smoke" if smoke else "candidate"
        budget = steps or (CFG["smoke_steps"] if smoke else CFG["candidate_steps"])
        output = self.checkpoints / mode
        summary = output / "train_summary.json"
        if summary.exists():
            report = json.loads(summary.read_text())
            if report.get("step") == budget and report.get("status") == "PASS":
                return
        snapshots = sorted(path for path in output.glob("[0-9]*") if (path / "trainer.pt").is_file())
        command = MODEL + [ROOT / "src/train.py", "--mode", mode, "--steps", budget,
                           "--data", self.data, "--output", output, "--save-every", 500 if steps else (50 if smoke else 100)]
        if snapshots:
            command += ["--resume", snapshots[-1]]
        if initialize:
            command += ["--initialize", initialize, "--sampling", "balanced_actions"]
        self.run(command, f"train_{mode}.log")

    def screen(self, training_run, steps):
        if not training_run or Path(training_run).name != training_run or training_run.startswith("."):
            raise ValueError("invalid training run ID")
        trained = ROOT / "checkpoints" / training_run / "candidate"
        entries = {row["scene"]: row for row in self.scenarios("validation")}
        # Fix the same easy/medium layouts for every candidate before inference.
        names = ("validation_easy_5000", "validation_easy_5002", "validation_easy_5005",
                 "validation_medium_6000", "validation_medium_6002", "validation_medium_6005")
        if self.worlds != WORLDS:
            names += tuple(row["scene"] for row in entries.values() if row["difficulty"] == "hard")[:3]
        summary = {}
        for step in steps:
            checkpoint = trained / f"{step:06d}" / "model"
            if not (checkpoint / "model.safetensors").is_file() or not (checkpoint.parent / "trainer.pt").is_file():
                raise RuntimeError(f"expected complete training checkpoint: {checkpoint}")
            model_digest = digest(checkpoint / "model.safetensors")
            results = []
            for name in names:
                report = self.episode(entries[name], "student", f"select_{step:06d}", checkpoint)
                results.append(dict(scene=name, difficulty=entries[name]["difficulty"],
                                    outcome=report["outcome"], stop_status=report["stop_status"],
                                    collision=report.get("collision"), interventions=report.get("interventions"),
                                    intervention_reason=report.get("intervention_reason")))
            if digest(checkpoint / "model.safetensors") != model_digest:
                raise RuntimeError(f"screening model changed: {checkpoint}")
            summary[str(step)] = dict(checkpoint=str(checkpoint), weights_sha256=model_digest, episodes=results,
                                      clean_successes=sum(result["outcome"] == "success" for result in results))
            atomic_json(self.out / "validation_screen.json", dict(layouts=names, training_run=training_run,
                        manifest_sha256=digest(self.worlds / "manifest.json"),
                        candidates=summary, preliminary_gate=any(x["clean_successes"] == len(names)
                                                                 for x in summary.values())))

    def evaluate(self, student_only=False, training_run=None, screen_run=None):
        training = self.checkpoints
        if training_run:
            if Path(training_run).name != training_run or training_run.startswith("."):
                raise ValueError("invalid training run ID")
            training = ROOT / "checkpoints" / training_run
        validation = self.scenarios("validation")
        chosen = self.out / "frozen_evaluation.json"
        layout_file = self.worlds / "manifest.json"
        if not chosen.exists():
            summary_path = training / "candidate/train_summary.json"
            if not summary_path.is_file():
                raise RuntimeError("candidate checkpoint verification required")
            summary = json.loads(summary_path.read_text())
            if summary.get("status") != "PASS" or summary.get("optimizer_steps") not in {CFG["candidate_steps"], 6000}:
                raise RuntimeError("candidate checkpoint training evidence failed")
            selection = []
            if screen_run:
                if Path(screen_run).name != screen_run or screen_run.startswith("."):
                    raise ValueError("invalid validation screening run ID")
                screened = json.loads((ROOT / "results" / screen_run / "validation_screen.json").read_text())
                if screened["training_run"] != training.name or not screened["preliminary_gate"]:
                    raise RuntimeError("validation screening gate was not passed")
                if (screened.get("manifest_sha256", digest(WORLDS / "manifest.json"))
                        != digest(layout_file)):
                    raise RuntimeError("screened course manifest differs")
                for step, entry in screened["candidates"].items():
                    path = training / "candidate" / f"{int(step):06d}" / "model"
                    if entry["checkpoint"] != str(path) or digest(path / "model.safetensors") != entry["weights_sha256"]:
                        raise RuntimeError("screened checkpoint identity changed")
                    selection.append((entry["clean_successes"], path))
            else:
                budget = summary["optimizer_steps"]
                choices = [training / "candidate" / f"{step:06d}" / "model" for step in (budget // 2, budget)]
                for path in choices:
                    results = [self.episode(entry, "student", f"select_{path.parent.name}", path)
                               for entry in validation]
                    successes = sum(result["outcome"] == "success" for result in results)
                    selection.append((successes, path))
            _, winner = max(selection)
            atomic_json(chosen, dict(model=str(winner), training_run=training.name,
                                     screening_run=screen_run, course_manifest=str(layout_file.relative_to(ROOT)),
                                     weights_sha256=digest(winner / "model.safetensors"),
                                     baseline_sha256=digest(BASELINE / "model.safetensors"),
                                     baseline_files={p.name: digest(p) for p in BASELINE.iterdir() if p.is_file()},
                                     model_files={p.name: digest(p) for p in winner.iterdir() if p.is_file()},
                                     manifest_sha256=digest(layout_file), config_sha256=digest(ROOT / "configs/experiment.json"),
                                     validation_successes=[(n, str(path)) for n, path in selection]))
        freeze = json.loads(chosen.read_text())
        model = Path(freeze["model"])
        if (freeze["manifest_sha256"] != digest(layout_file)
                or freeze["config_sha256"] != digest(ROOT / "configs/experiment.json")
                or any(digest(model / name) != sha for name, sha in freeze["model_files"].items())
                or any(digest(BASELINE / name) != sha for name, sha in freeze["baseline_files"].items())):
            raise RuntimeError("frozen test inputs changed")
        models = (("student", model),) if student_only else (("teacher", None), ("baseline", BASELINE), ("student", model))
        for source, checkpoint in models:
            for entry in self.scenarios("test", "special"):
                self.episode(entry, source, f"test_{source}", checkpoint)
                self.summarize()

    def summarize(self):
        paths = sorted(self.out.glob("test_*/*/episode.json"))
        results = [json.loads(path.read_text()) for path in paths]
        columns = ["source", "scene", "difficulty", "reachable", "outcome", "collision", "sim_s", "wall_s",
                   "path_m", "goal_distance_m", "goal_yaw_error_deg", "min_estimated_footprint_clearance_m", "stop_dwell_s",
                   "interventions", "rtf", "predictions", "stale_predictions", "cycles", "missed_cycles"]
        with (self.out / "eval_episodes.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)
        groups = {}
        runtime = {}
        for source in ("teacher", "baseline", "student"):
            source_rows = [row for row in results if row["source"] == source
                           and row.get("paused") is True and row.get("stop_status") == STOP_CONFIRMED]
            groups[source] = {}
            for group in ("all", "easy", "medium", "hard", "unreachable"):
                matching = [row for row in source_rows if
                            (group == "unreachable" and not row.get("reachable")) or
                            (row.get("reachable") and group in ("all", row["difficulty"]))]
                n = len(matching)
                counts = Counter(row["outcome"] for row in matching)
                count = counts["success"]
                groups[source][group] = dict(n=n, autonomous_success=count, rate=count / n if n else None,
                                              outcomes=counts, collisions=sum(bool(row.get("collision")) for row in matching))
            completed = sum(row.get("predictions", 0) for row in source_rows)
            stale = sum(row.get("stale_predictions", 0) for row in source_rows)
            runtime[source] = dict(completed_predictions=completed, stale_predictions=stale,
                                   stale_per_completed_prediction=stale / completed if completed else None,
                                   episodes=[dict(scene=row.get("scene"), rtf=row.get("rtf"),
                                                  inference_s=row.get("inference_s"),
                                                  completed_receive_age_s=row.get("completed_receive_age_s"),
                                                  sim_age_on_result_delivery_s=row.get("sim_age_on_result_delivery_s"))
                                             for row in source_rows])
        atomic_json(self.out / "eval_summary.json", groups)
        atomic_json(self.out / "runtime_metrics.json", runtime)

    def status(self):
        self.summarize()
        print(self.out)


def main():
    global STOP_REQUESTED
    signal.signal(signal.SIGINT, handle_stop)
    signal.signal(signal.SIGTERM, handle_stop)
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("preflight", "generate-worlds", "launch-demo", "verify-safety", "validate-scene",
                                         "collect-teacher", "recover-teacher", "collect-validation", "validate-dataset", "train-smoke", "train",
                                         "evaluate", "screen", "collect-hard", "train-refined", "shutdown", "package-review", "resume", "status"))
    parser.add_argument("--run", default="initial")
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--source-run")
    parser.add_argument("--student-only", action="store_true")
    parser.add_argument("--training-run")
    parser.add_argument("--screen-run")
    parser.add_argument("--course", default="course_v2")
    parser.add_argument("--initialize", type=Path)
    parser.add_argument("--screen-steps", nargs="+", type=int, default=(700, 1000))
    parser.add_argument("--shutdown-timeout", type=float, default=30.)
    args = parser.parse_args()
    if Path(args.course).name != args.course or args.course.startswith("."):
        parser.error("invalid project course name")
    if args.stage == "train-refined" and (not args.initialize or not args.initialize.is_dir()):
        parser.error("refined training requires an existing verified checkpoint")
    pipeline = Pipeline(args.run, ROOT / "worlds" / args.course)
    if args.stage == "shutdown":
        if not 0 <= args.shutdown_timeout <= 55:
            parser.error("--shutdown-timeout must be between 0 and 55 seconds")
        report = shutdown(pipeline.out, args.shutdown_timeout)
        print(json.dumps(report, allow_nan=False))
        return 2 if report["status"] == STOP_UNVERIFIED else 0

    stages = {
        "preflight": pipeline.preflight, "generate-worlds": pipeline.generate,
        "launch-demo": lambda: pipeline.demo(args.gui),
        "verify-safety": pipeline.safety_checks,
        "validate-scene": lambda: pipeline.episode(pipeline.scenarios("demo")[0], "probe", "demo_probe", gui=args.gui),
        "collect-teacher": pipeline.collect, "validate-dataset": pipeline.dataset,
        "recover-teacher": lambda: pipeline.recover_teacher(args.source_run),
        "collect-validation": pipeline.validation,
        "train-smoke": lambda: pipeline.train(True), "train": pipeline.train,
        "evaluate": lambda: pipeline.evaluate(args.student_only, args.training_run, args.screen_run),
        "screen": lambda: pipeline.screen(args.training_run, args.screen_steps),
        "collect-hard": pipeline.collect_hard,
        "train-refined": lambda: pipeline.train(steps=6000, initialize=args.initialize.resolve()),
        "status": pipeline.status,
        "package-review": lambda: pipeline.run(["/usr/bin/python3", ROOT / "src/review.py", pipeline.out], "package.log"),
    }
    ordered = ("generate-worlds", "launch-demo", "preflight", "collect-teacher", "validate-dataset",
               "train-smoke", "train", "evaluate", "package-review")
    with (pipeline.out / ".pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for stage in ordered if args.stage == "resume" else (args.stage,):
            pipeline.mark(stage, "START")
            try:
                stages[stage]()
            except Exception as exc:
                pipeline.mark(stage, "FAIL_OR_BLOCKED", error=str(exc))
                raise
            pipeline.mark(stage, "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
