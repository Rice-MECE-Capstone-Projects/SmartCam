"""Package only scoped source, summaries and bounded review media."""
import json
from pathlib import Path
import sys
import time
import zipfile

from common import BASELINE, ROOT, atomic_json, digest

DESTINATION = ROOT / "SmartCam_M1_DoorNav_Sim_Review.zip"


def source_hashes():
    reference = ROOT.parent / "SmartCam_M1_VLA_IndoorDemo"
    official = ROOT.parent.parent / "HiWonder_MentorPi"
    urdf = reference / "models/m1_lab.urdf"
    model = ROOT / "models/door_nav_m1.urdf"
    import xml.etree.ElementTree as ET
    meshes = [Path(elem.get("filename").removeprefix("file://"))
              for elem in ET.parse(model).findall(".//mesh")]
    assets = [urdf, reference / "results/visual_preflight_v1/configs/solver_500.world", official / "LICENSE",
              *meshes, *sorted(path for path in BASELINE.iterdir() if path.is_file())]
    files = [{"path": str(path), "size_bytes": path.stat().st_size, "sha256": digest(path)}
             for path in dict.fromkeys(assets)]
    local = sorted([p for folder in ("src", "configs", "scripts", "models", "tests", "docs")
                    for p in (ROOT / folder).iterdir() if p.is_file()] + [ROOT / "door-nav"])
    return dict(reused_assets=files, sources=[dict(path=str(p.relative_to(ROOT)), sha256=digest(p)) for p in local])


def package(run):
    atomic_json(run / "source_manifest.json", source_hashes())
    report = run / "TEST_REPORT.md"
    summary_path = run / "eval_summary.json"
    if not report.exists() and summary_path.exists():
        summary = json.loads(summary_path.read_text())
        rows = ["| Source | Level | Success / n | Collisions |",
                "| --- | --- | --- | --- |"]
        for source, levels in summary.items():
            for level, data in levels.items():
                rows.append(f"| {source} | {level} | {data['autonomous_success']} / {data['n']} | {data['collisions']} |")
        report.write_text("# DoorNav run report\n\n" + "\n".join(rows)
                          + "\n\nPer-episode outcomes and latency are in eval_episodes.csv and runtime_metrics.json.\n")
    included = [ROOT / name for name in ("README.md", "TASK_STATUS.md", "CODEX_HANDOFF.md", ".gitignore", "door-nav")]
    for dirname in ("src", "configs", "scripts", "models", "docs", "tests"):
        included += [p for p in (ROOT / dirname).iterdir() if p.is_file() and p.suffix != ".safetensors"]
    course = ROOT / "worlds/course_v2"
    included += [course / "manifest.json", course / "rejected.json",
                 *[p for p in (course / "demo_easy_0").iterdir() if p.is_file()]]
    included += [p for p in run.iterdir() if p.is_file() and p.suffix in (".log", ".json", ".jsonl", ".md", ".csv", ".sha256")
                 and p.name not in {"review_archive.json", "package.log", "derived_model.sdf"} and p.stat().st_size < 2_000_000]
    for pattern in ["demo_probe/episode.json", "dataset_api_retry/dataset_validation.json",
                    "processor_api_retry/processor_check.json", "demo_probe/*/scene_validation.json",
                    "demo_probe/*/sensor_rgb.png", "demo_probe/*/scene.png", "demo_teacher/*/episode.json",
                    "demo_teacher/*/front.mp4", "demo_teacher/*/trajectory.svg"]:
        included.extend(run.glob(pattern))
    for source in ("baseline", "student"):
        for outcome in ("success", "collision", "timeout"):
            for path in sorted(run.glob(f"test_{source}/*/episode.json")):
                if json.loads(path.read_text()).get("outcome") != outcome:
                    continue
                included.extend(p for p in [path, path.parent / "front.mp4", path.parent / "trajectory.svg"] if p.exists())
                break
    # Only local evidence from this run. Exclude generated datasets and weight files.
    included = sorted(set(p for p in included if p.is_file() and p.stat().st_size < 10_000_000))
    entries = [dict(path=str(p.relative_to(ROOT)), size_bytes=p.stat().st_size, sha256=digest(p)) for p in included]
    stage = run / f"temp_review_{time.monotonic_ns()}.zip"
    with zipfile.ZipFile(stage, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zip_file:
        for path in included:
            zip_file.write(path, str(path.relative_to(ROOT)))
        zip_file.writestr("PACKAGE_MANIFEST.json", json.dumps(entries, indent=2) + "\n")
    with zipfile.ZipFile(stage) as zip_file:
        if zip_file.testzip() is not None or set(zip_file.namelist()) != {"PACKAGE_MANIFEST.json", *(e["path"] for e in entries)}:
            raise RuntimeError("review archive CRC or manifest check failed")
    if DESTINATION.exists():
        DESTINATION.rename(run / f"previous_review_{time.monotonic_ns()}.zip")
    stage.replace(DESTINATION)
    result = dict(path=str(DESTINATION.relative_to(ROOT)), size_bytes=DESTINATION.stat().st_size,
                  sha256=digest(DESTINATION), files=len(entries) + 1, crc="PASS")
    atomic_json(run / "review_archive.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    package(Path(sys.argv[1]).resolve())
