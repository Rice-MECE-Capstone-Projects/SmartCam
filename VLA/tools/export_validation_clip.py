#!/usr/bin/python3
"""Export an attributed clip of an already-recorded failed student rollout."""
import argparse
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import cv2

from record_student_demo import ROOT, load, render_front, validate_video
from common import atomic_json, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--step", required=True, type=int)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--output-run", required=True)
    args = parser.parse_args()
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]+", value) for value in
           (args.run, args.scene, args.output_run)) or args.step <= 0:
        parser.error("invalid run, scene or step")
    source = ROOT / "results" / args.run / f"select_{args.step:06d}" / args.scene
    report = load(source / "episode.json")
    if (report["source"] != "student" or report["outcome"] == "success"
            or report["paused"] is not True or report["stop_status"] != "STOP_CONFIRMED"):
        raise ValueError("verified failed student episode required")
    out = ROOT / "results" / args.output_run
    out.mkdir(exist_ok=False)
    cv2.setNumThreads(1)
    with TemporaryDirectory(prefix=".render-", dir=out) as temporary:
        work = Path(temporary)
        for name in ("rgb", "decisions.jsonl"):
            (work / name).symlink_to(source / name)
        start = render_front(work)
        film = out / "Student_Validation_Failure.mp4"
        label = f"VALIDATION FAILURE  |  {report['outcome'].upper()}  |  {args.step} optimizer steps"
        filters = ("drawbox=x=0:y=0:w=iw:h=36:color=black@0.78:t=fill,"
                   f"drawtext=text='{label}':x=12:y=10:fontsize=17:fontcolor=white")
        invocation = ["ffmpeg", "-nostdin", "-v", "error", "-n", "-i", work / "front_raw.mp4",
                      "-t", "32", "-vf", filters, "-c:v", "libx264", "-threads", "2",
                      "-pix_fmt", "yuv420p", film]
        with (out / "ffmpeg.log").open("xb") as log:
            result = subprocess.run(invocation, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"failure clip transcode exited {result.returncode}")
    info = validate_video(film)
    record = dict(source_run=args.run, scene=args.scene, step=args.step, source_episode=str(source.relative_to(ROOT)),
                  source_outcome=report["outcome"], interventions=report["interventions"], film=film.name,
                  clip_origin_model_submit_ns=start, clip_duration_s=info["duration_s"],
                  presentation_success=False, media=info, ffmpeg_returncode=result.returncode,
                  source_sha256={name: digest(source / name) for name in
                                 ("episode.json", "decisions.jsonl", "actions.jsonl")})
    atomic_json(out / "video_evidence.json", record)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
