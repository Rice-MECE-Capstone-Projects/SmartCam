"""Replay recorded LaserScan and action data without changing earlier trial outcomes."""
import csv
import json
import math
from types import SimpleNamespace

from common import INDOOR_RESULTS, ROOT, atomic_json
from swept_guard import swept_reason


def main():
    root = INDOOR_RESULTS
    output = root / "06_evaluation"
    rows, incidents = [], []
    for group in ("student_p0", "student_retake", "student_final"):
        for ep in sorted((root / group).glob("*/episode.json")):
            meta = json.loads(ep.read_text())
            if meta["outcome"] != "collision":
                continue
            case = ep.parent
            read_rows = lambda name: [json.loads(row) for row in (case / name).read_text().splitlines()]
            previous = [0., 0.]
            first_reject = None
            contact = json.loads((case / "collision.json").read_text())
            for scan, decision in zip(read_rows("sensor_samples.jsonl"), read_rows("decisions.jsonl"), strict=True):
                ranges = [math.inf if value is None else value for value in scan["ranges"]]
                ros_scan = SimpleNamespace(header=SimpleNamespace(frame_id=scan["scan_frame"]), ranges=ranges,
                                           angle_min=scan["angle_min"], angle_increment=scan["angle_increment"],
                                           range_min=.05, range_max=12.)
                age = max(decision["action_submit_sim_ns"] - scan["scan_stamp_ns"],
                          decision["action_submit_mono_ns"] - scan["scan_receive_ns"]) / 1e9
                reason = swept_reason(ros_scan, age, decision["applied_action"], scan["odom_twist"], previous)
                previous = decision["applied_action"]
                first_reject = first_reject or (decision["action_submit_sim_ns"] if reason else None)
                def minimum():
                    return min((value for i, value in enumerate(ranges)
                                if abs(scan["angle_min"] + i * scan["angle_increment"]) < .35), default=12.)
                pose = scan["truth"]
                rows.append(dict(group=group, scene=meta["scene"], frame=decision["frame_id"],
                    rgb=str(case / decision["image"]), seconds_before_contact=(contact["sim_ns"] - decision["action_submit_sim_ns"]) / 1e9,
                    sim_x=pose["x"], sim_y=pose["y"], yaw=pose["yaw"], scan_age_s=age, min_360_m=min(ranges),
                    min_old_cone_m=minimum(), raw_v=decision["raw_action"][0], raw_w=decision["raw_action"][1],
                    applied_v=decision["applied_action"][0], applied_w=decision["applied_action"][1],
                    legacy_rejection=decision["rejection"], swept_replay_rejection=reason))
            incidents.append(dict(group=group, scene=meta["scene"], contact=contact,
                first_swept_rejection_before_contact_s=(contact["sim_ns"] - first_reject)/1e9 if first_reject else None))
    with (output / "collision_replay.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    atomic_json(output / "collision_replay.json", {"analysis": "counterfactual replay, not a live rollout",
                                                   "archived_scan_limit_m": [.05, 12.],
                                                   "episodes": incidents})


if __name__ == "__main__":
    main()
