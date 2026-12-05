"""Sample workshop resources and durable phase progress until the follow-up exits."""
from collections import Counter
import csv
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def main(root):
    status = root / "00_project_status"
    roster = ["smartcam-indoor-recovery-v2", "smartcam-indoor-camera-qualification"]
    while True:
        units = {}
        for service in roster:
            task = subprocess.run(["systemctl", "--user", "show", service,
                                   "-p", "ActiveState", "-p", "Result", "-p", "MainPID"],
                                  check=False, capture_output=True, text=True, timeout=5)
            units[service] = dict(line.split("=", 1) for line in task.stdout.splitlines() if "=" in line)
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.free,utilization.gpu",
                              "--format=csv,noheader,nounits"], check=False, capture_output=True,
                             text=True, timeout=5).stdout.strip().split(", ")
        stage = (status / "round2_stages.log").read_text().splitlines()
        table = status / "episodes.jsonl"
        counts = Counter()
        for line in table.read_text().splitlines():
            try:
                episode = json.loads(line)
            except json.JSONDecodeError:
                continue
            if episode["group"] == "teacher_recovery":
                counts[episode["outcome"]] += 1
        sample = dict(time=dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                      cpu_load_1m=os.getloadavg()[0], disk_free_gib=shutil.disk_usage(root).free / 2**30,
                      gpu_used_mib=gpu[0] if len(gpu) == 3 else None, gpu_free_mib=gpu[1] if len(gpu) == 3 else None,
                      gpu_util_percent=gpu[2] if len(gpu) == 3 else None,
                      new_attempts=sum(counts.values()), new_successes=counts["success"],
                      stage=stage[-1] if stage else None)
        log = status / "round2_resources.csv"
        with log.open("a", newline="") as stream:
            empty = stream.tell() == 0
            writer = csv.DictWriter(stream, fieldnames=sample)
            if empty:
                writer.writeheader()
            writer.writerow(sample)
        temporary = status / ".round2_live.json.tmp"
        temporary.write_text(json.dumps(dict(sample, units=units, new_outcomes=counts), indent=2) + "\n")
        temporary.replace(status / "round2_live.json")
        if all(item.get("ActiveState") not in ("active", "activating") for item in units.values()):
            return
        time.sleep(45)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
