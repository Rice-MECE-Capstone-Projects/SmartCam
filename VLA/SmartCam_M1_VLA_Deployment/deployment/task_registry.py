"""Pinned task selection shared by desktop, recorder and offline acceptance."""
import argparse
import json
from pathlib import Path
import sys

KIT = Path(__file__).resolve().parents[1]
TASK_CONFIG = json.loads((KIT / "configs/tasks.json").read_text())


def resolve_task(name, verify=True):
    entry = dict(TASK_CONFIG[name])
    entry["manifest"] = KIT / entry["manifest"]
    if verify:
        sys.path.insert(0, str(KIT / "scripts"))
        from verify_checkpoint import verify as verify_checkpoint
        entry["checkpoint"], _, _ = verify_checkpoint(entry["manifest"])
    return entry


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=TASK_CONFIG)
    args = parser.parse_args()
    print(resolve_task(args.task)["checkpoint"])
