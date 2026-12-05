#!/usr/bin/python3
"""Prepare a disjoint DoorNav hard-layout extension without running Gazebo."""
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import atomic_json, digest
from world import make_scene, write_scene


def main():
    base = ROOT / "worlds/course_v2"
    target = ROOT / "worlds/course_v3_hard"
    if target.exists():
        raise FileExistsError(target)
    original = json.loads((base / "manifest.json").read_text())
    seen = {key: {entry[key] for entry in original} for key in ("seed", "layout_family", "geometry_sha256")}
    additions, rejected = [], []
    with TemporaryDirectory(prefix=".hard-extension-", dir=target.parent) as temporary:
        staged = Path(temporary) / target.name
        shutil.copytree(base, staged)
        for split, first, required in (("train", 19000, 20), ("validation", 20000, 6)):
            count = 0
            for seed in range(first, first + 128):
                try:
                    scene = make_scene(seed, "hard")
                    identity = dict(seed=seed, layout_family=scene["layout_family"],
                                    geometry_sha256=scene["geometry_sha256"])
                    if any(value in seen[key] for key, value in identity.items()) or not scene["reachable"]:
                        raise ValueError("duplicate or inaccessible layout")
                except ValueError as exc:
                    rejected.append(dict(seed=seed, split=split, reason=str(exc)))
                    continue
                name = f"{split}_hard_{seed}"
                write_scene(staged / name, scene)
                additions.append(dict(scene=name, split=split, difficulty="hard", variant=scene["variant"], **identity))
                for key, value in identity.items():
                    seen[key].add(value)
                count += 1
                if count == required:
                    break
            if count != required:
                raise RuntimeError(f"bounded hard generation exhausted: {split} {count}/{required}")
        layouts = original + additions
        atomic_json(staged / "manifest.json", layouts)
        validator = subprocess.run([ROOT / "build/validate_xml", *[staged / row["scene"] / "room.world" for row in additions]],
                                   capture_output=True, text=True)
        (staged / "sdformat_extension.log").write_text(validator.stdout + validator.stderr)
        if validator.returncode:
            raise RuntimeError(validator.stdout + validator.stderr)
        atomic_json(staged / "extension_evidence.json", dict(status="STATIC_PASS", gazebo_trials=0,
                    base_manifest_sha256=digest(base / "manifest.json"), manifest_sha256=digest(staged / "manifest.json"),
                    distinct_layouts={key: len(values) for key, values in seen.items()}, sdformat_returncode=validator.returncode,
                    added_by_split=dict(Counter(row["split"] for row in additions)), rejected_seeds=rejected))
        staged.rename(target)
    print(target)
    print((target / "extension_evidence.json").read_text().strip())


if __name__ == "__main__":
    main()
