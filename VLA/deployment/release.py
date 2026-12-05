#!/usr/bin/env python3
"""Install and roll back checksum-verified local DoorNav Shadow releases."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
import uuid

ROOT = Path(__file__).resolve().parents[1]
SOFTWARE = ("deployment/gateway.py", "deployment/offboard_shadow.py", "src/policy.py",
            "src/common.py", "configs/experiment.json")
REQUIRED_MODEL = {"model.safetensors", "config.json", "policy_preprocessor.json", "policy_postprocessor.json"}


def sha256(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected ordinary release file: {path}")
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def read(path):
    return json.loads(path.read_text())


def verify(release):
    record = read(release / "release.json")
    if record["allow_closed_loop"] is not False or record["mode"] != "shadow":
        raise ValueError("refuse non-Shadow release")
    for name, expected in record["sha256"].items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or sha256(release / relative) != expected:
            raise ValueError(f"release integrity check failed: {name}")
    if not {f"model/{name}" for name in REQUIRED_MODEL} | set(SOFTWARE) <= record["sha256"].keys():
        raise ValueError("incomplete Shadow release")
    return record


def install(root, name, evaluation):
    frozen = read(evaluation)
    source = Path(frozen["model"]).resolve(strict=True)
    expected = frozen["model_files"]
    if (not REQUIRED_MODEL <= expected.keys() or expected["model.safetensors"] != frozen["weights_sha256"]
            or any(Path(file).name != file or file.startswith(".") for file in expected)
            or not any("normalizer_processor.safetensors" in file for file in expected)
            or not any("unnormalizer_processor.safetensors" in file for file in expected)):
        raise ValueError("missing or invalid frozen checkpoint artifacts")
    target = root / "releases" / name
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(prefix=".install-", dir=target.parent) as workspace:
        staged = Path(workspace) / name
        (staged / "model").mkdir(parents=True)
        hashes = {}
        for file, checksum in expected.items():
            if sha256(source / file) != checksum:
                raise ValueError(f"frozen model changed: {file}")
            shutil.copy2(source / file, staged / "model" / file)
            hashes[f"model/{file}"] = checksum
        for file in SOFTWARE:
            destination = staged / file
            destination.parent.mkdir(parents=True, exist_ok=True)
            hashes[file] = sha256(ROOT / file)
            shutil.copy2(ROOT / file, destination)
        record = dict(release=name, mode="shadow", allow_closed_loop=False,
                      source_checkpoint=str(source), evaluation_sha256=sha256(evaluation),
                      sha256=hashes)
        (staged / "release.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        verify(staged)
        staged.rename(target)
    return record


def select_release(root, name, operation):
    alias = root / "current"
    previous = None
    if alias.is_symlink():
        previous = alias.readlink()
        if previous.is_absolute() or len(previous.parts) != 2 or previous.parts[0] != "releases":
            raise ValueError("invalid existing release pointer")
    elif alias.exists():
        raise ValueError("current release pointer must be a symlink")
    destination = Path("releases") / name
    record = verify(root / destination)
    if record["release"] != name:
        raise ValueError("release name mismatch")
    temporary = root / f".current-{uuid.uuid4().hex}"
    temporary.symlink_to(destination, target_is_directory=True)
    temporary.replace(alias)
    entry = dict(at=datetime.now(timezone.utc).isoformat(), operation=operation,
                 previous=str(previous) if previous else None, current=name, allow_closed_loop=False)
    with (root / "release_history.jsonl").open("a") as log:
        log.write(json.dumps(entry) + "\n")
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("operation", choices=("install", "verify", "rollback"))
    parser.add_argument("--release", required=True)
    parser.add_argument("--frozen-evaluation", type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.release):
        parser.error("invalid release name")
    root = args.root.resolve()
    if args.operation == "verify":
        print(json.dumps(verify(root / "releases" / args.release), indent=2))
        return
    if args.operation == "install" and not args.frozen_evaluation:
        parser.error("install requires --frozen-evaluation")
    (root / "releases").mkdir(parents=True, exist_ok=True)
    with (root / ".release.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if args.operation == "install":
            install(root, args.release, args.frozen_evaluation.resolve())
        print(json.dumps(select_release(root, args.release, args.operation)))


if __name__ == "__main__":
    main()
