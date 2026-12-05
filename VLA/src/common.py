import hashlib
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDOOR_RESULTS = Path(os.environ.get("SMARTCAM_INDOOR_RESULTS", ROOT / "runs/indoor")).expanduser().resolve()
BASELINE = Path(os.environ.get("SMARTCAM_BASE_CHECKPOINT", ROOT / "checkpoints/base")).expanduser()
MODEL_PYTHON = Path(os.environ.get("SMARTCAM_MODEL_PYTHON", ROOT / ".venv-model/bin/python")).expanduser()
CFG = json.loads((ROOT / "configs/experiment.json").read_text())
TASK = CFG["task"]
NS = CFG["namespace"]
DRIVE = CFG["motion_topic"]
ROBOT = "door_nav_m1"
IMAGE = "observation.images.front"
SAFETY_FAULTS = {
    "heartbeat_missing": "missing_heartbeat",
    "heartbeat_invalid": "invalid_heartbeat",
    "heartbeat_expired": "expired_heartbeat",
    "clock_delivery_stalled": "sim_clock_stalled",
}


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else digest_blocks(stream)


def digest_blocks(stream):
    result = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        result.update(chunk)
    return result.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_bytes(canonical(value) + b"\n")
    temp.replace(path)


def append_event(path, event):
    data = canonical(event) + b"\n"
    with open(path, "ab", buffering=0) as stream:
        stream.write(data)


def finite_pair(value):
    return (
        isinstance(value, (tuple, list))
        and len(value) == 2
        and all(type(item) in (int, float) and math.isfinite(item) for item in value)
    )


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def limited(value):
    if not finite_pair(value):
        raise ValueError("invalid_action")
    v, w = value
    return [max(0.0, min(CFG["forward_limit_m_s"], v)),
            max(-CFG["turn_limit_rad_s"], min(CFG["turn_limit_rad_s"], w))]
