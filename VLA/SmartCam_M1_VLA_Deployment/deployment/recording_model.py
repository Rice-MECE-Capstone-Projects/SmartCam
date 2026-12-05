"""Run frozen VLA in a loopback-only namespace. Return diagnostic rows to a local pipe."""
import base64
import contextlib
import fcntl
import json
import os
from pathlib import Path
import sys
import time

from PIL import Image
import torch

kit = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(kit))
from gateway import TTL_NS, UNITS, FRAME
from indoor_contract import TASKS
from offboard_shadow import RGB_BYTES, SHAPE, ShadowService, predictor
from physical_diagnostics import pid_preview


def model_worker(checkpoint, images, target, out):
    namespace = os.readlink("/proc/self/ns/net")
    if namespace != os.environ.get("SMARTCAM_INDOOR_NETNS") or namespace == os.environ.get("SMARTCAM_INDOOR_HOST_NETNS"):
        raise SystemExit("The model must run in the isolated loopback namespace.")
    # One recorder model at a time; retain the pre-existing Shadow service.
    lock_dir = Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")) / "smartcam-m1"
    lock_dir.mkdir(mode=0o700, exist_ok=True)
    model_lock = (lock_dir / "recorder-model.lock").open("w")
    fcntl.flock(model_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    task = TASKS[target]
    seed = json.loads((kit / "configs/experiment.json").read_text())["train_seed"]
    torch.manual_seed(seed)
    engine = predictor(checkpoint, "cuda")
    start = time.monotonic_ns()
    engine(bytes(RGB_BYTES), [0., 0.], task)
    torch.manual_seed(seed)
    warmup_ms = (time.monotonic_ns() - start) / 1e6
    diagnostic = None

    def timed(pixels, state, instruction):
        nonlocal diagnostic
        begin = time.monotonic_ns()
        result = engine(pixels, state, instruction)
        diagnostic = dict(raw_normalized_action=result["normalized_action"],
                          decoded_action=result.get("decoded_action", result["action"]),
                          action=result["action"], unnormalizer_error=result["inverse_error"],
                          inference_ms=(time.monotonic_ns() - begin) / 1e6)
        return result

    guard = ShadowService(timed, tasks=(task,))
    health = guard.health()
    print(json.dumps(dict(ready=True, warmup_ms=warmup_ms, gpu=torch.cuda.get_device_name(),
                          checkpoint=str(checkpoint), peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                          task=task, watchdog_ms=TTL_NS // 1_000_000)), file=out, flush=True)
    for line in sys.stdin:
        row = json.loads(line)
        with Image.open(images / row["image"]) as rgb:
            pixels = base64.b64encode(rgb.convert("RGB").tobytes()).decode("ascii")
        diagnostic = None
        rgb, odom, scan = row["lower_capture_ns"]
        observation = dict(protocol="doornav_observation.v1", session=health["session"],
                           clock_domain=health["clock_domain"], seq=row["seq"], task=task,
                           allow_closed_loop=False, estop=None,
                           rgb=dict(capture_ns=rgb, encoding="rgb8", shape=list(SHAPE), raw_base64=pixels),
                           odom=dict(capture_ns=odom, measured_state=row["measured_state"], units=UNITS, frame=FRAME),
                           scan=dict(capture_ns=scan, front_obstacle_m=row["clearance_m"]))
        verdict = guard.observe(observation)
        done = time.monotonic_ns()
        assert verdict["allow_closed_loop"] is False and verdict["executed"] is False and verdict["applied_action"] == [0., 0.]
        candidate = verdict.get("candidate")
        preview = None
        if candidate and done < candidate["expires_ns"]:
            try:
                preview = pid_preview(candidate, row["measured"], odom, done)
                assert preview["applied_velocity_si"] == (0., 0., 0.)
            except ValueError as error:
                verdict["pid_preview_rejection"] = str(error)
        response = dict(seq=row["seq"], completed_mono_ns=done,
                        age_on_completion_ms=(done - min(row["lower_capture_ns"])) / 1e6,
                        inference=diagnostic, verdict=verdict, pid_preview=preview,
                        timely_candidate=bool(candidate and done <= candidate["expires_ns"]))
        print(json.dumps(response, allow_nan=False), file=out, flush=True)


if __name__ == "__main__":
    checkpoint, images, target = sys.argv[1:]
    with os.fdopen(os.dup(sys.stdout.fileno()), "w") as protocol:
        # Keep third-party model load messages out of the pipe protocol.
        sys.stdout.flush()
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        with contextlib.redirect_stdout(sys.stderr):
            model_worker(Path(checkpoint), Path(images), target, protocol)
