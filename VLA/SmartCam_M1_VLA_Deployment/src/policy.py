"""Model-side entry point. This process has no ROS imports or motion interface."""
import argparse
from contextlib import nullcontext
import importlib.metadata
import json
import os
from pathlib import Path
import struct
import sys
import time

import numpy as np
from PIL import Image
import torch

from common import BASELINE, CFG, IMAGE, TASK, atomic_json, finite_pair, limited

RGB_SHAPE = (240, 320, 3)
RGB_BYTES = int(np.prod(RGB_SHAPE))
TTL_NS = int(CFG["freshness_s"] * 1e9)


class Policy:
    def __init__(self, checkpoint, device):
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from safetensors.torch import load_file

        start = time.perf_counter()
        self.device = device
        envelope = Path(checkpoint) / "doornav_policy.json"
        self.bounded_output = envelope.is_file()
        if self.bounded_output and json.loads(envelope.read_text()) != {"version": 1, "action_space": "bounded_differential"}:
            raise ValueError("unknown DoorNav action-space metadata")
        if device == "cuda":
            torch.tensor([2.], device=device).square().cpu()
        conf = SmolVLAConfig.from_pretrained(str(checkpoint), local_files_only=True)
        conf.device = device
        if (set(conf.input_features) != {IMAGE, "observation.state"}
                or tuple(conf.input_features[IMAGE].shape) != (3, 240, 320)
                or tuple(conf.input_features["observation.state"].shape) != (2,)
                or conf.n_action_steps != 1 or tuple(conf.action_feature.shape) != (2,)):
            raise ValueError("checkpoint feature mismatch")
        self.model = SmolVLAPolicy.from_pretrained(
            str(checkpoint), config=conf, local_files_only=True, strict=True
        ).to(device).eval()
        self.pre, self.post = make_pre_post_processors(
            conf, pretrained_path=str(checkpoint),
            preprocessor_overrides={"device_processor": {"device": device}},
        )
        stats_path = next(Path(checkpoint).glob("policy_postprocessor_step_*_unnormalizer_processor.safetensors"))
        self.stats = load_file(str(stats_path))
        self.load_seconds = time.perf_counter() - start
        self.active_task = None

    def reset(self):
        self.model.reset()
        self.pre.reset()
        self.post.reset()
        self.active_task = None

    def predict(self, rgb, state, task):
        if rgb.shape != RGB_SHAPE or rgb.dtype != np.uint8 or not finite_pair(state) or not isinstance(task, str) or not task.strip() or len(task) > 128:
            raise ValueError("invalid observation")
        if task != self.active_task:
            self.reset()
            self.active_task = task
        obs = {IMAGE: torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().div_(255),
               "observation.state": torch.tensor(state, dtype=torch.float32), "task": task}
        amp = torch.autocast("cuda", dtype=torch.bfloat16) if self.device == "cuda" and CFG["bf16"] else nullcontext()
        with torch.inference_mode(), amp:
            action = self.model.select_action(self.pre(obs))
            result = self.post(action.clone()).detach().float().cpu().reshape(-1)
        raw = action.detach().float().cpu().reshape(-1)
        expected = raw * (self.stats["action.std"] + 1e-8) + self.stats["action.mean"]
        residual = float((result - expected).abs().max())
        values = result.tolist()
        if not finite_pair(values) or residual > 1e-5:
            raise ValueError("processor action audit failed")
        result = {"action": values, "normalized_action": raw.tolist(), "inverse_error": residual,
                  "units": ["m/s", "rad/s"], "frame": "base_footprint"}
        if self.bounded_output:
            result["decoded_action"] = values
            result["action"] = limited(values)
        return result


def benchmark(args):
    report = {"device": args.device, "checkpoint": str(args.checkpoint),
              "torch": str(torch.__version__), "cuda_runtime": torch.version.cuda,
              "cuda_available": torch.cuda.is_available(), "lerobot": importlib.metadata.version("lerobot"),
              "navigation_evidence": False}
    try:
        model = Policy(args.checkpoint, args.device)
        with Image.open(args.image) as image:
            rgb = np.asarray(image.convert("RGB").resize((320, 240)))
        report.update(load_s=model.load_seconds, rgb_shape=[3, 240, 320], state_shape=[2],
                      action_shape=[2], input_image=str(args.image))
        report["predictions"] = []
        torch.manual_seed(42)
        for _ in range(args.repeats):
            start = time.monotonic()
            result = model.predict(rgb, [0., 0.], TASK)
            report["predictions"].append(dict(result, seconds=time.monotonic() - start))
        report["peak_gpu_bytes"] = torch.cuda.max_memory_allocated() if args.device == "cuda" else None
        report["gpu"] = torch.cuda.get_device_name() if args.device == "cuda" else None
        report["status"] = "PASS"
    except Exception as exc:
        report.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        atomic_json(args.output, report)


def serve(args, outgoing):
    # Keep inference randomness independent of the simulator layout and seed.
    torch.manual_seed(CFG["train_seed"])
    model = Policy(args.checkpoint, "cuda")
    incoming = sys.stdin.buffer
    outgoing.write(b'{"status":"loaded"}\n')
    outgoing.flush()
    last = -1
    while header := incoming.read(4):
        if len(header) != 4:
            raise ValueError("incomplete observation header")
        size = struct.unpack("!I", header)[0]
        if not 0 < size < 4096:
            raise ValueError("invalid observation size")
        obs = json.loads(incoming.read(size))
        rgb = incoming.read(RGB_BYTES)
        start = time.monotonic_ns()
        if (set(obs) != {"session", "seq", "receive_ns", "state", "task"}
                or obs["session"] != args.session or type(obs["seq"]) is not int
                or obs["seq"] <= last or type(obs["receive_ns"]) is not int or len(rgb) != RGB_BYTES):
            raise ValueError("invalid observation envelope")
        last = obs["seq"]
        if 0 <= start - obs["receive_ns"] <= TTL_NS:
            result = model.predict(np.frombuffer(rgb, np.uint8).reshape(RGB_SHAPE), obs["state"], obs["task"])
        else:
            result = {"reject": "stale_before_inference"}
        complete = time.monotonic_ns()
        response = dict(result, session=args.session, seq=last, started_ns=start, completed_ns=complete,
                        peak_gpu_bytes=torch.cuda.max_memory_allocated())
        outgoing.write(json.dumps(response, allow_nan=False).encode() + b"\n")
        outgoing.flush()


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("benchmark")
    check.add_argument("--checkpoint", type=Path, default=BASELINE)
    check.add_argument("--device", choices=["cpu", "cuda"], required=True)
    check.add_argument("--image", type=Path, required=True)
    check.add_argument("--output", type=Path, required=True)
    check.add_argument("--repeats", type=int, default=3)
    worker = sub.add_parser("worker")
    worker.add_argument("--checkpoint", type=Path, required=True)
    worker.add_argument("--session", required=True)
    worker.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if args.command == "worker":
        # Libraries can log to stdout during startup. Preserve a dedicated response pipe.
        sys.stdout.flush()
        response_fd = os.dup(sys.stdout.fileno())
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        with os.fdopen(response_fd, "wb") as protocol:
            serve(args, protocol)
    else:
        benchmark(args)


if __name__ == "__main__":
    main()
