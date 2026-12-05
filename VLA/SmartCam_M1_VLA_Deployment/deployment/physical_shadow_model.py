#!/usr/bin/env python3
"""Run the existing Shadow safety service with physical-run diagnostic telemetry."""
import argparse
import json
from pathlib import Path
import time

from offboard_shadow import RGB_BYTES, ShadowService, predictor, serve
from indoor_contract import LIVE, REPLAY, STATE_SOURCE, TASKS


class PhysicalShadowService(ShadowService):
    def __init__(self, predict, gpu_bytes, *, mode=LIVE, now=time.monotonic_ns):
        self.diagnostic = None
        self.gpu_bytes = gpu_bytes
        if mode not in (LIVE, REPLAY):
            raise ValueError("unrecognized Shadow input scope")
        self.mode = mode

        def timed(pixels, state, task):
            started = now()
            result = predict(pixels, state, task)
            self.diagnostic = dict(model_action=result["action"],
                                   decoded_action=result.get("decoded_action", result["action"]),
                                   inference_ns=now() - started, gpu=self.gpu_bytes())
            return result

        super().__init__(timed, now=now, tasks=TASKS.values())

    def health(self):
        return dict(super().health(), input_scope=self.mode, approved_tasks=list(TASKS.values()))

    def observe(self, obs):
        self.diagnostic = None
        blocked = dict(status="REJECTED", allow_closed_loop=False, executed=False, applied_action=[0., 0.])
        if not isinstance(obs, dict) or obs.get("input_scope") != self.mode:
            return dict(blocked, reason="input_scope_mismatch")
        if self.mode == LIVE and (obs.get("physical_clock") != "ssh_bracket"
                                  or obs.get("state_source") != STATE_SOURCE):
            return dict(blocked, reason="unverified_physical_clock_or_state")
        # No physical E-stop state publisher has been trusted for this experiment.
        # A client cannot turn that unknown state into a permissive safety input.
        clock = obs.get("physical_clock") if isinstance(obs, dict) else None
        obs = dict(obs, estop=None)
        verdict = super().observe(obs)
        if self.diagnostic is not None:
            verdict["diagnostic_prediction"] = self.diagnostic
        if clock != "ssh_bracket":
            verdict["physical_clock_status"] = "unverified_source_age"
        return verdict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--input-scope", choices=(LIVE, REPLAY), default=LIVE)
    args = parser.parse_args()
    import torch

    policy_config = Path(__file__).resolve().parents[1] / "configs/experiment.json"
    seed = json.loads(policy_config.read_text())["train_seed"]
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    engine = predictor(args.checkpoint.resolve(), "cuda")
    warm_start = time.monotonic()
    engine(bytes(RGB_BYTES), [0., 0.], TASKS["chair"])
    torch.manual_seed(seed)
    print(f"CUDA warm-up on synthetic input: {time.monotonic() - warm_start:.2f} s", flush=True)

    def gpu():
        return dict(allocated_bytes=torch.cuda.memory_allocated(), peak_allocated_bytes=torch.cuda.max_memory_allocated())

    print(f"Physical local Shadow model loaded on {torch.cuda.get_device_name()}", flush=True)
    serve(args.socket, PhysicalShadowService(engine, gpu, mode=args.input_scope))


if __name__ == "__main__":
    main()
