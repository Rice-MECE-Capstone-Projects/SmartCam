#!/usr/bin/env python3
"""Run the existing Shadow safety service with physical-run diagnostic telemetry."""
import argparse
from pathlib import Path
import time

from offboard_shadow import ShadowService, predictor, serve


class PhysicalShadowService(ShadowService):
    def __init__(self, predict, gpu_bytes, *, now=time.monotonic_ns):
        self.diagnostic = None
        self.gpu_bytes = gpu_bytes

        def timed(pixels, state, task):
            started = now()
            result = predict(pixels, state, task)
            self.diagnostic = dict(model_action=result["action"],
                                   decoded_action=result.get("decoded_action", result["action"]),
                                   inference_ns=now() - started, gpu=self.gpu_bytes())
            return result

        super().__init__(timed, now=now)

    def observe(self, obs):
        self.diagnostic = None
        # No physical E-stop state publisher has been trusted for this experiment.
        # A client cannot turn that unknown state into a permissive safety input.
        clock = obs.get("physical_clock") if isinstance(obs, dict) else None
        if isinstance(obs, dict):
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
    args = parser.parse_args()
    import torch

    torch.cuda.reset_peak_memory_stats()
    engine = predictor(args.checkpoint.resolve(), "cuda")

    def gpu():
        return dict(allocated_bytes=torch.cuda.memory_allocated(), peak_allocated_bytes=torch.cuda.max_memory_allocated())

    print(f"Physical local Shadow model loaded on {torch.cuda.get_device_name()}", flush=True)
    serve(args.socket, PhysicalShadowService(engine, gpu))


if __name__ == "__main__":
    main()
