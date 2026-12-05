"""Local SmolVLA behavior cloning with train-split statistics and resumable CUDA checkpoints."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from common import BASELINE, CFG, IMAGE, ROOT, append_event, atomic_json, digest


def probe():
    torch.cuda.init()
    product = (torch.tensor([2., 3.], device="cuda") ** 2).tolist()
    if product != [4., 9.]:
        raise RuntimeError("unexpected CUDA arithmetic")
    if CFG["bf16"] and not torch.cuda.is_bf16_supported():
        raise RuntimeError("configured CUDA bf16 is unavailable")
    return dict(name=torch.cuda.get_device_name(0), memory_bytes=torch.cuda.get_device_properties(0).total_memory,
                available_bytes=torch.cuda.mem_get_info()[0], runtime=torch.version.cuda,
                torch=str(torch.__version__), squares=product, bf16=CFG["bf16"])


def batch(frame):
    from torch.utils.data import default_collate

    selected = {key: frame[key] for key in (IMAGE, "observation.state", "action", "action_is_pad", "task")}
    return default_collate([selected])


def balanced_action_pools(dataset, report):
    """Use train frames only and retain both ordinary and recovery maneuvers."""
    table = dataset.hf_dataset
    actions = np.asarray(table["action"], dtype=np.float32)
    episode = np.asarray(table["episode_index"])
    names = report["selected_layouts_by_split"]["train"]
    hard = np.asarray(["_hard_" in name for name in names])[episode]
    stop = (actions[:, 0] < CFG["stop_v_m_s"]) & (np.abs(actions[:, 1]) < CFG["stop_w_rad_s"])
    turn = ~stop & (np.abs(actions[:, 1]) >= .08)
    masks = (stop & ~hard, turn & ~hard, ~stop & ~turn & ~hard, stop & hard, turn & hard, ~stop & ~turn & hard)
    weights = (.12, .20, .33, .06, .17, .12)
    pools = [(np.flatnonzero(mask).tolist(), weight) for mask, weight in zip(masks, weights) if mask.any()]
    return list(zip(*pools))


def categorized_action_pools(dataset, report, split):
    from dataset import course_layouts
    from indoor_action_phases import phase_pools

    mapping = course_layouts((ROOT / report["course_manifest"]).parent)
    names = report["selected_layouts_by_split"][split]
    categories = np.asarray([mapping[name]["target_category"] for name in names])
    table = dataset.hf_dataset
    episodes = np.asarray(table["episode_index"])
    return phase_pools(table["action"], episodes, categories[episodes])


def object_action_pools(dataset, report):
    from indoor_action_phases import OBJECT_ACTION_WEIGHTS, object_training_pools

    pools = object_training_pools(categorized_action_pools(dataset, report, "train"))
    return tuple(pools.values()), tuple(OBJECT_ACTION_WEIGHTS[phase] for _, phase in pools)


def language_start_pairs(dataset, report, horizon=1):
    """Select same-spawn instruction pairs with different recorded actions."""
    from dataset import course_layouts
    from indoor_action_phases import differing_action_horizons

    course = course_layouts((ROOT / report["course_manifest"]).parent)
    names = report["selected_layouts_by_split"]["train"]
    index = np.asarray(dataset.hf_dataset["episode_index"])
    actions = np.asarray(dataset.hf_dataset["action"])
    starts = np.flatnonzero(np.r_[True, index[1:] != index[:-1]])
    families = defaultdict(list)
    for name, first in zip(names, starts, strict=True):
        families[course[name]["layout_family"]].append(int(first))
    return [(a, b) for starts in families.values() for a, b in combinations(starts, 2)
            if differing_action_horizons(actions, index, a, b, horizon)]


def train(args):
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.utils.constants import POLICY_POSTPROCESSOR_DEFAULT_NAME, POLICY_PREPROCESSOR_DEFAULT_NAME
    from dataset import load, require_training_integrity

    report_path = args.data / "dataset_validation.json"
    report = json.loads(report_path.read_text())
    require_training_integrity(args.data, report)
    if args.steps >= 1000:
        from dataset import course_layouts
        from indoor import NAMES

        course = (ROOT / report["course_manifest"]).parent
        layouts = course_layouts(course)
        counts = Counter(layouts[name]["target_category"] for name in report["selected_layouts_by_split"]["train"])
        minimum = 50 if course.name == "indoor_recovery" else 25
        deficient = {name: minimum - counts[name] for name in NAMES if counts[name] < minimum}
        if deficient:
            raise ValueError(f"formal training requires {minimum} admitted episodes per target: {deficient}")
    train_ds, validation = (load(args.data / split, CFG["chunk_size"]) for split in ("train", "validation"))
    for split, data in (("train", train_ds), ("validation", validation)):
        if data.num_episodes != report["counts"][split] or len(data) != report["splits"][split]["frames"]:
            raise ValueError(f"loaded dataset differs from audited counts: {split}")
    gpu = probe()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(CFG["train_seed"])
    rng = random.Random(CFG["train_seed"])
    sampling = getattr(args, "sampling", "uniform")
    first_action_every = getattr(args, "first_action_every", 0)
    paired_period = getattr(args, "paired_update_period", 4)
    object_sampling = sampling in ("object_actions", "object_horizon_pairs")
    sampler = object_action_pools if object_sampling else (
        balanced_action_pools if sampling == "balanced_actions" else None)
    pools, probabilities = sampler(train_ds, report) if sampler else ((), ())
    pair_horizon = CFG["chunk_size"] if sampling == "object_horizon_pairs" else 1
    language_pairs = language_start_pairs(train_ds, report, pair_horizon) if object_sampling else []
    phase_sha = digest(ROOT / "src" / "indoor_action_phases.py") if object_sampling else None
    if object_sampling and not language_pairs:
        raise ValueError("same-start, distinct-action language pairs are required")
    torch.cuda.reset_peak_memory_stats()
    run_start = time.monotonic()
    stats_hash = digest(args.data / "train/meta/stats.json")
    data_hash = digest(report_path)
    if args.resume and args.resume.parent != args.output:
        raise ValueError("resume checkpoint must be in the same training run")
    source = args.resume / "model" if args.resume else args.initialize
    conf = SmolVLAConfig.from_pretrained(str(source), local_files_only=True)
    conf.device = "cuda"
    conf.chunk_size, conf.n_action_steps = CFG["chunk_size"], CFG["n_action_steps"]
    conf.freeze_vision_encoder = conf.train_expert_only = conf.train_state_proj = True
    conf.use_amp = CFG["bf16"]
    conf.push_to_hub = False
    if sampler:
        conf.num_steps = 5
    model = SmolVLAPolicy.from_pretrained(str(source), config=conf, strict=True, local_files_only=True).cuda()
    pre, post = make_pre_post_processors(conf, dataset_stats=train_ds.meta.stats)
    parameters = {name: value for name, value in model.named_parameters() if value.requires_grad}
    frozen = [(name, p) for name, p in model.named_parameters() if not p.requires_grad]
    if not parameters or not frozen:
        raise RuntimeError("unexpected freeze configuration")
    frozen_parameter = frozen[0][1]
    frozen_sample = frozen_parameter.detach().flatten()[:4096].cpu().clone()
    optimizer = torch.optim.AdamW(parameters.values(), lr=CFG["train_lr"], betas=conf.optimizer_betas,
                                  eps=conf.optimizer_eps, weight_decay=conf.optimizer_weight_decay)
    first_step = 0
    if args.resume:
        saved = torch.load(args.resume / "trainer.pt", weights_only=False, map_location="cpu")
        if (saved["stats_hash"] != stats_hash or saved["data_hash"] != data_hash or saved["mode"] != args.mode
                or saved.get("sampling", "uniform") != sampling
                or saved.get("first_action_every", 0) != first_action_every
                or saved.get("paired_update_period", 4) != paired_period):
            raise RuntimeError("resume data or mode mismatch")
        optimizer.load_state_dict(saved["optimizer"])
        if phase_sha is not None and saved.get("action_phase_sha256") != phase_sha:
            raise RuntimeError("Cannot resume object-action training under a different sampling definition")
        rng.setstate(saved["sampler"])
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        first_step = saved["step"]
        if first_step > args.steps:
            raise ValueError("resume step is past configured budget")
    train_audit = {"gpu": gpu, "source": str(source), "same_start_instruction_pairs": len(language_pairs),
                   "paired_update_period": paired_period if language_pairs else None, "action_phase_sha256": phase_sha,
                   "language_pair_horizon_ticks": pair_horizon if language_pairs else None,
                   "trainable_parameters": sum(p.numel() for p in parameters.values()),
                   "frozen_parameters": sum(p.numel() for _, p in frozen), "trainable_names": sorted(parameters),
                   "dataset_validation_sha256": data_hash, "train_stats_sha256": stats_hash, "seed": CFG["train_seed"],
                   "frames": len(train_ds), "batch_size": 1, "learning_rate": CFG["train_lr"], "mode": args.mode, "chunk_size": conf.chunk_size,
                   "first_action_every": first_action_every, "validation_reduction": "full_valid_window",
                   "sampling": sampling, "sampling_pool_sizes": [len(pool) for pool in pools],
                   "sampling_pool_weights": probabilities, "inference_denoise_steps": conf.num_steps}
    atomic_json(args.output / f"train_config_from_{first_step:06d}.json", train_audit)
    smoke_indices = [round(i * (len(train_ds) - 1) / 7) for i in range(8)]

    def fixed_loss(dataset, indices):
        model.eval()
        with torch.random.fork_rng(devices=[0]), torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=CFG["bf16"]):
            torch.manual_seed(721)
            losses = [float(model(pre(batch(dataset[index])))[0]) for index in indices]
        model.train()
        return float(np.mean(losses))

    if object_sampling:
        phase_groups = categorized_action_pools(validation, report, "validation")
        val_indices = sorted({rows[index] for rows in phase_groups.values() for index in (0, len(rows) // 2, -1)})
        atomic_json(args.output / "action_phase_audit.json",
                    dict(train=[dict(category=category, phase=phase, frames=len(rows))
                                for (category, phase), rows in categorized_action_pools(train_ds, report, "train").items()],
                         validation=[dict(category=category, phase=phase, frames=len(rows))
                                     for (category, phase), rows in phase_groups.items()],
                         validation_frame_indices=val_indices))
    else:
        val_indices = [round(i * (len(validation) - 1) / 7) for i in range(8)]
    fit_path = args.output / "fit_start.json"
    fit_before = None
    if args.mode == "smoke":
        if fit_path.exists():
            fit_before = json.loads(fit_path.read_text())["loss"]
        else:
            fit_before = fixed_loss(train_ds, smoke_indices)
            atomic_json(fit_path, {"loss": fit_before})
    start = time.monotonic()
    attempt = time.monotonic_ns()
    train_loss = Counter()
    model.train()
    with open(args.output / f"train_metrics_from_{first_step:06d}_{time.monotonic_ns()}.csv", "x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "loss", "grad_norm", "wall_s", "gpu_peak_bytes", "validation_loss"])
        for step in range(first_step + 1, args.steps + 1):
            if args.mode == "smoke":
                index = rng.choice(smoke_indices)
            elif pools:
                index = rng.choice(rng.choices(pools, weights=probabilities, k=1)[0])
            else:
                index = rng.randrange(len(train_ds))
            optimizer.zero_grad(set_to_none=True)
            paired = bool(language_pairs and step % paired_period == 0)
            if paired:
                first, second = map(train_ds.__getitem__, rng.choice(language_pairs))
                # Both tasks start in the same geometry and pose. Sharing one real
                # initial observation and t=1 action noise makes language the only
                # policy input that changes between these two gradient terms.
                if rng.randrange(2):
                    first, second = second, first
                second[IMAGE], second["observation.state"] = first[IMAGE], first["observation.state"]
                noise = torch.randn((1, conf.chunk_size, conf.max_action_dim), device="cuda")
                timestep = torch.ones(1, device="cuda")
                samples = (first, second)
                extra = dict(noise=noise, time=timestep)
            else:
                samples = (train_ds[index],)
                extra = {}
            loss = torch.zeros((), device="cuda")
            first_action_only = first_action_every > 0 and step % first_action_every == 0
            for sample in samples:
                model_batch = batch(sample)
                if first_action_only:
                    mask = model_batch["action_is_pad"].clone()
                    if mask.dtype != torch.bool or mask.ndim != 2 or mask[:, 0].any():
                        raise ValueError("expected a valid first action in the episode window")
                    mask[:, 1:] = True
                    model_batch["action_is_pad"] = mask
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=CFG["bf16"]):
                    term, _ = model(pre(model_batch), **extra)
                if not bool(torch.isfinite(term)):
                    raise RuntimeError(f"nonfinite loss at step {step}")
                (term / len(samples)).backward()
                loss += term.detach() / len(samples)
            if step == first_step + 1 and (any(p.grad is not None for _, p in frozen) or
                                          not any(p.grad is not None for p in parameters.values())):
                raise RuntimeError("gradient/freeze audit failed")
            grad = torch.nn.utils.clip_grad_norm_(parameters.values(), 10., error_if_nonfinite=True)
            if step == first_step + 1 and float(grad) <= 0:
                raise RuntimeError("zero first gradient")
            optimizer.step()
            train_loss["sum"] += float(loss.detach())
            append_event(args.output / "optimizer_steps.jsonl",
                         dict(attempt=attempt, optimizer_steps=step, resumed_at=first_step,
                              paired_language=paired, first_action_only=first_action_only))
            if step == first_step + 1 or step % 10 == 0 or step == args.steps:
                writer.writerow([step, float(loss.detach()), float(grad), time.monotonic() - start,
                                 torch.cuda.max_memory_allocated(), ""])
                stream.flush()
            if step % args.save_every and step != args.steps:
                continue
            val = fixed_loss(validation, val_indices)
            snapshot = args.output / f"{step:06d}"
            stage = args.output / f".{step:06d}.incomplete"
            if snapshot.exists():
                raise FileExistsError(snapshot)
            if stage.exists():
                stage.rename(args.output / f".{step:06d}.interrupted_{time.monotonic_ns()}")
            stage.mkdir()
            target = stage / "model"
            model.save_pretrained(target)
            pre.save_pretrained(target, config_filename=f"{POLICY_PREPROCESSOR_DEFAULT_NAME}.json")
            post.save_pretrained(target, config_filename=f"{POLICY_POSTPROCESSOR_DEFAULT_NAME}.json")
            if sampler:
                atomic_json(target / "doornav_policy.json", {"version": 1, "action_space": "bounded_differential"})
            torch.save(dict(step=step, optimizer=optimizer.state_dict(), sampler=rng.getstate(),
                            cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                            mode=args.mode, sampling=sampling, action_phase_sha256=phase_sha,
                            first_action_every=first_action_every, paired_update_period=paired_period,
                            stats_hash=stats_hash, data_hash=data_hash), stage / "trainer.pt")
            atomic_json(stage / "metrics.json",
                        dict(step=step, validation_loss=val, gpu_peak_bytes=torch.cuda.max_memory_allocated(),
                             elapsed_s=time.monotonic() - run_start, mean_training_loss=train_loss["sum"] / (step - first_step)))
            stage.rename(snapshot)
            writer.writerow([step, "", "", time.monotonic() - start, torch.cuda.max_memory_allocated(), val])
            stream.flush()
    fit_after = fixed_loss(train_ds, smoke_indices) if args.mode == "smoke" else None
    if not torch.equal(frozen_sample, frozen_parameter.detach().flatten()[:4096].cpu()):
        raise RuntimeError("frozen parameter changed")
    if args.mode == "smoke" and not fit_after < fit_before:
        raise RuntimeError(f"small-sample loss did not improve: {fit_before} -> {fit_after}")
    target = args.output / f"{args.steps:06d}" / "model"
    sample = validation[0]
    rgb = sample[IMAGE].permute(1, 2, 0).mul(255).round().byte().numpy()
    state = sample["observation.state"].tolist()
    del optimizer, model, pre, post, parameters, frozen, frozen_parameter
    torch.cuda.empty_cache()
    from policy import Policy
    replay = Policy(target, "cuda")
    restored = replay.predict(rgb, state, sample["task"])
    errors = []
    for index in val_indices:
        frame = validation[index]
        pixels = frame[IMAGE].permute(1, 2, 0).mul(255).round().byte().numpy()
        inferred = replay.predict(pixels, frame["observation.state"].tolist(), frame["task"])["action"]
        errors.append(np.abs(np.asarray(inferred) - np.asarray(frame["action"][0])))

    atomic_json(args.output / "train_summary.json",
                dict(status="PASS", step=args.steps, optimizer_steps=args.steps,
                     optimizer_steps_this_attempt=args.steps - first_step, checkpoint=str(target), reload=restored,
                     peak_gpu_bytes=torch.cuda.max_memory_allocated(), elapsed_s=time.monotonic() - run_start,
                     sample_loss_before=fit_before, sample_loss_after=fit_after,
                     validation_action_mae=np.mean(errors, axis=0).tolist(), validation_mae_frames=len(errors),
                     coverage_frame_equivalents=(args.steps - first_step) / len(train_ds)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--mode", choices=("smoke", "candidate"), default="candidate")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--initialize", type=Path, default=BASELINE)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--steps", type=int, default=CFG["candidate_steps"])
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--first-action-every", type=int, choices=(0, 2), default=0,
                        help="Apply LeRobot action_is_pad to future ticks every second training update")
    parser.add_argument("--paired-update-period", type=int, choices=(2, 4), default=4)
    parser.add_argument("--sampling", choices=("uniform", "balanced_actions", "object_actions", "object_horizon_pairs"), default="uniform")
    args = parser.parse_args()
    if args.probe:
        print(json.dumps(probe()))
    else:
        train(args)
