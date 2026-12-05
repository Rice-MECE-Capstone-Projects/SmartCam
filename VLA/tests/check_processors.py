"""CPU metadata and processor round-trip using the clearly synthetic API fixture."""
from pathlib import Path
import sys

import torch
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.utils.constants import POLICY_POSTPROCESSOR_DEFAULT_NAME, POLICY_PREPROCESSOR_DEFAULT_NAME

from common import BASELINE, CFG, IMAGE, atomic_json
from dataset import load
from train import batch

fixture, output = map(Path, sys.argv[1:3])
output.mkdir(parents=True, exist_ok=False)
dataset = load(fixture, CFG["chunk_size"])
conf = SmolVLAConfig.from_pretrained(str(BASELINE), local_files_only=True)
conf.device = "cpu"
conf.chunk_size = CFG["chunk_size"]
pre, post = make_pre_post_processors(conf, dataset_stats=dataset.meta.stats)
prepared = pre(batch(dataset[0]))
assert tuple(prepared[IMAGE].shape) == (1, 3, 240, 320)
assert tuple(prepared["action"].shape) == (1, 16, 2)
assert tuple(prepared["action_is_pad"].shape) == (1, 16)
for name, proc in [(POLICY_PREPROCESSOR_DEFAULT_NAME, pre), (POLICY_POSTPROCESSOR_DEFAULT_NAME, post)]:
    proc.save_pretrained(output, config_filename=f"{name}.json")
pre_reload, post_reload = make_pre_post_processors(conf, pretrained_path=str(output))
reload_batch = pre_reload(batch(dataset[0]))
assert torch.equal(reload_batch["action"], prepared["action"])
action = torch.tensor([[.2, .15]])
residual = float((post_reload(action.clone()) - post(action.clone())).abs().max())
assert residual == 0
atomic_json(output / "processor_check.json", {"status": "PASS", "source": "non-training API fixture",
                                              "action_shape": list(prepared["action"].shape),
                                              "state_shape": list(prepared["observation.state"].shape),
                                              "mask_shape": list(prepared["action_is_pad"].shape),
                                              "reload_max_abs_error": residual,
                                              "train_steps": 0})
