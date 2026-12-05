"""Real GPU policy task reset, including the LeRobot queue and processors."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

KIT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(KIT/'src'),str(KIT/'deployment')]
from policy import Policy
from task_registry import resolve_task

checkpoint=resolve_task('door')['checkpoint']
policy=Policy(checkpoint,'cuda')
source=KIT.parent/'results/m1_operator_runs/chair-readonly-20261204T043601Z-1724583'
row=json.loads((source/'observations.jsonl').read_text().splitlines()[1])
rgb=np.asarray(Image.open(source/row['image']).convert('RGB'))
torch.manual_seed(42)
a=policy.predict(rgb,row['measured_state'],'Move to the door.')
assert len(policy.model._queues['action'])==0
policy.predict(rgb,row['measured_state'],'Move to the chair.')
assert policy.active_task=='Move to the chair.' and len(policy.model._queues['action'])==0
torch.manual_seed(42)
b=policy.predict(rgb,row['measured_state'],'Move to the door.')
assert a==b,'Task reset failed to reproduce the fixed-seed initial observation'
policy.reset()
assert policy.active_task is None and len(policy.model._queues['action'])==0
print(json.dumps(dict(status='PASS',real_cuda=True,tasks=['door','chair','door'],
                     fixed_seed_result_identical=True,old_action_queue_empty=True,
                     peak_gpu_bytes=torch.cuda.max_memory_allocated())))
