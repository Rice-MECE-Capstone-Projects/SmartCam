"""Exec-spawned CUDA policy worker; one model and one request, with no ROS imports."""
import base64
import contextlib
import fcntl
import json
import os
from pathlib import Path
import sys
import time

def main(out):
    kit=Path(__file__).resolve().parents[1]
    sys.path[:0]=[str(kit/'src'),str(kit/'deployment')]
    from task_registry import resolve_task
    import numpy as np
    import torch
    from policy import Policy
    namespace=os.readlink('/proc/self/ns/net')
    if namespace!=os.environ.get('SMARTCAM_INDOOR_NETNS') or namespace==os.environ.get('SMARTCAM_INDOOR_HOST_NETNS'):
        raise RuntimeError('GPU worker requires private loopback namespace')
    lockdir=Path(os.environ.get('XDG_RUNTIME_DIR',f'/run/user/{os.getuid()}'))/'smartcam-m1'
    lockdir.mkdir(mode=0o700,exist_ok=True)
    lock=(lockdir/'recorder-model.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    entry=resolve_task(sys.argv[1]);start=time.monotonic()
    if len(sys.argv)>2:
        sys.path.insert(0,str(kit/'scripts'))
        from verify_checkpoint import verify
        entry['checkpoint'],_,_=verify(entry['manifest'],Path(sys.argv[2]))
    torch.manual_seed(42);policy=Policy(entry['checkpoint'],'cuda')
    policy.predict(np.zeros((240,320,3),np.uint8),[0.,0.],entry['instruction'])
    policy.reset();torch.manual_seed(42)
    print(json.dumps(dict(ready=True,task=sys.argv[1],instruction=entry['instruction'],checkpoint=str(entry['checkpoint']),
        load_and_warm_s=time.monotonic()-start,gpu=torch.cuda.get_device_name(),peak_gpu_bytes=torch.cuda.max_memory_allocated())),file=out,flush=True)
    for line in sys.stdin:
        request=json.loads(line);begin=time.monotonic_ns()
        pixels=base64.b64decode(request['rgb'],validate=True)
        result=policy.predict(np.frombuffer(pixels,dtype=np.uint8).reshape(240,320,3),request['state'],entry['instruction'])
        print(json.dumps(dict(result,seq=request['seq'],inference_ms=(time.monotonic_ns()-begin)/1e6,
            gpu_allocated_bytes=torch.cuda.memory_allocated(),gpu_reserved_bytes=torch.cuda.memory_reserved()),allow_nan=False),file=out,flush=True)

if __name__=='__main__':
    with os.fdopen(os.dup(sys.stdout.fileno()),'w') as out:
        sys.stdout.flush();os.dup2(sys.stderr.fileno(),sys.stdout.fileno())
        with contextlib.redirect_stdout(sys.stderr):main(out)
