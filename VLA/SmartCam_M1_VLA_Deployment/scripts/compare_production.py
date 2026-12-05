#!/usr/bin/python3
"""Compare saved parameter snapshots/trajectories. No automatic physical tuning."""
import argparse
import json
from pathlib import Path
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('before',type=Path);parser.add_argument('after',type=Path);parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
def flatten(data,prefix=''):
    result={}
    for k,v in data.items():
        key=(prefix+'.'+k).strip('.')
        if isinstance(v,dict):result.update(flatten(v,key))
        else:result[key]=v
    return result
a,b=(flatten(yaml.safe_load((p/'parameters.yaml').read_text())) for p in (args.before,args.after))
diff={key:dict(before=a.get(key),after=b.get(key)) for key in set(a)|set(b) if a.get(key)!=b.get(key)}
(args.output/'parameter_diff.json').write_text(json.dumps(diff,indent=2)+'\n')
fig,axes=plt.subplots(1,2,figsize=(10,4))
for label,directory in [('Before',args.before),('After',args.after)]:
    rows=[json.loads(s) for s in (directory/'control.jsonl').read_text().splitlines()]
    valid=[r for r in rows if r.get('measured_pose')]
    axes[0].plot([r['measured_pose'][0] for r in valid],[r['measured_pose'][1] for r in valid],label=label)
    values=[r for r in rows if r.get('tracking_error_m_rad')]
    start=rows[0]['epoch_ns']
    axes[1].plot([(r['epoch_ns']-start)/1e9 for r in values],[r['tracking_error_m_rad'][2] for r in values],label=label)
axes[0].set(xlabel='odom x (m)',ylabel='odom y (m)',title='Measured source trajectories');axes[0].axis('equal')
axes[1].set(xlabel='Time (s)',ylabel='Heading error (rad)',title='PID tracking error');axes[0].legend();axes[1].legend()
fig.tight_layout();fig.savefig(args.output/'parameter_trajectory_comparison.png',dpi=150)
print(json.dumps(dict(status='PASS',parameter_differences=len(diff),automatic_tuning=False)))
