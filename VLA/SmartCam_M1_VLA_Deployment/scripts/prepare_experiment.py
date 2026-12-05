#!/usr/bin/python3
"""Prepare an exact parameter/model snapshot; never grants onsite authorization."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import uuid
import yaml

KIT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(KIT/'m1_onboard'),str(KIT/'deployment'),str(KIT/'scripts')]
from smartcam_m1.configuration import load
from smartcam_m1.common import digest
from task_registry import resolve_task
from verify_checkpoint import verify

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=KIT/'m1_onboard/config/runtime.yaml')
    parser.add_argument('--task',choices=('door','chair'));parser.add_argument('--output',type=Path)
    args=parser.parse_args();cfg=load(args.config)
    if args.task:cfg['active_task']=args.task
    task=cfg['active_task'];entry=resolve_task(task,verify=False)
    override=cfg['task_profiles'][task]['checkpoint']
    checkpoint,_,_=verify(entry['manifest'],Path(override) if override else None)
    session=uuid.uuid4().hex
    run_id='M1-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+session[:8]
    output=args.output or KIT.parent/'results/m1_operator_runs'/run_id
    output.mkdir(parents=True,exist_ok=False)
    (output/'parameters.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    plan=dict(experiment_id=run_id,session=session,task=task,config_sha256=digest(cfg),
        instruction=entry['instruction'],checkpoint=str(checkpoint),
        model_sha256=json.loads(entry['manifest'].read_text())['sha256'],physical_authorized=False)
    (output/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    acceptance=dict(operator='',checks={k:'PHYSICAL_VALIDATION_PENDING' for k in
        ('identity','independent_estop','onboard_disconnect_stop','single_motion_owner','feedback_axes_tf','imu_axis_bias',
         'clear_workspace','recording_ready','basic_pid','continuous_motion_range','action_projection')},max_duration_s=.25)
    (output/'ONSITE_ACCEPTANCE_TEMPLATE.json').write_text(json.dumps(acceptance,indent=2)+'\n')
    print(json.dumps(dict(status='PREPARED_DISARMED',directory=str(output.resolve()),experiment_id=run_id),indent=2))

if __name__=='__main__':main()
