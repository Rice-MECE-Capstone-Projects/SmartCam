#!/usr/bin/python3
"""Inspect/change validated runtime YAML only while the local controller is stopped."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time
import yaml

KIT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(KIT/'m1_onboard'))
from smartcam_m1.configuration import load,update,RANGES

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=KIT/'m1_onboard/config/runtime.yaml')
    parser.add_argument('--set',action='append',default=[],metavar='FIELD=YAML_VALUE')
    parser.add_argument('--list',action='store_true');parser.add_argument('--compare',type=Path)
    args=parser.parse_args();cfg=load(args.config)
    if args.list:print(json.dumps(RANGES,indent=2));return
    if args.compare:
        other=load(args.compare)
        def flatten(data,prefix=''):
            result={}
            for k,v in data.items():
                key=(prefix+'.'+k).strip('.')
                if isinstance(v,dict):result.update(flatten(v,key))
                else:result[key]=v
            return result
        a,b=flatten(other),flatten(cfg)
        print(json.dumps({k:dict(before=a.get(k),after=b.get(k)) for k in set(a)|set(b) if a.get(k)!=b.get(k)},indent=2));return
    if args.set:
        runtime=Path(os.environ.get('XDG_RUNTIME_DIR',f'/run/user/{os.getuid()}'))/'smartcam-m1'
        runtime.mkdir(parents=True,exist_ok=True)
        workstation_lock=(runtime/'production.lock').open('a')
        fcntl.flock(workstation_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        from importlib.util import module_from_spec,spec_from_file_location
        spec=spec_from_file_location('installer',KIT/'m1_onboard/scripts/manage_install.py');installer=module_from_spec(spec);spec.loader.exec_module(installer)
        locks=installer.inactive(args.config)
        for assignment in args.set:
            key,raw=assignment.split('=',1);cfg=update(cfg,key,yaml.safe_load(raw))
        backup=args.config.with_name(args.config.name+f'.{time.time_ns()}.bak');backup.write_bytes(args.config.read_bytes())
        temporary=args.config.with_suffix('.tmp');temporary.write_text(yaml.safe_dump(cfg,sort_keys=False));temporary.replace(args.config)
        print('PARAMETERS_SAVED_DISARMED backup='+str(backup))
    print(json.dumps(dict(status='PASS',config=str(args.config),active_task=cfg['active_task'],
        inference_hz=cfg['experiment']['inference_hz'],control_hz=cfg['experiment']['control_hz'],physical_limits=cfg['limits']),indent=2))

if __name__=='__main__':main()
