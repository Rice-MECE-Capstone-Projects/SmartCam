#!/usr/bin/python3
"""Repeatable source deployment without pip/apt, service start or vendor edits."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

def source_files(source):
    files=[]
    for directory in ('m1_onboard','low_level'):
        files.extend(p for p in (source/directory).rglob('*') if p.is_file() and
            '__pycache__' not in p.parts and not any(part in ('build','install','log') for part in p.relative_to(source).parts)
            and p.suffix in ('.py','.xml','.yaml','.cfg','.service','.sh','.md') or
            p.is_file() and p==source/'m1_onboard/resource/smartcam_m1')
    return sorted(set(files))

def current_link(root):
    link=root/'current'
    return link.resolve() if link.is_symlink() else None

def swap(root,name,target):
    temporary=root/('.'+name+'.new')
    temporary.unlink(missing_ok=True);temporary.symlink_to(target);temporary.replace(root/name)

def inactive(config):
    import yaml
    data=yaml.safe_load(config.read_text())
    directory=Path(data['runtime']['directory'])
    locks=[]
    for role in ('camera_relay','sensors','gateway','watchdog','guardian','rf2o_runtime','target_aux'):
        directory.mkdir(parents=True,exist_ok=True)
        stream=(directory/(role+'.lock')).open('a')
        try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Stop the onboard runtime before installation or parameter changes')
        locks.append(stream)
    return locks

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('install','verify','rollback','uninstall','dry-run','check-inactive'))
    parser.add_argument('--source',type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument('--root',type=Path,default=Path('/home/ubuntu/smartcam-m1'))
    args=parser.parse_args();source=args.source.resolve();root=args.root.resolve()
    if args.action in ('install','dry-run'):
        from catkin_pkg.package import parse_package
        assert parse_package(str(source/'m1_onboard/package.xml')).get_build_type()=='ament_python'
    if args.action=='dry-run':
        files=source_files(source)
        assert files and (source/'m1_onboard/package.xml').is_file()
        from catkin_pkg.package import parse_package
        assert parse_package(str(source/'m1_onboard/package.xml')).get_build_type()=='ament_python'
        subprocess.run(['/usr/bin/python3','-c','import yaml,numpy,rclpy,geometry_msgs,sensor_msgs,nav_msgs,tf2_ros'],check=True)
        assert shutil.which('colcon')
        print(json.dumps(dict(status='PASS',action='dry-run',files=len(files),root=str(root),service_started=False,
                             remote_identity='M1_INSPECTION_PENDING' if root==Path('/home/ubuntu/smartcam-m1') else 'local_stage')))
        return
    root.mkdir(parents=True,exist_ok=True)
    install_lock=(root/'install.lock').open('a');fcntl.flock(install_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    config=root/'config/runtime.yaml'
    if config.exists() and args.action!='verify':locks=inactive(config)
    if args.action=='check-inactive':
        assert config.is_file(),'Deploy a configuration before checking runtime ownership'
        print('INACTIVE: all onboard role locks are available');return
    if args.action=='verify':
        current=current_link(root);assert current and (current/'install/local_setup.bash').is_file()
        manifest=json.loads((current/'source_sha256.json').read_text())
        for name,expected in manifest.items():assert hashlib.sha256((current/'source'/name).read_bytes()).hexdigest()==expected,name
        print(json.dumps(dict(status='PASS',release=str(current),service_start_required=True)));return
    if args.action=='rollback':
        previous=(root/'previous').resolve(strict=True)
        assert (previous/'install/local_setup.bash').is_file()
        before=current_link(root);swap(root,'current',previous)
        if before:swap(root,'previous',before)
        print(json.dumps(dict(status='ROLLED_BACK_DISARMED',release=str(previous))));return
    if args.action=='uninstall':
        (root/'current').unlink(missing_ok=True)
        print('UNINSTALLED_DISARMED: releases, logs and config retained for recovery');return
    files=source_files(source)
    manifest={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    revision=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()[:16]
    release=root/'releases'/revision
    if (release/'source_sha256.json').is_file():
        assert json.loads((release/'source_sha256.json').read_text())==manifest
        for name,expected in manifest.items():assert hashlib.sha256((release/'source'/name).read_bytes()).hexdigest()==expected,name
    else:
        release.mkdir(parents=True,exist_ok=True)
        for file in files:
            destination=release/'source'/file.relative_to(source);destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(file,destination)
        command=['colcon','--log-base',str(release/'log'),'build','--base-paths',str(release/'source/m1_onboard'),
            '--build-base',str(release/'build'),'--install-base',str(release/'install'),'--executor','sequential']
        subprocess.run(command,check=True)
        prefix=subprocess.check_output(['bash','-c','source /opt/ros/humble/setup.bash; source "$1/local_setup.bash"; ros2 pkg prefix smartcam_m1',
            'smartcam',str(release/'install')],text=True).strip()
        assert Path(prefix)==release/'install/smartcam_m1','ROS cannot resolve the installed package'
        (release/'source_sha256.json').write_text(json.dumps(manifest,indent=2)+'\n')
    if not config.exists():
        config.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source/'m1_onboard/config/runtime.yaml',config)
    previous=current_link(root)
    if previous!=release:
        if previous:swap(root,'previous',previous)
        swap(root,'current',release)
    (root/'INSTALLATION.json').write_text(json.dumps(dict(revision=revision,source=str(source),
        configuration_preserved=True,service_started=False,allow_closed_loop=False),indent=2)+'\n')
    print(json.dumps(dict(status='INSTALLED_DISARMED',revision=revision,idempotent=previous==release)))

if __name__=='__main__':main()
