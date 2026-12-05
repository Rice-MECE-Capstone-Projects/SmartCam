#!/usr/bin/python3
"""Workstation deploy/verify/rollback front end. Default dry-run has no SSH."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time

KIT=Path(__file__).resolve().parents[1]
ROOT='/home/ubuntu/smartcam-m1'
spec=importlib.util.spec_from_file_location('manager',KIT/'m1_onboard/scripts/manage_install.py')
manager=importlib.util.module_from_spec(spec);spec.loader.exec_module(manager)

def connection():
    subprocess.run([str(KIT/'scripts/connect_m1.sh')],check=True)
    profile=Path(os.environ.get('XDG_CONFIG_HOME',str(Path.home()/'.config')))/'smartcam-m1/robot.json'
    if not profile.is_file():profile=KIT/'configs/authorized_robot.json'
    script='source "$1"; read_robot_profile "$2"; verify_robot_route >&2; c="$(readlink -f "${XDG_RUNTIME_DIR:?}/smartcam-m1/verified-control")"; verify_robot_master "$c" >&2; printf "%s\\n%s\\n" "$robot" "$c"'
    address,control=subprocess.check_output(['bash','-ec',script,'smartcam',str(KIT/'scripts/m1_transport.sh'),str(profile)],text=True).splitlines()
    return ['ssh','-F','/dev/null','-S',control,'-o','ControlMaster=no','-o','BatchMode=yes','-o','ProxyCommand=false',f'pi@{address}']

def remote(ssh,args,**kwargs):
    return subprocess.run(ssh+[shlex.join(args)],check=True,**kwargs)

def container(ssh,command,**kwargs):
    return remote(ssh,['docker','exec','-i','-u','ubuntu','MentorPi','bash','-c',
        'source /opt/ros/humble/setup.bash; '+command],**kwargs)

def bundle(path):
    files=manager.source_files(KIT)
    with tarfile.open(path,'w:gz') as tar:
        for file in files:tar.add(file,arcname=str(file.relative_to(KIT)),recursive=False)
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('deploy','verify','rollback','uninstall','stop','start-disarmed','diagnose','configure','authorize','clock-check','clock-sync'))
    parser.add_argument('--apply',action='store_true');parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--online-check',action='store_true',help='Explicit onsite read-only identity/environment inspection; no installation')
    parser.add_argument('--motors-inhibited',action='store_true')
    parser.add_argument('--config',type=Path);parser.add_argument('--prepared',type=Path);parser.add_argument('--acceptance',type=Path)
    args=parser.parse_args()
    if args.online_check:
        ssh=connection()
        remote(ssh,['docker','exec','-i','-u','ubuntu','MentorPi','bash','-s'],input=(KIT/'m1_onboard/scripts/check_environment.sh').read_bytes())
        listed=subprocess.run(ssh+[shlex.join(['env','LC_ALL=C','systemctl','list-unit-files','smartcam-m1-onboard.service'])],capture_output=True,text=True)
        if listed.returncode and not (listed.returncode==1 and '0 unit files listed.' in listed.stdout and not listed.stderr.strip()):
            raise RuntimeError('Cannot inspect owned unit: '+listed.stderr)
        print(listed.stdout,end='')
        print('ONLINE_ENVIRONMENT_CHECKED_DISARMED: service absence before first install is expected; no service start or motion authorization.');return
    if args.dry_run or not args.apply:
        with tempfile.TemporaryDirectory(prefix='m1-bundle-') as directory:
            path=Path(directory)/'onboard.tar.gz';sha=bundle(path)
            print(json.dumps(dict(status='PASS',mode='DRY_RUN_NO_SSH',action=args.action,archive_sha256=sha,
                onboard_target=ROOT,unit='smartcam-m1-onboard.service',dependency_install=False,
                service_auto_start=False,physical_identity='PHYSICAL_VALIDATION_PENDING'),indent=2))
        return
    if args.action not in ('deploy','verify','stop','diagnose','clock-check') and not args.motors_inhibited:
        parser.error('Onsite deployment/configuration/lifecycle needs --motors-inhibited; it never authorizes motion')
    if args.action=='authorize':
        if not args.prepared or not args.acceptance:parser.error('Prepared experiment and actual onsite acceptance required')
        sys.path.insert(0,str(KIT/'m1_onboard'))
        from smartcam_m1.configuration import load
        from smartcam_m1.authorization import CHECKS
        from smartcam_m1.common import digest
        cfg=load(args.prepared/'parameters.yaml');plan=json.loads((args.prepared/'plan.json').read_text());accept=json.loads(args.acceptance.read_text())
        if plan.get('config_sha256')!=digest(cfg) or plan.get('task')!=cfg['active_task']:raise ValueError('Prepared plan no longer matches parameters')
        if not all(accept.get('checks',{}).get(k)=='PASS' for k in CHECKS) or not accept.get('operator'):raise ValueError('Actual onsite acceptance is incomplete; no SSH/authorization attempted')
        if not cfg['imu']['bias_verified']:raise ValueError('IMU calibration is unverified; no SSH/authorization attempted')
        if not 0<accept.get('max_duration_s',.25)<=min(20.,cfg['experiment']['duration_s']):raise ValueError('Invalid motion duration')
        if accept.get('max_duration_s',.25)>.25 and accept['checks'].get('continuous_motion_range')!='PASS':raise ValueError('Continuous range not accepted; no SSH attempted')
        if cfg['action_processing']['limit_strategy']=='project' and accept['checks'].get('action_projection')!='PASS':raise ValueError('Reference projection not accepted; no SSH attempted')
    ssh=connection()
    if args.action in ('clock-check','clock-sync'):
        if args.action=='clock-sync':
            if subprocess.check_output(['timedatectl','show','--property=NTPSynchronized','--value'],text=True).strip()!='yes':
                raise RuntimeError('Workstation must have a synchronized system clock first')
            active=subprocess.run(ssh+[shlex.join(['systemctl','is-active','--quiet','smartcam-m1-onboard.service'])]).returncode==0
            if active:raise RuntimeError('Stop the owned onboard service before changing the shared host/container clock')
            container(ssh,f'if test -f {ROOT}/current/source/m1_onboard/scripts/manage_install.py; then /usr/bin/python3 {ROOT}/current/source/m1_onboard/scripts/manage_install.py check-inactive --root {ROOT}; fi')
            remote(ssh,['sudo','-n','date','-u','-s',f'@{time.time_ns()/1e9:.6f}'],stdout=subprocess.DEVNULL)
        samples=[]
        for _ in range(3):
            before=time.time_ns()
            native=int(subprocess.check_output(ssh+[shlex.join(['python3','-c','import time;print(time.time_ns())'])],text=True).strip())
            after=time.time_ns()
            samples.append(dict(robot_epoch_ns=native,workstation_midpoint_ns=(before+after)//2,rtt_ms=(after-before)/1e6,
                robot_minus_workstation_ms=(native-(before+after)/2)/1e6))
        best=min(samples,key=lambda sample:sample['rtt_ms'])
        qualified=abs(best['robot_minus_workstation_ms'])+best['rtt_ms']/2<=100.
        report=dict(status='PASS' if qualified else 'FAIL',action=args.action,source='ACTUAL_PINNED_SSH_HOST_CLOCK',
            bound_ms=100.,samples=samples,physical_commands=0,recorded_header_edits=False,
            remaining_action='Recheck actual native sensor freshness; system-clock agreement alone does not qualify sensors')
        output=KIT.parent/'results/m1_operator_runs'/f'clock-{time.time_ns()}.json'
        output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(dict(report,evidence=str(output)),indent=2))
        if not qualified:raise RuntimeError('Clock agreement is outside the 100 ms bound')
        return
    if args.action=='stop':remote(ssh,['sudo','-n','systemctl','stop','smartcam-m1-onboard.service']);return
    if args.action in ('verify','diagnose'):
        container(ssh,f'/usr/bin/python3 {ROOT}/current/source/m1_onboard/scripts/manage_install.py verify --root {ROOT}')
        remote(ssh,['systemctl','show','smartcam-m1-onboard.service','--property=ActiveState,SubState,MainPID'])
        if args.action=='diagnose':
            remote(ssh,['docker','exec','-u','ubuntu','MentorPi','bash','-c',
                f'source /opt/ros/humble/setup.bash; source {ROOT}/current/install/local_setup.bash; '
                f'export ROS_DOMAIN_ID=$(cat {ROOT}/config/ros_domain) FASTRTPS_DEFAULT_PROFILES_FILE={ROOT}/config/udp.xml; '
                f'ros2 run smartcam_m1 diagnostics --config {ROOT}/config/runtime.yaml --duration 10 --output {ROOT}/logs/sensor-diagnostics.json'])
        return
    if args.action=='start-disarmed':
        remote(ssh,['sudo','-n','systemctl','stop','smartcam-m1-onboard.service'])
        container(ssh,f'/usr/bin/python3 {ROOT}/current/source/m1_onboard/scripts/manage_install.py check-inactive --root {ROOT}')
        # Remove only an unconsumed staged release, never a prior result.
        container(ssh,f'if test -f {ROOT}/runtime/authorization.json; then mv {ROOT}/runtime/authorization.json {ROOT}/runtime/authorization.cancelled.$(date +%s); fi')
        remote(ssh,['sudo','-n','systemctl','start','smartcam-m1-onboard.service']);return
    if args.action=='authorize':
        if not args.prepared or not args.acceptance:parser.error('Provide prepared experiment and actual onsite acceptance record')
        sys.path.insert(0,str(KIT/'m1_onboard'))
        from smartcam_m1.configuration import load
        from smartcam_m1.authorization import CHECKS
        from smartcam_m1.common import digest
        cfg=load(args.prepared/'parameters.yaml');plan=json.loads((args.prepared/'plan.json').read_text());accept=json.loads(args.acceptance.read_text())
        if not all(accept.get('checks',{}).get(k)=='PASS' for k in CHECKS) or not accept.get('operator'):
            raise ValueError('Actual onsite acceptance/operator is incomplete; no authorization created')
        duration=accept.get('max_duration_s',.25)
        if not 0<duration<=min(20.,cfg['experiment']['duration_s']):raise ValueError('Invalid per-run duration')
        if duration>.25 and accept['checks'].get('continuous_motion_range')!='PASS':raise ValueError('20 s range has not been accepted onsite')
        remote(ssh,['sudo','-n','systemctl','stop','smartcam-m1-onboard.service'])
        container(ssh,f'/usr/bin/python3 {ROOT}/current/source/m1_onboard/scripts/manage_install.py check-inactive --root {ROOT}')
        if not cfg['imu']['bias_verified']:raise ValueError('IMU bias/axes must be validated in the configuration first')
        data=subprocess.check_output(ssh+[shlex.join(['docker','exec','-u','ubuntu','MentorPi','python3','-c',
            'import json,time;from pathlib import Path;print(json.dumps(dict(boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),created_mono_ns=time.monotonic_ns())))'])],text=True)
        release=dict(json.loads(data),session=plan['session'],experiment_id=plan['experiment_id'],task=cfg['active_task'],
            config_sha256=digest(cfg),operator=accept['operator'],checks=accept['checks'],max_duration_s=duration)
        container(ssh,f'mkdir -p {ROOT}/runtime; cat > {ROOT}/config/runtime.yaml',input=(args.prepared/'parameters.yaml').read_bytes())
        container(ssh,f'cat > {ROOT}/runtime/authorization.json',input=json.dumps(release).encode())
        plan.update(physical_authorized=True,onsite_operator=accept['operator'],max_duration_s=duration)
        (args.prepared/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
        remote(ssh,['sudo','-n','systemctl','start','smartcam-m1-onboard.service'])
        print('ONSITE_RELEASE_STAGED: start the matching workstation plan immediately; single-use, expires after 60 s.');return
    active=subprocess.run(ssh+[shlex.join(['systemctl','is-active','--quiet','smartcam-m1-onboard.service'])]).returncode==0
    if active:raise RuntimeError('Stop the owned service before replacing code or configuration')
    if args.action=='configure':
        if not args.config:parser.error('--config required')
        sys.path.insert(0,str(KIT/'m1_onboard'))
        from smartcam_m1.configuration import load
        load(args.config)
        container(ssh,f'/usr/bin/python3 {ROOT}/current/source/m1_onboard/scripts/manage_install.py check-inactive --root {ROOT}')
        container(ssh,f'cp {ROOT}/config/runtime.yaml {ROOT}/config/runtime.yaml.backup.$(date +%s); cat > {ROOT}/config/runtime.yaml.new && mv {ROOT}/config/runtime.yaml.new {ROOT}/config/runtime.yaml',input=args.config.read_bytes());return
    if args.action=='deploy':
        with tempfile.TemporaryDirectory(prefix='m1-deploy-') as directory:
            archive=Path(directory)/'onboard.tar.gz';sha=bundle(archive);stage=ROOT+'/uploads/'+sha[:16]
            container(ssh,f'mkdir -p {shlex.quote(stage)}')
            with archive.open('rb') as stream:remote(ssh,['docker','exec','-i','-u','ubuntu','MentorPi','tar','-xzf','-','-C',stage],stdin=stream)
            container(ssh,f'/usr/bin/python3 {stage}/m1_onboard/scripts/manage_install.py install --source {stage} --root {ROOT}')
        unit=(KIT/'m1_onboard/systemd/smartcam-m1-onboard.service').read_bytes()
        remote(ssh,['sudo','-n','tee','/etc/systemd/system/smartcam-m1-onboard.service'],input=unit,stdout=subprocess.DEVNULL)
        remote(ssh,['sudo','-n','systemctl','daemon-reload'])
        print('DEPLOYED_DISARMED: unit installed but not enabled or started.');return
    container(ssh,f'/usr/bin/python3 - {args.action} --root {ROOT}',input=(KIT/'m1_onboard/scripts/manage_install.py').read_bytes())
    if args.action=='rollback':
        unit=subprocess.check_output(ssh+[shlex.join(['docker','exec','-u','ubuntu','MentorPi','cat',ROOT+'/current/source/m1_onboard/systemd/smartcam-m1-onboard.service'])])
        remote(ssh,['sudo','-n','tee','/etc/systemd/system/smartcam-m1-onboard.service'],input=unit,stdout=subprocess.DEVNULL)
        remote(ssh,['sudo','-n','systemctl','daemon-reload'])
        print('ROLLED_BACK_DISARMED: matching host unit restored; not started or enabled.')
    if args.action=='uninstall':
        remote(ssh,['sudo','-n','systemctl','disable','smartcam-m1-onboard.service'])
        remote(ssh,['sudo','-n','mv','/etc/systemd/system/smartcam-m1-onboard.service','/etc/systemd/system/smartcam-m1-onboard.service.uninstalled'])
        remote(ssh,['sudo','-n','systemctl','daemon-reload'])

if __name__=='__main__':main()
