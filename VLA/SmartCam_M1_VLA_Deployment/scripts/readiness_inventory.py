"""Read-only local inventory for the tomorrow verification entry point."""
import ast
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

KIT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(KIT),str(KIT/'deployment'),str(KIT/'scripts'),str(KIT/'m1_onboard')]
from task_registry import resolve_task
# Mirror setup.py's explicit source mapping during this pre-build inspection.
# The separate colcon/runtime checks exercise the actual installed package.
import smartcam_m1
smartcam_m1.__path__.append(str(KIT))
report=dict(python=sys.version,physical_mode='DISARMED',models={},imports=[],configs=[],desktop=[],sources={})
for name in ('door','chair'):
    entry=resolve_task(name)
    manifest=json.loads(entry['manifest'].read_text())
    report['models'][name]=dict(checkpoint=str(entry['checkpoint']),sha256=manifest['sha256'],instruction=entry['instruction'])
for folder in ('deployment','scripts','low_level','src','m1_onboard'):
    for file in (KIT/folder).rglob('*.py'):
        if any(part in ('build','install','__pycache__') for part in file.relative_to(KIT).parts):continue
        ast.parse(file.read_text(),filename=str(file))
        report['sources'][str(file.relative_to(KIT))]=hashlib.sha256(file.read_bytes()).hexdigest()
for name in ('continuous_control','gateway','physical_adapter','physical_diagnostics','task_registry','low_level.pose_pid_controller',
             'smartcam_m1.configuration','smartcam_m1.camera_relay','smartcam_m1.sensors','smartcam_m1.gateway',
             'smartcam_m1.watchdog','smartcam_m1.guardian','smartcam_m1.rf2o_runtime','smartcam_m1.diagnostics','smartcam_m1.target_aux'):
    importlib.import_module(name);report['imports'].append(name)
from smartcam_m1.configuration import load
report['production_runtime']=load(KIT/'m1_onboard/config/runtime.yaml')
for file in (KIT/'configs').glob('*.json'):
    json.loads(file.read_text());report['configs'].append(str(file))
for file in (KIT/'scripts').glob('*.sh'):
    subprocess.run(['bash','-n',str(file)],check=True)
for file in (Path.home()/'Desktop').glob('smartcam-m1-*.desktop'):
    subprocess.run(['desktop-file-validate',str(file)],check=True)
    assert str(KIT/'scripts/m1_desktop.sh') in file.read_text()
    report['desktop'].append(str(file))
assert len(report['desktop'])>=5
report['disk_free_GiB']=shutil.disk_usage(KIT).free/1024**3
assert report['disk_free_GiB']>=20,'disk_space_below_20_GiB'
report['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,memory.used,driver_version','--format=csv'],text=True).strip()
report['network_routes']=json.loads(subprocess.check_output(['ip','-j','-4','route'],text=True))
report['rustdesk_active']=subprocess.run(['systemctl','is-active','--quiet','rustdesk']).returncode==0
assert report['rustdesk_active'],'RustDesk is unavailable'
report['motion_config']=json.loads((KIT/'configs/physical_shadow.json').read_text())
assert report['motion_config']['allow_closed_loop'] is False
report['status']='PASS'
Path(sys.argv[1]).write_text(json.dumps(report,indent=2)+'\n')
print('PASS: environment, model SHA-256, imports, configuration, desktop, disk and RustDesk')
