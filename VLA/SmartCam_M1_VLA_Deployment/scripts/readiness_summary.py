import json
from pathlib import Path
import sys

root=Path(sys.argv[1]);failed=int(sys.argv[2])
pending=['M1 reboot SSH identity/address and live sensor discovery',
         'Reapply UDP-only profile to original controller processes after motor inhibition; verify exact one subscriber',
         'Onboard stop watchdog installation, independent E-stop and communication-loss stopping',
         'RF2O/IMU physical axis and distance validation; fresh RGB-D/CameraInfo and base_footprint TF',
         'Exclusive motion ownership, clear workspace and per-run onsite authorization',
         'Continuous physical mode remains disabled; recorded RGB gaps exceed the 500 ms budget',
         'Door localization and reliable Chair detection/goal success remain unqualified']
experiments={}
for task in ('door','chair'):
    path=root/f'{task}-20s/experiment_summary.json'
    experiments[task]=json.loads(path.read_text()) if path.exists() else {'stop_reason':'missing_results'}
report=dict(status='FAIL' if failed else 'OFFLINE_VALIDATED',software_checks_passed=not bool(failed),
            physical_motion_ready=False,continuous_physical_enabled=False,experiments=experiments,
            physical_validation_pending=pending)
report['uninterrupted_sensor_window']='FAIL' if any(s.get('sensor_freshness_stop',True) for s in experiments.values()) else 'PASS'
(root/'readiness.json').write_text(json.dumps(report,indent=2)+'\n')
(root/'TOMORROW_READY_REPORT.md').write_text('# Tomorrow readiness\n\n'
    +'Status: '+report['status']+'. Physical motion: PHYSICAL_VALIDATION_PENDING.\n\n'
    +'Requirement | Implementation Path | Verification Method | Actual Result | Evidence File | Status | Remaining Action\n'
    +'--- | --- | --- | --- | --- | --- | ---\n'
    +'Workstation preparation | verify_tomorrow_ready.sh | Actual CUDA, ROS DDS, desktop and export | '+report['status']
    +' | verification.log; inventory.json | '+('FAIL' if failed else 'PASS')+' | Inspect pending physical checks\n'
    +'Uninterrupted 20 s sensor validity | ContinuousControl | Actual recorded input freshness | '
    +report['uninterrupted_sensor_window']+' | */control_trace.csv | '+report['uninterrupted_sensor_window']
    +' | Obtain a fresh qualifying sensor window; retain 500 ms limit\n'
    +'Physical readiness | Existing onsite gates | Hardware test required | DISARMED | readiness.json | PHYSICAL_VALIDATION_PENDING | '
    +'; '.join(pending)+'\n')
print(json.dumps(dict(status=report['status'],physical_motion_ready=False,evidence=str(root)),indent=2))
