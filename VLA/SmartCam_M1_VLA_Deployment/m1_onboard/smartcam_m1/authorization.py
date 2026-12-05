"""Consume one per-run onsite release. Never create a physical approval by default."""
import json
import os
from pathlib import Path
import time
from .common import digest

CHECKS=('identity','independent_estop','onboard_disconnect_stop','single_motion_owner',
        'feedback_axes_tf','imu_axis_bias','clear_workspace','recording_ready','basic_pid')

def consume(path, config):
    return _consume(path, config, CHECKS, 'vla')

def consume_basic(path, config):
    checks=tuple(k for k in CHECKS if k!='basic_pid')+('onsite_operator',)
    # Commission the moving-stop response within the pre-existing 250 ms
    # envelope. The earlier independently verified hardware cutoff and onsite
    # operator remain mandatory; this release cannot run a PID tuning session.
    if config.get('basic_motion',{}).get('mode')=='stop_acceptance':
        checks=tuple(k for k in checks if k!='onboard_disconnect_stop')+('supervised_stop_acceptance',)
        basic=config['basic_motion']
        if (basic['duration_s']>.25 or basic['reference_si'][1:]!=[0.,0.] or
            not 0<basic['reference_si'][0]<=.03 or config['limits']['forward_m_s']>.03):
            raise ValueError('stop_acceptance_reduced_envelope')
        release=_consume(path, config, checks, 'basic_stop_acceptance')
        if release and release['max_duration_s']>.25:raise ValueError('stop_acceptance_duration')
        return release
    return _consume(path, config, checks, 'basic_motion')

def _consume(path, config, checks, purpose):
    if not path:return None
    file=Path(path)
    if not file.exists():return None
    if '.consumed' in file.name:raise ValueError('authorization_already_consumed')
    data=json.loads(file.read_text())
    if data.get('purpose','vla')!=purpose:raise ValueError('authorization_purpose_mismatch')
    if data.get('boot_id')!=Path('/proc/sys/kernel/random/boot_id').read_text().strip():raise ValueError('authorization_from_other_boot')
    if data.get('config_sha256')!=digest(config) or data.get('task')!=config['active_task']:raise ValueError('authorization_config_or_task')
    if not all(data.get('checks',{}).get(k)=='PASS' for k in checks):raise ValueError('physical_acceptance_incomplete')
    if not data.get('operator') or not data.get('session') or not data.get('experiment_id'):raise ValueError('onsite_release_missing')
    if not 0<=time.monotonic_ns()-data['created_mono_ns']<60_000_000_000:raise ValueError('authorization_expired')
    maximum=data['max_duration_s']
    if type(maximum) not in (int,float) or not 0<maximum<=20:raise ValueError('invalid_motion_duration')
    if maximum>.25 and data['checks'].get('continuous_motion_range')!='PASS':raise ValueError('continuous_range_not_accepted')
    if config['action_processing']['limit_strategy']=='project' and data['checks'].get('action_projection')!='PASS':
        raise ValueError('reference_projection_not_accepted_onsite')
    if data.get('isolated_test'):
        if (os.environ.get('SMARTCAM_INDOOR_NETNS')!=os.readlink('/proc/self/ns/net') or
            os.environ.get('SMARTCAM_INDOOR_NETNS')==os.environ.get('SMARTCAM_INDOOR_HOST_NETNS')):
            raise ValueError('test_release_outside_private_namespace')
    # Atomic rename consumes the approval; a service restart cannot reuse it.
    ledger=Path(config['runtime']['directory'])/'consumed_sessions';ledger.mkdir(parents=True,exist_ok=True)
    import uuid
    session=str(uuid.UUID(data['session']))
    consumed=file.with_name(file.name+'.consumed.'+session)
    if consumed.exists():raise ValueError('authorization_already_consumed')
    with (ledger/session).open('x') as stream:stream.write(data['experiment_id'])
    file.rename(consumed)
    return data
