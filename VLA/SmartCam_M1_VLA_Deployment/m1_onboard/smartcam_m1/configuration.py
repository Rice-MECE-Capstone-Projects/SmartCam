"""One validated YAML contract for onboard and workstation programs; SI units."""
import copy
import math
from pathlib import Path
import yaml

RANGES = {
    'experiment.duration_s': (.05,20.,'s'), 'experiment.inference_hz': (1.,8.,'Hz'),
    'experiment.control_hz': (10.,50.,'Hz'), 'limits.forward_m_s': (.001,.08,'m/s'),
    'limits.yaw_rad_s': (.001,.25,'rad/s'), 'limits.acceleration_m_s2': (.01,.55,'m/s^2'),
    'limits.yaw_acceleration_rad_s2': (.01,2.,'rad/s^2'),
    'safety.freshness_ms': (50.,500.,'ms'), 'safety.lease_ms': (20.,250.,'ms'),
    'safety.min_clearance_m': (.60,10.,'m'), 'safety.pair_skew_ms': (1.,150.,'ms'),
    'goal.distance_m': (.60,2.,'m'), 'goal.slow_distance_m': (.61,3.,'m'),
    'goal.yaw_tolerance_rad': (.001,.35,'rad'), 'goal.dwell_s': (2.,5.,'s'),
    'recording.fps': (1.,15.,'Hz'), 'recording.minimum_free_gib': (20.,1000.,'GiB'),
    'recording.queue_frames': (1,4,'frames'), 'imu.bias_rad_s': (-.15,.15,'rad/s'),
    'runtime.lidar_forward_deg': (-360.,360.,'degrees'),
}

def value(config, key):
    for part in key.split('.'): config=config[part]
    return config

def validate(config):
    # Earlier saved runtime-v1 files safely retain the original rejection policy.
    config.setdefault('action_processing',{'limit_strategy':'reject'})
    if config['schema']!='smartcam_m1.runtime.v1':raise ValueError('Unsupported parameter schema')
    if config['active_task'] not in ('door','chair'):raise ValueError('Invalid active task')
    if config['action_processing']['limit_strategy'] not in ('reject','project'):raise ValueError('Invalid action limit strategy')
    for key,(low,high,unit) in RANGES.items():
        v=value(config,key)
        if type(v) not in (int,float) or not math.isfinite(v) or not low<=v<=high:
            raise ValueError(f'{key} requires [{low},{high}] {unit}')
    for group,maximum in [('kp',5.),('ki',1.),('kd',2.)]:
        vector=config['pid'][group]
        if len(vector)!=3 or not all(type(x) in (int,float) and math.isfinite(x) and 0<=x<=maximum for x in vector):
            raise ValueError(f'pid.{group} requires three finite gains in [0,{maximum}]')
    for task,entry in config['task_profiles'].items():
        if task not in ('door','chair') or entry['instruction']!=f'Move to the {task}.':raise ValueError('Task instruction mismatch')
        expected='CHECKPOINT_MANIFEST_DOOR_6000.json' if task=='door' else 'CHECKPOINT_MANIFEST_FORMAL_3000.json'
        if entry['manifest']!=expected:raise ValueError('Frozen manifest mismatch')
        if entry['checkpoint'] is not None and (not isinstance(entry['checkpoint'],str) or not Path(entry['checkpoint']).is_absolute()):
            raise ValueError('Checkpoint override must be an absolute workstation path or null for the pinned default')
    if set(config['task_profiles'])!={'door','chair'}:raise ValueError('Both task profiles required')
    if config['topics']['rf2o'] in ('/odom','/odom_raw') or config['topics']['command']!='/controller/cmd_vel':
        raise ValueError('Independent RF2O and stock controller interface required')
    for topic in config['topics'].values():
        if not isinstance(topic,str) or not topic.startswith('/') or any(c.isspace() for c in topic):raise ValueError('Invalid topic')
    if config['goal']['slow_distance_m']<=config['goal']['distance_m']:raise ValueError('Slow distance must exceed stop distance')
    if type(config['imu']['bias_verified']) is not bool or type(config['recording']['enabled']) is not bool:raise ValueError('Boolean parameter required')
    if not config['recording']['enabled']:raise ValueError('Experiment recording must remain enabled')
    if type(config['recording']['queue_frames']) is not int:raise ValueError('Recording queue must be an integer')
    if config['safety']['lease_ms']<2000/config['experiment']['control_hz']:raise ValueError('Lease must cover at least two control periods')
    return config

def load(path):
    return validate(yaml.safe_load(Path(path).read_text()))

def update(config, field, new):
    result=copy.deepcopy(config);entry=result
    parts=field.split('.')
    for part in parts[:-1]:entry=entry[part]
    if parts[-1] not in entry:raise ValueError('Unknown parameter')
    entry[parts[-1]]=new
    return validate(result)
