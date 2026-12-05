"""Bound a valid learned differential reference; never expand approved limits."""
from .common import finite

def constrain(action,config):
    if len(action)!=2 or not finite(action):raise ValueError('action_shape')
    vx,w=action
    # The frozen action contract is forward-only, <=0.15 m/s and <=0.60 rad/s.
    if not 0<=vx<=.15 or abs(w)>.6:raise ValueError('outside_frozen_action_contract')
    limits=config['limits'];factor=max(1.,vx/limits['forward_m_s'],abs(w)/limits['yaw_rad_s'])
    if factor>1 and config['action_processing']['limit_strategy']=='reject':raise ValueError('candidate_limit')
    return [vx/factor,w/factor]
