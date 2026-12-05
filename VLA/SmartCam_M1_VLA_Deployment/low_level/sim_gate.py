"""Final scan-based 2D swept footprint gate. Valid only for the simulator."""
import math
from .mecanum_kinematics import vector
from .state_estimator import TTL


def guard(command, particles, scan_age, receipt_age, now_age, radius=.23):
    vx,vy,w = vector(command,3)
    if max(scan_age,receipt_age,now_age)>TTL or min(scan_age,receipt_age,now_age)<0:
        return "stale_scan_or_state"
    if len(particles)<90:
        return "invalid_scan_coverage"
    if math.hypot(vx,vy)>.18001 or abs(w)>.60001:
        return "command_bounds"
    horizon=.5
    for i in range(6):
        t=horizon*i/5
        if abs(w)<1e-8:
            dx,dy=vx*t,vy*t
        else:
            s,c=math.sin(w*t),1-math.cos(w*t)
            dx,dy=(vx*s-vy*c)/w,(vx*c+vy*s)/w
        if any((x-dx)**2+(y-dy)**2 < radius**2 for x,y in particles):
            return "swept_clearance"
    return None
