"""A new, timestamped VLA action renews one cadence slot, without dead reckoning state."""
import math

from .mecanum_kinematics import vector
from .pose_pid_controller import rotate, ZERO
from .state_estimator import TTL, wrap


class VLAReference:
    def __init__(self):
        self.last_sequence = -1
        self.cancel()

    def cancel(self):
        self.reference = None
        self.expiry = 0

    def update(self, action, pose, stamp, now, sequence, slot=.25):
        self.cancel()
        vx,w=vector(action,2)
        x,y,yaw=vector(pose,3)
        if (type(sequence) is not int or sequence<=self.last_sequence or not 0<=now-stamp<TTL
                or not 0<slot<=.25 or not 0<=vx<=.15 or abs(w)>.6):
            raise ValueError("invalid VLA reference")
        self.last_sequence=sequence
        if not vx and not w:
            return None
        self.expiry=min(stamp+TTL,now+round(slot*1e9))
        dt=(self.expiry-now)/1e9
        dx,dy=(vx*dt,0.) if abs(w)<1e-8 else (vx/w*math.sin(w*dt),vx/w*(1-math.cos(w*dt)))
        gx,gy=rotate((dx,dy),yaw)
        self.reference=(x+gx,y+gy,wrap(yaw+w*dt)),(vx,ZERO[1],w)
        return self.reference

    def active(self,now):
        if now>=self.expiry:
            self.cancel()
        return self.reference
