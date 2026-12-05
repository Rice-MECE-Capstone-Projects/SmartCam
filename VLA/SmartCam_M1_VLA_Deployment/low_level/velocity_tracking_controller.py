"""PI compensation for independently measured chassis velocity."""
from .pose_pid_controller import Limits, ZERO, limit
from .mecanum_kinematics import vector


class VelocityPI:
    def __init__(self, bounds=Limits(), kp=.20, ki=.12):
        self.bounds,self.kp,self.ki=bounds,kp,ki
        self.reset()

    def reset(self):
        self.integral=self.previous=ZERO

    def step(self, reference, measured, dt):
        try:
            reference=vector(reference,3)
            measured=vector(measured,3)
            if not 0 < dt <= .5:
                raise ValueError("invalid control cadence")
        except ValueError:
            self.reset()
            raise
        if not any(reference):
            self.reset()
            return ZERO
        error=tuple(a-b for a,b in zip(reference,measured,strict=True))
        trial=tuple(max(-.15,min(.15,x+e*dt)) for x,e in zip(self.integral,error,strict=True))
        raw=tuple(r+self.kp*e+self.ki*i for r,e,i in zip(reference,error,trial,strict=True))
        self.previous=limit(raw,self.previous,dt,self.bounds)
        if max(abs(x-y) for x,y in zip(raw,self.previous,strict=True)) < 1e-6:
            self.integral=trial
        return self.previous
