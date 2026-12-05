"""Feedback tracking in odom with body-frame commands for the isolated simulator."""
from dataclasses import dataclass
import math

from .mecanum_kinematics import vector
from .state_estimator import TTL, wrap

ZERO = (0., 0., 0.)


def rotate(pair, yaw):
    x, y = pair
    c, s = math.cos(yaw), math.sin(yaw)
    return c*x-s*y, s*x+c*y


@dataclass(frozen=True)
class Limits:
    speed: float = .18
    yaw_rate: float = .6
    acceleration: float = .55
    yaw_acceleration: float = 2.


def limit(command, previous, dt, bounds):
    x, y, z = vector(command, 3)
    scale = max(1., math.hypot(x,y)/bounds.speed, abs(z)/bounds.yaw_rate)
    target = x/scale, y/scale, z/scale
    error = tuple(v-p for v,p in zip(target,previous,strict=True))
    factor = max(1., math.hypot(*error[:2])/(bounds.acceleration*dt), abs(error[2])/(bounds.yaw_acceleration*dt))
    return tuple(p+d/factor for p,d in zip(previous,error,strict=True))


class PosePID:
    def __init__(self, kp=(1.7,1.7,2.7), ki=(.13,.13,.12), kd=(.24,.24,.30), bounds=Limits()):
        self.kp,self.ki,self.kd=tuple(kp),tuple(ki),tuple(kd)
        self.bounds=bounds
        self.cancel()

    def cancel(self):
        self.goal = None
        self.command = self.integral = self.derivative = ZERO
        self.since = None
        self.settled = False

    def set_goal(self, pose, now, timeout, relative_to=None, dwell=2., tolerance=(.022, math.radians(2.5))):
        if timeout <= 0 or dwell < 0:
            raise ValueError("invalid goal timing")
        pose = vector(pose,3)
        if relative_to is not None:
            x,y,yaw = vector(relative_to,3)
            dx,dy = rotate(pose[:2],yaw)
            pose = x+dx,y+dy,wrap(yaw+pose[2])
        self.cancel()
        self.goal,self.last,self.until,self.dwell=pose,now,now+round(timeout*1e9),dwell
        self.tolerance=vector(tolerance,2)

    def step(self, state, now, feedforward=ZERO, settling_velocity=None):
        if self.goal is None or self.settled:
            return ZERO
        if self.last >= now or now >= self.until or not 0 <= now-state.stamp <= TTL:
            self.cancel()
            raise ValueError("feedback or goal expired")
        dt=(now-self.last)/1e9
        if dt > .5:
            self.cancel()
            raise ValueError("controller cadence exceeded")
        self.last=now
        try:
            x,y,yaw=vector(state.pose,3)
            vx,vy,w=vector(state.velocity,3)
            feedforward=vector(feedforward,3)
            still=vector(settling_velocity,3) if settling_velocity is not None else (vx,vy,w)
        except ValueError:
            self.cancel()
            raise
        err=self.goal[0]-x,self.goal[1]-y,wrap(self.goal[2]-yaw)
        world_velocity=(*rotate((vx,vy),yaw),w)
        self.derivative=tuple((d*.08-v*dt)/(.08+dt) for d,v in zip(self.derivative,world_velocity,strict=True))
        target_reached=math.hypot(*err[:2]) <= self.tolerance[0] and abs(err[2]) <= self.tolerance[1]
        stopped=math.hypot(*still[:2]) <= .015 and abs(still[2]) <= .04
        if target_reached:
            self.command=self.integral=ZERO
            self.since=(self.since if self.since is not None else now) if stopped else None
            self.settled=self.since is not None and now-self.since>=self.dwell*1e9
            return ZERO
        self.since=None
        proposed=tuple(max(-.25,min(.25,i+e*dt)) for i,e in zip(self.integral,err,strict=True))
        world=tuple(p*e+i*q+d*v for p,i,d,e,q,v in zip(self.kp,self.ki,self.kd,err,proposed,self.derivative,strict=True))
        bx,by=rotate(world[:2],-yaw)
        raw=tuple(a+b for a,b in zip((bx,by,world[2]),feedforward,strict=True))
        self.command=limit(raw,self.command,dt,self.bounds)
        if max(abs(a-b) for a,b in zip(raw,self.command,strict=True)) < 1e-6:
            self.integral=proposed
        return self.command
