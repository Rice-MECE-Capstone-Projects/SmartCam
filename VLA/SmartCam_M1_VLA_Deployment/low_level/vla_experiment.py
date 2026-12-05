"""Two alternative action adapters for the existing isolated Gazebo supervisor."""
from .pose_pid_controller import Limits, PosePID, ZERO
from .velocity_tracking_controller import VelocityPI
from .vla_reference_generator import VLAReference


class DifferentialComparisonAdapter:
    """Uses measured simulation odometry, with lateral inputs fixed at zero."""
    def __init__(self, mode):
        if mode not in ("velocity_pi","short_pose"):
            raise ValueError("unsupported research adapter")
        self.mode=mode
        bounds=Limits(speed=.15,yaw_rate=.60)
        self.velocity=VelocityPI(bounds)
        self.pose=PosePID(bounds=bounds)
        self.generator=VLAReference()
        self.sequence=0
        self.cancel()

    def cancel(self):
        self.velocity.reset()
        self.pose.cancel()
        self.generator.cancel()
        self.previous=ZERO
        self.deadline=self.last=0

    def step(self, action, state, capture, now):
        try:
            return self._step(action,state,capture,now)
        except ValueError:
            self.cancel()
            raise

    def _step(self, action, state, capture, now):
        self.sequence+=1
        reference=self.generator.update(action,state.pose,capture,now,self.sequence)
        if reference is None:
            self.cancel()
            return [0.,0.]
        self.deadline=self.generator.expiry
        dt=max(.05,min(.25,(now-self.last)/1e9)) if self.last else .25
        self.last=now
        goal,ff=reference
        if self.mode=="velocity_pi":
            out=self.velocity.step(ff,state.velocity,dt)
        else:
            self.pose.set_goal(goal,now-round(dt*1e9),timeout=dt+.26,dwell=.25,tolerance=(0.,0.))
            self.pose.command=self.previous
            # Holonomic lateral terms remain absent from the matched differential drive.
            out=self.pose.step(state,now,feedforward=ff)
        self.previous=(max(0.,min(.15,out[0])),0.,out[2])
        return [self.previous[0],self.previous[2]]

    def expired(self,now):
        return self.deadline and now>=self.deadline
