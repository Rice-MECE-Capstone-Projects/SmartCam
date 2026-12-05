"""Read-only measured stopping check, independent of RGB and published velocity."""
import math

class StopObservation:
    def __init__(self):
        self.last=0;self.since=None;self.confirmed=False;self.samples=0
    def offer(self,sensor,now_ros_ns):
        if not sensor or not sensor.get('motion_feedback_valid'):
            self.since=None;self.confirmed=False;return False
        native=sensor['odom_ns']
        if not all(type(sensor.get(k)) is int and 0<=now_ros_ns-sensor[k]<=500_000_000 for k in ('odom_ns','imu_ns')):
            self.since=None;self.confirmed=False;return False
        if native<=self.last:return self.confirmed
        if native-self.last>500_000_000:self.since=None
        self.last=native;self.samples+=1
        vx,vy,omega=sensor['velocity']
        still=math.isfinite(vx) and math.isfinite(vy) and math.isfinite(omega) and math.hypot(vx,vy)<=.015 and abs(omega)<=.04
        self.since=(self.since if self.since is not None else native) if still else None
        self.confirmed=self.since is not None and native-self.since>=2_000_000_000
        return self.confirmed
