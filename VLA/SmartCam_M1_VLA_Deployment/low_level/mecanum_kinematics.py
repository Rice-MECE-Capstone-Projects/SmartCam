"""MentorPi M1 signed port-speed convention, with SI body motion."""
from dataclasses import dataclass
import math


def vector(values, size):
    try:
        values = tuple(values)
        valid = len(values) == size and all(math.isfinite(x) for x in values)
    except TypeError as error:
        raise ValueError("invalid finite vector") from error
    if not valid:
        raise ValueError("invalid finite vector")
    return values


@dataclass(frozen=True)
class Mecanum:
    wheelbase: float
    track: float
    diameter: float

    def __post_init__(self):
        if min(vector((self.wheelbase, self.track, self.diameter), 3)) <= 0:
            raise ValueError("invalid wheel geometry")

    def inverse(self, body, max_rps=None):
        """Return vendor-signed RPS in port order 1 LF, 2 LR, 3 RF, 4 RR."""
        x, y, w = vector(body, 3)
        p = w * (self.wheelbase + self.track) / 2
        c = math.pi * self.diameter
        wheels = (-(x-y-p)/c, -(x+y-p)/c, (x+y+p)/c, (x-y+p)/c)
        if max_rps is None:
            return wheels
        if not math.isfinite(max_rps) or max_rps <= 0:
            raise ValueError("invalid wheel rate limit")
        scale = max(1., max(map(abs, wheels)) / max_rps)
        return tuple(v/scale for v in wheels)

    def forward(self, port_rps):
        """Use independently sampled wheel RPS when estimating actual motion."""
        a, b, c, d = vector(port_rps, 4)
        s = math.pi*self.diameter/4
        return s*(-a-b+c+d), s*(a-b+c-d), s*(a+b+c+d)/((self.wheelbase+self.track)/2)
