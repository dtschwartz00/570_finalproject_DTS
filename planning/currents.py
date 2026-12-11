"""Analytic ocean current fields: velocity (u, v) in m/s at position (x, y) and time t.

Fields are defined mathematically so experiments are reproducible and the
planner and the simulator see exactly the same currents.
"""

import math


class UniformCurrent:
    """Constant current everywhere, e.g. a steady cross-current.

    speed: m/s, direction_deg: direction the water flows toward (0 = +x, 90 = +y).
    """

    def __init__(self, speed, direction_deg=90.0):
        a = math.radians(direction_deg)
        self.u, self.v = speed * math.cos(a), speed * math.sin(a)
        self.peak_speed = abs(speed)
        self.name = "uniform"

    def velocity(self, x, y, t):
        return self.u, self.v


class ReversingTide:
    """Spatially uniform current whose strength reverses sinusoidally in time

    w(t) = peak_speed * sin(2 pi t / period + phase) along direction_deg
    With a period comparable to the mission, the best time to cross the
    flow changes during the mission, which is what makes timing matter
    """

    def __init__(self,
                 peak_speed,
                 period_s=1800.0,
                 direction_deg=90.0,
                 phase=0.0):
        a = math.radians(direction_deg)
        self.ex, self.ey = math.cos(a), math.sin(a)
        self.peak_speed = abs(peak_speed)
        self.period = period_s
        self.phase = phase
        self.name = "tide"

    def velocity(self, x, y, t):
        s = self.peak_speed * math.sin(2 * math.pi * t / self.period +
                                       self.phase)
        return s * self.ex, s * self.ey


def make_field(kind, peak_speed, rng=None, direction_deg=90.0):
    """Build a field by name. The tide gets a random phase if rng is given

    direction_deg: direction the current flows toward. The default, 90 deg,
    is across the start-to-dock line (the dock is due +x of the start)
    """
    if kind == "none":
        f = UniformCurrent(0.0)
        f.name = "none"
        return f
    if kind == "uniform":
        return UniformCurrent(peak_speed, direction_deg)
    if kind == "tide":
        phase = 0.0 if rng is None else float(rng.uniform(0, 2 * math.pi))
        return ReversingTide(peak_speed, 1800.0, direction_deg, phase)
    raise ValueError(f"unknown field kind: {kind}")
