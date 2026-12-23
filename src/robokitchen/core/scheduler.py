"""Fixed clock with ordered, deterministic phases. No backend dependencies."""

from enum import IntEnum


class Phase(IntEnum):
    CONTROL = 10
    PHYSICS = 20
    EXCHANGE = 30
    OBSERVE = 40
    AUDIO = 50


class Scheduler:
    def __init__(self, hz):
        if type(hz) is not int or hz <= 0:
            raise ValueError("Expected positive integer Hz")
        self.hz = hz
        self.dt = 1.0 / hz
        self.subtick = 0
        self._rate = None
        self._steps = {}
        self._plan = None

    def register(self, phase: Phase, name, step):
        if self._plan is not None:
            raise RuntimeError("Clock already running")
        if not name or name in self._steps or not callable(step):
            raise ValueError("Invalid or duplicate system")
        self._steps[name] = (Phase(phase), step)

    def physics_sample(self, hz):
        if type(hz) is not int or hz < self.hz or hz % self.hz:
            raise ValueError(f"Expected an integer multiple of {self.hz} Hz")
        if self.subtick and hz != self._rate:
            raise ValueError("Cannot change sampling rate mid-step")
        self._rate = hz
        self.subtick = (self.subtick + 1) % (hz // self.hz)
        return self.subtick == 0

    def advance(self, frame):
        if self._plan is None:
            self._plan = tuple(sorted(self._steps.values(), key=lambda x: x[0]))
        for _, step in self._plan:
            step(frame)
