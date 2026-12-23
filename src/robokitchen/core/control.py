"""Control time in simulation ticks, wall latency in monotonic seconds."""

from collections import deque
from math import ceil, isfinite
from queue import SimpleQueue
from time import monotonic, sleep

from .realtime import Latest


class Control:
    """One owner applies actions. A policy thread only sees detached observations."""

    def __init__(self, policy, hz, mode, latency_ms=0, *, now=monotonic, wait=sleep):
        if mode not in ("offline", "latency", "realtime") or hz <= 0:
            raise ValueError("Invalid timing configuration")
        if (
            not isfinite(latency_ms)
            or latency_ms < 0
            or (latency_ms and mode != "latency")
        ):
            raise ValueError("Supply nonnegative delay only with latency mode")
        self.mode, self.hz, self.delay = mode, hz, ceil(latency_ms * hz / 1000)
        self.latency_ms = latency_ms
        self.policy, self.now, self.wait = policy, now, wait
        self.pending = deque()
        self.results = SimpleQueue()
        self.worker = Latest(self._infer) if mode == "realtime" else None
        self.rows = []
        self.start = None
        self.end = None

    def _infer(self, tick, obs):
        start = self.now()
        action = self.policy(obs)
        self.results.put((tick, start, self.now(), action))

    def _collect(self):
        while not self.results.empty():
            index, start, stop, value = self.results.get()
            self.rows[index].update(
                infer_s=start - self.start, ready_s=stop - self.start
            )
            self.pending.append((index, value))

    def action(self, obs, fallback):
        if self.start is None:
            self.start = self.now()
        tick = len(self.rows)
        row = dict(
            tick=tick, sample_s=self.now() - self.start, applied=None, discarded=[]
        )
        self.rows.append(row)
        if not self.worker:
            self._infer(tick, obs)
        self._collect()
        if self.worker:
            self.worker.submit(tick, obs)
        action = fallback
        while self.pending and self.pending[0][0] + self.delay <= tick:
            index, value = self.pending.popleft()
            if row["applied"] is not None:
                row["discarded"].append(row["applied"])
            row["applied"] = index
            action = value
        row["dispatch_s"] = self.now() - self.start
        return action

    def pace(self, fraction):
        """Pace long control periods at intermediate physics boundaries."""
        if self.worker:
            target = (len(self.rows) - 1 + fraction) / self.hz
            start = self.now()
            delay = target - (start - self.start)
            if delay > 0:
                self.wait(delay)
                row = self.rows[-1]
                row["paced_s"] = row.get("paced_s", 0.0) + self.now() - start

    def advance(self):
        target = len(self.rows) / self.hz
        self.rows[-1]["finish_s"] = self.now() - self.start
        if self.worker:
            delay = target - (self.now() - self.start)
            if delay > 0:
                self.wait(delay)
        self.end = self.now() - self.start
        self.rows[-1]["wall_s"] = self.end

    def close(self):
        if self.worker:
            self.worker.close()
            # Log the final inference without applying it beyond the episode.
            self._collect()

    def trace(self):
        return dict(
            mode=self.mode,
            hz=self.hz,
            latency_ms=self.latency_ms,
            dropped_observations=self.worker.dropped if self.worker else 0,
            samples=self.rows,
        )
