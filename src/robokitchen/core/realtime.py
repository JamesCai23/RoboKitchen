"""Single simulation owner, independent display rate and bounded background work."""

from threading import Condition, Thread


class Cadence:
    """Consume all simulation debt. Only obsolete display requests can be skipped."""

    def __init__(self, now, hz=60, display_hz=20, batch=3):
        if not 0 < display_hz <= hz or batch < 1:
            raise ValueError("Invalid rates or step budget")
        self.hz, self.display_hz, self.batch = hz, display_hz, batch
        self.skipped = 0
        self.restart(now)

    def restart(self, now):
        self.start = now
        self.ticks = self.slot = 0

    def due(self, now):
        elapsed = max(now - self.start, 0)
        steps = min(self.batch, int(elapsed * self.hz + 1e-8) - self.ticks)
        self.ticks += steps
        current = int(elapsed * self.display_hz + 1e-8)
        draw = current >= self.slot
        if draw:
            self.skipped += current - self.slot
            self.slot = current + 1
        return steps, draw

    def lag(self, now):
        return max(0.0, now - self.start - self.ticks / self.hz)

    def delay(self, now):
        tick = min(self.slot / self.display_hz, (self.ticks + self.batch) / self.hz)
        return max(0.0, self.start + tick - now)


class Latest:
    """One job running, at most one waiting. Only submit detached snapshots."""

    def __init__(self, consume):
        self.consume = consume
        self.ready = Condition()
        self.pending = self.error = None
        self.closed = False
        self.dropped = 0
        self.thread = Thread(target=self._run, daemon=True)
        self.thread.start()

    def check(self):
        if self.error:
            raise RuntimeError("Background worker failed") from self.error

    def submit(self, *args):
        with self.ready:
            self.check()
            if self.closed:
                raise RuntimeError("Worker closed")
            self.dropped += self.pending is not None
            self.pending = args
            self.ready.notify()

    def _run(self):
        while True:
            with self.ready:
                self.ready.wait_for(lambda: self.closed or self.pending is not None)
                if self.pending is None:
                    return
                args, self.pending = self.pending, None
            try:
                self.consume(*args)
            except BaseException as exc:
                with self.ready:
                    self.error = exc
                return

    def close(self):
        with self.ready:
            self.closed = True
            self.ready.notify()
        self.thread.join()
        self.check()
