"""EN26 clock and task bindings for the original robot tool dispatcher."""
import math
import time

from robokitchen.harness.control import Episode
from robokitchen.harness.runtime import interact
from .metrics import settings, time_report, outcome
from .registry import ROOT, resolve, check, public_text


class Preparation:
    """The host supplies reference media out-of-band and opens the action channel after reset."""
    def __init__(self, task, mode, *, workspace=ROOT):
        self.root = workspace
        self.task = task
        self.mode = mode
        self.row = resolve(workspace, [task])[task]
        self.budget = settings(task, mode)
        self.text = public_text(self.row, workspace)
        self.started = None

    def open(self):
        check(self.started is None, "review cannot restart")
        self.started = time.monotonic()
        return {"instructions": self.text, "review_s": self.budget["review_s"],
                "simulation_s": self.budget["simulation_s"], "inference_s": self.budget["inference_s"],
                "mode": self.mode}

    def end(self):
        check(self.started is not None and not hasattr(self, "elapsed"), "review not active")
        self.elapsed = time.monotonic()-self.started
        check(0 <= self.elapsed <= self.budget["review_s"], "review expired")

    def bind(self, env, camera, root, measure, *, task, kitchen, revision):
        check(hasattr(self, "elapsed") and 0 <= self.elapsed <= self.budget["review_s"], "review missing")
        check(not hasattr(self, "bound"), "episode already bound")
        check((task, kitchen, revision) == (self.task, self.row["kitchen"], self.row["revision"]),
              "reset does not match the reviewed task")
        check(resolve(self.root, [task])[task] == self.row, "selection changed during review")
        self.bound = True
        return Session(self, env, camera, root, measure)


class Session(Episode):
    """Keep the original joint validation, tools and 60 Hz physical stepping in both modes."""
    def __init__(self, prep, env, camera, root, measure):
        self.prep = prep
        self.budget = prep.budget
        self.inference_s = 0.
        self.reason = None
        live = self.budget["advance_during_deliberation"]
        seconds = self.budget["simulation_s"]
        spec = dict(control_hz=20, max_steps=20*seconds, max_calls=1000000)
        opts = dict(timing="realtime" if live else "paused", latency_ms=0,
                    timeout=math.ceil(seconds/0.9)+self.budget["inference_s"]+60)
        super().__init__(env, camera, root, spec, opts, measure)
        self.waiting = 0.

    def stop(self, reason):
        self.reason = reason
        raise TimeoutError(reason)

    def meter(self):
        if self.reason:
            self.stop(self.reason)
        if self.waiting is not None:
            now = self.clock()
            self.inference_s += now - self.waiting
            self.waiting = now
            if self.inference_s > self.budget["inference_s"]:
                self.stop("inference")

    def tick(self, row=None, *, settle=False):
        if self.reason:
            self.stop(self.reason)
        if len(self.rows)-1 >= self.spec["max_steps"]:
            self.stop("simulation")
        if self.clock() >= self.options["timeout"]:
            self.stop("watchdog")
        super().tick(row, settle=settle)

    def catch_up(self):
        # A late request cannot earn motion or cooking time beyond the inference cutoff.
        if self.live:
            due = self.clock()
            if self.waiting is not None:
                due = min(due, self.waiting+self.budget["inference_s"]-self.inference_s)
            while self.t + 1/self.hz <= due:
                self.tick()
        self.meter()

    def call(self, uid, name, args):
        self.catch_up()
        self.waiting = None
        try:
            reply = super().call(uid, name, args)
            if "remaining_steps" in reply:
                reply["remaining_steps"] = self.spec["max_steps"] - (len(self.rows)-1)
            return reply
        finally:
            if not self.done:
                self.waiting = self.clock()

    def run(self, channel, judge):
        """Trusted judge observes only the captured ticks. No messages or scores go back to policy."""
        status = interact(channel, self)
        self.waiting = None
        if status == "done":
            try:
                # Keep simulating under the last joint command, without forcing release.
                for _ in range(math.ceil(self.prep.row["release_s"]*self.hz)):
                    self.tick(settle=True)
            except TimeoutError:
                status = "timeout"
        wall = self.clock()
        result = dict(status=status, cause=self.reason or ("watchdog" if status=="timeout" else None),
                      task=self.prep.task, revision=self.prep.row["revision"], mode=self.prep.mode,
                      review_s=self.prep.elapsed, simulation_s=self.t, wall_s=wall,
                      inference_s=self.inference_s, decision=None)
        result.update(time_report(self.prep.task, self.prep.mode, simulation_s=self.t,
                                  wall_s=wall, inference_s=self.inference_s))
        if self.live and len(self.rows)>1:
            lag = [max(0, r["wall_s"]-r["tick"]/self.hz)*1000 for r in self.rows[1:]]
            result.update(mean_lag_ms=sum(lag)/len(lag), peak_lag_ms=max(lag))
        if (status not in {"done","timeout"} or result["cause"] == "watchdog"
                or result["rtf_in_band"] is False):
            return result
        verdict = judge(self.prep.row, tuple(self.rows))
        if verdict is not None:
            result["decision"] = outcome(self.prep.task, success=verdict["success"],
                                         witnesses=verdict["witnesses"], timeout=status=="timeout")
        return result
