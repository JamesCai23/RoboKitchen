"""EN26 clock and task bindings for the original robot tool dispatcher."""
import math
import time
from pathlib import Path

from robokitchen.harness.control import Episode, InvalidCommand
from robokitchen.harness.runtime import interact
from .metrics import PROTOCOL, settings, time_report, outcome
from .observation import ObservationCamera, POSE, PROFILES, save_pose
from .registry import ROOT, resolve, check, public_text, read


class Preparation:
    """The host supplies reference media out-of-band and opens the action channel after reset."""
    def __init__(self, task, mode, *, workspace=ROOT, profile="full"):
        check(profile in PROFILES, "invalid sensor profile")
        self.profile = profile
        self.reference = None
        self.root = Path(workspace)
        self.task = task
        self.mode = mode
        self.row = resolve(workspace, [task])[task]
        self.budget = settings(task, mode)
        self.text = public_text(self.row, workspace)
        self.started = None

    def evaluation_contract(self):
        """Apply trial pacing in memory, retaining the original development record."""
        contract = read(self.root / self.row["paths"]["contract"])
        timing = contract["timing"]
        timing["rtf"] = list(PROTOCOL["live_rtf"]) if self.mode == "live" else None
        for key in ("peak_lag_ms_lt", "mean_lag_ms_lt"):
            timing.pop(key, None)
        timing.update(mode=self.mode, review_s=self.budget["review_s"],
                      simulation_s=self.budget["simulation_s"], inference_s=self.budget["inference_s"],
                      execution_rate=PROTOCOL["execution_rate"])
        return contract

    def open(self):
        check(self.started is None, "review cannot restart")
        self.started = time.monotonic()
        return {"instructions": self.text, "review_s": self.budget["review_s"],
                "simulation_s": self.budget["simulation_s"], "inference_s": self.budget["inference_s"],
                "mode": self.mode, "sensors": list(PROFILES[self.profile]), "reference": self.reference,
                "release_s": self.row["release_s"], "execution_rate": PROTOCOL["execution_rate"]}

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
        super().__init__(env, ObservationCamera(camera, prep.profile), root, spec, opts, measure)
        self.waiting = 0.
        self.pace_origin = None
        self.active_s = 0.
        self.requests = 0

    def begin_motion(self):
        self.pace_origin = (self.t, self.clock())

    def end_motion(self):
        if self.pace_origin is not None:
            self.active_s += self.clock() - self.pace_origin[1]
            self.pace_origin = None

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
            if self.inference_s >= self.budget["inference_s"]:
                self.inference_s = float(self.budget["inference_s"])
                self.stop("inference")

    def tick(self, row=None, *, settle=False):
        if self.reason:
            self.stop(self.reason)
        if len(self.rows)-1 >= self.spec["max_steps"]:
            self.stop("simulation")
        if self.clock() >= self.options["timeout"]:
            self.stop("watchdog")
        if not self.live:
            # Start a new paced interval after each pause. Never replay the paused time.
            if self.pace_origin is None:
                self.begin_motion()
            sim0, wall0 = self.pace_origin
            due = wall0 + (self.t - sim0) + 1 / self.hz
            time.sleep(max(0., due - self.clock()))
        super().tick(row, settle=settle)

    def catch_up(self):
        # A late request cannot earn motion or cooking time beyond the inference cutoff.
        if self.reason:
            self.stop(self.reason)
        if self.live:
            due = self.clock()
            if self.waiting is not None:
                due = min(due, self.waiting+self.budget["inference_s"]-self.inference_s)
            due = min(due, self.spec["max_steps"] / self.hz)
            while len(self.rows) / self.hz <= due:
                self.tick()
        self.meter()
        if len(self.rows)-1 >= self.spec["max_steps"]:
            self.stop("simulation")

    def call(self, uid, name, args):
        self.requests += 1
        self.catch_up()
        self.waiting = None
        try:
            if name == "step":
                if (isinstance(args, dict) and isinstance(args.get("actions"), list)
                        and len(args["actions"]) > self.spec["max_steps"] - (len(self.rows)-1)):
                    raise InvalidCommand("Batch exceeds remaining simulation time")
                if not self.live:
                    self.begin_motion()
            reply = super().call(uid, name, args)
            if "remaining_steps" in reply:
                reply["remaining_steps"] = self.spec["max_steps"] - (len(self.rows)-1)
                reply["remaining_inference_s"] = max(0., self.budget["inference_s"] - self.inference_s)
                allowed = (*POSE, "time_s", "remaining_steps", "remaining_inference_s", "camera")
                reply = {key: value for key, value in reply.items() if key in allowed}
                if name == "get_scene_state":
                    reply["proprioception"] = save_pose(self.root, len(self.calls), reply)
            return reply
        finally:
            self.end_motion()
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
            finally:
                self.end_motion()
        wall = self.clock()
        result = dict(status=status, cause=self.reason or ("watchdog" if status=="timeout" else None),
                      protocol=PROTOCOL["version"], sensors=self.prep.profile,
                      video=self.prep.reference is not None, robot_calls=self.requests,
                      coverage=self.prep.reference["coverage"] if self.prep.reference else None,
                      camera_reads=sum("camera" in x for x in self.calls),
                      task=self.prep.task, revision=self.prep.row["revision"], mode=self.prep.mode,
                      review_s=self.prep.elapsed, simulation_s=self.t, wall_s=wall,
                      inference_s=self.inference_s, decision=None)
        result.update(time_report(self.prep.task, self.prep.mode, simulation_s=self.t,
                                  wall_s=wall, inference_s=self.inference_s))
        if not self.live:
            result["motion_wall_s"] = self.active_s
            result["motion_rtf"] = self.t / self.active_s if self.active_s else None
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
