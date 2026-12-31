"""EN26 clock and task bindings for the original robot tool dispatcher."""
import math
import select
import socket
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event
import time
from pathlib import Path

from robokitchen.harness.control import Episode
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
                      simulation_budget_s=self.budget["simulation_budget_s"], wall_budget_s=self.budget["wall_budget_s"],
                      execution_rate=PROTOCOL["execution_rate"])
        return contract

    def open(self):
        check(self.started is None, "review cannot restart")
        self.started = time.monotonic()
        return {"instructions": self.text, "review_s": self.budget["review_s"],
                "simulation_budget_s": self.budget["simulation_budget_s"], "wall_budget_s": self.budget["wall_budget_s"],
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
        check(self.budget == settings(self.task, self.mode), "budget changed during review")
        self.bound = True
        return Session(self, env, camera, root, measure)


class _Inbound:
    """Timestamp one complete request while the main thread runs physics."""
    def __init__(self, channel, session):
        self.channel = channel
        self.session = session
        self.received = None
        self.reader, self.notify = socket.socketpair()
        self.stopping = Event()
        self.worker = ThreadPoolExecutor(max_workers=1)

    def close(self):
        self.stopping.set()
        self.worker.shutdown(wait=True)
        self.reader.close()
        self.notify.close()

    def fileno(self):
        return self.reader.fileno()

    def sendall(self, data):
        # Limit transport stalls by the same control deadline. The
        # receiver never touches simulator state or computes a budget.
        left = self.session.limit - self.session.clock()
        if left <= 0:
            self.session.stop("wall")
        previous = self.channel.gettimeout()
        try:
            self.channel.settimeout(left if previous is None else min(left, previous))
            self.channel.sendall(data)
        finally:
            self.channel.settimeout(previous)
        if not self.session.done:
            # A request may already be readable. Timestamp it before
            # scheduling physics or a reader for a fragmented request.
            first = b""
            if select.select([self.channel], [], [], 0)[0]:
                first = self.channel.recv(32769)
                if not first or first.endswith(b"\n"):
                    self.received = self.session.clock()
                    self.pending = Future()
                    self.pending.set_result(first)
                    self.notify.sendall(b"1")
                    return
            self.pending = self.worker.submit(self._read,first)

    def _read(self,first):
        # The transport still expects a single newline-delimited frame.
        # Only the dispatcher decodes it or touches the simulator.
        frame = bytearray(first)
        try:
            while not self.stopping.is_set():
                if not select.select([self.channel], [], [], .05)[0]:
                    continue
                data = self.channel.recv(32769)
                if not data:
                    return b""
                frame.extend(data)
                if len(frame)>32769:
                    raise ValueError("Invalid bridge frame")
                if frame.endswith(b"\n"):
                    self.received = self.session.clock()
                    return bytes(frame)
        finally:
            self.notify.sendall(b"1")

    def recv(self, size):
        self.reader.recv(1)
        data = self.pending.result()
        check(len(data)<=size,"oversize request")
        return data


class Session(Episode):
    """Keep the original joint validation, tools and 60 Hz physical stepping in both modes."""
    def __init__(self, prep, env, camera, root, measure):
        self.prep = prep
        self.budget = prep.budget
        self.inference_s = 0.
        self.reason = None
        live = self.budget["advance_during_deliberation"]
        self.limit = self.budget["wall_budget_s"]
        # The limit counts all physical ticks, including passive and release
        # ticks. A batch may execute its legal prefix up to the deadline.
        self.simulation_ticks = self.budget["simulation_budget_s"] * PROTOCOL["control_hz"]
        spec = dict(control_hz=PROTOCOL["control_hz"], max_steps=math.inf, max_calls=math.inf)
        opts = dict(timing="realtime" if live else "paused", latency_ms=0, timeout=self.limit)
        super().__init__(env, ObservationCamera(camera, prep.profile), root, spec, opts, measure)
        self.waiting = 0.
        self.pace_origin = None
        self.active_s = 0.
        self.requests = 0
        self.inbound = None

    def begin_motion(self):
        self.pace_origin = (self.t, self.clock())

    def end_motion(self):
        if self.pace_origin is not None:
            self.active_s += self.clock() - self.pace_origin[1]
            self.pace_origin = None

    def stop(self, reason):
        self.reason = reason
        raise TimeoutError(reason)

    def meter(self, now):
        # Telemetry only. Once the complete request has arrived the
        # server may still be rendering or catching up to its timestamp.
        if self.waiting is not None:
            until = min(self.limit, now)
            self.inference_s += max(0., until - self.waiting)
            self.waiting = max(self.waiting, until)

    def _check_deadlines(self):
        elapsed = self.clock()
        if self.reason:
            self.stop(self.reason)
        if elapsed >= self.limit:
            self.stop("wall")
        if len(self.rows) - 1 >= self.simulation_ticks:
            self.stop("simulation")

    def tick(self, row=None, *, settle=False):
        self._check_deadlines()
        if not self.live and self.pace_origin is None:
            self.begin_motion()
        if self.live:
            due = len(self.rows) / self.hz
        else:
            sim0, wall0 = self.pace_origin
            due = wall0 + (len(self.rows) / self.hz - sim0)
        # A partial interval cannot justify another physical sample.
        if due > self.limit:
            time.sleep(max(0., self.limit - self.clock()))
            self.stop("wall")
        try:
            super().tick(row, settle=settle)
        except TimeoutError:
            self._check_deadlines()
            raise
        if not self.live:
            delay = due - self.clock()
            if delay > 0:
                time.sleep(delay)
        # Include state readout, capture and pacing even on the last tick.
        # A late row stays in the private acquisition log, outside scoring.
        self.rows[-1]["wall_s"] = self.clock()
        if self.rows[-1]["wall_s"] > self.limit:
            self.stop("wall")
        # The last required release sample may land exactly on the limit.
        # Otherwise stop now, even inside a step batch or a Live idle period.
        if len(self.rows) - 1 >= self.simulation_ticks and not settle:
            self.stop("simulation")

    def catch_up(self, received=None):
        if self.reason:
            self.stop(self.reason)
        if received is None and self.inbound is not None:
            received = self.inbound.received
        polling = received is None and self.inbound is not None and self.waiting is not None
        now = self.clock() if received is None else received
        if self.live:
            # Never accept a late request just because simulation is behind.
            # At the deadline, evaluate only ticks actually completed in time.
            while len(self.rows) / self.hz <= min(now, self.limit):
                if self.clock() >= self.limit:
                    break
                if polling and self.inbound.received is not None:
                    break
                self.tick()
        if polling and self.inbound.received is not None:
            now = min(now, self.inbound.received)
        self.meter(now)
        self._check_deadlines()

    def call(self, uid, name, args):
        self.requests += 1
        arrival = self.inbound.received if self.inbound is not None else self.clock()
        self.catch_up(arrival)
        if self.inbound is not None:
            self.inbound.received = None
        self.waiting = None
        try:
            if name == "step" and not self.live:
                self.begin_motion()
            reply = super().call(uid, name, args)
            self._check_deadlines()
            if name == "plan_motion" and "start_state" in reply:
                # The detached planner echoes its input state. Limit this
                # nested path to the same public pose fields as direct reads.
                state = reply["start_state"]
                reply["start_state"] = {k: state[k] for k in (*POSE, "time_s") if k in state}
            if name in ("get_robot_state", "get_scene_state", "step"):
                allowed = (*POSE, "time_s", "camera")
                reply = {key: value for key, value in reply.items() if key in allowed}
                if name == "get_scene_state":
                    reply["proprioception"] = save_pose(self.root, len(self.calls), reply)
                    self._check_deadlines()
            return reply
        finally:
            self.end_motion()
            if not self.done:
                self.waiting = self.clock()

    def run(self, channel, judge):
        """The wall interval starts at control handoff and includes final release."""
        check(not getattr(self, "_ran", False), "control cannot restart")
        self._ran = True
        self.inbound = _Inbound(channel, self)
        # Normal host entry excludes review, binding, reset and all warmup.
        # Direct tool users must retain any already charged calls or ticks.
        if not self.requests and len(self.rows) == 1 and not self.inference_s:
            self.start = time.monotonic()
            self.waiting = 0.
        try:
            try:
                status = interact(self.inbound, self)
                if status == "done":
                    # Keep last joint targets. Release is physically measured.
                    for _ in range(math.ceil(self.prep.row["release_s"] * self.hz)):
                        self.tick(settle=True)
            except TimeoutError:
                status = "timeout"
            finally:
                self.end_motion()
            # Exclude transport teardown and offline judging, including on
            # timeout. Deadline equality is allowed only for a completed hold.
            wall = self.clock()
            if self.waiting is not None:
                received = self.inbound.received
                self.meter(wall if received is None else received)
                self.waiting = None
            if self.reason == "simulation":
                status = "timeout"
            elif wall > self.limit or (wall >= self.limit and status != "done"):
                status, self.reason = "timeout", "wall"
            elif len(self.rows) - 1 >= self.simulation_ticks and status != "done":
                status, self.reason = "timeout", "simulation"
        finally:
            self.inbound.close()
            self.inbound = None
        on_time = len(self.rows)
        while on_time > 1 and self.rows[on_time-1]["wall_s"] > self.limit:
            on_time -= 1
        sim = (on_time - 1) / self.hz
        result = dict(status=status, cause=self.reason or ("watchdog" if status=="timeout" else None),
                      protocol=PROTOCOL["version"], sensors=self.prep.profile,
                      video=self.prep.reference is not None, robot_calls=self.requests,
                      coverage=self.prep.reference["coverage"] if self.prep.reference else None,
                      camera_reads=sum("camera" in x for x in self.calls),
                      task=self.prep.task, revision=self.prep.row["revision"], mode=self.prep.mode,
                      review_s=self.prep.elapsed, simulation_s=sim, wall_s=wall,
                      scored_ticks=on_time-1, late_ticks=len(self.rows)-on_time,
                      inference_s=self.inference_s, decision=None)
        result.update(time_report(self.prep.task, self.prep.mode, simulation_s=sim,
                                  wall_s=wall, inference_s=self.inference_s))
        if not self.live:
            result["motion_wall_s"] = self.active_s
            result["motion_rtf"] = sim / self.active_s if self.active_s else None
        if self.live and on_time > 1:
            lag = [max(0, r["wall_s"]-r["tick"]/self.hz)*1000 for r in self.rows[1:on_time]]
            result.update(mean_lag_ms=sum(lag)/len(lag), peak_lag_ms=max(lag))
        if (status not in {"done","timeout"} or result["cause"] == "watchdog"
                or result["rtf_in_band"] is False):
            return result
        trusted = self.rows if on_time == len(self.rows) else self.rows[:on_time]
        verdict = judge(self.prep.row, tuple(trusted))
        if verdict is not None:
            result["decision"] = outcome(self.prep.task, success=verdict["success"],
                                         witnesses=verdict["witnesses"], timeout=status=="timeout")
        return result
