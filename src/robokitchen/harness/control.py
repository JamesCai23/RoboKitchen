"""Only joint targets cross the action boundary, always checked by the simulator."""

import math
import time
from concurrent.futures import ThreadPoolExecutor

from . import TOOLS


class InvalidCommand(ValueError):
    pass


def validate(name, args, joints, last, measured, remaining):
    if name not in TOOLS or not isinstance(args, dict):
        raise InvalidCommand("Unknown request")
    if name in ("plan_motion", "solve_ik"):
        raise InvalidCommand("Use the planning dispatcher")
    if name != "step":
        if args:
            raise InvalidCommand("This method takes no arguments")
        return []
    rows = args.get("actions")
    if (
        set(args) != {"actions"}
        or not isinstance(rows, list)
        or not 1 <= len(rows) <= min(40, remaining)
    ):
        raise InvalidCommand("Expected 1 to 40 actions within the remaining budget")
    targets = []
    for index, row in enumerate(rows):
        if type(row) is not list or len(row) != len(joints):
            raise InvalidCommand("Invalid joint count")
        target = []
        for i, (q, j) in enumerate(zip(row, joints, strict=True)):
            lo, hi = j["limits"]
            # Project sub-micrometre encoder noise onto the physical end stop.
            if type(q) not in (int, float) or not lo - 1e-7 <= q <= hi + 1e-7:
                raise InvalidCommand("Target outside the joint limits")
            q = min(hi, max(lo, q))
            target.append(q)
            if (
                abs(q - last[i])
                > j.get("increment", 0.1 if j["unit"] == "rad" else 0.005) + 1e-9
            ):
                raise InvalidCommand("Target changes too quickly")
            if index == 0 and j["unit"] == "rad" and abs(q - measured[i]) > 1:
                raise InvalidCommand("Target too far from measured state")
        last = target
        targets.append(target)
    return targets


class Episode:
    def __init__(self, env, camera, root, spec, options, measure):
        self.env, self.camera, self.root = env, camera, root
        self.spec, self.options, self.measure = spec, options, measure
        self.hz = spec["control_hz"]
        if self.hz <= 0 or 60 % self.hz:
            raise ValueError("Control rate must divide the kitchen tick rate")
        self.live = options["timing"] == "realtime"
        self.delay = math.ceil(options["latency_ms"] * self.hz / 1000)
        self.last = [j["home"] for j in env.joints]
        self.steps = 0
        self.calls = []
        self.seen = set()
        self.rows = [dict(tick=0, wall_s=0, action=None, **measure(env))]
        self.done = False
        self.start = time.monotonic()

    def clock(self):
        return time.monotonic() - self.start

    @property
    def t(self):
        return (len(self.rows) - 1) / self.hz

    def tick(self, row=None, *, settle=False):
        due = len(self.rows) / self.hz
        if self.live:
            time.sleep(max(0, due - self.clock()))
        if not settle and self.clock() >= self.options["timeout"]:
            raise TimeoutError
        if row is not None:
            self.last = row
            self.env.drive(row)
            self.steps += 1
        self.env.step(60 // self.hz)
        recording = getattr(self.env, "recording", None)
        if recording is not None:
            recording.tick(self.env.tick, self.env.state(), row, self.env.pcm[-1], settle=settle)
        self.rows.append(
            dict(
                tick=len(self.rows),
                wall_s=self.clock(),
                action=row,
                joint_positions=self.env.state()["joint_positions"],
                **self.measure(self.env),
            )
        )

    def catch_up(self):
        # Actions received late must never be applied to historical simulation ticks.
        if self.live:
            received = self.clock()
            while self.t + 1 / self.hz <= received:
                self.tick()

    def call(self, uid, name, args):
        if self.done or not uid or uid in self.seen or len(uid) > 128:
            raise InvalidCommand("Invalid or duplicate operation")
        if len(self.calls) >= self.spec["max_calls"] and (name != "done" or args):
            raise InvalidCommand("Call budget exhausted")
        self.seen.add(uid)
        event = {
            "name": name,
            "sim_s": self.t,
            "wall_s": self.clock(),
            "accepted": False,
        }
        self.calls.append(event)
        state = self.env.state()
        if name in ("solve_ik", "plan_motion"):
            from .motion import Planner

            if type(args) is not dict:
                raise InvalidCommand("Expected arguments")
            planner = Planner(self.env.joints, state, self.last, self.hz)
            with ThreadPoolExecutor(max_workers=1) as pool:
                job = pool.submit(planner.query, name, args)
                while not job.done() and self.live:
                    self.catch_up()
                    time.sleep(0.002)
                result = job.result()
            event["accepted"] = True
            event["returned_s"] = self.clock()
            return result
        actions = validate(
            name,
            args,
            self.env.joints,
            self.last,
            state["joint_positions"],
            self.spec["max_steps"] - self.steps,
        )
        event["accepted"] = True
        if name == "done":
            self.done = True
            return {"done": True}
        if actions:
            for _ in range(self.delay):
                self.tick()
            if self.delay:
                validate(
                    name,
                    args,
                    self.env.joints,
                    self.last,
                    self.env.state()["joint_positions"],
                    self.spec["max_steps"] - self.steps,
                )
            for row in actions:
                self.tick(row)
            state = self.env.state()
        if name == "get_scene_state":
            state["camera"] = self.camera.capture(self.root, len(self.calls), self.t)
            event["camera"] = state["camera"]
        event["returned_s"] = self.clock()
        return dict(
            time_s=self.t, remaining_steps=self.spec["max_steps"] - self.steps, **state
        )
