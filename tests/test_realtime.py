from contextlib import closing
from threading import Event

import pytest

from robokitchen.core.control import Control
from robokitchen.core.realtime import Cadence, Latest
from robokitchen.evaluation.timing import assess


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def wait(self, delay):
        self.t += delay


def test_display_skip_retains_every_physics_tick():
    c = Cadence(42, display_hz=15, batch=5)
    assert c.due(42) == (0, True)
    assert c.due(42.2) == (5, True)
    assert c.skipped == 2
    assert c.due(42.2) == (5, False)
    assert c.due(42.2) == (2, False)
    assert c.ticks == 12
    assert c.lag(42.2) == pytest.approx(0)
    c.restart(53)
    assert c.due(53) == (0, True)


def test_latest_bounds_backlog_and_surfaces_failure():
    seen, started, release = [], Event(), Event()

    def work(index):
        started.set()
        assert release.wait(3)
        seen.append(index)

    with closing(Latest(work)) as output:
        output.submit(1)
        assert started.wait(3)
        output.submit(2)
        output.submit(3)
        release.set()
    assert seen == [1, 3]
    assert output.dropped == 1
    with pytest.raises(RuntimeError, match="Background"):
        with closing(Latest(lambda: 1 / 0)) as output:
            output.submit()


@pytest.mark.parametrize(
    "mode,delay,ticks",
    [("offline", 0, 0), ("latency", 0, 0), ("latency", 51, 2), ("latency", 200, 4)],
)
def test_control_applies_once_and_rounds_up(mode, delay, ticks):
    clock = Clock()
    with closing(
        Control(lambda x: x, 20, mode, delay, now=clock, wait=clock.wait)
    ) as c:
        actions = []
        for i in range(10):
            actions.append(c.action(i, None))
            clock.wait(0.01)
            c.advance()
    assert actions == [None] * ticks + list(range(10 - ticks))
    spec = dict(robot_api_call_limit=10, control_hz=20)
    report = assess(c.trace(), spec)
    assert report["clock_valid"] is None
    assert report["simulated_delay_ticks_max"] == ticks
    assert report["no_action"] == ticks
    c.rows[7]["applied"] = c.rows[6]["applied"]
    with pytest.raises(ValueError, match="Replayed"):
        assess(c.trace(), spec)


def test_busy_policy_does_not_block_or_hide_clock_stall():
    clock = Clock()
    entered, done = Event(), Event()

    def policy(x):
        entered.set()
        assert done.wait(3)
        return x

    with closing(Control(policy, 20, "realtime", now=clock, wait=clock.wait)) as c:
        assert c.action(0, None) is None
        assert entered.wait(3)
        c.pace(0.5)
        c.advance()
        assert clock.t == pytest.approx(0.05)
        assert c.action(1, None) is None
        clock.wait(0.65)
        c.advance()
        assert c.action(2, None) is None
        c.advance()
        done.set()
    report = assess(c.trace(), dict(robot_api_call_limit=3, control_hz=20))
    assert not report["clock_valid"]
    assert report["dropped_observations"] == 1
    assert report["peak_lag_ms"] == 600.0
    assert report["over_budget"] == 1


def test_timed_recipe_uses_observation_and_delivers_transfer_once():
    import numpy as np
    from robokitchen.demos.skillet_mix.runtime import recipe
    from robokitchen.demos.skillet_mix.task import Action

    clock = Clock()
    with closing(
        Control(
            lambda obs: recipe("", obs), 20, "latency", 100, now=clock, wait=clock.wait
        )
    ) as c:
        events = []
        for i in range(6):
            obs = {"pan_C": np.array([120.0, 130.0]), "t": 3.95 + i / 20}
            events.append(c.action(obs, Action()).event)
            clock.wait(0.001)
            c.advance()
    assert events == [None, None, None, "load", None, None]


def test_latency_trace_cannot_claim_a_different_delay():
    clock = Clock()
    with closing(
        Control(lambda x: x, 20, "latency", 50, now=clock, wait=clock.wait)
    ) as c:
        for i in range(3):
            c.action(i, None)
            clock.wait(0.01)
            c.advance()
    trace = c.trace()
    trace["latency_ms"] = 100
    with pytest.raises(ValueError, match="delay"):
        assess(trace, dict(robot_api_call_limit=3, control_hz=20))
