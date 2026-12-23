from types import MappingProxyType

import pytest
from robokitchen.core import Entity, Phase, World


def test_phases_and_lifetime():
    seen = []
    with World() as w:
        w.add(Entity("room", "scene"))
        w.add(Entity("a", "food", "mushroom", "room"))
        with pytest.raises(ValueError):
            w.add(Entity("a", "duplicate"))
        with pytest.raises(ValueError):
            w.add(Entity("b", "food", parent="absent"))
        w.on_close(lambda: seen.append("closed"))
        w.scheduler.register(
            Phase.AUDIO, "listen", lambda f: seen.append(f.observations["load"])
        )

        def integrate(f):
            f.observations["load"] = f.command
            if f.command:
                f.emit("load", "a", f.command)

        w.scheduler.register(Phase.PHYSICS, "move", integrate)
        a = w.advance(7.0)
        b = w.advance(0.0)
        assert a.tick == 1 and a.elapsed_s == 0.05 and b.elapsed_s == 0.1
        assert (
            isinstance(a.observations, MappingProxyType) and a.events[0].entity == "a"
        )
        assert b.events == () and a.observations["load"] == 7.0
        with pytest.raises(RuntimeError):
            w.scheduler.register(Phase.AUDIO, "late", integrate)
    w.close()
    assert seen == [7.0, 0.0, "closed"]
    with pytest.raises(RuntimeError):
        w.advance(None)


def test_scheduler_fail_closed():
    with World(20) as w:
        with pytest.raises(ValueError):
            w.scheduler.physics_sample(99)
        assert not w.scheduler.physics_sample(120)
        with pytest.raises(ValueError):
            w.scheduler.physics_sample(100)
        assert [w.scheduler.physics_sample(120) for _ in range(5)] == [False] * 4 + [
            True
        ]
        w.scheduler.register(
            Phase.CONTROL, "invalid", lambda f: f.emit("test", "missing")
        )
        with pytest.raises(ValueError):
            w.advance(None)
        assert w.closed and w.tick == 0
