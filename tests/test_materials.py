import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
from robokitchen.behaviors.cooking.tissue import Tissue
from robokitchen.materials.fluid import INGREDIENTS, OIL
from robokitchen.materials.food import food
from robokitchen.solvers.contact.batch import Batch, BatchSpec
from robokitchen.solvers.ports import Solvers


@pytest.mark.parametrize("kind", ["mushroom", "eggplant", "zucchini"])
def test_material_conservation(kind):
    record = food(kind)
    regions = np.array(list(record.thermal))
    m, p, law = record.bind(regions, 0.097)
    assert m.sum() == pytest.approx(0.097)
    assert m @ p["water"] == pytest.approx(0.097 * record.bulk["water"])
    assert np.all(law["E_MPa"] > 0)
    assert record.profile and record.fracture_J_m2 > 0 and record.minimum_kg > 0
    with pytest.raises(TypeError):
        record.bulk["water"] = 1
    with pytest.raises(ValueError):
        record.bind(np.array(["missing"]), 0.1)


def test_partial_material_and_fluids():
    assert food("lemon").profile is None
    with pytest.raises(ValueError, match="regional model"):
        food("lemon").bind(np.array(["skin"]), 0.1)
    with pytest.raises(ValueError):
        replace(OIL, cp=np.nan)
    np.testing.assert_allclose(np.sum(list(INGREDIENTS.values()), axis=1), 1)


@pytest.mark.parametrize("cohort", [[False, True, False], [True, True], [False, False]])
def test_reduced_tissue_contacts(cohort):
    n = len(cohort)
    spec = BatchSpec(
        np.full(n, 0.017),
        np.full(n, 0.012),
        np.full(n, 0.009),
        np.array(cohort),
        (),
        0.05,
        300,
        19,
        None,
    )
    b = Batch(spec)
    b.where[:] = 0
    b.press[:] = 2
    b.pairs = np.array([[0, 1]])
    t = Tissue(b)
    t.v.T[t.i == 1] += 10
    power = t.sum(t.exchange(b, t.local))
    np.testing.assert_allclose(power[:2], [0.09, -0.09])
    assert power.sum() == pytest.approx(0)
    t.deform(b, 0.05, False)
    assert np.all(t.scale == 1) and not t.squeeze.any()
    t.deform(b, 0.05)
    assert (t.scale[:, 2] < 1).all()


def test_solver_dependencies():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import robokitchen.materials.food, robokitchen.materials.fluid, sys; assert 'robokitchen.solvers' not in sys.modules; "
            "import robokitchen.solvers.ports, robokitchen.behaviors.cooking.mixture; "
            "assert not {'pxr','omni','scene','skillet'} & sys.modules.keys()",
        ],
        check=True,
    )


def test_world_factories(monkeypatch):
    from robokitchen.demos.skillet_mix.task import Action, Task

    called = []

    def spy(key):
        def call(*args, **kwargs):
            called.append(key)
            return getattr(Solvers(), key)(*args, **kwargs)

        return call

    solvers = Solvers(
        **{key: spy(key) for key in ("film", "air", "tissue", "plume", "compression")}
    )
    from pxr import Usd
    from robokitchen.scenes.kitchen.surfaces import ASSET
    from robokitchen.solvers.contact.batch import Batch
    from robokitchen.demos.skillet_mix.dynamics import batch_spec

    class EmptyPan(Batch):
        # Only exercises the empty first tick before the first transfer.
        def step(self, tip):
            assert tip is None

        def resize(self, *args):
            pass

        def close(self):
            pass

    monkeypatch.setattr(
        "robokitchen.demos.skillet_mix.task.Dynamics",
        lambda seed, **_: EmptyPan(batch_spec(seed)),
    )
    with Task(stage=Usd.Stage.Open(str(ASSET)), solvers=solvers, audio=False) as env:
        with pytest.raises(ValueError):
            env.step(Action(g=1))
        assert not env.world.closed and env.world.tick == 0
        env.step(Action(add="oil", g=1, extra=("salt", 0.2)))
        assert {e.name: e.value for e in env.world.state.events} == {
            "dose.oil_g": 1,
            "dose.salt_g": 0.2,
        }
        assert sorted(called) == [
            "air",
            "compression",
            "film",
            "film",
            "plume",
            "tissue",
        ]
        from robokitchen.video.snapshot import snapshot

        current_tick = env.world.tick
        saved = snapshot(env)
        assert current_tick == env.world.tick
        for key, source in [
            ("pos", env.b.pos),
            ("scale", env.d.f.scale),
            ("pressure", env.b.press),
            ("metal", env.d.pan.T),
        ]:
            assert not np.shares_memory(saved[key], source)

        old = env.world
        env.reset()
        assert old.closed and not env.d.inputs.any()
        assert called.count("air") == 2 and env.world.solvers is solvers
