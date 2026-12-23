"""A transfer should depend on thermal state and actual seasoning uptake."""

from types import SimpleNamespace

import numpy as np
from robokitchen.solvers.contact.batch import PAN, PLATE, RESERVE
from robokitchen.tasks.skillet_mix.service import Service
from robokitchen.tasks.skillet_mix.task import Action


def fixture(t):
    batch = SimpleNamespace(where=np.full(4, PAN), pos=np.zeros((4, 3)))

    def release(ids, destination, *, extra_height):
        assert (batch.where[ids] == PAN).all()
        batch.where[ids] = destination
        batch.pos[ids, 2] = extra_height + 0.014

    batch.release = release
    f = SimpleNamespace(
        half=np.array([True, True, False, False]),
        soft=np.array([0.19, 0.19, 0.1, 0.3]),
        center=np.array([79.0, 75.0, 50.0, 89.0]),
    )
    return SimpleNamespace(
        b=batch,
        world=SimpleNamespace(elapsed_s=t),
        expert=lambda: Action(),
        d=SimpleNamespace(
            f=f,
            attached=np.ones((3, 4)),
            pan=SimpleNamespace(T=np.array([120.0]), inner=np.array([True])),
        ),
    )


def test_reserve_heat_and_timing():
    env = fixture(87.95)
    service = Service()
    service.command(env)
    assert not service.moves
    env.world.elapsed_s = 88
    service.command(env)
    np.testing.assert_array_equal(env.b.where, [RESERVE, PAN, PAN, PAN])
    env.world.elapsed_s = 96
    service.command(env)
    assert len(service.moves) == 1


def test_sauce_gate_and_off_time():
    env = fixture(720)
    env.d.attached[1, 3] = 0.0
    service = Service()
    assert 0 < service.command(env).heat <= 1
    assert not service.moves
    env.d.attached[1, 3] = 1.0
    env.world.elapsed_s = 808
    assert service.command(env).heat == 0
    np.testing.assert_array_equal(env.b.where, [PAN, PAN, PAN, PLATE])
    env.expert = lambda: Action(event="plate")
    env.world.elapsed_s = 824
    service.command(env)
    assert (env.b.where == PLATE).all()
    assert env.b.pos[0, 2] > env.b.pos[3, 2]
    assert sorted(i for move in service.moves for i in move["ids"]) == [0, 1, 2, 3]


def test_clearance_heat_is_local_and_reversible():
    from robokitchen.solvers.thermal.gap import gap_power

    p = SimpleNamespace(T=np.full(6, 120.0), z=np.zeros(6), spec={"emissivity": 0.8})
    T = np.array([30.0, 30.0, 30.0, 30.0, 120.0, 135.0])
    heat = gap_power(
        p,
        np.arange(6),
        np.array([0.002, 0.02, 0.002, 0.002, 0.002, 0.002]),
        np.full(6, 0.0001),
        np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        np.array([True, True, True, False, True, True]),
        T,
    )
    assert heat[0] > heat[1] > 0
    np.testing.assert_allclose(heat[2:5], 0.0, atol=1e-12)
    assert heat[5] < 0.0
