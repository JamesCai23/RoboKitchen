"""Kit-free checks of shared pan heat, private sensor coverage and identity."""

from types import SimpleNamespace

import numpy as np
import pytest

from robokitchen.behaviors.appliances.galley import Galley
from robokitchen.behaviors.appliances.portions import Portion, validate_portions
from robokitchen.harness.sensors import surface_map

PROFILE = {
    "grams": 8.3,
    "cp_J_gK": 3.48,
    "height_m": 0.013,
    "internal_W_K": 0.64,
    "contact_W_K": 1.15,
    "soft_Ks": 265,
    "brown_Ks": 245,
    "water": 0.77,
}


def room():
    device = {"cp_J_kgK": 450.0, "conductivity_W_mK": 18.0, "radius_m": 0.115}
    fn = {
        "kind": "gas",
        "dials": ["Jet0", "Jet1"],
        "vessels": {"pan": device, "pot": device},
    }
    plan = {
        "burners": [{"watts": 2400.0}, {"watts": 1800.0}],
        "water": {"tip": [0, 0, 1.2], "floor_z": 0.8, "rate_ml_s": 100.0},
    }
    m = Galley(fn, plan, {"pan": 0.9, "pot": 1.2})
    m.portions = {i: Portion(PROFILE) for i in ("a", "b", "c")}
    return m


def advance(m, supports, seconds=0.05):
    for _ in range(round(seconds * 20)):
        m.advance(0.05, {}, {}, {"pan": 1.0, "pot": 1.0}, set(), supports=supports)


def test_each_pan_pays_net_contact_energy_once():
    m = room()
    control = room()
    for x in (m, control):
        x.pots["pan"].base = 145.0
        x.pots["pot"].base = 65.0
    advance(control, {})
    advance(m, {"a": ("pan", 1.0), "b": ("pan", -1.0), "c": ("pot", 1.0)})
    for pan, ids in (("pan", "ab"), ("pot", "c")):
        pot = m.pots[pan]
        delta = control.pots[pan].base - pot.base
        assert delta * pot.capacity * 0.88 == pytest.approx(
            sum(m.portions[i].received for i in ids)
        )
    a, b, c = m.portions.values()
    assert a.faces[0] > a.faces[1] and a.faces == b.faces[::-1]
    assert a.received > c.received > 0
    advance(m, {"a": ("pan", 1.0)}, 4)
    assert b.seconds == c.seconds == 0.05
    assert a.seconds > 4 and a.core > b.core
    q = a.received
    advance(m, {})
    assert a.received == q


def test_flipping_wetting_and_reversing_heat():
    a, b = Portion(PROFILE), Portion(PROFILE)
    for i in range(420):
        a.advance(0.05, 175, 1 if i < 210 else -1)
        b.advance(0.05, 100, 1, 1)
    assert a.face_s == pytest.approx([10.5, 10.5])
    assert min(a.sear) > 0 and a.water_g < b.water_g
    assert b.faces[0] == b.faces[1] and b.brown == 0
    assert a.advance(0.05, 22) < 0
    assert a.core > b.core > 22


@pytest.mark.parametrize(
    "bad",
    [
        {"id": "x"},
        {"kind": "../shrimp"},
        {"xy_m": [0, float("nan")]},
        {"support": "../../x"},
        {"temperature_C": -12},
        {"height_m": 0.001},
    ],
)
def test_bad_reset(bad):
    a = {"id": "x", "kind": "shrimp", "support": "Saute", "xy_m": [0.025, 0]}
    validate_portions([a])
    with pytest.raises(ValueError):
        validate_portions([a, dict(a, id="y") | bad])


def test_thermal_frontmost_samples_and_private_counts():
    cam = (np.zeros(3), np.eye(3), 1.0)
    grid = SimpleNamespace(xyz=np.array([[0.0, 0.0, 1.0]]), T=np.array([80.0]), h=0.001)
    fields = [("/World/portion_a", np.zeros(3), np.eye(3), grid)]
    labels = {"1": "/World/portion_a/surface", "2": "/World/portion_ab/surface"}
    samples = {}
    for idx, value in ((1, 35315), (2, 0)):
        heat = surface_map(
            np.ones((1, 1)),
            np.array([[idx]]),
            labels,
            cam,
            fields,
            stride=1,
            sample_counts=samples,
        )
        assert int(heat[0, 0]) == value
    assert samples == {"/World/portion_a": 1}


def test_cooling_does_not_reverse_cooked_color():
    sample = Portion(PROFILE)
    for _ in range(250):
        sample.advance(0.05, 150.0)
    brown_side = sample.set_fraction[0]
    assert brown_side > sample.set_fraction[1] >= 0
    start = sample.faces[0]
    for _ in range(1200):
        sample.advance(0.05, 22.0)
    assert sample.faces[0] < start
    assert brown_side <= sample.set_fraction[0] <= 1
