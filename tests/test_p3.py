"""Material and topology invariants. No Kit or prerecorded trajectory required."""

import numpy as np
import pytest
from robokitchen.solvers.deformable.fracture import Edge, Front
from robokitchen.behaviors.interaction.cutting.controls import Fixture, deformation
from robokitchen.behaviors.interaction.cutting.specimen import sample, skillet
from robokitchen.behaviors.interaction.cutting.trial import CFG, HotCut, stroke


def finish(front):
    for _ in range(80):
        children = front.advance(0.02, 25, 0.01, True)
        if children:
            return children
    pytest.fail(front.rejected or "Unfinished cut")


@pytest.mark.parametrize("kind", CFG["samples"])
def test_locality_relaxation_and_conduction(kind):
    cold = deformation(kind, False)
    hot = deformation(kind, True)
    fixed = deformation(kind, True, lock=True)
    assert 0 < cold["peak_mm"] < hot["peak_mm"]
    assert hot["unloaded_mm"] < 0.3 * hot["peak_mm"]
    assert hot["distant_mean_mm"] < 0.3 * hot["peak_mm"]
    assert abs(hot["food_J"] - fixed["food_J"]) > 1.0e-5
    assert abs(hot["error_J"]) < 1.0e-6 and abs(hot["water_kg"]) < 1.0e-11


def test_stroke_is_not_a_timer():
    b = sample("zucchini")
    front = stroke(b, CFG["tools"]["knife"], 0.8, 29)
    with pytest.raises(ValueError):
        b.v.fragment(front.side)
    for feed, load, support in [(0.2, 55, False), (0.2, 0.001, True), (0.0, 55, True)]:
        assert front.advance(feed, load, 0.5, support) is None
        assert not front.work_J and not front.travel
    exposed = b.v.exposed_m2.sum()
    front.advance(0.004, 25.0, 0.08, True)
    assert 0 < front.fraction < 1 and not b.retired and front.cut_sites > 0
    assert b.v.exposed_m2.sum() - exposed == pytest.approx(
        2 * front.cut_sites * b.v.pitch**2
    )
    before = (front.travel, front.work_J, front.heat_J, front.cut_sites)
    for feed in (0.0, 0.003, 0.004):
        assert front.advance(feed, 30, 0.01, True) is None
    assert before == (front.travel, front.work_J, front.heat_J, front.cut_sites)
    finish(front)
    with pytest.raises(RuntimeError):
        finish(front)
    with pytest.raises(RuntimeError):
        b.deform(0.1, [], [])


@pytest.mark.parametrize("kind", CFG["samples"])
def test_oblique_conservative_cut(kind):
    b = sample(kind, 92, 65)
    rng = np.random.default_rng(33)
    b.coat[:] = rng.random(b.v.n) * 1e-9
    b.season[:] = rng.random((b.v.n, 3)) * 1e-10
    initial = b.inventory()
    f = stroke(b, CFG["tools"]["turner"], **CFG["samples"][kind])
    children = finish(f)
    assert b.retired and f.cut_sites and f.work_J > f.damage_J > 0.0
    assert f.damage_J + 2 * f.heat_J == pytest.approx(f.work_J)
    assert sum(c.mesh.volume() for c in children) == pytest.approx(
        b.mesh.volume(), abs=1e-13
    )
    initial[2] += f.heat_J
    np.testing.assert_allclose(
        sum(c.inventory() for c in children), initial, atol=1.0e-11
    )
    np.testing.assert_array_equal(
        np.sort(np.concatenate([c.ids for c in children])), b.ids
    )
    for c in children:
        np.testing.assert_array_equal(c.v.T, b.v.T[c.ids])
        np.testing.assert_array_equal(c.season, b.season[c.ids])
        assert c.v.n and not c.retired
    t = children[1].v.T.copy()
    for _ in range(3):
        p = children[0].v
        p.step(0.01, np.full(p.n, 0.001))
    np.testing.assert_array_equal(t, children[1].v.T)


def test_second_stroke_and_invalid_edges():
    b = sample("zucchini")

    def front(width=0.00025, length=0.12, offset=0):
        return Front(
            b, Edge(b.centre + [offset, 0, 0], (1, 0, 0), (0, 0, 1), width, length)
        )

    assert front(length=0.0001).rejected == "edge_too_short"
    assert front(offset=2.0).rejected == "miss"
    with pytest.raises(ValueError):
        front(width=np.nan)
    a, c = finish(front())
    parts = finish(stroke(a, CFG["tools"]["knife"], -0.7, 90))
    assert sum(d.mass for d in (*parts, c)) == pytest.approx(b.mass)
    assert all(d.mesh.volume() > 0 for d in parts)


def test_gap_and_unsupported_samples_do_not_conduct():
    b = sample("eggplant")
    h = skillet()
    for height, force in [(0.015, 1.0), (0.004725, 0.0)]:
        h.advance(0.01, [(b, ([0.0, 0.0, height], np.eye(3)), force)])
        assert not h.into_food_J and not h.area_m2


@pytest.mark.parametrize(
    "warm,tool,separated",
    [(True, "turner", True), (False, "turner", False), (False, "knife", True)],
)
def test_one_world_clock(warm, tool, separated):
    with HotCut(None, "eggplant", tool, warm, backend=Fixture) as world:
        events = []
        for _ in range(55):
            events.extend(world.step().events)
        assert len(events) == int(separated)
        assert len(world.bodies) == 1 + int(separated)
        assert world.result()["max_energy_residual_J"] < 1.0e-6
        assert world.rows[-1]["pan_to_food_J"] > world.rows[40]["pan_to_food_J"]


def test_crack_transport_and_no_healing_after_fragment():
    b = sample("eggplant")
    v = b.v
    mask = b.xyz[:, 0] > 0
    cut = mask[v.i] != mask[v.j]
    # Deliberately leave a separate, older local crack entirely in one half.
    cut[np.flatnonzero(mask[v.i] & mask[v.j])[0]] = True
    v.sever(cut)
    v.T[mask] = 80.0
    v.H[:] = v.capacity_J_K * (v.T - 22.0)
    zero = np.zeros(v.n)
    v.step(0.02, zero, air_area_m2=zero)
    np.testing.assert_allclose(v.T[~mask], 22.0)
    assert len(v.fragment(mask).i) == int(mask[v.i].sum())
    assert len(v.fragment(~mask).i) == int((~mask[v.i]).sum())


def test_boundary_optimization_matches_generic_contact():
    b = sample("eggplant")
    h = b.v.pitch
    points = b.xyz[[5, 119, 380]]
    loads = np.array([[0, 0, -0.12], [0, 0.1, 0.14], [0.01, 0, 0.02]])
    # Independent vectorized reference, normalized over all exposed cells.
    d = b.xyz[None] - points[:, None]
    weights = np.exp(-np.square(d).sum(-1) / (1.1 * h * h)) * b.patch.surface
    weights /= weights.sum(1, keepdims=True)
    ref = (weights.T @ loads) * (2.0 / (h * b.patch.modulus(b.v)))[:, None]
    dt = 0.01
    nu = b.law["nu"]
    ref /= (1.0 + b.law["tau_s"] / dt + nu / (1 - nu) * b.patch.degree)[:, None]
    ref -= np.average(ref, weights=b.patch.mass, axis=0)
    actual = b.deform(dt, points, loads)
    np.testing.assert_allclose(ref, actual, rtol=1.0e-10, atol=1.0e-14)


def test_closed_render_mushroom():
    import trimesh
    from robokitchen.backends.isaacsim.geometry import fungus_mesh

    xyz, faces, _, _ = fungus_mesh(closed=True)
    mesh = trimesh.Trimesh(xyz, faces, process=False)
    assert mesh.is_volume and mesh.euler_number == 2
