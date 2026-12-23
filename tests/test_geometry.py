import pytest

pytest.importorskip("fcl")
import numpy as np
import trimesh as tm
from pxr import Gf, Usd
from pxr import UsdGeom as G
from pxr import UsdPhysics as P
from robokitchen.evaluation.geometry.__main__ import open_stage
from robokitchen.evaluation.geometry.audit import audit
from robokitchen.evaluation.geometry.report import publish, verify


def scene():
    s = Usd.Stage.CreateInMemory()
    G.SetStageMetersPerUnit(s, 0.01)
    return s


def cube(s, path, x=0, side=100):
    b = G.Cube.Define(s, path)
    b.CreateSizeAttr(side)
    t = b.AddTranslateOp()
    t.Set((x, 0, 0))
    return b, t


def test_arbitrary_names_units_contact_and_animation():
    s = scene()
    cube(s, "/A/one")
    _, x = cube(s, "/tools/two")
    for time, pos in enumerate([110, 100, 99.95, 70, 79, 102]):
        x.Set((pos, 0, 0), time)
    r = audit(s, list(range(6)))
    assert r["unapproved_intervals"] == 1
    assert r["sample_counts"] == {"penetration": 2, "touch": 2}
    e = r["events"][0]
    assert e["first"] == 3 and e["last"] == 4 and e["depth_mm"] == pytest.approx(300)
    a = audit(s, [3], allow=[dict(a="/tools/*", b="/A/one", reason="press fit")])
    assert a["allowed_intervals"] == 1 and not a["unapproved_intervals"]


def test_aabb_false_positive():
    s = scene()
    for j in [0, 1]:
        c = G.Cube.Define(s, "/Rot" + str(j))
        c.AddTranslateOp().Set((0, 40 * j, 0))
        c.AddRotateZOp().Set(45)
        c.AddScaleOp().Set((100, 5, 5))
    r = audit(s, [0])
    assert r["stats"]["narrow_tests"] == 1 and not r["events"]


def test_hidden_collider_and_rigid_scope():
    s = scene()
    root = G.Xform.Define(s, "/NonKitchen").GetPrim()
    P.RigidBodyAPI.Apply(root)
    for i in (0, 1):
        b, _ = cube(s, "/NonKitchen/P" + str(i), i * 10)
        b.MakeInvisible()
        P.CollisionAPI.Apply(b.GetPrim())
    assert not audit(s, [0], mode=1, include_internal=True)["events"]
    assert not audit(s, [0], mode=2)["events"]
    assert (
        audit(s, [0], mode=2, include_internal=True)["events"][0]["layer"]
        == "collision"
    )


def test_sphere_inside_watertight_mesh():
    s = scene()
    m = G.Mesh.Define(s, "/Can")
    g = tm.creation.box(extents=[100] * 3)
    m.CreatePointsAttr(g.vertices.tolist())
    m.CreateFaceVertexCountsAttr([3] * len(g.faces))
    m.CreateFaceVertexIndicesAttr(g.faces.ravel().tolist())
    b = G.Sphere.Define(s, "/Marble")
    b.CreateRadiusAttr(5)
    assert audit(s, [0])["events"][0]["kind"] == "contained"


def test_dynamic_mesh_and_unsupported():
    s = scene()
    cube(s, "/Body")
    m = G.Mesh.Define(s, "/Fabric")
    m.CreateFaceVertexCountsAttr([3])
    m.CreateFaceVertexIndicesAttr([0, 1, 2])
    for t, x in enumerate((60, 0, 60)):
        m.GetPointsAttr().Set([(x, 0, 0), (x, 80, 0), (x, 0, 80)], t)
    G.BasisCurves.Define(s, "/Fiber")
    r = audit(s, [0, 1, 2])
    assert r["events"][0]["kind"] == "embedded"
    assert (
        r["events"][0]["first"] == 1
        and r["events"][0]["last"] == 1
        and "/Fiber" in r["skipped"]
    )


def test_stage_manifest(tmp_path):
    s = scene()
    cube(s, "/Test")
    cube(s, "/Spare", 40)
    p = tmp_path / "factory.usda"
    s.GetRootLayer().Export(str(p))
    loaded = open_stage(p)
    out = tmp_path / "run"
    publish(out, audit(loaded, [0]), p, loaded, {})
    assert verify(out)["unapproved_intervals"] == 1
    (out / "events.csv").write_text("modified")
    with pytest.raises(ValueError):
        verify(out)


def test_external_glb(tmp_path):
    s = tm.Scene()
    for x in (0, 0.5):
        s.add_geometry(
            tm.creation.box(),
            transform=tm.transformations.translation_matrix((x, 0, 0)),
        )
    p = tmp_path / "set.glb"
    s.export(p)
    assert audit(open_stage(p), [0])["surface_intervals"] > 0


def test_thin_rotated_solids_and_containment_bound():
    from types import SimpleNamespace

    from robokitchen.evaluation.geometry.shapes import separation_bound
    from scipy.spatial.transform import Rotation

    R = Rotation.from_euler("xyz", [22, 15, 37], degrees=True).as_matrix()

    def slab(half, z):
        return SimpleNamespace(
            rot=R, extent=np.array([0.15, 0.15, half]), origin=R @ [0.0, 0.0, z]
        )

    # A sheet seated in a slot cannot need a 15 cm motion to separate.
    assert separation_bound(slab(0.0003, 0), slab(0.0004, 0.0002)) == pytest.approx(
        0.0005
    )
    assert separation_bound(slab(0.0003, 0), slab(0.0004, 0.001)) == 0.0
    # The required translation includes the distance to the outside.
    assert separation_bound(slab(0.03, 0), slab(0.06, 0)) == pytest.approx(0.09)


def test_authored_hull_depth_and_offset_pivot():
    s = scene()
    # 100 cm wide parts, one with its coordinates far from its pivot.
    for i, offset in enumerate([0, 754]):
        m = G.Mesh.Define(s, f"/Part{i}")
        m.CreateSubdivisionSchemeAttr("none")
        g = tm.creation.box(extents=[100] * 3)
        m.CreatePointsAttr((g.vertices + [offset, 0, 0]).tolist())
        m.CreateFaceVertexCountsAttr([3] * len(g.faces))
        m.CreateFaceVertexIndicesAttr(g.faces.ravel().tolist())
        m.AddTranslateOp().Set((99 * i - offset, 0, 0))
        P.CollisionAPI.Apply(m.GetPrim())
        P.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("convexHull")
    r = audit(s, [0])
    assert len(r["collision_hulls"]) == 2
    physical = [e for e in r["events"] if e["layer"] == "collision"]
    assert len(physical) == 1
    assert physical[0]["depth_mm"] == pytest.approx(10, abs=0.01)
    assert physical[0]["kind"] == "penetration"


def test_convex_collider_does_not_fill_visual_hole():
    s = scene()
    g = tm.creation.annulus(r_min=20, r_max=50, height=40)
    m = G.Mesh.Define(s, "/Ring")
    m.CreateSubdivisionSchemeAttr("none")
    m.CreatePointsAttr(g.vertices.tolist())
    m.CreateFaceVertexCountsAttr([3] * len(g.faces))
    m.CreateFaceVertexIndicesAttr(g.faces.ravel().tolist())
    P.CollisionAPI.Apply(m.GetPrim())
    P.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("convexHull")
    b, _ = cube(s, "/Pin", side=10)
    P.CollisionAPI.Apply(b.GetPrim())
    assert audit(s, [0], mode=1)["events"] == []
    e = audit(s, [0])["events"]
    assert len(e) == 1 and e[0]["layer"] == "collision"
    assert e[0]["depth_mm"] == pytest.approx(250, abs=0.05)


def test_point_instances_use_real_ids_and_skip_stored_prototypes():
    s = scene()
    rows = G.PointInstancer.Define(s, "/Batch")
    root = G.Xform.Define(s, "/Batch/Stored")
    root.AddTranslateOp().Set((7, 0, 0))
    P.RigidBodyAPI.Apply(root.GetPrim())
    cube(s, "/Batch/Stored/A", x=4, side=10)
    rows.CreatePrototypesRel().SetTargets([root.GetPath()])
    rows.AddTranslateOp().Set((100, 0, 0))
    rows.CreateProtoIndicesAttr([0, 0])
    rows.CreateIdsAttr().Set([31, 97], 0)
    rows.GetIdsAttr().Set([97, 31], 1)
    pose = rows.CreatePositionsAttr()
    pose.Set([(0, 0, 0), (50, 0, 0)], 0)
    pose.Set([(5, 0, 0), (0, 0, 0)], 1)
    pose.Set([(5, 0, 0), (0, 0, 0)], 2)
    rows.CreateInvisibleIdsAttr().Set([], 0)
    rows.GetInvisibleIdsAttr().Set([31], 2)
    r = audit(s, [0, 1, 2])
    assert not r["skipped"]
    assert r["shapes"] == 2 and r["expanded_point_instances"] == 2
    assert len(r["events"]) == 1
    e = r["events"][0]
    assert e["first"] == e["last"] == 1 and e["depth_mm"] == pytest.approx(50)
    assert e["body_a"] != e["body_b"]
    assert "/id_31/" in e["a"] and "/id_97/" in e["b"]


def test_point_instance_scale_origin_and_orientation():
    s = scene()
    rows = G.PointInstancer.Define(s, "/Points")
    p, _ = cube(s, "/Points/Geometry", x=10, side=10)
    rows.CreatePrototypesRel().SetTargets([p.GetPath()])
    rows.AddTranslateOp().Set((100, 0, 0))
    rows.CreateProtoIndicesAttr([0])
    rows.CreatePositionsAttr([(2, 0, 0)])
    rows.CreateScalesAttr([(2, 1, 1)])
    rows.CreateOrientationsAttr([Gf.Quath(0, 0, 0, 1)])
    cube(s, "/Machine", x=95, side=10)
    r = audit(s, [0])
    assert not r["skipped"] and len(r["events"]) == 1
    assert r["events"][0]["depth_mm"] == pytest.approx(20)


def test_invalid_point_instancer_is_reported():
    s = scene()
    g = G.PointInstancer.Define(s, "/Bad")
    g.CreateProtoIndicesAttr([3])
    g.CreatePositionsAttr([(0, 0, 0)])
    r = audit(s, [0])
    assert r["status"] == "review" and "/Bad" in r["skipped"]


def test_fractional_authored_contact_and_focus():
    from argparse import Namespace

    from robokitchen.evaluation.geometry.__main__ import sample_times

    s = scene()
    s.SetStartTimeCode(0)
    s.SetEndTimeCode(2)
    _, t = cube(s, "/Clamp/Pad")
    cube(s, "/Box")
    cube(s, "/Others/a", 500)
    cube(s, "/Others/b", 520)
    for stamp, x in ((0, 180), (0.368, 190), (0.37, 94), (0.375, 180), (1, 180)):
        t.Set((x, 0, 0), stamp)
    opts = Namespace(times=None, start=None, end=None, step=1, knots=False)
    coarse = sample_times(s, opts)
    assert coarse == [0, 1, 2]
    assert not audit(s, coarse, focus=["/Box"])["events"]
    opts.knots = True
    grid = sample_times(s, opts)
    assert grid == [0, 0.368, 0.37, 0.375, 1, 2]
    for target in ["/Box", "/Clamp/*"]:
        result = audit(s, grid, focus=[target])
        assert result["focus_shapes"] == 1 and result["status"] == "fail"
        [event] = result["events"]
        assert event["peak"] == 0.37 and event["depth_mm"] == pytest.approx(60.0)
    assert len(audit(s, grid)["events"]) == 2
    with pytest.raises(ValueError):
        audit(s, grid, focus=["/Typo/*"])
    opts.start = 0.375
    assert sample_times(s, opts) == [0.375, 1, 1.375, 2]
    opts.step = 1e-14
    with pytest.raises(ValueError):
        sample_times(s, opts)


def test_hidden_focus_is_inconclusive():
    s = scene()
    g, _ = cube(s, "/ghost")
    g.MakeInvisible()
    cube(s, "/Scene")
    assert audit(s, [0], focus=["/ghost"])["status"] == "review"


def test_mesh_self_crossings_detect_only_transverse_nonincident_faces(tmp_path):
    s = scene()
    m = G.Mesh.Define(s, "/folded")
    m.CreateSubdivisionSchemeAttr("none")
    m.CreateFaceVertexCountsAttr([3, 3, 3])
    m.CreateFaceVertexIndicesAttr([0, 1, 2, 3, 4, 5, 2, 1, 6])
    pts = np.array(
        [
            [-5.0, -5.0, 0],
            [5, -5, 0],
            [0, 5, 0],
            [0, -2, -2],
            [0, 2, -2],
            [0, 0, 2],
            [9, 5, 0],
        ]
    )
    data = m.CreatePointsAttr()
    for t, h in [(0, 4), (0.5, 0), (1, 4)]:
        at = pts.copy()
        at[3:6, 2] += h
        data.Set(at, t)
    cfg = dict(mode=1, self_crossings=True)
    assert audit(s, [0.0, 1.0], **cfg)["status"] == "clear_at_samples"
    report = audit(s, [0.0, 0.5, 1.0], **cfg)
    assert report["status"] == "fail"
    assert report["self_checked_meshes"] == 1
    assert len(report["events"]) == 1
    e = report["events"][0]
    assert e["kind"] == "self_crossing" and e["samples"] == 1 and e["peak"] == 0.5
    assert e["triangles"] in ([0, 1], [1, 0])
    assert e["depth_mm"] is None and e["crossing_length_mm"] == pytest.approx(20)
    assert e["point_m"] == pytest.approx([0, 0, 0])
    assert audit(s, [0.5])["events"] == []
    # A face sampling the same vertex, an edge contact or a coplanar
    # triangulation seam should not be classified as crossing itself.
    m.GetFaceVertexIndicesAttr().Set([0, 1, 2, 0, 4, 5, 2, 1, 6])
    assert audit(s, [0.5], **cfg)["events"] == []


def test_self_crossings_mark_inapplicable_selection():
    s = scene()
    cube(s, "/cube")
    assert audit(s, [0], mode=1, self_crossings=True)["status"] == "review"


@pytest.mark.parametrize("fast", [True, False])
def test_embedded_vertex_depth(fast):
    if fast:
        pytest.importorskip("igl")
    from robokitchen.evaluation.geometry.embedding import embedded, solid

    m = tm.creation.box(extents=(0.03, 0.03, 0.03))
    target = solid(m.vertices, m.faces)
    source = tm.creation.box(extents=(0.01, 0.01, 0.01))

    def at(x):
        return solid(source.vertices + [x, 0, 0], source.faces)

    assert embedded(target, at(0.019), fast=fast).depth_m == pytest.approx(0.001)
    assert embedded(target, at(0.021), fast=fast).depth_m == 0.0
    with pytest.raises(ValueError):
        solid(m.vertices, m.faces[:-1])
