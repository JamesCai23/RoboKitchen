"""Reparent details and their colliders as complete, free-standing products."""

import shutil
from pxr import UsdGeom as G, UsdPhysics as P, Gf, Sdf
import author as a
from author import cube, cyl, box, prim, rigid, group, wrap, plane, turned


def move_product(src, lo, hi, name, mass, slide=False):
    items = [
        p
        for p in prim(src).GetChildren()
        if p.GetName().split("_")[-1].isdigit()
        and lo <= int(p.GetName().split("_")[-1]) <= hi
    ]
    assert len(items) == hi - lo + 1, (src, lo, hi, len(items))
    b = Gf.Range3d()
    for p in items:
        if p.HasAPI(P.CollisionAPI):
            b.UnionWith(a.cache.ComputeWorldBound(p).ComputeAlignedRange())
    assert not b.IsEmpty()
    center = b.GetMidpoint()
    body = rigid(group(None, name, [1000 * x for x in center]), mass)
    inv = Gf.Matrix4d().SetTranslate(-center)
    for old in items:
        # Keep original authored references to the existing shared material palette.
        dst = body.GetPath().AppendChild(old.GetName())
        if not Sdf.CopySpec(a.source, old.GetPath(), a.stage.GetRootLayer(), dst):
            raise RuntimeError(f"Cannot reparent {old.GetPath()} into {dst}")
        part = a.stage.GetPrimAtPath(dst)
        xf = G.Xformable(part)
        xf.ClearXformOpOrder()
        xf.AddTransformOp(opSuffix="item").Set(
            G.Xformable(old).ComputeLocalToWorldTransform(0) * inv
        )
        old.SetActive(False)
    if slide:
        cube(body, "rear", (-222, 0, 9), (5, 351, 148), "frost", True)
        a.slider(body, "X", 0.324)
    return body


def split():
    for i in range(2):
        move_product(
            "cold_storage", 762 + 5 * i, 766 + 5 * i, "crisper_" + str(i), 1.2, True
        )
    for i in range(7):
        move_product(
            "cold_storage", 772 + 2 * i, 773 + 2 * i, "citrus_" + str(i), 0.188
        )
    move_product("cold_storage", 786, 792, "sausage_pack", 0.42)
    for src, start, ends in [
        ("cold_storage", 793, [796, 800, 804, 808, 813, 818, 822, 826, 830, 834, 838]),
        ("fridge", 866, [870, 875, 880, 885]),
        (
            "fridge",
            895,
            [897, 900, 905, 910, 915, 920, 925, 929, 933, 938, 942, 946, 951],
        ),
        (
            "fridge",
            961,
            [964, 968, 972, 976, 980, 984, 988, 992, 997, 1001, 1006, 1011, 1016],
        ),
    ]:
        for i in ends:
            kind = next(
                p.GetName().split("_")[0]
                for p in prim(src).GetChildren()
                if p.GetName().endswith("_" + str(i).zfill(4))
            )
            if 866 <= i <= 885:
                kind = "butter"
            elif i == 830:
                kind = "oat_milk"
            mass = {
                "tin": 0.33,
                "cup": 0.16,
                "sachet": 0.132,
                "butter": 0.115,
                "oat_milk": 0.63,
            }.get(kind, 0.29)
            move_product(src, start, i, kind + "_" + str(i), mass)
            start = i + 1
    a.remove(prim("freezer"), 1052, 1057)


def steak(lib):
    # Keep the raw five-stage mesh, UVs and original texture set. Packaged with a tray collider.
    folder = a.root / "assets/beef"
    src = lib / "objects/misc/five_stage_steak_cooking"
    shutil.copytree(src, folder, dirs_exist_ok=True)
    for i, (x, y, z, angle) in enumerate(
        [(-1515, -2257, 1250, 85), (-1530, -1920, 1250, 95), (-1526, -2190, 1517, 97)]
    ):
        tray = rigid(group(None, "ribeye_" + str(i), (x, y, z + 1), angle), 0.347)
        box(tray, "tray", (0, 0, 6), (272, 180, 12), 13, "ink")
        box(tray, "absorbent_pad", (0, 0, 12), (250, 157, 2), 9, "chalk")
        for j, sign in enumerate([-1, 1]):
            box(tray, "rimA" + str(j), (0, sign * 86, 16), (262, 6, 18), 2, "ink")
            box(tray, "rimB" + str(j), (sign * 132, 0, 16), (6, 164, 18), 2, "ink")
        cube(tray, "collision", (0, 0, 22), (270, 178, 44), None, True)
        model = G.Xform.Define(a.stage, a.path(tray, "ribeye")).GetPrim()
        model.GetReferences().AddReference("../../../assets/beef/model.usda")
        for api in ("PhysicsRigidBodyAPI", "PhysxRigidBodyAPI", "PhysicsMassAPI"):
            model.RemoveAppliedSchema(api)
        model.GetChild("Collision").SetActive(False)
        xf = G.Xformable(model)
        xf.ClearXformOpOrder()
        xf.AddTranslateOp(opSuffix="pack").Set(a.v((0, 0, 28)))
        xf.AddScaleOp(opSuffix="pack").Set(Gf.Vec3f(0.693, 0.69, 0.69))
        # Parchment sleeve with a front edge ticket.
        box(tray, "sleeve", (71, 0, 44.3), (78, 179, 1.4), 0.6, "ceramic")
        plane(tray, "ticket", (71, 0, 45.2), (0, 141, 0), (-76, 0, 0), "butcher")
        plane(tray, "price", (71, -89.6, 26), (77, 0, 0), (0, 0, 27), "batch")


def stock():
    for i, (y, key, mat) in enumerate(
        [
            (-2320, "iceMint", "sage"),
            (-2190, "iceBerry", "cranberry"),
            (-2082, "iceVanilla", "putty"),
            (-1920, "iceCocoa", "coffee"),
            (-1793, "iceMint", "sage"),
        ]
    ):
        obj = rigid(
            group(None, "gelato_" + str(i), (-1291, y, 1326), i * 9 - 16), 0.297
        )
        cyl(obj, "collision", (0, 0, 60), 43, 120, None, collider=True)
        turned(
            obj,
            "tub",
            [(0, 35), (1, 38), (6, 39), (27, 40.5), (100, 40.5), (114, 41.6)],
            "ceramic",
        )
        wrap(obj, "sleeve", 40.8, 64, 75, key)
        turned(obj, "press_lid", [(103, 42), (105, 43), (117, 43), (120, 40)], mat)
        cyl(obj, "seal", (0, 0, 108), 43.3, 1.5, "ceramic")
    for i, (x, y, z, angle, key, mat) in enumerate(
        [
            (-1516, -1882, 1517, 5, "peas", "teal"),
            (-1691, -1790, 1517, -9, "berries", "blue"),
            (-1700, -2042, 1517, 4, "dumpling", "ceramic"),
        ]
    ):
        obj = rigid(group(None, "frozen_" + key, (x, y, z + 1), angle), 0.412)
        cube(obj, "collision", (0, 0, 104), (100, 157, 208), None, True)
        rings = []
        import numpy as np

        t = np.arange(48) * np.pi / 24
        for height, w, r in [
            (0, 64, 33),
            (3, 72, 41),
            (22, 76, 49),
            (91, 78, 48),
            (155, 79, 32),
            (190, 78, 4),
            (208, 78, 2),
        ]:
            rings.append(
                np.stack(
                    [
                        r * np.cos(t) * (1 + 0.045 * np.cos(t * 7)),
                        w * np.sin(t),
                        height + 0 * t,
                    ],
                    1,
                )
            )
        a.loft(obj, "pouch", rings, mat)
        # Match the printed patch to the changing curvature of the sealed pouch.
        rows = [22, 91, 155]
        face = []
        uv = []
        for row, h in enumerate(rows):
            for j in range(-9, 10):
                pt = rings[row + 2][j].copy()
                pt[0] += 0.55
                face.append(pt)
                uv.append(
                    (
                        0.5 + 0.5 * np.sin(j * np.pi / 24) / np.sin(9 * np.pi / 24),
                        (h - 22) / 133,
                    )
                )
        a.mesh(
            obj,
            "film",
            face,
            [(k, k + 1, k + 20, k + 19) for k in range(38) if (k + 1) % 19],
            key,
            uv,
        )
        box(obj, "crimp", (0, 0, 205), (5, 156, 6), 1, "chalk")
    cube(prim("cold_storage"), "freezerVent", (0, 678, 1640), (474, 10, 122), "chalk")
    for i in range(13):
        box(
            prim("cold_storage"),
            "louvre" + str(i),
            ((i - 6) * 31, 672, 1640),
            (11, 2, 74),
            3,
            "ink",
        )
