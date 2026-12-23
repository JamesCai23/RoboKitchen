"""Countertop tools, hardware and finishes. No authored animation."""

import math
import numpy as np
from pxr import UsdGeom as G, UsdPhysics as P, Gf
from scipy.spatial.transform import Rotation
import author as a
from author import (
    prim,
    cube,
    cyl,
    box,
    turned,
    wrap,
    line,
    mesh,
    plane,
    group,
    loft,
    bind,
    material,
)


def fascia():
    room = prim("room")
    a.remove(room, 89, 113)
    for i, x in enumerate([-1330, -880, -470, 580, 1340]):
        p = group(room, "duplex_" + str(i), (x, 728, 1112))
        box(p, "plate", (0, 0, 0), (79, 10, 121), 6, "ceramic", True)
        for n, z in enumerate([-22, 27]):
            t = group(p, "receptacle_" + str(n), (0, 0, z))
            # Rounded NEMA duplex faces with asymmetric slots, U-shaped ground and central screw.
            box(t, "shadow", (0, -5.6, 0), (39, 1.2, 37), 16, "putty")
            box(t, "face", (0, -7, 0), (37, 2, 35), 15, "ceramic")
            if n and not i:
                continue
            for j, dx in enumerate([-6.35, 6.35]):
                box(
                    t,
                    "slot" + str(j),
                    (dx, -8.2, 4),
                    (2.4, 0.6, 9.0 - j * 1.8),
                    0.8,
                    "ink",
                )
            cyl(t, "earth", (0, -8.3, -7), 3.15, 0.6, "ink", "Y")
            cube(t, "base", (0, -8.3, -8.6), (6.3, 0.6, 3.2), "ink")
        cyl(p, "screw", (0, -5.36, 2), 2.7, 0.62, "inox", "Y")
        cube(p, "groove", (0, -5.75, 2), (4, 0.22, 0.63), "charcoal")
    washer = prim("washer_door")
    for i, x in enumerate([-272, -209, -148, -92, -12, 44, 105, 168]):
        a.remove(washer, 1116 + i * 3, 1116 + i * 3)
        plane(
            washer,
            "cycle_" + str(i),
            (x + 52, -32.1, 718),
            (40, 0, 0),
            (0, 0, 9),
            "wash" + str(i),
        )
        cyl(
            washer,
            "button_bezel" + str(i),
            (x + 52, -32.4, 699),
            10.34,
            0.65,
            "chrome",
            "Y",
        )
        cyl(washer, "button_face" + str(i), (x + 52, -33, 699), 9.43, 0.7, "inox", "Y")
        cyl(
            washer,
            "led" + str(i),
            (x + 52, -31, 734),
            1.35,
            1,
            "lcd" if i == 2 else "charcoal",
            "Y",
        )
    plane(washer, "countdown", (0, -32.4, 730), (40, 0, 0), (0, 0, 18), "clock")
    for i in [-1, 1]:
        box(washer, "bracket" + str(i + 1), (i * 87, -37, 670), (16, 14, 6), 2, "inox")
    box(washer, "rail", (0, -62, 679), (201, 6, 14), 2, "inox")
    box(washer, "railLip", (0, -66, 675), (196, 2, 2), 0.9, "chrome")


def pantry():
    material("green_glass", "303820", 0.23, 0.15)
    material("grind", "412e21", 0.03, 0.61)
    material("ground", "e7ded1", 0.04, 0.63)
    material("copper", "bc8059", 0.82, 0.22)
    material("ivory", "ebe1cb", 0, 0.35)
    # Use the physical radii and the two-part collision profiles of the prior shakers.
    oil = prim("oil")
    a.remove(oil, 2646, 2652)
    turned(
        oil,
        "olive_glass",
        [
            (0, 28),
            (1, 31),
            (4, 33),
            (158, 33),
            (167, 32),
            (175, 29),
            (184, 22),
            (189, 15),
            (195, 13),
            (229, 13),
            (230, 14.5),
            (234, 14.5),
        ],
        "green_glass",
    )
    cyl(oil, "base_collider", (0, 0, 84), 33, 168, None, collider=True)
    cyl(oil, "neck_collider", (0, 0, 206), 15.5, 76, None, collider=True)
    turned(oil, "shoulder_collider", [(168, 32), (191, 14)], None, n=16)
    P.CollisionAPI.Apply(oil.GetChild("shoulder_collider"))
    P.MeshCollisionAPI.Apply(oil.GetChild("shoulder_collider")).CreateApproximationAttr(
        "convexHull"
    )
    wrap(oil, "extra_virgin", 33.35, 88, 99, "evoo", angle=16)
    turned(oil, "cap", [(213, 14), (214, 15.1), (245, 15.1), (246, 14)], "brass")
    for i, z in enumerate([216, 220, 222, 242]):
        cyl(oil, "crimp_" + str(i), (0, 0, z), 15.4, 1, "ink")
    for i, z in enumerate([10, 14, 161]):
        cyl(oil, "seam_" + str(i), (0, 0, z), 33.1 if i < 2 else 32.97, 0.85, "brass")
    oil.GetAttribute("physics:mass").Set(0.73)
    for key, n, c, h in [("salt", 2653, "ground", 89), ("pepper", 2666, "grind", 100)]:
        p = prim(key)
        a.remove(p, n, n + 1)
        turned(
            p,
            "jar",
            [
                (0, 29),
                (3, 32.8),
                (h - 9, 32.8),
                (h - 3, 32),
                (h + 2, 30),
                (h + 9, 17),
                (h + 18, 17),
            ],
            c,
        )
        wrap(p, "label", 33.03, 43, 47, key + "Wrap", angle=23 if key == "salt" else -9)
        cyl(p, "ring", (0, 0, 3), 33, 2, "inox")
        cyl(p, "gasket", (0, 0, h + 8), 18.3, 2, "charcoal")
        cyl(p, "necklip", (0, 0, h + 10), 18.2, 1, "chrome")
        if key == "pepper":
            # Irregular exposed peppercorns below the mill.
            rng = np.random.default_rng(29)
            pts = []
            faces = []
            for j in range(4):
                for t in np.arange(39) * 2 * math.pi / 39 + j * 0.34:
                    c0 = [
                        31 * math.cos(t),
                        31 * math.sin(t),
                        70 + 5 * j + rng.normal(0, 0.45),
                    ]
                    b = len(pts)
                    pts.extend(
                        np.vstack((np.eye(3), -np.eye(3))) * rng.uniform(2.36, 3.25)
                        + c0
                    )
                    for ix in (0, 3):
                        for iy in (1, 4):
                            for iz in (2, 5):
                                faces.append([b + ix, b + iy, b + iz])
            mesh(p, "peppercorns", pts, faces, "obsidian")
        else:
            for i in range(3):
                cyl(p, "flute" + str(i), (0, 0, 70 + 4 * i), 33.05, 1.7, "ceramic")
    a.remove(prim("jam"), 2643, 2643)
    wrap(prim("jam"), "label", 32.35, 47, 47, "jamWrap", angle=39)
    # A low retaining wall prevents the jars from sliding off the platter at reset.
    tray = prim("seasoning_tray")
    for i, t in enumerate(np.arange(28) * 360 / 28):
        g = group(tray, "rail_" + str(i), (0, 0, 0), float(t))
        cube(g, "edge", (136, 0, 32), (6, 30, 12), None, True)
    for k, x, y in [
        ("oil", -1026, 541),
        ("salt", -1100, 523),
        ("pepper", -936, 526),
        ("jam", -1001, 628),
    ]:
        prim(k).GetAttribute("xformOp:translate").Set(a.v((x, y, 937.0)))
        P.MassAPI.Apply(prim(k)).CreateCenterOfMassAttr(
            Gf.Vec3f(0, 0, 0.082 if k == "oil" else 0.045)
        )
    # Decorative bands are hollow so the tools remain visible inside the crock.
    for i, z in enumerate([11, 16, 137, 141]):
        wrap(
            prim("tool_cup"),
            "brim" + str(i),
            74.15,
            z,
            1.5,
            "brass" if i in (1, 2) else "charcoal",
        )
    kettle = prim("kettle")
    for i, (z, r) in enumerate([(7, 88), (11, 89), (173, 63.9), (179, 63)]):
        cyl(
            kettle,
            "spin" + str(i),
            (0, 0, z),
            r,
            1.4,
            "brass" if i in (1, 3) else "ink",
        )
    turned(kettle, "knob_bezel", [(180, 18), (182, 20), (184, 18)], "brass")
    wrap(kettle, "badge", 88, 53, 12, "logo", angle=13, arc=0.59)
    line(kettle, "spout_tip", (-198, 0, 143), (-207, 0, 144), 7.6, "chrome")
    line(kettle, "opening", (-207, 0, 144), (-207.6, 0, 144), 5.45, "obsidian")
    for i, z in enumerate([0, 1, 2]):
        wrap(
            prim("kettle_base"),
            "dial_" + str(i),
            18.17,
            26 + i * 1.4,
            0.6,
            "brass" if i == 1 else "chrome",
            (76, -75),
        )
    for i in range(7):
        t = math.radians(-40 + i * 44)
        cyl(
            prim("kettle_base"),
            "tick_" + str(i),
            (76 + 21 * math.cos(t), -75 + 21 * math.sin(t), 25.5),
            1,
            0.6,
            "ivory",
        )
    plane(
        prim("kettle_base"), "digits", (-73, -71, 26), (28, 0, 0), (0, 12, 0), "clock"
    )


def sink():
    p = prim("compost_lid")
    a.remove(p, 1734, 1737)
    for name in ["lid_1754", "inner_lid_1756"]:
        bind(p.GetChild(name), "sage")
    box(p, "thumb", (0, -160, 1), (88, 21, 10), 7, "sage", True)
    box(p, "grip", (0, -166, 6), (65, 5, 2), 2, "brass")
    box(p, "vent_plate", (0, -73, 6.1), (126, 74, 2), 19, "teal")
    for i in range(12):
        box(p, "slot" + str(i), (-50 + 9 * i, -73, 7.3), (3.2, 48, 1), 1.5, "ink")
    for i in [-1, 1]:
        cyl(p, "pivot" + str(i + 1), (i * 81, 0, 0), 8.2, 8, "brass", "X")
    b = prim("compost")
    box(b, "recess", (0, -77, 19), (87, 2, 22), 4, "teal")
    plane(b, "mark", (0, -78.3, 19), (78, 0, 0), (0, 0, 15), "lid")
    for i in range(3):
        box(b, "base_" + str(i), (0, -76.2, -80 + i * 4), (171, 1.4, 1.6), 0.6, "putty")
    soap = prim("detergent")
    a.remove(soap, 2680, 2680)
    a.remove(soap, 2686, 2688)
    wrap(soap, "handwash", 43.4, 79, 79, "soapWrap", angle=-12)
    for n, z in enumerate([178, 184]):
        cyl(soap, "thread_" + str(n), (0, 0, z), 23.3, 1.4, "brass")
    faucet = prim("faucet")
    for i, z in enumerate([236, 239, 277, 281]):
        cyl(
            faucet,
            "aerator_" + str(i),
            (98.9, -178.42, z),
            23.7,
            1.35,
            "chrome" if i % 2 else "ink",
        )
    tap = prim("tap")
    cyl(tap, "index", (0, 0, 87.5), 8.15, 1.15, "brass")
    for i, color in enumerate(["cranberry", "blue"]):
        cyl(tap, "mix" + str(i), (24.7, (-1) ** i * 5, 2), 2.5, 1.5, color, "X")
    for n, z in enumerate([13, 89]):
        box(
            prim("sponge_caddy"),
            "bar" + str(n),
            (0, -32.4, z),
            (92, 2, 2),
            0.7,
            "brass",
        )


def tools():
    # Rest the knife broadside on the board. The saved cutting fixture retains its sharp pose.
    for n in ["knife_rest", "prep_rest"]:
        prim(n).SetActive(False)
    p = prim("knife")
    p.GetAttribute("xformOp:translate").Set(a.v((-133, 306, 957)))
    q = Rotation.from_euler("ZY", [-94, -90], degrees=True).as_quat()
    p.GetAttribute("xformOp:orient").Set(
        Gf.Quatf(float(q[3]), Gf.Vec3f(*q[:3].tolist()))
    )
    G.Imageable(p.GetChild("panel_1964")).MakeInvisible()
    a.remove(p, 1965, 1967)
    a.remove(p, 1969, 1969)
    t = np.arange(32) * 2 * math.pi / 32
    rings = []
    for y, r, w, z in [
        (-63, 7, 10, 0),
        (-61, 12, 14, 0),
        (-54, 13.4, 15, 0),
        (-29, 13.5, 12, 2),
        (14, 12.8, 11, 2),
        (45, 12, 13, 1),
        (57, 11, 13, 1),
    ]:
        rings.append(np.column_stack((r * np.sin(t), t * 0 + y, z + w * np.cos(t))))
    loft(p, "grip", rings, "obsidian")
    box(p, "tang", (0, -2, 1), (2.2, 119, 26), 1, "inox")
    box(p, "butt", (0, -61, 0), (22, 3.3, 27), 1, "chrome")
    box(p, "bolster", (0, 59, 0), (23, 9, 30), 3, "inox")
    for i, y in enumerate([-44, -4, 37]):
        cyl(p, "pin" + str(i), (0, y, 1), 3.15, 26.8, "chrome", "X")
        cyl(p, "inlay" + str(i), (13.5, y, 1), 1.4, 0.2, "inox", "X")
    blade = p.GetChild("blade_1968")
    pts = np.array(blade.GetAttribute("points").Get()) * 1000
    profile = pts[: len(pts) // 2]
    bind(blade, "inox")
    for sign in [-1, 1]:
        x = 1.53 * sign
        plane(
            p,
            "engraving" + str(sign + 1),
            (x, 113, 6),
            (0, 75, 0),
            (0, 0, 11),
            "steelMark",
        )
        # The polished secondary bevel follows the authored cutting edge.
        contour = profile[:, 1:]
        ys = np.unique(contour[:, 0])
        zs = [min(contour[contour[:, 0] == y, 1]) for y in ys]
        verts = [(x, y, z + d) for y, z in zip(ys, zs) for d in (0, 2.3)]
        mesh(
            p,
            "bevel" + str(sign + 1),
            verts,
            [(i, i + 2, i + 3, i + 1) for i in range(0, len(verts) - 2, 2)],
            "chrome",
        )
    p = prim("spatula/visual")
    p.GetChild("blade").SetActive(False)

    # Solid cheeks and five longitudinal slots with rounded ends. Retain the broad collision proxy.
    def strip(key, sections):
        rings = []
        for x, lo, hi in sections:
            z = 0.43 + 3.35 * ((x + 50) / 100) ** 1.72
            rings.append(
                [
                    (x, lo, z - 0.38),
                    (x, hi, z - 0.38),
                    (x, hi, z + 0.38),
                    (x, lo, z + 0.38),
                ]
            )
        loft(p, key, rings, "inox", smooth=False)

    strip("edge", [(-50, -31.2, 31.2), (-46, -38, 38), (-39, -40, 40)])
    strip("heel", [(25, -32, 32), (42, -24, 24), (50, -16, 16)])
    for i in range(6):
        sec = []
        for x in [-39, -38, -35, -31, -11, 9, 19, 23, 24, 25]:
            width = 40 - (x + 39) * 0.125
            gap = 3.55 * math.sqrt(max(0.0, 1 - (max(0, abs(x + 7) - 27) / 5) ** 2))
            lo = -width if i == 0 else (i - 3) * 10.6 + gap
            hi = width if i == 5 else (i - 2) * 10.6 - gap
            sec.append((x, lo, hi))
        strip("rib" + str(i), sec)
    for i, x in enumerate([184, 193, 291, 296]):
        c = np.array([x, 0, 124 + (x - 179) * 0.47])
        delta = np.array([0.56, 0, 0.26])
        line(p, "lathe" + str(i), c - delta, c + delta, 10 if i < 2 else 12, "brass")
