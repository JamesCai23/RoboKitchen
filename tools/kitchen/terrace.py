"""A glazed pocket door, fixed sidelight and enclosed, daylit breakfast alcove."""

import numpy as np
from pxr import UsdLux, Gf, UsdGeom as G
from author import cube, group, rigid, slider, material, cyl, mesh, plane, turned, line
import author as a


def light(parent, name, position, radius, intensity, color):
    l = UsdLux.SphereLight.Define(a.stage, a.path(parent, name))
    l.AddTranslateOp().Set(a.v(position))
    l.CreateRadiusAttr(radius * 0.001)
    l.CreateIntensityAttr(intensity)
    l.CreateColorAttr(Gf.Vec3f(*color))
    l.CreateSpecularAttr(0.14)


def botanical(parent, name, x, y, z, scale):
    pot = group(parent, name, (x, y, z))
    G.Xformable(pot).AddScaleOp().Set(Gf.Vec3f(scale))
    turned(
        pot, "pot", [(0, 105), (4, 116), (292, 154), (304, 159), (316, 153)], "ceramic"
    )
    cyl(pot, "soil", (0, 0, 317), 149, 4, "coffee")
    rng = np.random.default_rng(4)
    for i in range(17):
        t = 2.39996 * i
        f = np.array([np.sin(t), np.cos(t), 0])
        u = np.array([-np.cos(t), np.sin(t), 0])
        h = np.array([0, 0, 1])
        reach = (220 + 0.75 * i**2) * rng.uniform(0.85, 1.08)
        height = 870 - i * 35
        A = 56 * f + h * 322
        B = f * reach * 0.57 + h * (height + 305)
        line(pot, "stem" + str(i), A, B, 4, "leaf")
        vs = []
        for k in np.linspace(0, 1, 14):
            c = B + f * reach * 0.68 * k + h * ((415 - 18 * i) * k - 186 * k * k)
            for side in [-1, 0, 1]:
                vs.append(
                    c + (u * side * 96 - h * abs(side) * 31) * np.sin(k * np.pi) ** 0.67
                )
        mesh(
            pot,
            "blade" + str(i),
            vs,
            [(n, n + 3, n + 4, n + 1) for n in range(39) if n % 3 < 2],
            ["leaf", "olive", "leaf"][i % 3],
        )


def make():
    material("limestone", "e4d8c8", rough=0.72)
    material("oak", "ad8162", rough=0.52)
    material("silverleaf", "809a8c", rough=0.65)
    material("frame", "51463e", metal=0.65, rough=0.3)
    material("bronzewood", texture="materials/kitchen_01/texture/dining_walnut.jpg")
    p = group(None, "garden_wall")
    # An actual return beyond the glass so grazing-angle reflections never expose the void.
    cube(p, "floor", (0, -5160, -26), (4120, 1320, 52), "oak", True)
    cube(p, "ceiling", (0, -5240, 2625), (4150, 1180, 50), "chalk", True)
    cube(p, "back", (-45, -5765, 1300), (3810, 70, 2600), "limestone", True)
    for i, x in enumerate((-1995, 1905)):
        cube(
            p,
            "return_" + str(i),
            (x, -5122 if not i else -5312, 1300),
            (90, 1384 if not i else 1004, 2600),
            "limestone",
            True,
        )
    for i, (x, w) in enumerate(((-1490, 920), (1445, 830))):
        cube(p, "wing" + str(i), (x, -4380, 1300), (w, 95, 2600), "limestone", True)
        cube(p, "trim" + str(i), (x, -4325, 66), (w, 15, 132), "chalk")
        cube(p, "topCornice" + str(i), (x, -4323, 2555), (w, 18, 88), "chalk")
    cube(p, "header", (0, -4380, 2470), (2060, 95, 260), "limestone", True)
    cube(p, "fascia", (0, -4307, 2354), (2160, 29, 86), "frame")
    cube(p, "runner", (0, -4378, 6), (2060, 121, 12), "frame", True)
    for i, x in enumerate([-1013, 1013]):
        cube(p, "jamb" + str(i), (x, -4379, 1176), (34, 110, 2328), "frame", True)
    for index, (x, y) in enumerate([(-497, -4414), (497, -4348)]):
        leaf = group(None, "glass_slider" if index else "glass_panel", (x, y, 1175))
        if index:
            rigid(leaf, 14.0)
            slider(leaf, "X", -0.907)
        for side in [-1, 1]:
            cube(
                leaf,
                "stile" + str(1 + side),
                (side * 479, 0, 0),
                (36, 38, 2318),
                "frame",
                True,
            )
            cube(
                leaf,
                "rail" + str(1 + side),
                (0, 0, side * 1137),
                (922, 38, 44),
                "frame",
                True,
            )
            cube(
                leaf,
                "mullion" + str(1 + side),
                (0, 0, side * 714),
                (922, 22, 17),
                "frame",
            )
        for j, (z, h) in enumerate([(-919, 391), (0, 1410), (919, 391)]):
            cube(leaf, "centre" + str(j), (0, 0, z), (16, 22, h), "frame")
        cube(leaf, "safety_glass", (0, 0, 0), (922, 5, 2230), None, True)
        for j, (zc, h) in enumerate([(-919, 391), (0, 1410), (919, 391)]):
            for side in [-1, 1]:
                plane(
                    leaf,
                    "pane" + str(j) + "_" + str(side + 1),
                    (side * 234.5, 0, zc),
                    (-453, 0, 0),
                    (0, 0, h),
                    "glazing",
                )
        if index:
            for sign in [-1, 1]:
                cyl(
                    leaf,
                    "mount" + str(sign + 1),
                    (479, 47, sign * 200 - 95),
                    11,
                    56,
                    "brass",
                    "Y",
                    True,
                )
            cyl(leaf, "handle", (479, 87, -95), 13, 500, "brass", collider=True)
    # Slim oak console and window beyond the partition.
    cube(p, "baseboard", (-45, -5719, 70), (3810, 22, 140), "chalk")
    cube(p, "window", (-50, -5727, 1665), (2670, 4, 1450), "daylight")
    for n, x in enumerate([-1400, -500, 400, 1300]):
        cube(p, "bar" + str(n), (x, -5693, 1660), (36, 56, 1468), "ceramic")
    for n, z in enumerate([900, 2420]):
        cube(p, "cross" + str(n), (-50, -5691, z), (2790, 66, 52), "ceramic")
    cube(p, "console", (0, -5483, 387), (1824, 446, 686), "coffee")
    for n in range(4):
        x = (n - 1.5) * 455
        plane(
            p,
            "front" + str(n),
            (x, -5259, 387),
            (-448, 0, 0),
            (0, 0, 672),
            "bronzewood",
        )
        cyl(p, "knob" + str(n), (x + 129, -5244, 629), 13, 28, "brass", "Y")
    cube(p, "worktop", (0, -5483, 747), (1880, 480, 34), "putty")
    botanical(p, "palm", -1434, -5110, 0, 1.06)
    botanical(p, "fig", 515, -5410, 765, 0.62)
    v = group(p, "vase", (-580, -5460, 764))
    turned(
        v,
        "vase",
        [(0, 70), (28, 92), (111, 118), (175, 98), (220, 42), (295, 35), (300, 40)],
        "sage",
    )
    for n in range(3):
        cyl(p, "dish" + str(n), (-248, -5404, 780 + n * 32), 130 - n * 6, 30, "ceramic")
    # Matte artwork on the kitchen-side pier.
    cube(p, "picture", (-1482, -4313, 1460), (556, 38, 776), "coffee")
    cube(p, "mount", (-1482, -4291, 1460), (533, 6, 751), "ceramic")
    cube(p, "poster", (-1482, -4287, 1460), (405, 2, 590), "silverleaf")
    sun = group(p, "printSun", (-1430, -4285, 1560))
    t = np.arange(72) * np.pi / 36
    mesh(
        sun,
        "disc",
        np.column_stack([96 * np.cos(t), t * 0, 96 * np.sin(t)]),
        [tuple(range(72))],
        "ivory",
    )
    mesh(
        p,
        "hills",
        [
            (-1684, -4282, 1166),
            (-1280, -4282, 1166),
            (-1280, -4282, 1400),
            (-1404, -4282, 1328),
            (-1684, -4282, 1526),
        ],
        [(0, 1, 2, 3, 4)],
        "teal",
    )
    light(p, "windowBounce", (0, -4870, 2160), 258, 135, (1.0, 0.87, 0.7))
    for n, x in enumerate([-1530, 1450]):
        cyl(p, "spot" + str(n), (x, -3920, 2598), 62, 4, "opal")
        light(p, "wash" + str(n), (x, -3930, 2415), 93, 99, (1.0, 0.85, 0.68))
