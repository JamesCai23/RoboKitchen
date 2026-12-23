"""Slow motion of measured poses and actual evolving mesh, no invented keyframes."""

import ctypes
import subprocess
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from robokitchen.behaviors.interaction.cutting import variants

W, H = 1440, 810
DARK = "#16262b"
INK = "#eff4ee"
GRAY = "#9fb3b7"
MINT = "#80e6bf"
GOLD = "#f9c169"
FONT = "/usr/share/fonts/truetype/"
NAMES = {"zucchini": "Zucchini", "mushroom": "Mushroom", "eggplant": "Eggplant"}
COLORS = np.array(
    [[85, 170, 164], [136, 220, 190], [255, 205, 104], [252, 114, 69], [222, 53, 62]]
)
BASIS = np.array(
    [
        [0.94, 0.342, 0],
        [0.342 * 0.75, -0.94 * 0.75, -0.661],
        [-0.342 * 0.661, 0.94 * 0.661, -0.75],
    ]
)
BASIS[2] *= -1
S = 2
CW, CH = 438, 339


@lru_cache(None)
def font(size, weight):
    file = {"bold": "DejaVuSans-Bold", "mono": "DejaVuSansMono", "book": "DejaVuSans"}[
        weight
    ]
    return ImageFont.truetype(FONT + "dejavu/" + file + ".ttf", size)


def text(draw, x, y, value, size=19, color=INK, weight="book", anchor="la"):
    draw.text((x, y), value, fill=color, font=font(size, weight), anchor=anchor)


def palette(d):
    return np.stack(
        [np.interp(d, np.linspace(0, 0.6, len(COLORS)), ch) for ch in COLORS.T], -1
    )


def build(cache):
    src = Path(__file__).with_name("surface.cpp")
    dll = cache / "surface.so"
    subprocess.run(
        ["g++", "-std=c++17", "-O3", "-fPIC", "-shared", str(src), "-o", str(dll)],
        check=True,
    )
    fn = ctypes.CDLL(str(dll)).surface
    fn.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    fn.restype = None
    return fn


def project(p, centre, scale):
    return (p - centre) @ BASIS.T * (scale * S) + np.array(
        [CW * S / 2, CH * S / 2, 0.0]
    )


def field(data, t, draw_mesh, centre, scale):
    buf = np.zeros((CH * S, CW * S, 3), np.float32)
    buf[:, :, 0] = -1.0e5
    n = len(data["whole_xyz"])
    for key in ("whole",) if t < n else ("a", "b"):
        j = t if t < n else t - n
        p = project(data[key + "_xyz"][j], centre, scale)
        xyz = np.ascontiguousarray(np.c_[p, data[key + "_mm"][j]], np.float32)
        f = np.ascontiguousarray(data[key + "_f"], np.int32)
        draw_mesh(
            CW * S, CH * S, buf.ctypes.data, xyz.ctypes.data, len(f), f.ctypes.data
        )
    img = np.empty(buf.shape, np.uint8)
    img[:] = (25, 43, 49)
    for z in np.arange(-0.05, 0.051, 0.01):
        for axis in (0, 1):
            pts = np.array([[z, -0.06, 0], [z, 0.06, 0]])
            if axis:
                pts = pts[:, [1, 0, 2]]
            a, b = np.round(project(pts, centre, scale)[:, :2]).astype(int)
            cv2.line(img, a, b, (35, 56, 62), 1, cv2.LINE_AA)
    mask = buf[:, :, 0] > -1.0e4
    disp = buf[:, :, 1][mask]
    img[mask] = (palette(disp) * buf[:, :, 2][mask, None]).clip(0, 255).astype("u1")
    if t < n and data["trace"][t, 1] > 0:
        origin, _normal, axis, _up = data["edge"][t]
        # Dotted projected line denotes actuator location even behind material.
        points = project(
            origin + np.linspace(-0.027, 0.027, 38)[:, None] * axis, centre, scale
        )
        for p in points:
            cv2.circle(
                img, tuple(p[:2].astype(int)), 3, (255, 245, 218), -1, cv2.LINE_AA
            )
    return Image.fromarray(cv2.resize(img, (CW, CH), interpolation=cv2.INTER_AREA))


def movie(cache, output, preview=False):
    cv2.setNumThreads(1)
    raster = build(cache)
    output.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        "20",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    from contextlib import nullcontext

    with (
        nullcontext() if preview else subprocess.Popen(cmd, stdin=subprocess.PIPE)
    ) as proc:
        for page, kind in enumerate(NAMES):
            sets = []
            for label, item, tool, warm in variants():
                if kind == item:
                    with np.load(cache / (label + ".npz")) as f:
                        sets.append(dict(f))
            pos = np.concatenate(
                [
                    v.reshape(-1, 3)
                    for d in sets
                    for k, v in d.items()
                    if k.endswith("_xyz")
                ]
            )
            q = pos @ BASIS.T
            centre = np.linalg.solve(BASIS, 0.5 * (q.min(0) + q.max(0)))
            scale = min(
                8600.0, (CW - 32) / np.ptp(q[:, 0]), (CH - 30) / np.ptp(q[:, 1])
            )
            for t in [18] if preview else range(len(sets[0]["trace"])):
                im = Image.new("RGB", (W, H), "#101d22")
                d = ImageDraw.Draw(im)
                text(
                    d,
                    42,
                    27,
                    "ROBOKITCHEN    /    MATERIAL RESPONSE",
                    17,
                    MINT,
                    "bold",
                )
                text(d, 40, 53, NAMES[kind], 44, INK, "bold")
                text(
                    d,
                    W - 42,
                    28,
                    f"{page + 1:02d}   /   03    •    1/3 SPEED",
                    17,
                    GRAY,
                    "mono",
                    "ra",
                )
                text(
                    d,
                    W - 42,
                    65,
                    f"{sets[0]['trace'][t, 0]:.2f} s",
                    30,
                    INK,
                    "mono",
                    "ra",
                )
                for j, data in enumerate(sets):
                    x = 40 + j * 460
                    _seconds, force, depth, peak, _temp, heat = data["trace"][t]
                    split = t >= len(data["whole_xyz"])
                    d.rounded_rectangle((x, 133, x + CW, 643), 14, fill=DARK)
                    text(
                        d,
                        x + 18,
                        150,
                        ["Cold  /  turner", "Hot  /  turner", "Cold  /  knife"][j],
                        23,
                        INK,
                        "bold",
                    )
                    text(
                        d,
                        x + 18,
                        188,
                        [
                            "22 °C     3.50 mm     8 N",
                            "92 °C     3.50 mm     8 N",
                            "22 °C     0.25 mm    12 N",
                        ][j],
                        17,
                        GRAY,
                        "mono",
                    )
                    im.paste(field(data, t, raster, centre, scale), (x, 218))
                    state = (
                        "Separated"
                        if split
                        else ("Cutting" if depth else "Pressing")
                        if force
                        else "Intact"
                    )
                    text(
                        d,
                        x + 18,
                        568,
                        state,
                        21,
                        MINT if split else GOLD if force else INK,
                        "bold",
                    )
                    text(
                        d,
                        x + CW - 18,
                        570,
                        f"{1000 * depth:.2f} mm feed",
                        18,
                        INK,
                        "mono",
                        "ra",
                    )
                    text(d, x + 18, 606, f"{peak:.3f} mm peak", 17, GRAY, "mono")
                    text(
                        d, x + CW - 18, 606, f"{heat:.1f} J in", 17, GRAY, "mono", "ra"
                    )
                text(d, 41, 669, "Surface displacement", 18, INK, "bold")
                for i, c in enumerate(palette(np.linspace(0, 0.6, 215))):
                    d.line((312 + i, 673, 312 + i, 685), fill=tuple(c.astype(int)))
                text(d, 285, 669, "0", 17, GRAY, "mono")
                text(d, 540, 669, "0.6 mm", 17, GRAY, "mono")
                text(d, 672, 669, "• • •   Actuator line", 18, INK)
                px = int(0.01 * scale)
                d.line((1380 - px, 680, 1380, 680), fill=INK, width=3)
                text(d, 1366 - px, 669, "10 mm", 17, INK, "mono", "ra")
                text(
                    d,
                    41,
                    714,
                    "Initial tissue temperature   /   Edge width   /   Force limit      •      Prescribed actuator, native PhysX support and fragment motion",
                    16,
                    GRAY,
                )
                d.rounded_rectangle((41, 765, 1399, 769), 2, fill="#30494d")
                d.rounded_rectangle(
                    (41, 765, 41 + int(1358 * (t + 1) / len(data["trace"])), 769),
                    2,
                    fill=MINT,
                )
                if t == 18:
                    im.save(cache / (kind + ".png"))
                if not preview:
                    proc.stdin.write(im.tobytes())
            for _ in range(14):
                if not preview:
                    proc.stdin.write(im.tobytes())
        if preview:
            return
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Encoder failed")


def single(folder, preview):
    """Encode one guided cut using its deformed surfaces and measured load."""
    with np.load(folder / "cut.npz") as f:
        data = dict(f)
    raster = build(folder)
    pos = np.concatenate(
        [v.reshape(-1, 3) for key, v in data.items() if key.endswith("_xyz")]
    )
    q = pos @ BASIS.T
    centre = np.linalg.solve(BASIS, 0.5 * (q.min(0) + q.max(0)))
    scale = min(8600.0, (CW - 32) / np.ptp(q[:, 0]), (CH - 30) / np.ptp(q[:, 1]))
    dest = folder / "cut.mp4"

    def frame(t):
        im = Image.new("RGB", (520, 500), "#101d22")
        draw = ImageDraw.Draw(im)
        text(draw, 40, 23, "ZUCCHINI   /   KNIFE", 19, MINT, "bold")
        text(draw, 480, 23, "1/3 SPEED", 16, GRAY, "mono", "ra")
        im.paste(field(data, t, raster, centre, scale), (40, 66))
        sec, force, depth, peak, *_ = data["trace"][t]
        text(
            draw,
            40,
            417,
            f"{sec:.2f} s    {force:.2f} N    {depth * 1000:.1f} mm feed",
            17,
            INK,
            "mono",
        )
        text(
            draw,
            40,
            453,
            "Two fragments" if t >= len(data["whole_xyz"]) else "One piece",
            18,
            MINT,
            "bold",
        )
        text(draw, 480, 453, f"{peak:.2f} mm peak", 17, GRAY, "mono", "ra")
        return im

    n = len(data["trace"])
    preview_path = folder / "cut.png"
    frame(min(n - 1, len(data["whole_xyz"]) + 5)).save(preview_path)
    if preview:
        return preview_path
    with subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "520x500",
            "-r",
            "20",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(dest),
        ],
        stdin=subprocess.PIPE,
    ) as proc:
        for t in range(n):
            proc.stdin.write(frame(t).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Cut encoder failed")
    return dest
