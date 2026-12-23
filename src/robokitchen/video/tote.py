"""Evidence frames and motion plots for tote load tests."""

from functools import lru_cache
import csv
import json
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from robokitchen.evaluation.tote import AXES, GROUPS, HZ, Case
from robokitchen.scenes.kitchen.tote import topology


class Capture:
    def __init__(self, env, out):
        self.env = env
        self.folder = out / "frames"
        self.folder.mkdir(exist_ok=True)
        for _ in range(5):
            env.frame()

    def record(self, step):
        frame = self.env.frame()
        if not frame:
            raise RuntimeError("Missing table frame")
        (self.folder / f"{step:05}.jpg").write_bytes(frame)


INK = "#153b41"
TEAL = "#087b76"
RUST = "#c44e28"
MUTED = "#506d70"
PAPER = "#f4f5ef"


@lru_cache(None)
def font(size, bold):
    try:
        return ImageFont.truetype(
            "DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size
        )
    except OSError:
        return ImageFont.load_default(size)


def title(case):
    kind = case.kind
    if kind == "rest":
        return "Empty bag" if case.empty else "Loaded bag at rest"
    if kind == "unstitched":
        return "Control  /  stitches removed"
    if kind == "grasp":
        return "Viewer handle pull  /  70 N limit"
    if kind == "transport":
        return "Lift, move 105 mm and set down  /  70 N limit"
    if kind == "drag":
        return (
            f"Viewer drag  /  {case.newtons:g} N limit  /  {case.ramp / HZ:.2f} s ramp"
        )
    if kind == "squeeze":
        return (
            "Empty" if case.empty else "Loaded"
        ) + f"  /  squeeze  {case.newtons:g} N per side"
    label = {
        "single": "One handle",
        "pair": "Two handles",
        "press": "Top press",
        "pulse": "Lift at base" if case.axis[2] else "Side push",
    }[kind]
    return f"{label}  /  {case.newtons:g} N  /  {case.duration / HZ:.2f} s"


def phase(case, step):
    if not case.duration:
        return "OBSERVE"
    t = step - case.start
    if t <= 0:
        return "SETTLE"
    if t > case.duration:
        return "RELEASED"
    if case.kind in ("press", "squeeze") and t > case.duration - 36:
        return "RETRACT"
    return "LOAD"


class Panel:
    """Replay a camera sample next to the measured bag-local trajectories."""

    def __init__(self, folder, profile, case):
        self.folder = folder
        self.profile = profile
        self.case = case
        self.bag = np.genfromtxt(folder / "bag.csv", names=True, delimiter=",")
        self.steps = range(0, case.steps + 1, case.stride)
        with np.load(folder / "motion.npz") as data:
            rim, _ = topology(data["faces"], data["tags"])
            pose = data["poses"][:, 0]
            self.mouth = (
                (data["cloth"][:, rim] - pose[:, None, :, 3]) @ (pose[:, :, :3] @ AXES)
            )[:, :, :2]
        self.paths = {}
        if not case.empty:
            with (folder / "items.csv").open() as f:
                rows = {name: [] for name in GROUPS}
                for row in csv.DictReader(f):
                    rows[row["item"]].append(
                        [float(row["bag_m_" + i]) for i in "xy"]
                        + [int(row["inside_segments"])]
                    )
                self.paths = {name: np.asarray(path) for name, path in rows.items()}

    def preview_step(self):
        # Show a difficult instant, never choose a trial by its outcome.
        b = self.bag
        severity = np.maximum(1 - b["low_ratio"], 1 - b["opening_ratio"])
        if self.case.kind == "squeeze":
            severity = 1 - b["width_ratio"]
        elif self.case.kind in ("single", "pair", "transport", "grasp"):
            severity = b["front_travel_mm"]
        elif self.case.kind in ("pulse", "drag"):
            severity = (
                abs(b["z_m"] - b["z_m"][self.case.start // 2]) + 0.002 * b["tilt_deg"]
            )
        return max(self.steps, key=lambda i: severity[i // 2])

    def frame(self, step):
        image = Image.new("RGB", (1280, 744), PAPER)
        d = ImageDraw.Draw(image)

        def text(x, y, label, size=16, color=INK, bold=False, anchor="lm"):
            d.text((x, y), label, font=font(size, bold), fill=color, anchor=anchor)

        i = step // 2
        b = self.bag
        case = self.case
        text(
            24,
            24,
            f"ROBOKITCHEN     /     {self.profile.upper()}     /     {self.folder.name.upper()}",
            15,
            TEAL,
            True,
        )
        text(24, 58, title(case), 28, INK, True)
        code = phase(case, step)
        text(1080, 44, code, 18, RUST if code == "LOAD" else TEAL, True, "rm")
        text(1256, 44, f"{step / HZ:.2f} s", 28, INK, True, "rm")
        with Image.open(self.folder / "frames" / f"{step:05}.jpg") as src:
            image.paste(src.resize((832, 468), Image.Resampling.BILINEAR), (24, 88))
        d.rounded_rectangle((872, 88, 1256, 556), 12, fill="white")
        text(890, 110, "TOP VIEW   /   BAG FRAME", 15, TEAL, True)

        def project(path):
            return (
                (path * [620.0, -620.0] + [1064, 245])
                .clip([884, 132], [1243, 358])
                .round()
                .astype(int)
                .tolist()
            )

        d.polygon(
            [tuple(p) for p in project(self.mouth[i])],
            fill="#e5f2ea",
            outline=TEAL,
            width=3,
        )
        for n, (name, path) in enumerate(self.paths.items()):
            xy = [tuple(p) for p in project(path[max(0, i - 12) : i + 1, :2])]
            color = TEAL if path[i, 2] else RUST
            if len(xy) > 1:
                d.line(xy, fill=color, width=2)
            x, y = xy[-1]
            d.ellipse((x - 11, y - 11, x + 11, y + 11), fill=color, outline="white")
            text(x, y, str(n + 1), 12, "white", True, "mm")
            text(
                890 + 174 * (n // 7),
                387 + 22 * (n % 7),
                f"{n + 1:02}   {name.replace('_', ' ')}",
                15,
                color,
                not bool(path[i, 2]),
            )
        if not self.paths:
            text(1064, 438, "No groceries", 19, MUTED, False, "mm")
        readings = [
            ("Input peak", "load_N", 80, "N", TEAL),
            ("Rim height  /  p10", "low_mm", 420, "mm", TEAL),
            ("Opening", "opening_ratio", 1.5, "%", TEAL),
            ("Base tilt", "tilt_deg", 180, "°", INK),
            ("Outside now", "outside", len(GROUPS), "", RUST),
        ]
        if case.kind in ("pair", "single", "transport", "grasp"):
            readings[1:4] = [
                ("Front clip rise", "front_travel_mm", 850, "mm", TEAL),
                ("Base + load rise", "joint_rise_mm", 300, "mm", TEAL),
                ("Front edge p95", "front_edge_p95", 3, "x", INK),
            ]
        elif case.kind == "squeeze":
            readings[1:3] = [
                ("Jaw gap", "pad_gap_mm", 430, "mm", TEAL),
                ("Mid width", "width_mm", 350, "mm", TEAL),
            ]
        elif case.kind == "press":
            readings[2] = ("Plate height", "pad_height_mm", 500, "mm", TEAL)
        for n, (name, key, scale, unit, color) in enumerate(readings):
            x = 24 + 249 * n
            values = b[key]
            val = values[i]
            if key == "load_N":
                val = values[max(0, i - case.stride // 2 + 1) : i + 1].max()
                if case.kind == "squeeze":
                    name += "  /  jaw"
            if unit == "%":
                val *= 100
            label = (
                f"{val:.1f} {unit}"
                if key in ("load_N", "front_edge_p95", "joint_rise_mm")
                else f"{val:.0f} {unit}"
            )
            if key == "outside":
                label = "—" if case.empty else f"{int(val)} / {len(GROUPS)}"
            text(x, 585, name, 16, MUTED)
            text(x, 616, label, 24, color, True)
            points = [
                tuple(p)
                for p in np.column_stack(
                    (
                        np.linspace(x, x + 230, len(b)),
                        687 - 44 * np.clip(values / scale, 0, 1),
                    )
                ).astype(int)
            ]
            d.line((x, 688, x + 230, 688), fill="#c4d6d1")
            d.line(points, fill="#c4d6d1", width=2)
            if i:
                d.line(points[: i + 1], fill=color, width=2)
            a, c = points[i]
            d.ellipse((a - 4, c - 4, a + 4, c + 4), fill=color)
        speed = case.stride / 6
        text(
            24,
            717,
            f"Isaac Sim   /   {speed:g}x time   /   input peak since last frame   /   orange = all centers outside   /   0.4 s trails clipped to panel",
            15,
            MUTED,
        )
        return image


def render(folder, preview=False):
    config = json.loads((folder / "tote.json").read_text())
    if not (folder / "evaluation.json").exists():
        raise ValueError("Run robokitchen eval on the recording first")

    def panels():
        for name, args in config["trials"].items():
            yield Panel(folder / name, config["profile"], Case(**args))

    if preview:
        target = folder / "preview"
        target.mkdir(exist_ok=True)
        for p in panels():
            p.frame(p.preview_step()).save(
                target / (p.folder.name + ".jpg"), quality=92
            )
        return target

    target = folder / "tote.mp4"
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "1280x744",
        "-framerate",
        "10",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(target),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for p in panels():
            for step in p.steps:
                proc.stdin.write(p.frame(step).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Tote video encode failed")
    return target
