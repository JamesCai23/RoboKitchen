"""Compose native-rate windows with the solver's audio, diagnostics and steam pass."""

import csv
import gzip
import subprocess
import wave

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from robokitchen.tasks.skillet_mix import CFG, DT, NZ, N
from robokitchen.tasks.skillet_mix.shots import SHOTS, edit

from .skillet import view

W, H = 1152, 648
RATE = CFG["thermal_hz"]

INK = "#14382f"
PAPER = "#fbf8ee"
MONO = ImageFont.truetype("DejaVuSansMono.ttf", 25)
SMALL = ImageFont.truetype("DejaVuSansMono.ttf", 19)
CN = ImageFont.truetype("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", 30)
SUB = ImageFont.truetype("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", 21)


def project(cam, xyz):
    eye, q = cam
    p = (xyz - eye) @ q
    return (W / 2, H / 2) + p[:, :2] / (-p[:, 2:]) * [W * 56 / 36, -W * 56 / 36]


class Vapor:
    """Camera-space approximation. No change to the mass or heat solver."""

    def __init__(self, xy):
        self.xy = xy
        gen = np.random.default_rng(901)
        self.offset = gen.random(len(xy))
        self.drift = gen.uniform(-0.003, 0.003, xy.shape)
        self.noise = gen.normal(size=(256, 256)).astype("f")
        self.haze = np.zeros((H // 4, W // 4), "f")
        self.first = -1

    def apply(self, img, d, steam, s, k):
        a, b, _, mode = SHOTS[s]
        if mode in ("plate", "reserve", "hero"):
            return img
        t = k * DT
        cam = view(mode, t, (t - a) / (b - a))
        wet = d["water"]
        if s != self.first:
            self.haze[:] = 0
            self.first = s
        if steam < 0.057:
            return img
        # Water on hot pan cells supports small short-lived bubbles in uncovered areas.
        prob = np.minimum(wet / 0.00024, 1) * np.clip((d["metal"] - 92) / 30, 0, 1)
        phase = (self.offset * 26 + t * (2 + self.offset)) % 1
        mask = (prob > 0.16) & (phase < 0.84) & (self.offset < 0.63)
        if mask.any():
            xy = self.xy[mask] + self.drift[mask]
            uv = project(cam, np.c_[xy, wet[mask] + 0.0007])
            body = d["where"] == 0
            q = project(cam, d["pos"][body])
            free = (np.sum((uv[:, None] - q) ** 2, axis=2) > 68**2).all(1)
            if d["tool"]:
                free[:] = False
            for (x, y), size in zip(uv[free], phase[mask][free]):
                x, y = int(x), int(y)
                if 0 <= x < W and 0 <= y < H and img[y, x].mean() < 135:
                    r = 1 + int(size * 4)
                    color = tuple(
                        int(j) for j in np.minimum(255, img[y, x].astype(int) + 62)
                    )
                    cv2.ellipse(
                        img,
                        (x, y),
                        (r, max(1, int(r * cam[1][2, 2]))),
                        0,
                        170,
                        300,
                        color,
                        1,
                        cv2.LINE_AA,
                    )
        # Use a projected emission map and lift it with the camera's up vector.
        heat = prob + 0.008 * (d["metal"] > 100)
        points = project(cam, np.c_[self.xy, np.full(len(wet), 0.029)])
        source = np.zeros_like(self.haze)
        x, y = np.floor(points / 4).astype(int).T
        h, w = self.haze.shape
        good = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        np.add.at(source, (y[good], x[good]), heat[good])
        source = cv2.GaussianBlur(source, (0, 0), 10)
        source /= max(source.max(), 1.0e-6)
        vel = (
            np.diff(
                project(cam, np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.009]])), axis=0
            )[0]
            / 4
        )
        rise = np.float32([[1, 0, vel[0] + 1.4], [0, 1, vel[1] - 1.0]])
        self.haze = 0.89 * cv2.warpAffine(self.haze, rise, (w, h)) + 0.11 * source
        noise = sum(
            cv2.warpAffine(
                self.noise,
                np.float32([[m, 0, np.sin(t) * 6], [0, m, -t * rate]]),
                (w, h),
                borderMode=cv2.BORDER_WRAP,
            )
            for m, rate in [(30, 30), (12, 37), (6, 50)]
        )
        alpha = cv2.resize(
            np.clip(self.haze * (1 + 0.32 * noise) * max(0, steam - 0.057), 0, 0.32),
            (W, H),
        )
        return cv2.addWeighted(
            img, 1.0, ((255 - img) * alpha[:, :, None]).astype("uint8"), 1.0, 0.0
        )


def seconds(t):
    return f"{int(t // 60):02}:{int(t % 60):02}"


def annotate(a, s, r):
    canvas = Image.new("RGB", (W, H + 80), PAPER)
    canvas.paste(Image.fromarray(a))
    g = ImageDraw.Draw(canvas)
    t = float(r["t_s"])
    g.rectangle((0, H, round(W * t / CFG["duration_s"]), H + 3), "#c4933c")
    g.rounded_rectangle((28, H + 23, 107, H + 60), radius=8, fill=INK)
    g.text((67, H + 41), "SIM", fill=PAPER, font=SMALL, anchor="mm")
    g.text((130, H + 41), SHOTS[s][2], fill=INK, font=CN, anchor="lm")
    g.text((412, H + 41), "烹饪时钟", fill=INK, font=SUB, anchor="lm")
    g.text((519, H + 41), seconds(t), fill=INK, font=MONO, anchor="lm")
    if t > 824:
        label, value = "装盘", f"{int(r['served'])} / {N}"
    elif 214 < t < 216:
        label, value = "暂存", f"{NZ - int(r['pan_count'])} / {NZ}"
    elif t >= 702 and int(r["served"]) > 0:
        label, value = "已装盘", f"{int(r['served'])} / {N}"
    elif 4 < t < 214 and int(r["pan_count"]) < NZ:
        label, value = "已暂存", f"{NZ - int(r['pan_count'])} / {NZ}"
    elif t >= 702:
        label, value = "锅内水量", f"{float(r['pan_water_g']):.1f} g"
    elif 220 < t < 340:
        label, value = "蒸发", f"{float(r['steam_g_s']):.2f} g/s"
    else:
        label, value = "累计翻面", str(int(r["turns"]))
    g.text((664, H + 41), label, font=SUB, fill=INK, anchor="lm")
    g.text((763, H + 41), value, font=MONO, fill=INK, anchor="lm")
    g.text((953, H + 41), "锅温", font=SUB, fill=INK, anchor="lm")
    g.text(
        (1124, H + 41), f"{float(r['pan_C']):.0f} °C", font=MONO, fill=INK, anchor="rm"
    )
    return canvas


def soundtrack(samples, cuts, folder):
    assert samples.shape == (len(cuts), 48000 // RATE, 2)
    ramp = np.linspace(0, 1, 600)[:, None]
    for i, (s, _) in enumerate(cuts):
        if i == 0 or cuts[i - 1][0] != s:
            samples[i, : len(ramp)] = (samples[i, : len(ramp)] * ramp).round()
        if i + 1 == len(cuts) or cuts[i + 1][0] != s:
            samples[i, -len(ramp) :] = (samples[i, -len(ramp) :] * ramp[::-1]).round()
    with wave.open(str(folder / "clip.wav"), "wb") as f:
        f.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
        f.writeframes(samples.tobytes())


def verify_trace(cuts, clock, folder):
    """Catch stale image sequences and traces from another policy."""
    stamp = (folder / "movie.npz").stat().st_mtime_ns
    if any(
        (folder / "frames" / f"{j:04}.jpg").stat().st_mtime_ns < stamp
        for j in range(len(cuts))
    ):
        raise RuntimeError("Trace changed after rendering. Re-render the recording.")
    with np.load(folder / "movie.npz") as z:
        checks = {
            "pan_C": z["metal"].mean(1),
            "press_N": z["pressure"].sum(1),
            "coat_g": z["coat"].sum(1) * 1000,
            "pan_count": (z["where"] == 0).sum(1),
            "served": (z["where"] == 2).sum(1),
            "aroma_mg": z["attached"][:, 1].sum(1) * 1e6,
        }
        for field, actual in checks.items():
            expected = [float(clock[k][field]) for s, k in cuts]
            np.testing.assert_allclose(
                actual, expected, rtol=3e-6, atol=1e-6, err_msg=field
            )


def publish(folder):
    cv2.setNumThreads(1)
    cuts = edit()
    with np.load(folder / "movie.npz") as src:
        soundtrack(src["pcm"], cuts, folder)
        data = {k: src[k] for k in ("water", "metal", "where", "pos", "tool")}
    with np.load(folder / "static.npz") as z:
        plume = Vapor(z["pan"][:, :2])
    with gzip.open(folder / "clock.csv.gz", "rt") as f:
        clock = list(csv.DictReader(f))
    verify_trace(cuts, clock, folder)
    with (folder / "edit.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["clip_start_s", "clip_end_s", "sim_start_s", "sim_end_s", "action", "view"]
        )
        for s, shot in enumerate(SHOTS):
            ids = [i for i, (j, _) in enumerate(cuts) if j == s]
            writer.writerow([min(ids) / RATE, (max(ids) + 1) / RATE, *shot])
    picks = [0, 1, 3, 5, 6, 8, 10, 12, 14, 15, 16, 19]
    sheet = Image.new("RGB", (3 * 480, 4 * 310), PAPER)
    dest = folder / "cut.mp4"
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H + 80}",
        "-r",
        str(RATE),
        "-i",
        "-",
        "-i",
        str(folder / "clip.wav"),
        "-threads",
        "3",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "160k",
        "-movflags",
        "+faststart",
        str(dest),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        for j, (s, k) in enumerate(cuts):
            img = cv2.imread(str(folder / "frames" / f"{j:04}.jpg"))
            if img is None:
                raise FileNotFoundError(j)
            a = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            r = clock[k]
            d = {key: v[j] for key, v in data.items()}
            a = plume.apply(a, d, float(r["steam_g_s"]), s, k)
            canvas = annotate(a, s, r)
            enc.stdin.write(canvas.tobytes())
            if s in picks and k == round((SHOTS[s][0] + 0.83) / DT):
                i = picks.index(s)
                x = i % 3 * 480
                y = i // 3 * 310
                sheet.paste(
                    Image.fromarray(a).resize((478, 269), Image.Resampling.LANCZOS),
                    (x, y),
                )
                g = ImageDraw.Draw(sheet)
                g.text(
                    (x + 12, y + 289),
                    seconds(float(r["t_s"])),
                    font=SMALL,
                    anchor="lm",
                    fill=INK,
                )
                g.text((x + 94, y + 288), SHOTS[s][2], font=SUB, anchor="lm", fill=INK)
            if j == len(cuts) - 5:
                canvas.save(folder / "cook.jpg", quality=96)
    if enc.returncode:
        raise RuntimeError("ffmpeg failed")
    dest.replace(folder / "cook.mp4")
    sheet.save(folder / "stages.jpg", quality=94)
