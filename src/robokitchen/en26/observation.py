"""On-demand observations. Only the selected sensor files cross the public boundary."""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import wave

import numpy as np
from PIL import Image, ImageDraw

from .registry import check

PROFILES = {
    "base": ("rgb", "proprioception"),
    "thermal": ("rgb", "proprioception", "thermal"),
    "audio": ("rgb", "proprioception", "audio"),
    "full": ("rgb", "proprioception", "thermal", "audio"),
}
POSE = ("joint_positions", "base_xy_yaw", "end_effectors", "lift_m")
CAL = ("width", "height", "fx", "fy", "cx", "cy", "optical_to_base")


def _file(directory, name):
    path = (directory / name).resolve(strict=True)
    check(path.is_file() and path.is_relative_to(directory.resolve()), "unexpected camera file")
    return path


def spectrum(waveform):
    """Time (left to right), frequency (low to high), common dBFS scale per channel."""
    n, hop = 1024, 480
    x = np.asarray(waveform, dtype=np.float32) / 32768
    window = np.hanning(n).astype(np.float32)
    y = np.pad(x, ((n//2, n//2), (0, 0)))
    frames = np.lib.stride_tricks.sliding_window_view(y, n, axis=0)[::hop]
    amp = np.abs(np.fft.rfft(frames * window, axis=-1)) * (2 / window.sum())
    amp[:, :, [0, -1]] *= .5
    db = 20 * np.log10(np.maximum(amp, 1e-5))
    levels = np.uint8(np.rint(np.clip((db + 90) / 90, 0, 1) * 255))
    result = Image.new("L", (580, 302))
    draw = ImageDraw.Draw(result)
    for i, channel in enumerate(("L", "R")):
        top = 5 + 140 * i
        tile = Image.fromarray(levels[:, i, :].T[::-1]).resize((504, 128), Image.Resampling.BOX)
        result.paste(tile, (58, top))
        for row, text in ((0, "24 kHz"), (59, channel), (113, "0 Hz")):
            draw.text((5, top+row), text, fill=235)
    draw.text((58, 280), f"0 - {len(x)/48000:.3f} s       black -90 dBFS    white 0 dBFS", fill=235)
    return result


def thermal_preview(raw):
    x = np.clip((raw.astype(np.float32) * .01 - 273.15) / 250, 0, 1)
    rgb = np.stack([np.minimum(2*x, 1), .2 + .8*np.maximum(2*x-1, 0), np.maximum(1-2*x, 0)], axis=-1)
    rgb[raw == 0] = 0
    return Image.fromarray(np.rint(rgb * 255).astype(np.uint8))


def publish(camera, private, public, index, t, profile):
    """Copy decoded public pixels and PCM only. Never expose private masks or camera metadata."""
    sensors = PROFILES[profile]
    check(abs(camera["time_s"] - t) < 1e-6, "RGB timestamp mismatch")
    prefix = f"frames/{index:05d}"
    public = Path(public)
    (public / "frames").mkdir(exist_ok=True)
    obs = {key: camera[key] for key in CAL if key in camera}
    obs.update(time_s=t, rgb=prefix+".jpg")
    source = _file(private, camera["rgb"])
    with Image.open(source) as frame:
        check(frame.size == (obs["width"], obs["height"]) and frame.mode == "RGB", "RGB layout")
        check(frame.format == "JPEG" and not frame.getexif(), "expected camera JPEG without EXIF")
    with (public / obs["rgb"]).open("xb") as stream:
        stream.write(source.read_bytes())
    if "thermal" in sensors:
        raw = camera["thermal"]
        check(raw["invalid"] == 0 and raw["scale_K"] == .01 and raw["stride"] == 4
              and abs(raw["time_s"] - t) < 1e-6, "thermal timestamp or calibration mismatch")
        with Image.open(_file(private, raw["path"])) as im:
            values = np.asarray(im)
        check(values.shape == (obs["height"]//4, obs["width"]//4) and values.dtype == np.uint16,
              "expected registered 16-bit temperature, one plane")
        count = int(np.count_nonzero(values))
        check(count == raw["valid_pixels"], "incorrect thermal coverage")
        heat = dict(path=prefix+"-thermal.png", preview=prefix+"-preview.png", invalid=0,
                    time_s=t, scale_K=.01, stride=4, valid_pixels=count)
        Image.fromarray(values).save(public / heat["path"], compress_level=1)
        thermal_preview(values).save(public / heat["preview"], compress_level=1)
        obs["thermal"] = heat
    if "audio" in sensors:
        raw = camera["audio"]
        a, b, gap = (float(raw[k]) for k in ("start_s", "end_s", "gap_s"))
        check(0 <= a+1e-6 and a <= b and abs(t-b) < 1e-6 and b-a <= 4.00001
              and math.isfinite(gap) and gap >= 0, "invalid audio interval")
        audio = dict(start_s=a, end_s=b, gap_s=gap, available=bool(raw["available"]),
                     path=None, spectrum=None, channels=2, sample_rate_hz=48000, encoding="pcm_s16le")
        if audio["available"]:
            with wave.open(str(_file(private, raw["path"])), "rb") as f:
                check((f.getsampwidth(), f.getnchannels(), f.getframerate()) == (2, 2, 48000),
                      "expected 48 kHz PCM16 stereo")
                n = f.getnframes()
                check(0 < n <= 192000 and abs(n - (b-a)*48000) <= 1, "audio clock mismatch")
                pcm = f.readframes(n)
                check(len(pcm) == 4*n, "incomplete stereo data")
            audio.update(path=prefix+".wav", spectrum=prefix+"-spectrum.png")
            with wave.open(str(public / audio["path"]), "wb") as f:
                f.setparams((2, 2, 48000, n, "NONE", "not compressed"))
                f.writeframes(pcm)
            spectrum(np.frombuffer(pcm, "<i2").reshape(-1, 2)).save(public / audio["spectrum"])
        else:
            check(raw["path"] is None and abs(a-b) <= 1/48000, "missing audio samples")
        obs["audio"] = audio
    return obs


class ObservationCamera:
    """The simulator renders the same sensors in every condition. Gate access at publication."""
    def __init__(self, camera, profile):
        check(profile in PROFILES, "unknown sensor condition")
        self.camera = camera
        self.profile = profile
        self.audio_end = 0.

    def capture(self, root, index, t):
        with TemporaryDirectory(prefix="en26-sensors-") as temp:
            private = Path(temp)
            check(not private.resolve().is_relative_to(Path(root).resolve()), "private capture overlaps public")
            (private / "frames").mkdir()
            camera = self.camera.capture(private, index, t)
            check(all(k in camera for k in CAL), "missing camera calibration")
            if "audio" in PROFILES[self.profile]:
                raw = camera["audio"]
                check(abs(raw["start_s"] - self.audio_end - raw["gap_s"]) <= 1/48000,
                      "unreported audio gap")
            obs = publish(camera, private, root, index, t, self.profile)
            if "audio" in obs:
                self.audio_end = obs["audio"]["end_s"]
            return obs


def save_pose(root, index, state):
    """Preserve the inline robot state for existing clients and also offer an immutable JSON."""
    measured = {k: state[k] for k in POSE}
    measured["time_s"] = state["time_s"]
    name = f"frames/{index:05d}-proprioception.json"
    with (Path(root)/name).open("x") as stream:
        json.dump(measured, stream, allow_nan=False)
    return name
