"""Bound, causal observations from Isaac's RobotCamera or an independent array source."""
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path
import wave

import numpy as np

RATE = 48_000
RGB = (648, 1152, 3)
THERMAL = (162, 288)
FORMAT = "RoboKitchen-EN/modal-v1"


@lru_cache
def _plans():
    from importlib.resources import files
    return json.loads(files(__package__).joinpath("cues.json").read_text(encoding="utf-8"))


def plan(task_id):
    """Return a fresh task record with its private sensor review prompts."""
    from copy import deepcopy
    from ..catalog import get
    cues = _plans()[task_id]
    task = get(task_id)
    require(task["id"] == task_id, "unexpected catalog task")
    return {**deepcopy(task), **cues}


def require(ok, description):
    if not ok:
        raise ValueError(description)


def close(actual, target, description="simulation clock mismatch"):
    require(math.isclose(float(actual), float(target), rel_tol=0, abs_tol=1e-6), description)


def dump(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def preview(raw):
    # Matches the harness temperature preview, including invalid pixels.
    x = np.clip((raw.astype(float) * 0.01 - 273.15) / 250, 0, 1)
    rgb = np.stack([np.minimum(2*x, 1), 0.2 + 0.8*np.maximum(2*x-1, 0),
                    np.maximum(1-2*x, 0)], axis=-1)
    rgb[raw == 0] = 0
    return np.rint(255*rgb).astype(np.uint8)


def check_tick(row, index, hz, dof=None):
    require(type(row["tick"]) is int and row["tick"] == index, "control tick missing or reordered")
    close(row["sim_s"], index / hz)
    require(isinstance(row["phase"], str) and row["phase"].strip(), "missing phase")
    q = np.array(row["q"], dtype=float)
    require(q.ndim == 1 and q.size and np.isfinite(q).all(), "invalid measured joint vector")
    require(dof is None or dof == len(q), "joint count changed")
    require(isinstance(row["contacts"], dict), "missing contact sample")
    for key, val in row["contacts"].items():
        require(isinstance(key, str) and key.strip() and math.isfinite(val) and val >= 0,
                "invalid contact impulse")
    for key, xyz in row.get("points_m", {}).items():
        require(key in row["contacts"] and np.shape(xyz) == (3,) and np.isfinite(xyz).all(),
                "invalid contact point")
    return q


def paths(i, mode):
    key = f"frames/{i:05d}"
    return {"rgb": key + (".jpg" if mode == "isaac" else ".png"),
            "thermal": key + "-thermal.png", "preview": key + "-preview.png",
            "audio": key + ".wav" if i else None}


def check_meta(obs, i, t, previous, mode):
    labels = paths(i, mode)
    close(obs["time_s"], t)
    require((obs["height"], obs["width"]) == RGB[:2], "unexpected camera geometry")
    if mode == "isaac" or "optical_to_base" in obs:
        pose = np.asarray(obs["optical_to_base"], dtype=float)
        require(pose.shape == (4, 4) and np.isfinite(pose).all() and
                np.allclose(pose[3], [0, 0, 0, 1]) and
                np.allclose(pose[:3,:3].T @ pose[:3,:3], np.eye(3), atol=1e-4) and
                np.linalg.det(pose[:3,:3]) > 0, "invalid camera extrinsics")
        for k in ("fx", "fy", "cx", "cy"):
            require(0 < obs[k] < math.inf, "invalid camera intrinsics")
        require(obs["cx"] < RGB[1] and obs["cy"] < RGB[0], "principal point outside RGB")
    th, a = obs["thermal"], obs["audio"]
    require(obs["rgb"] == labels["rgb"] and th["path"] == labels["thermal"] and
            th["preview"] == labels["preview"] and a["path"] == labels["audio"], "sensor path mismatch")
    require(th["scale_K"] == .01 and th["invalid"] == 0 and th["stride"] == 4,
            "thermal calibration mismatch")
    close(th["time_s"], t)
    require(a["available"] is bool(i) and a["encoding"] == "pcm_s16le" and
            a["channels"] == 2 and a["sample_rate_hz"] == RATE, "stereo stream missing or incompatible")
    close(a["gap_s"], 0, "lost audio")
    close(a["start_s"], previous, "non-contiguous audio")
    close(a["end_s"], t, "audio out of sync")
    return labels


class Recorder:
    """Keep live files private. No resampling, retiming, or generation of missing streams."""

    def __init__(self, root, task_id, run_id, hz=20):
        self.task = plan(task_id)
        require(isinstance(run_id, str) and run_id.strip(), "run_id required")
        require(hz in (10, 20), "expected 10 or 20 Hz")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        require(not any(self.root.iterdir()), "refusing to overwrite an existing recording")
        (self.root / "frames").mkdir()
        self.run_id, self.hz = run_id, hz
        self.i, self.last, self.previous = -1, -1, 0.0
        self.env = self.mode = self.dof = None
        self.closed = False
        self.nframes = 0

    def _append(self, name, row):
        with (self.root / name).open("a", encoding="utf-8") as handle:
            handle.write(dump(row) + "\n")

    def tick(self, tick, sim_s, phase, q, contacts, *, points_m=None):
        require(not self.closed and tick <= max(self.last + self.hz, 0) and
                (tick == 0 or self.last >= 0), "closed or missing required frame")
        row = {"tick": tick, "sim_s": float(sim_s), "phase": phase,
               "q": np.asarray(q, dtype=float).tolist(),
               "contacts": {k: float(x) for k, x in contacts.items()},
               "points_m": {} if points_m is None else points_m}
        measured = check_tick(row, self.i+1, self.hz, self.dof)
        self._append("ticks.jsonl", row)
        self.i, self.time, self.dof = tick, row["sim_s"], len(measured)

    def observe(self, env, tick, phase):
        if self.i < 0:
            self.env, self.origin = env, float(env.t)
        require(env is self.env, "environment changed")
        hits, xyz = {}, {}
        for pair, (impulse, point) in env.hits.items():
            name = "/".join(pair)
            hits[name] = impulse
            if point is not None:
                xyz[name] = np.asarray(point, dtype=float).tolist()
        q = env.state()["joint_positions"]
        require(len(q) == 20, "expected ArmKitchen joint vector")
        self.tick(tick, float(env.t) - self.origin, phase, q, hits, points_m=xyz)

    def _begin(self, mode):
        require(not self.closed and self.i > self.last, "duplicate frame or no tick")
        require(self.mode in (None, mode), "cannot mix cameras")
        self.mode = mode

    def _save(self, obs, visibility=None):
        files = check_meta(obs, self.i, self.time, self.previous, self.mode)
        hashes = {k: digest(self.root / v) for k, v in files.items() if v}
        self._append("frames.jsonl", {"tick": self.i, "obs": obs, "sha256": hashes,
                                     "visible_samples": visibility})
        self.nframes += 1
        self.last, self.previous = self.i, self.time
        return obs

    def capture(self, camera):
        """Use the production writer once. Return the unchanged policy observation only."""
        self._begin("isaac")
        require(camera.env is self.env and self.env is not None and self.env.microphone is not None,
                "capture requires observe and a live microphone")
        close(float(self.env.t)-self.origin, self.time)
        obs = camera.capture(self.root, self.i, self.time)
        close(float(self.env.t)-self.origin, self.time, "physics advanced during readback")
        counts = getattr(camera, "visible_samples", None)
        if counts is not None:
            counts = {str(k): int(v) for k, v in counts.items()}
        return self._save(obs, counts)

    def frame(self, rgb, thermal_ck, pcm, *, calibration=None):
        """Raw arrays in RGB order, cK, and samples accumulated since previous frame."""
        from PIL import Image
        self._begin("arrays")
        rgb, th = np.asarray(rgb), np.asarray(thermal_ck)
        require(rgb.shape == RGB and rgb.dtype == np.uint8, "invalid RGB input")
        require(th.shape == THERMAL and th.dtype == np.uint16, "invalid thermal input")
        files = paths(self.i, self.mode)
        if self.i:
            samples = round(self.time*RATE) - round(self.previous*RATE)
            pcm = np.asarray(pcm)
            require(pcm.shape == (samples, 2) and pcm.dtype == np.dtype("<i2"), "invalid PCM samples")
            with wave.open(str(self.root / files["audio"]), "wb") as wav:
                wav.setnchannels(2)
                wav.setsampwidth(2)
                wav.setframerate(RATE)
                wav.writeframes(pcm.tobytes())
        else:
            require(pcm is None, "audio at reset")
        for key, array in (("rgb", rgb), ("thermal", th), ("preview", preview(th))):
            Image.fromarray(array).save(self.root / files[key], compress_level=1)
        obs = {"time_s": self.time, "rgb": files["rgb"], "width": RGB[1], "height": RGB[0],
               "thermal": {"time_s": self.time, "scale_K": .01, "invalid": 0, "stride": 4,
                           "valid_pixels": int(np.count_nonzero(th)), "path": files["thermal"],
                           "preview": files["preview"]},
               "audio": {"path": files["audio"], "available": bool(self.i), "encoding": "pcm_s16le",
                         "sample_rate_hz": RATE, "channels": 2, "gap_s": 0.0,
                         "start_s": self.previous, "end_s": self.time}}
        if calibration is not None:
            obs.update({k: calibration[k] for k in ("fx", "fy", "cx", "cy", "optical_to_base")})
        return self._save(obs)

    def finish(self, trace_path):
        require(not self.closed and self.last == self.i and self.i > 0, "final frame missing or empty capture")
        manifest = {"format": FORMAT, "task_id": self.task["id"], "run_id": self.run_id,
                    "hz": self.hz, "mode": self.mode, "ticks": self.i+1, "frames": self.nframes,
                    "trace_sha256": digest(trace_path),
                    "cue_sha256": hashlib.sha256(dump(self.task).encode()).hexdigest(),
                    "sha256": {k: digest(self.root/k) for k in ("ticks.jsonl", "frames.jsonl")}}
        with (self.root / "manifest.json").open("x", encoding="utf-8") as handle:
            handle.write(dump(manifest) + "\n")
        self.closed = True
        return manifest
