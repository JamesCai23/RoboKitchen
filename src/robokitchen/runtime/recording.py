"""Record original sensor deliveries and motor commands on the simulator clock.

Only an actual camera exposure creates a video frame. Audio covers the preceding
control interval. The temperature stream and uncompressed stereo samples are
the quantitative record. The H.264/AAC movie is for playback.
"""
import json
import math
import os
import queue
import struct
import subprocess
import threading
import time
import zlib
from pathlib import Path

import numpy as np


def _prefix(key, length):
    """Encode an EBML element header, reserving lengths of all ones."""
    tag = key.to_bytes((key.bit_length() + 7) // 8, "big")
    size = ((length + 1).bit_length() + 6) // 7
    return tag + (length | (1 << (7 * size))).to_bytes(size, "big")


def _element(key, value):
    if type(value) is int:
        value = value.to_bytes(max(1, (value.bit_length() + 7) // 8), "big")
    return _prefix(key, len(value)) + value


def _header(width, height):
    """Supply explicit millisecond timestamps to the encoder over one pipe."""
    e = _element
    doctype = e(0x4282, b"matroska") + e(0x4287, 4) + e(0x4285, 2)
    segment = bytes.fromhex("18538067 01ffffffffffffff")
    info = e(0x2ad7b1, 1_000_000) + e(0x4d80, b"sensor") + e(0x5741, b"sensor")
    size = e(0xb0, width) + e(0xba, height) + e(0x2eb524, b"RGB\x18")
    video = (e(0xd7, 1) + e(0x73c5, 1) + e(0x83, 1) + e(0x86, b"V_UNCOMPRESSED")
             + e(0x23e383, 50_000_000) + e(0xe0, size))
    fmt = e(0xb5, struct.pack(">d", 48000)) + e(0x9f, 2) + e(0x6264, 16)
    audio = (e(0xd7, 2) + e(0x73c5, 2) + e(0x83, 2) + e(0x86, b"A_PCM/INT/LIT")
             + e(0xe1, fmt))
    return (e(0x1a45dfa3, doctype) + segment + e(0x1549a966, info)
            + e(0x1654ae6b, e(0xae, video) + e(0xae, audio)))


def _block(pipe, track, tick, payload):
    # Pass the RGB buffer directly to the pipe without another full-frame copy.
    stamp = _element(0xe7, tick * 50)
    header = _prefix(0xa3, len(payload) + 4) + bytes((0x80 | track, 0, 0, 0x80))
    pipe.write(_prefix(0x1f43b675, len(stamp) + len(header) + len(payload)) + stamp + header)
    pipe.write(payload)


_WIDTH, _HEIGHT = 1152, 648
_SAMPLES = 2400
_PCM_BYTES = 4 * _SAMPLES
_HEAT_SHAPE = (_HEIGHT // 4, _WIDTH // 4)
_HEAT_BYTES = 2 * _HEAT_SHAPE[0] * _HEAT_SHAPE[1]


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _json_default(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x).__name__)


def _line(obj):
    return (json.dumps(obj, allow_nan=False, separators=(",", ":"),
                       default=_json_default) + "\n").encode()


def _vector(row, n, name):
    v = np.asarray(row)
    _require(v.shape == (n,) and v.dtype.kind in "iuf" and np.isfinite(v).all(), name)


def _check_tick(row):
    t = row["tick"]
    _require(type(t) is int and t >= 0, "invalid tick")
    state = row["state"]
    _vector(state["joint_positions"], 20, "invalid joint measurements")
    _vector(state["base_xy_yaw"], 3, "invalid base pose")
    _vector([state["lift_m"]], 1, "invalid lift")
    for side in ("left", "right"):
        pose = state["end_effectors"][side]
        _vector(pose["position"], 3, "invalid tip position")
        _vector(pose["quaternion_wxyz"], 4, "invalid tip orientation")
    if row["action"] is not None:
        _require(t and not row["settle"], "unexpected drive during reset or release")
        _vector(row["action"], 20, "invalid motor targets")


def _camera_meta(meta):
    # Keep sensor observations. Renderer configuration and object labels are private.
    keys = ("tick", "request_ns", "rendered_ns", "delivered_ns", "native_counts",
            "valid", "minimum_cK", "maximum_cK")
    record = {k: meta[k] for k in keys}
    for value in meta.values():
        if isinstance(value, dict) and "state" in value and "tick" in value:
            record["coverage"] = {k: value[k] for k in (
                "state", "tick", "geometry_ids", "registered_hits", "depth_pixels", "fields"
            ) if k in value}
    return record


def _check_frame(row, prev, heat):
    x = row["exposure"]
    t = row["tick"]
    _require(x["tick"] == t == row["pts"], "exposure and presentation clocks differ")
    _require(x["request_ns"] <= x["rendered_ns"] <= x["delivered_ns"], "exposure clock order")
    _require(len(x["native_counts"]) == 4, "missing native sensor counters")
    if prev is not None:
        _require(prev["delivered_ns"] <= x["request_ns"], "overlapping exposures")
        _require(all(a + 1 == b for a, b in zip(prev["native_counts"], x["native_counts"])),
                 "sensor counters skipped or repeated an exposure")
    valid = int(np.count_nonzero(heat))
    _require(valid == x["valid"], "thermal coverage mismatch")
    _require(int(heat.max()) == x["maximum_cK"], "maximum temperature mismatch")
    _require((int(heat[heat > 0].min()) if valid else 0) == x["minimum_cK"],
             "minimum temperature mismatch")


def _encoder(ffmpeg, directory, log):
    # The passthrough setting preserves consecutive exposures 50 or 100 ms apart.
    options = subprocess.check_output([ffmpeg, "-hide_banner", "-h", "full"],
                                      stderr=subprocess.STDOUT)
    timing = (["-fps_mode:v", "passthrough"] if b"-fps_mode" in options else ["-vsync", "0"])
    args = [ffmpeg, "-nostdin", "-v", "error", "-n", "-filter_threads", "1",
            "-f", "matroska", "-analyzeduration", "100000", "-probesize", "2621440",
            "-i", "pipe:0", "-map", "0:v:0", "-map", "0:a:0", "-c:v", "libx264",
            "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-tune", "zerolatency", "-threads:v", "2", "-bf", "0", "-g", "16",
            "-enc_time_base:v", "1:20", "-video_track_timescale", "20", *timing,
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            "-movflags", "+frag_keyframe+delay_moov+default_base_moof",
            "-flush_packets", "1", str(directory / "recording.mp4")]
    return subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log)


def _write_report(path, report):
    temp = path / "report.tmp"
    temp.write_bytes(_line(report))
    temp.replace(path / "report.json")


class Recording:
    """One recorder per reset. Call from the host thread, including idle and release ticks.

    The camera and control callbacks may arrive in either order for a given tick.
    The writer has bounded capacity. It waits for space instead of dropping frames.
    Keep the recording directory separate from the agent's working directory.
    """

    def __init__(self, directory, *, ffmpeg="ffmpeg", metadata=None):
        self.path = Path(directory)
        self.path.mkdir(parents=True, exist_ok=True, mode=0o700)
        _require(not any(self.path.iterdir()), "recording directory is not empty")
        self.ffmpeg = os.fspath(ffmpeg)
        self._jobs = queue.Queue(maxsize=6)
        self._closed = False
        self._last_tick = self._last_frame = -1
        self._last_exposure = None
        self._error_log = (self.path / "issues.jsonl").open("xb", buffering=0)
        self._lock = threading.Lock()
        self._files = {}
        self._checks = {}
        metadata = json.loads(_line(metadata or {}))
        release = math.ceil(metadata.get("release_s", 0) * 20)
        self._report = {
            "status": "recording", "complete": False, "issues": [], "issue_count": 0,
            "metadata": metadata, "required_settle_ticks": release, "tick_hz": 20, "time_base": [1, 20],
            "width": _WIDTH, "height": _HEIGHT, "thermal_shape": list(_HEAT_SHAPE),
            "thermal_format": "zlib per frame, little-endian uint16 cK, zero for no data",
            "audio_rate": 48000, "audio_channels": 2, "audio_format": "s16le",
            "frames": 0, "ticks": 0, "samples_per_channel": 0, "settle_ticks": 0,
            "zero_coverage_frames": 0, "max_frame_gap": 0, "checksums": self._checks,
        }
        _write_report(self.path, self._report)
        for filename in ("frames.jsonl", "ticks.jsonl", "audio.s16le", "temperature.bin"):
            self._files[filename] = (self.path / filename).open("xb", buffering=0)
            self._checks[filename] = 0
        self._thread = threading.Thread(target=self._writer, daemon=True, name="sensor-writer")
        self._thread.start()

    def _issue(self, stream, tick, reason):
        row = dict(stream=stream, tick=tick, reason=str(reason)[:256])
        with self._lock:
            self._report["issue_count"] += 1
            if len(self._report["issues"]) < 12:
                self._report["issues"].append(row)
            try:
                self._error_log.write(_line(row))
            except OSError:
                pass

    def _append(self, filename, payload):
        f = self._files[filename]
        if f.write(payload) != len(payload):
            raise OSError("short write to " + filename)
        self._checks[filename] = zlib.crc32(payload, self._checks[filename])

    def _enqueue(self, job):
        while self._thread.is_alive():
            try:
                self._jobs.put(job, timeout=0.5)
                return
            except queue.Full:
                continue
        self._issue("writer", self._last_tick, "writer stopped")

    def tick(self, tick, state, action, pcm, *, settle=False):
        """Snapshot measured state after the motor mix. Tick zero has no audio or drive."""
        if self._closed:
            raise RuntimeError("recording closed")
        try:
            _require(type(tick) is int and tick > self._last_tick, "duplicate or stale control")
            row = dict(tick=tick, state=state, action=action, settle=bool(settle),
                       captured_ns=time.monotonic_ns())
            _check_tick(row)
            if tick:
                raw = np.asarray(pcm)
                _require(raw.shape == (_SAMPLES, 2) and raw.dtype == np.int16, "invalid stereo block")
                audio = raw.astype("<i2", copy=False).tobytes()
            else:
                _require(pcm is None and not settle, "reset cannot contain audio or release")
                audio = b""
            if tick != self._last_tick + 1:
                self._issue("control", tick, f"missing ticks {self._last_tick + 1}..{tick - 1}")
            # Serializing here releases all references to mutable simulation state.
            self._enqueue(("control", tick, _line(row), audio, None))
            self._last_tick = tick
        except (ValueError, KeyError, IndexError, TypeError, OverflowError) as exc:
            self._issue("control", tick, exc)

    def frame(self, tick, rgb, thermal, exposure):
        """Submit the native RGB and cK planes once, after each completed exposure."""
        if self._closed:
            raise RuntimeError("recording closed")
        try:
            _require(type(tick) is int and tick >= 0 and tick > self._last_frame, "duplicate or stale exposure")
            image, heat = np.asarray(rgb), np.asarray(thermal)
            _require(image.shape == (_HEIGHT, _WIDTH, 3) and image.dtype == np.uint8, "invalid RGB plane")
            _require(heat.shape == _HEAT_SHAPE and heat.dtype == np.uint16, "invalid cK plane")
            gap = tick - self._last_frame
            if (self._last_frame < 0 and tick != 0) or gap > 2:
                self._issue("camera", tick, f"exposure gap after tick {self._last_frame}")
            row = dict(tick=tick, pts=tick, exposure=_camera_meta(exposure))
            self._enqueue(("camera", tick, _line(row), image.tobytes(),
                           heat.astype("<u2", copy=False).tobytes()))
            self._last_frame = tick
        except (ValueError, KeyError, IndexError, TypeError, OverflowError) as exc:
            self._issue("camera", tick, exc)

    def _control(self, row, audio):
        r = self._report
        row.update(sample_offset=r["samples_per_channel"], samples=len(audio) // 4,
                   pcm_crc32=zlib.crc32(audio))
        self._append("audio.s16le", audio)
        self._append("ticks.jsonl", _line(row))
        r["samples_per_channel"] += row["samples"]
        r["ticks"] += int(row["tick"] > 0)
        if r["settle_ticks"] and not row["settle"]:
            self._issue("control", row["tick"], "control resumed after final release")
        r["settle_ticks"] += int(row["settle"])

    def _camera(self, row, image, raw):
        r = self._report
        prev = self._last_exposure
        if prev:
            r["max_frame_gap"] = max(r["max_frame_gap"], row["tick"] - prev["tick"])
        try:
            _check_frame(row, prev, np.frombuffer(raw, "<u2"))
        except (ValueError, TypeError, KeyError) as exc:
            self._issue("camera", row["tick"], exc)
        self._last_exposure = row["exposure"]
        r["zero_coverage_frames"] += int(row["exposure"]["valid"] == 0)
        packed = zlib.compress(raw, 1)
        row.update(index=r["frames"], thermal_offset=self._files["temperature.bin"].tell(),
                   thermal_bytes=len(packed), thermal_crc32=zlib.crc32(raw),
                   rgb_crc32=zlib.crc32(image))
        self._append("temperature.bin", packed)
        self._append("frames.jsonl", _line(row))
        r["frames"] += 1

    def _writer(self):
        process = None
        with (self.path / "encoder.log").open("xb") as log:
            try:
                process = _encoder(self.ffmpeg, self.path, log)
                process.stdin.write(_header(_WIDTH, _HEIGHT))
            except Exception as exc:
                self._issue("encoder", 0, exc)
            writing = process is not None
            while True:
                job = self._jobs.get()
                if job is None:
                    break
                kind, tick, data, payload, heat = job
                try:
                    row = json.loads(data)
                    if kind == "control":
                        self._control(row, payload)
                    else:
                        self._camera(row, payload, heat)
                except Exception as exc:
                    self._issue(kind, tick, exc)
                if writing and payload:
                    try:
                        if kind == "camera":
                            _block(process.stdin, 1, tick, payload)
                        else:
                            _block(process.stdin, 2, tick - 1, payload)
                    except OSError as exc:
                        self._issue("encoder", tick, exc)
                        writing = False
            if process:
                try:
                    process.stdin.close()
                except OSError as exc:
                    self._issue("encoder", self._last_tick, exc)
                if process.wait() != 0:
                    self._issue("encoder", self._last_tick, "encoding failed; see encoder.log")

    def close(self, *, final_tick, completed=True, error=None, rtf=None, expected_frames=None, timed_out=False):
        """Drain the writer and inspect packet times.

        Pass the source camera's exposure count to catch an omitted final delivery.
        Supply release_s in the constructor metadata to enforce the recorded tail.
        A timing ratio never gates the result.
        """
        if self._closed:
            return self._report
        self._closed = True
        self._enqueue(None)
        self._thread.join()
        for f in self._files.values():
            f.close()
        r = self._report
        if error is not None or not completed:
            self._issue("episode", final_tick, error or "stopped before completion")
        if self._last_tick != final_tick or r["ticks"] != final_tick:
            self._issue("control", final_tick, f"last control tick {self._last_tick}")
        if self._last_frame < 0 or not 0 <= final_tick - self._last_frame < 2:
            self._issue("camera", final_tick, f"last exposure tick {self._last_frame}")
        if r["samples_per_channel"] != final_tick * _SAMPLES:
            self._issue("audio", final_tick, "sample count mismatch")
        # A deadline can stop physics before release. Retain exactly that prefix;
        # the judge records a timeout, and no post-deadline samples are invented.
        r["timed_out"]=bool(timed_out)
        if not timed_out and r["settle_ticks"] < r["required_settle_ticks"]:
            self._issue("control", final_tick, "incomplete final release")
        if expected_frames is not None and r["frames"] != expected_frames:
            self._issue("camera", final_tick, f"expected {expected_frames} source exposures")
        r.update(final_tick=final_tick, last_frame_tick=self._last_frame, rtf=rtf,
                 expected_frames=expected_frames)
        try:
            r["movie"] = _packets(self.path, self.ffmpeg)
            self._checks["recording.mp4"] = _crc(self.path / "recording.mp4")
        except Exception as exc:
            self._issue("movie", final_tick, exc)
        r["complete"] = r["issue_count"] == 0
        r["status"] = "complete" if r["complete"] else "partial"
        self._error_log.close()
        _write_report(self.path, r)
        return r


def _crc(path):
    value = 0
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            value = zlib.crc32(data, value)
    return value


def _packets(path, ffmpeg):
    """Compare actual media timestamps to the delivered frames without decoding twice."""
    args = [ffmpeg, "-nostdin", "-v", "error", "-xerror", "-copyts", "-i",
            str(path / "recording.mp4"), "-map", "0:v:0", "-map", "0:a:0",
            "-c", "copy", "-f", "framecrc", "pipe:1"]
    with (path / "frames.jsonl").open("rb") as frames, subprocess.Popen(
            args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as p:
        video = 0
        audio_end = None
        times = {}
        try:
            for raw in p.stdout:
                line = raw.decode().strip()
                if line.startswith("#"):
                    if line.startswith("#tb "):
                        key, val = line.split(":")
                        times[int(key.split()[1])] = val.strip()
                    if line.startswith("#dimensions 0:"):
                        _require(line.split()[-1] == f"{_WIDTH}x{_HEIGHT}", "video resolution changed")
                    continue
                stream, _, pts, duration = map(int, line.split(",")[:4])
                if stream == 0:
                    frame = frames.readline()
                    _require(frame, "unrecorded video frame")
                    row = json.loads(frame)
                    _require(row["index"] == video and pts == row["pts"] == row["tick"],
                             f"MP4 timestamp mismatch at frame {video}")
                    video += 1
                else:
                    if audio_end is not None:
                        _require(pts == audio_end, f"audio discontinuity at sample {pts}")
                    else:
                        _require(-1024 <= pts <= 0, "unexpected audio start")
                    audio_end = pts + duration
            _require(p.wait() == 0, "could not read the MP4 streams")
        except BaseException:
            p.kill()
            raise
        _require(video > 0 and not frames.readline(), "missing video frame")
        _require(times == {0: "1/20", 1: "1/48000"}, "unexpected media clocks")
        original = (path / "audio.s16le").stat().st_size // 4
        _require(audio_end is not None and 0 <= audio_end - original < 1024,
                 f"audio packet end {audio_end} differs from {original} measured samples")
    return dict(frames=video, video_time_base=[1, 20], audio_time_base=[1, 48000],
                audio_end=audio_end, aac_padding=audio_end - original)


def read_temperature(directory, row):
    """Load one original cK plane using its entry from frames.jsonl."""
    with (Path(directory) / "temperature.bin").open("rb") as f:
        f.seek(row["thermal_offset"])
        return _temperature(f, row)


def _temperature(f, row):
    _require(f.tell() == row["thermal_offset"], "invalid thermal offset")
    length = row["thermal_bytes"]
    _require(0 < length < 2 * _HEAT_BYTES, "invalid thermal block size")
    data = zlib.decompress(f.read(length))
    _require(len(data) == _HEAT_BYTES and zlib.crc32(data) == row["thermal_crc32"],
             "damaged thermal data")
    return np.frombuffer(data, "<u2").reshape(_HEAT_SHAPE)


def verify(directory, *, ffmpeg="ffmpeg"):
    """Read every sidecar, check integrity, continuity and the actual MP4 packet times.

    Returns a dictionary. A partial recording remains partial even if its saved
    prefix is internally consistent. Checksums detect storage or transfer damage.
    """
    path = Path(directory)
    issues = []
    result = dict(valid=False, complete=False, frames=0, ticks=0, issues=issues)
    try:
        r = json.loads((path / "report.json").read_bytes())
        result["complete"] = r["complete"]
        if not r["complete"] or r["issue_count"] or r["status"] != "complete":
            issues.append("recording is partial")
        expected = {"ticks.jsonl", "frames.jsonl", "recording.mp4", "audio.s16le", "temperature.bin"}
        for filename in sorted(expected):
            if r["checksums"].get(filename) != _crc(path / filename):
                issues.append("invalid checksum for " + filename)
        count = release = 0
        with (path / "ticks.jsonl").open("rb") as ticks, (path / "audio.s16le").open("rb") as audio:
            for i, line in enumerate(ticks):
                row = json.loads(line)
                _check_tick(row)
                _require(row["tick"] == i, f"missing control at {i}")
                _require(row["sample_offset"] * 4 == audio.tell(), "invalid audio offset")
                size = _PCM_BYTES if i else 0
                pcm = audio.read(size)
                _require(len(pcm) == size == row["samples"] * 4 and zlib.crc32(pcm) == row["pcm_crc32"],
                         f"audio mismatch at {i}")
                _require(not release or row["settle"], "non-contiguous final release")
                release += int(row["settle"])
                count += 1
            _require(not audio.read(1), "unindexed audio data")
            _require(audio.tell() == r["samples_per_channel"] * 4, "wrong audio length")
        final = count - 1
        _require(final == r["ticks"] == r["final_tick"] and release == r["settle_ticks"],
                 "control duration mismatch")
        _require(r.get("timed_out") or release >= math.ceil(r["metadata"].get("release_s", 0) * 20),
                 "incomplete final release")
        result["ticks"] = final
        prev = None
        empty = gap = 0
        with (path / "frames.jsonl").open("rb") as frames, (path / "temperature.bin").open("rb") as heat:
            for i, line in enumerate(frames):
                row = json.loads(line)
                _require(row["index"] == i, "frame index mismatch")
                _check_frame(row, prev, _temperature(heat, row))
                t = row["tick"]
                if prev:
                    step = t - prev["tick"]
                    _require(1 <= step <= 2, f"invalid exposure interval at {t}")
                    gap = max(gap, step)
                else:
                    _require(t == 0, "missing reset exposure")
                prev = row["exposure"]
                empty += int(prev["valid"] == 0)
                result["frames"] += 1
            _require(not heat.read(1), "unindexed thermal data")
        _require(prev and prev["tick"] == r["last_frame_tick"] and 0 <= final - prev["tick"] < 2,
                 "camera tail mismatch")
        _require(empty == r["zero_coverage_frames"] and gap == r["max_frame_gap"],
                 "camera diagnostics differ")
        _require(result["frames"] == r["frames"], "frame count mismatch")
        _require(r["expected_frames"] in (None, result["frames"]), "source exposure count mismatch")
        # FFmpeg demuxers may retain encoder padding or trim it at the edit
        # list. Raw PCM length, both clocks and every presentation time agree.
        observed = _packets(path, ffmpeg)
        archived = r["movie"]
        for field in ("frames", "video_time_base", "audio_time_base"):
            _require(observed[field] == archived[field], "MP4 summary mismatch")
        for movie in (observed, archived):
            _require(0 <= movie["aac_padding"] < 1024 and
                     movie["audio_end"] - movie["aac_padding"] == r["samples_per_channel"],
                     "AAC end does not match the recorded stereo samples")
    except (OSError, KeyError, ValueError, TypeError, IndexError, zlib.error) as exc:
        issues.append(str(exc))
    result["valid"] = not issues
    return result
