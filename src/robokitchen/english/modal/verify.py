"""Read back a sealed recording, including signal content and an independent trace."""
import csv
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import wave

import numpy as np


from .evidence import (RATE, RGB, THERMAL, FORMAT, check_meta, check_tick, close, digest,
                       dump, plan, preview, require)


def _trace(path):
    opener = gzip.open if path.suffix == ".gz" else open
    name = path.with_suffix("") if path.suffix == ".gz" else path
    with opener(path, "rt", encoding="utf-8") as handle:
        if name.suffix == ".csv":
            yield from csv.DictReader(handle)
        elif name.suffix == ".json":
            obj = json.load(handle)
            rows = obj["rows"] if isinstance(obj, dict) else obj
            require(isinstance(rows, list), "trace must contain a list of sample rows")
            yield from rows
        else:
            for line in handle:
                yield json.loads(line)


def _crosscheck(row, actual, i, q, manifest):
    require(isinstance(actual, dict), f"missing independent trace tick {i}")
    for key in ("task_id", "run_id"):
        if key in actual:
            require(actual[key] == manifest[key], f"trace {key} mismatch")
    if "tick" in actual:
        require(float(actual["tick"]) == i, f"trace tick mismatch at {i}")
    if "phase" in actual:
        require(actual["phase"] == row["phase"], f"trace phase mismatch at {i}")
    close(actual.get("time_s", actual.get("sim_s")), row["sim_s"], f"trace clock mismatch at {i}")
    joint = actual.get("q", actual.get("joint_positions"))
    require(joint is not None, f"missing measured joints at {i}")
    ref = np.asarray(json.loads(joint) if isinstance(joint, str) else joint, dtype=float)
    require(ref.shape == q.shape and np.allclose(ref, q, rtol=0, atol=1e-6),
            f"trace position mismatch at {i}")
    hits = actual.get("contacts_Ns")
    if hits is not None:
        hits = json.loads(hits) if isinstance(hits, str) else hits
        require(set(hits) == set(row["contacts"]), f"contact identities differ at {i}")
        for k, v in hits.items():
            close(v, row["contacts"][k], f"contact impulse mismatch at {i}")
    return hits is not None


def _image(path, expected, fmt):
    from PIL import Image
    with Image.open(path) as img:
        require(img.size == expected[:2][::-1] and img.format == fmt, f"wrong geometry or format {path.name}")
        if len(expected) == 3:
            require(img.mode == "RGB", f"not RGB {path.name}")
            return np.asarray(img)
        with path.open("rb") as handle:
            require(handle.read(26)[24:26] == b"\x10\x00", "temperature PNG must be 16-bit grayscale")
        return np.asarray(img, dtype=np.uint16)


def _wav(path, n, monitor=None):
    with wave.open(str(path), "rb") as wav:
        require((wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes(),
                 wav.getcomptype()) == (2, 2, RATE, n, "NONE"), f"WAV header mismatch {path.name}")
        pcm = np.frombuffer(wav.readframes(n), dtype="<i2")
    return _samples(pcm, n, monitor)


def _samples(pcm, n, monitor=None):
    require(pcm.size == 2*n, "truncated WAV")
    if monitor is not None:
        monitor.pcm(pcm)
    pcm = pcm.reshape(-1, 2).astype(np.int32)
    return {"samples": n, "peak": np.abs(pcm).max(axis=0).tolist(),
            "stereo_difference": bool((pcm[:, 0] != pcm[:, 1]).any()),
            "clipped": int((np.abs(pcm) >= 32767).sum())}


def _frame(root, item, mode, i, t, prev, *, native_digests=None, monitor=None):
    obs = item["obs"]
    files = check_meta(obs, i, t, prev, mode)
    paths = {k: root / v for k, v in files.items() if v}
    for p in paths.values():
        require(not p.is_symlink() and p.is_file(), f"missing or linked sensor file: {p.name}")
    hashes = {k: digest(p) for k, p in paths.items()}
    if native_digests is None:
        require(hashes == item["sha256"], f"sensor hash mismatch at {i}")
    else:
        native_digests.update({files[k]: h for k, h in hashes.items()})
    rgb = _image(paths["rgb"], RGB, "JPEG" if mode == "isaac" else "PNG")
    if monitor is not None:
        monitor.rgb(i, rgb)
    th = _image(paths["thermal"], THERMAL, "PNG")
    require(np.array_equal(_image(paths["preview"], (*THERMAL, 3), "PNG"), preview(th)),
            f"false colour does not match thermal at {i}")
    valid = th[th != 0]
    require(len(valid) == obs["thermal"]["valid_pixels"], f"thermal coverage mismatch at {i}")
    counts = item.get("visible_samples")
    if counts is not None:
        require(isinstance(counts, dict) and all(type(v) is int and 0 <= v <= th.size
                                                 for v in counts.values()), "bad visibility diagnostic")
    stat = {"tick": i, "sim_s": t, "valid_pixels": len(valid), "visible_samples": counts,
            "rgb": files["rgb"], "thermal": files["thermal"],
            "temperature_range_C": [round(int(v)*.01-273.15, 2) for v in (valid.min(), valid.max())]
            if valid.size else None,
            "camera_calibrated": "optical_to_base" in obs,
            "rgb_range": [int(rgb.min()), int(rgb.max())],
            "spatial_contrast": float(rgb[::4, ::4].mean(axis=-1).std())}
    if i:
        stat["audio"] = _wav(paths["audio"], round(t*RATE) - round(prev*RATE), monitor)
    return stat, hashlib.sha256(rgb.tobytes()).hexdigest(), set(paths.values())


def audit(root, trace_path, *, task_id=None, run_id=None, manifest_sha256=None):
    """Return private findings. Even an intact recording needs provenance and human reviews."""
    result = {"integrity_ok": False, "modal_complete": False, "delivery_accepted": False,
              "status": "invalid", "visual_review": "pending", "provenance": "unverified",
              "errors": [], "gaps": [], "frames": []}
    try:
        _verify(Path(root), Path(trace_path), result, task_id, run_id, manifest_sha256)
    except Exception as err:
        result["errors"].append(f"{type(err).__name__}: {err}")
    return result


def _verify(root, trace_path, result, task_id, run_id, manifest_sha256):
    manifest_path = root / "manifest.json"
    require(not any((root/f).is_symlink() for f in
                    ("manifest.json", "frames.jsonl", "ticks.jsonl", "frames")), "linked evidence")
    require(trace_path.resolve() != (root/"ticks.jsonl").resolve() and
            not trace_path.samefile(root/"ticks.jsonl"), "trace must be independent")
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    require(m["format"] == FORMAT and m["mode"] in ("isaac", "arrays"), "unexpected evidence format")
    require(isinstance(m["run_id"], str) and m["run_id"].strip(), "absent run identity")
    if task_id is not None:
        require(task_id == m["task_id"], "unexpected task")
    if run_id is not None:
        require(run_id == m["run_id"], "unexpected run")
    if manifest_sha256 is not None:
        require(manifest_sha256 == digest(manifest_path), "manifest digest mismatch")
    cue = plan(m["task_id"])
    require(m["cue_sha256"] == hashlib.sha256(dump(cue).encode()).hexdigest(), "cue plan changed")
    require(m["trace_sha256"] == digest(trace_path), "external trajectory changed")
    require(m["sha256"] == {k: digest(root / k) for k in ("ticks.jsonl", "frames.jsonl")},
            "event log changed")
    require(m["trace_sha256"] != m["sha256"]["ticks.jsonl"], "recording cannot be its own trajectory")
    hz = m["hz"]
    require(hz in (10, 20) and m["ticks"] > 1 and m["frames"] >= 2, "invalid recording length")
    result.update(task_id=m["task_id"], run_id=m["run_id"], mode=m["mode"], hz=hz,
                  manifest_sha256=digest(manifest_path), cue=cue)
    seen_files, rgb_hashes, phases, sampled = set(), set(), set(), set()
    first, moved, touches, matched, n = None, False, 0, 0, 0
    last, prev = -1, 0.
    stats, gaps = result["frames"], result["gaps"]
    with (root/"ticks.jsonl").open(encoding="utf-8") as ft, (root/"frames.jsonl").open(encoding="utf-8") as ff:
        images = map(json.loads, ff)
        frame = next(images, None)
        for i, (row, tr) in enumerate(itertools.zip_longest(map(json.loads, ft), _trace(trace_path))):
            require(row is not None and tr is not None, "trace/control length mismatch")
            q = check_tick(row, i, hz, None if first is None else len(first))
            if first is None:
                first = q
                require(m["mode"] != "isaac" or len(q) == 20, "ArmKitchen joint count mismatch")
            moved |= bool(np.max(abs(q-first)) > 1e-6)
            touches += int(any(v > 0 for v in row["contacts"].values()))
            matched += int(_crosscheck(row, tr, i, q, m))
            phases.add(row["phase"])
            n += 1
            if frame is not None and frame["tick"] == i:
                require(type(frame["tick"]) is int and i-last <= hz, "unsupported capture gap")
                stat, rgb_hash, files = _frame(root, frame, m["mode"], i, row["sim_s"], prev)
                stat["phase"] = row["phase"]
                sampled.add(row["phase"])
                stats.append(stat)
                seen_files.update(files)
                rgb_hashes.add(rgb_hash)
                last, prev = i, row["sim_s"]
                frame = next(images, None)
            require(last >= 0 and i-last < hz, f"missing RGB/thermal frame by tick {i}")
    require(frame is None and last == n-1 and n == m["ticks"] and len(stats) == m["frames"],
            "missing, extra or reordered observations")
    require(seen_files == set((root/"frames").iterdir()), "unbound media present")
    audio = [s["audio"] for s in stats[1:]]
    require(sum(a["samples"] for a in audio) == round(prev*RATE), "audio coverage mismatch")
    observed = [s for s in stats if s["valid_pixels"]]
    absent = [s["tick"] for s in stats if not s["valid_pixels"]]
    if not observed:
        gaps.append("no modeled surface visible in thermal")
    if len(observed) == 1:
        gaps.append("no thermal comparison available")
    if len(rgb_hashes) < 2:
        gaps.append("unchanged RGB stream")
    if any(s["spatial_contrast"] < 1 for s in stats):
        gaps.append("flat or obscured RGB frame")
    if not all(s["camera_calibrated"] for s in stats):
        gaps.append("missing camera calibration")
    if not any(a["stereo_difference"] for a in audio):
        gaps.append("no independent stereo evidence")
    if not all(any(a["peak"][ch] for a in audio) for ch in (0, 1)):
        gaps.append("silent audio channel")
    if not moved:
        gaps.append("no measured joint motion, verify assistance")
    if not touches:
        gaps.append("no contact impulses captured")
    if phases != sampled:
        gaps.append("phases without paired frames")
    if matched != n:
        gaps.append("independent contact trace incomplete")
    if m["mode"] == "arrays":
        gaps.append("independent array source needs simulator provenance")
    result.update(ticks=n, duration_s=prev, contact_ticks=touches, crosschecked_contact_ticks=matched,
                  audio_samples=round(prev*RATE), unmeasured_thermal_ticks=absent,
                  phases_without_frame=sorted(phases-sampled), integrity_ok=True,
                  modal_complete=not gaps, status="sensor_gaps" if gaps else "pending_review")
