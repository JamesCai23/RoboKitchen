"""Inspect native cooking and operation recordings in place, without rewriting clocks."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import re
import wave

import numpy as np

from .evidence import THERMAL, RGB, RATE, check_tick, close, digest, dump, plan, require
from .verify import _frame, _trace, _image, _samples
from .inspection import inspection
from .fields import verify_fields
from .room import Room
from .matched import crosscheck, target_visibility
from .content import ContentReview


def _pose(eye, target, fov):
    a, b = np.asarray(eye, dtype=float), np.asarray(target, dtype=float)
    require(a.shape == b.shape == (3,) and np.isfinite([a, b]).all() and
            np.linalg.norm(a-b) > 1e-6 and 0 < fov < 180, "invalid review camera pose")


def _ck(value):
    return int(np.clip(round((value+273.15)*100), 1, 65535))


def _heat(raw, counts, temperatures, *, cook):
    """Where instance masks are disjoint, counted codes must match measured body temperatures."""
    require(isinstance(counts, dict) and all(type(v) is int and 0 <= v <= raw.size for v in counts.values()),
            "invalid projected pixel counts")
    observed = raw[raw != 0]
    n = len(observed)
    require(sum(counts.values()) >= n and max(counts.values(), default=0) <= n,
            "projected counts disagree with thermal image")
    expected = Counter()
    for key, count in counts.items():
        if not count:
            continue
        if key not in temperatures:
            require(cook, f"untracked temperature field {key}")
            continue  # The cook camera also samples independent, nonuniform pan fields.
        expected[_ck(temperatures[key])] += count
    code, count = np.unique(observed, return_counts=True)
    actual = dict(zip(code.tolist(), count.tolist()))
    overlap = sum(counts.values()) - n
    require(sum(max(0, v-actual.get(c, 0)) for c, v in expected.items()) <= overlap,
            "body temperature codes disagree with trace")
    if not cook:
        require(all(actual[c] <= expected[c] for c in actual), "unexplained thermal code")
    return {"valid_pixels": n, "modeled_body_pixels": sum(expected.values()),
            "temperature_range_C": [round(int(v)*.01 - 273.15, 2) for v in (code[0], code[-1])]
            if n else None, "overlap_pixels": overlap}


def _cook_frame(root, raw, row, tick, previous, hashes, parts, monitor=None):
    t = row["time_s"]
    stat, rgb_hash, _ = _frame(root, {"obs": raw, "visible_samples": raw["pixels"]},
                              "isaac", tick, t, previous, native_digests=hashes, monitor=monitor)
    temperatures = {"/World/"+p["name"]: x["C"] for p, x in zip(parts, row["pieces"])}
    th = _image(root/stat["thermal"], THERMAL, "PNG")
    if "surface_fields" in raw:
        stat.update(_heat(th, raw["pixels"], {}, cook=True))
        stat["_surface_ranges"] = {}
        stat["modeled_body_pixels"] = verify_fields(root, raw, th, temperatures, hashes,
                                                     ranges=stat["_surface_ranges"],
                                                     sample=monitor.surfaces if monitor else None)
        stat["surface_check"] = "per-instance field membership"
    elif "material" in raw:
        # In field-based runs, a scalar body mean is not a measured surface temperature.
        stat.update(_heat(th, raw["pixels"], {}, cook=True))
        stat["modeled_body_pixels"] = sum(raw["pixels"].get(k, 0) for k in temperatures)
        stat["surface_check"] = "missing spatial field evidence"
    else:
        stat.update(_heat(th, raw["pixels"], temperatures, cook=True))
        stat["surface_check"] = "uniform body code histogram"
        if stat["overlap_pixels"] == 0:
            stat["_surface_ranges"] = {k: (_ck(v), _ck(v)) for k,v in temperatures.items()}
    if "closeup" in raw:
        tag = raw["tag"]
        require(re.fullmatch(r"[A-Za-z0-9_-]+", tag) and raw["closeup"] == f"{tick:05d}-{tag}.jpg",
                "unexpected close-up path")
        name = raw["closeup"]
        require(not (root/name).is_symlink(), "linked close-up")
        _pose(raw["eye"], raw["at"], raw["review_fov"])
        view = _image(root/name, RGB, "JPEG")
        stat.update(closeup=name, closeup_contrast=float(view[::4,::4].mean(axis=-1).std()))
        hashes[name] = digest(root/name)
    return stat, rgb_hash


def _ops_frame(root, raw, row, tick, serial, wav, hashes, monitor=None):
    require(raw["phase"] == row["phase"], "phase mismatch")
    _pose(raw["eye_m"], raw["target_m"], raw["fov_deg"])
    for k, ext in (("rgb", ".jpg"), ("thermal", "-K.png")):
        name = raw[k]
        require(name == f"frames/{serial:05d}{ext}" and not (root/name).is_symlink(), "bad native path")
        hashes[name] = digest(root/name)
    rgb = _image(root/raw["rgb"], RGB, "JPEG")
    if monitor is not None:
        monitor.rgb(tick, rgb)
    th = _image(root/raw["thermal"], THERMAL, "PNG")
    stat = _heat(th, raw["counts"], row["temperature_C"], cook=False)
    require(stat["valid_pixels"] == raw["valid_pixels"], "wrong thermal pixel count")
    stat.update(tick=tick, sim_s=raw["time_s"], rgb=raw["rgb"], thermal=raw["thermal"],
                visible_samples=raw["counts"], spatial_contrast=float(rgb[::4,::4].mean(axis=-1).std()),
                near_black=raw["near_black"])
    end = raw["audio_end_sample"]
    require(type(end) is int and end == round(row["time_s"]*RATE), "bad microphone end sample")
    n = end - wav.tell()
    require(n >= 0, "audio clock reversed")
    if n:
        stat["audio"] = _samples(np.frombuffer(wav.readframes(n), dtype="<i2"), n, monitor)
    return stat, hashlib.sha256(rgb.tobytes()).hexdigest()


def _load(root, name, hashes):
    p = root / name
    require(not p.is_symlink() and p.is_file(), f"missing or linked {name}")
    hashes[name] = digest(p)
    return p


def _setup(root, evidence, hashes, cook, context):
    def load(name):
        return json.loads(_load(root, name, hashes).read_text(encoding="utf-8"))
    if cook:
        require(evidence["backend"] == "Isaac Sim PhysX" and evidence["assisted"] is True
                and evidence["complete"] is True and evidence["control_Hz"] == 20,
                "incomplete cook trial or unexpected backend")
        close(evidence["dt_s"], .05, "wrong cooking timestep")
        require(load("plan.json")["id"] == evidence["key"] and
                hashes["plan.json"] == evidence["plan_sha256"], "plan mismatch")
        require(evidence["trace_sha256"] == hashes["trace.jsonl.gz"], "cook trace digest mismatch")
        require(load("measurements.json") == evidence, "measurements differ from evidence")
        frames = load("frames.json")
        require(frames == evidence["frames"], "frame index differs from measurements")
        return frames, None
    require(evidence["backend"] == "Isaac Sim / PhysX" and evidence["mode"] == "force_assisted_isaac"
            and evidence["autonomous"] is False and evidence["sample_hz"] == 20, "unexpected ops backend")
    require(evidence["trace"] == "trace.jsonl.gz" and evidence["frames"] == "frames.jsonl"
            and evidence["audio"] == "microphone.wav" and evidence["audio_rate"] == RATE, "ops file mismatch")
    require(load("input.json")["task"]["id"] == evidence["key"], "ops task mismatch")
    if "trace_sha256" in evidence:
        require(evidence["trace_sha256"] == hashes["trace.jsonl.gz"], "ops trace digest mismatch")
    frames = list(_trace(_load(root, "frames.jsonl", hashes)))
    require(len(frames) == evidence["frame_count"] and
            sum(x["valid_pixels"] > 0 for x in frames) == evidence["thermal_nonempty"] and
            sum(x["near_black"] for x in frames) == evidence["black_frames"], "frame summary mismatch")
    wav = context.enter_context(wave.open(str(_load(root, "microphone.wav", hashes)), "rb"))
    require((wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getcomptype()) ==
            (2, 2, RATE, "NONE"), "incorrect native stereo audio format")
    return frames, wav


def _row(row, i, cook, start, parts):
    if cook:
        close(row["t"], row["time_s"], "cook timestamps diverged")
        # Runtime permits append-only formation of new solid parts, such as each poured crepe.
        active = len(row["pieces"])
        require(0 < active <= len(parts) and set(row["xyz_m"]) == {p["name"] for p in parts[:active]},
                "missing or unexpected cooking pieces")
        require(set(row["contacts"]) == set(row["contacts_Ns"]), "contact sample mismatch")
        points = {}
        for key, (impulse, point) in row["contacts"].items():
            close(impulse, row["contacts_Ns"][key], "contact impulse mismatch")
            if point is not None:
                points[key] = point
        for p, x in zip(parts, row["pieces"]):
            require(math.isfinite(x["C"]) and np.allclose(x["xyz"], row["xyz_m"][p["name"]]),
                    "unmatched body sample")
    else:
        close(row["sim_s"]-start, row["time_s"], "ops relative clock changed")
        points = row["contact_m"]
        require(set(points) == set(row["contacts_Ns"]), "missing contact point")
        require(all(math.isfinite(v) for v in row["temperature_C"].values()), "invalid body temperature")
    return check_tick({"tick": i, "sim_s": row["time_s"], "q": row["q"], "phase": row["phase"],
                       "contacts": row["contacts_Ns"], "points_m": points}, i, 20, 20)


def _native(root, task_id, expected_sha256, report, context):
    hashes = {}
    require(not (root/"frames").is_symlink(), "linked sensor directory")
    summary = "evidence.json"
    if (root/"error.txt").exists():
        report["errors"].append("worker error recorded")
    if not (root/summary).is_file() and (root/"measurements.json").is_file():
        summary = "measurements.json"
        report["errors"].append("missing evidence.json, partial measurements for diagnosis only")
    evidence = json.loads(_load(root, summary, hashes).read_text(encoding="utf-8"))
    key = evidence["key"]
    require(key == (task_id or root.name), "unexpected native task")
    cue = plan(key)
    cook = cue["category"] == "cooking"
    report.update(task_id=key, run_id=root.parent.name, hz=20, cue=cue,
                  mode="native_cook" if cook else "native_ops", assisted=True,
                  camera="mast plus close-ups" if cook else "review camera, egocentric microphone",
                  thermal_model="visible pan and food surfaces" if cook else "lumped visible bodies")
    trace = _load(root, "trace.jsonl.gz", hashes)
    frames, wav = _setup(root, evidence, hashes, cook, context)
    require(len(frames) >= 2 and frames[0]["tag"] == "reset", "missing reset frame")
    parts = evidence.get("parts", [])
    monitor = ContentReview(key, parts, material_audio=evidence.get("material_audio"))
    room = Room(root, key, cook, hashes)
    stats, gaps = report["frames"], report["gaps"]
    previous, serial, contact_ticks, n = 0., 0, 0, 0
    moved = False
    active = 0
    rgb_hashes, sampled, phases = set(), set(), set()
    for i, row in enumerate(_trace(trace)):
        if i == 0:
            start = row.get("sim_s")
            require(row["phase"] == "reset", "trace does not start at reset")
        q = _row(row, i, cook, start, parts)
        monitor.tick(i, row)
        room.tick(row)
        if cook:
            require(len(row["pieces"]) >= active, "non-append body change")
            active = len(row["pieces"])
        if not i:
            initial_q = q
        moved |= bool(np.max(np.abs(q-initial_q)) > 1e-6)
        phases.add(row["phase"])
        contact_ticks += int(any(v > 0 for v in row["contacts_Ns"].values()))
        n += 1
        while serial < len(frames):
            raw = frames[serial]
            # Match a recorded timestamp to an existing tick. Never synthesize or retime one.
            delta = raw["time_s"] - row["time_s"]
            require(math.isfinite(delta) and delta >= -1e-6, "bad or reversed frame timestamp")
            if delta > 1e-6:
                break
            require((not serial and i == 0) or serial > 0, "missing initial capture")
            if cook:
                require(not serial or raw["time_s"] > previous, "duplicated cook frame")
                stat, code = _cook_frame(root, raw, row, i, previous, hashes, parts, monitor)
            else:
                require(type(raw["index"]) is int and raw["index"] == i, "ops frame index mismatch")
                stat, code = _ops_frame(root, raw, row, i, serial, wav, hashes, monitor)
            stat.update(tag=raw["tag"], phase=row["phase"], interval_s=raw["time_s"]-previous)
            monitor.frame(stat, raw, row, code)
            stats.append(stat)
            rgb_hashes.add(code)
            sampled.add(row["phase"])
            previous = raw["time_s"]
            serial += 1
    require(n >= 2 and serial == len(frames) and stats[-1]["tick"] == n-1, "missing end frame")
    if cook:
        require(evidence["samples"] == n-1, "cook sample count mismatch")
        require(active == len(parts), "final piece count differs from inventory")
        if any(s["surface_check"] == "missing spatial field evidence" for s in stats):
            gaps.append("spatial field evidence unavailable")
        directory = root/"surface-fields"
        if directory.exists():
            require({root/f for f in hashes if f.startswith("surface-fields/")} == set(directory.iterdir()),
                    "unbound surface field files")
        close(evidence["elapsed_s"], previous, "cook elapsed time mismatch")
    else:
        require(stats[-1]["tag"] == "finish", "missing native finish marker")
        close(evidence["timing"]["sim_s"], previous, "ops elapsed time mismatch")
        require(wav.tell() == wav.getnframes(), "unmatched audio tail")
    expected_files = {root/name for name in hashes if name.startswith("frames/")}
    require(expected_files == set((root/"frames").iterdir()), "unbound sensor files")
    audio = [s["audio"] for s in stats if "audio" in s]
    samples = sum(a["samples"] for a in audio)
    require(samples == round(previous * RATE), "native audio duration differs from trace")
    report["inspection"] = inspection(key)
    report["room_review"] = room.finish(row, _pose)
    report["content_review"] = monitor.finish()
    visibility = target_visibility(key, stats, parts)
    report["target_visibility"] = visibility
    if visibility["registered"]:
        if visibility["never_seen"]:
            gaps.append("target outside thermal field throughout")
        if visibility["last_frame_hidden"] and key in ("06E", "09E", "06M"):
            gaps.append("final delivery or tool hidden from calibrated camera")
        if cook and visibility["counts"] and len(visibility["last_frame_hidden"]) == len(visibility["counts"]):
            gaps.append("served food outside final mast thermal field")
    if not cook and (root/"modal").exists():
        report["matched_stream"] = crosscheck(root, key, frames, hashes)
    bundle = hashlib.sha256(dump(hashes).encode()).hexdigest()
    if expected_sha256 is not None:
        require(bundle == expected_sha256, "native evidence digest differs from independent pin")
    if max(s["interval_s"] for s in stats) > 1.000001:
        gaps.append("visual sampling gap exceeds one second")
    if phases != sampled:
        gaps.append("phases without paired frames")
    if not contact_ticks:
        gaps.append("no contact impulses captured")
    if not any(a["stereo_difference"] for a in audio):
        gaps.append("no independent stereo evidence")
    if not all(any(a["peak"][ch] for a in audio) for ch in (0, 1)):
        gaps.append("silent audio channel")
    if len(rgb_hashes) < 2:
        gaps.append("unchanged RGB stream")
    if any(s.get("near_black") or s["spatial_contrast"] < 1 or s.get("closeup_contrast", 5) < 1
           for s in stats):
        gaps.append("flat, black or obscured frame")
    if sum(s["modeled_body_pixels"] > 0 for s in stats) < 2:
        gaps.append("insufficient target thermal visibility")
    if cook and not all("closeup" in s for s in (stats[0], stats[-1])):
        gaps.append("missing initial or final food close-up")
    valid = not report["errors"]
    report.update(ticks=n, duration_s=previous, audio_samples=samples, contact_ticks=contact_ticks,
                  joint_motion_observed=moved, phases_without_frame=sorted(phases-sampled),
                  max_frame_interval_s=max(s["interval_s"] for s in stats),
                  unmeasured_thermal_ticks=[s["tick"] for s in stats if not s["valid_pixels"]],
                  target_missing_ticks=[s["tick"] for s in stats if not s["modeled_body_pixels"]],
                  trace_sha256=hashes["trace.jsonl.gz"], bundle_sha256=bundle,
                  digest_pinned=expected_sha256 is not None, integrity_ok=valid, modal_complete=valid and not gaps,
                  status="invalid" if not valid else ("sensor_gaps" if gaps else "pending_review"))


def audit_native(root, *, task_id=None, expected_sha256=None):
    """No Isaac import, file generation, sensor substitution or result promotion."""
    report = {"integrity_ok": False, "modal_complete": False, "delivery_accepted": False,
              "status": "invalid", "visual_review": "pending", "provenance": "unverified",
              "errors": [], "gaps": [], "frames": []}
    try:
        with ExitStack() as context:
            _native(Path(root), task_id, expected_sha256, report, context)
    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording")
    parser.add_argument("--task-id")
    parser.add_argument("--expected-sha256")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    review = audit_native(args.recording, task_id=args.task_id, expected_sha256=args.expected_sha256)
    if args.summary:
        review["frame_count"] = len(review.pop("frames"))
        review.pop("cue", None)
    print(json.dumps(review, indent=2, allow_nan=False))
    raise SystemExit(2 if not review["integrity_ok"] else 1 if review["gaps"] else 0)
