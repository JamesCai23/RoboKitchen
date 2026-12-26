"""Checks specific to the EN ops worker's simultaneous JPEG, PNG and PCM paths."""
import hashlib
import io
import math
import wave

import numpy as np
from PIL import Image

from .evidence import THERMAL, RATE, require, close
from .verify import audit, _trace, _image


def crosscheck(root, task_id, native_frames, hashes):
    """Require exact decoded thermal and PCM and compare the actual RGB by the worker's JPEG codec."""
    d = root / "modal"
    require(d.is_dir() and not d.is_symlink(), "linked or missing modal stream")
    report = audit(d, root/"trace.jsonl.gz", task_id=task_id, run_id=root.parent.name)
    require(report["integrity_ok"], "modal stream failed: " + str(report["errors"]))
    require(report["mode"] == "arrays", "unexpected ops recorder source")
    hashes["modal/manifest.json"] = report["manifest_sha256"]
    by_tick = {}
    for f in native_frames:
        by_tick.setdefault(f["index"], []).append(f)
    matched = 0
    with wave.open(str(root/"microphone.wav"), "rb") as full:
        for row in _trace(d/"frames.jsonl"):
            obs, i = row["obs"], row["tick"]
            require(i in by_tick, "modal frame missing in native index")
            # OpenCV cv2.imwrite uses libjpeg quality 90 in the native operations recorder. Re-encode in memory only.
            buff = io.BytesIO()
            with Image.open(d / obs["rgb"]) as rgb:
                rgb.save(buff, format="JPEG", quality=90)
            encoded = hashlib.sha256(buff.getvalue()).hexdigest()
            candidates = [x for x in by_tick[i] if hashes[x["rgb"]] == encoded]
            require(candidates, f"RGB does not match native JPEG at tick {i}")
            frame = candidates[0]
            close(obs["time_s"], frame["time_s"], "modal and native time diverged")
            focus = obs["width"]*.5/math.tan(math.radians(frame["fov_deg"]*.5))
            for key, target in (("fx", focus), ("fy", focus),
                                ("cx", obs["width"]/2), ("cy", obs["height"]/2)):
                close(obs[key], target, f"intrinsic {key} differs from native capture")
            require(np.array_equal(_image(root/frame["thermal"], THERMAL, "PNG"),
                                   _image(d/obs["thermal"]["path"], THERMAL, "PNG")),
                    f"thermal image does not match native at tick {i}")
            if i:
                with wave.open(str(d/obs["audio"]["path"]), "rb") as chunk:
                    n = chunk.getnframes()
                    require(chunk.readframes(n) == full.readframes(n), f"audio differs at tick {i}")
            require(full.tell() == round(RATE * obs["time_s"]), "audio clocks diverged")
            matched += 1
        require(full.tell() == full.getnframes(), "modal audio stops before native")
    return {"frames": matched, "samples": report["audio_samples"], "manifest_sha256": report["manifest_sha256"],
            "standalone_gaps": report["gaps"], "status": "matched_native"}


def target_visibility(key, stats, parts):
    """Identify required bodies independently of background hot pixels. Do not infer physical success."""
    targets = {
        "06E": [f"Tortilla{i}" for i in range(6)] + ["CornPlateA", "CornPlateB", "SlottedBlade", "StoneRest"],
        "09E": ["Serving0", "Serving1", "Serving2", "SoupLadle", "SpoonRest"],
        "06M": ["Saute", "Casserole"], "07M": ["Crepe", "Saucier", "AlloyPan"],
        "09M": ["LowBake", "HighBake"], "10M": ["HotSupper", "ColdDish"],
    }.get(key)
    if parts:
        # The masts may see a pan, leftover butter or tools without seeing the dish.
        targets = ["/World/" + x["name"] for x in parts if x.get("group") not in ("butter", "oil", "salt")]
    if not targets:
        return {"registered": False}
    counts = {}
    for target in targets:
        by_tick = {}
        for s in stats:
            count = s["visible_samples"].get(target, 0)
            if count:
                by_tick[s["tick"]] = max(count, by_tick.get(s["tick"], 0))
        counts[target] = {"ticks_seen": len(by_tick), "max_pixels": max(by_tick.values(), default=0),
                          "last_seen_tick": max(by_tick, default=None),
                          "final_pixels": by_tick.get(stats[-1]["tick"], 0)}
    return {"registered": True, "counts": counts,
            "never_seen": [key for key, x in counts.items() if not x["ticks_seen"]],
            "last_frame_hidden": [key for key, x in counts.items() if not x["final_pixels"]]}
