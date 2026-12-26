"""Compact, per-run audit for a read-only directory of native EN trials."""
import argparse
import json
from pathlib import Path
import re

from . import audit_native


def scan(folder):
    paths = sorted(p for p in Path(folder).glob("*/*") if p.is_dir()
                   and re.fullmatch(r"(?:0[1-9]|10)(?:C[1-5]|[PME])", p.name))
    if not paths:
        raise ValueError("No RUN_ID/TASK_ID directories found")
    for p in paths:
        r = audit_native(p, task_id=p.name)
        out = {k:r.get(k) for k in ("status", "integrity_ok", "modal_complete", "delivery_accepted",
                   "mode", "errors", "gaps", "duration_s", "ticks", "contact_ticks", "joint_motion_observed",
                   "audio_samples", "max_frame_interval_s", "trace_sha256", "bundle_sha256")}
        out.update(task_id=p.name, run_id=p.parent.name, frame_count=len(r["frames"]),
                   paired_frames=r.get("matched_stream",{}).get("frames"),
                   missing_phases=r.get("phases_without_frame"),
                   unseen_final=r.get("target_visibility",{}).get("last_frame_hidden"),
                   room_status=r.get("room_review",{}).get("status"),
                   room_issues=r.get("room_review",{}).get("issues"),
                   content_issues=r.get("content_review",{}).get("issues"),
                   nonzero_pcm_tick_pct=r.get("content_review",{}).get("audio",{}).get("nonzero_percent"),
                   final_task_pixels=r.get("content_review",{}).get("thermal",{}).get("final_main_pixels"),
                   visual_review="pending")
        yield out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proof_root")
    worst = 0
    for item in scan(parser.parse_args().proof_root):
        print(json.dumps(item, ensure_ascii=False, allow_nan=False), flush=True)
        worst = max(worst, 2 if not item["integrity_ok"] else int(bool(item["gaps"])))
    raise SystemExit(worst)
