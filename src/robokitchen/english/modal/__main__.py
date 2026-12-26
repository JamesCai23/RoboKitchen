"""python -m robokitchen.english.modal RECORDING TRACE --task-id 01C1 --run-id ..."""
import argparse
import json

from . import audit

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("recording")
p.add_argument("trace")
p.add_argument("--task-id", required=True)
p.add_argument("--run-id", required=True)
p.add_argument("--manifest-sha256", help="digest pinned by an independent runner")
args = p.parse_args()
report = audit(args.recording, args.trace, task_id=args.task_id, run_id=args.run_id,
               manifest_sha256=args.manifest_sha256)
print(json.dumps(report, indent=2, allow_nan=False))
raise SystemExit(2 if not report["integrity_ok"] else 1 if report["gaps"] else 0)
