"""Replay an existing assisted run. A replay alone cannot sign off appearance."""
from pathlib import Path
import json

from .catalog import key_for


def replay(value, directory, *, controls=True, sensors=False):
    key = key_for(value)
    root = Path(directory).resolve(strict=True)
    if root.name != key or not (root / "evidence.json").is_file():
        raise ValueError(f"Expected a closed run with evidence for {key}")
    if len(key) == 4:
        from .recipe_policy.adapter import inspect_run

        score = inspect_run(root, controls=controls)
        goal = score.get("passed") is True
        adverse = score.get("controls_passed") is True if controls else None
    else:
        from .operation_policy.batch import inspect

        score = inspect(root / "trace.jsonl.gz", controls=controls)
        goal = score.get("joint_observations_pass") is True
        adverse = score.get("controls_pass") is True if controls else None
    if score.get("id", score.get("key",key)) != key:
        raise ValueError("Trace identity does not match its task")
    run_kind = "assisted"
    if (root / "intervention.json").is_file():
        intervention = json.loads((root / "intervention.json").read_bytes())
        if intervention.get("id", intervention.get("key")) != key:
            raise ValueError("Treatment identity mismatch")
        run_kind = "physical_negative"
    result = {"id":key, "kind":run_kind, "observed_goal":goal, "signal_controls":adverse,
              "independent":score, "scope":"Offline evidence only. No release approval."}
    if sensors:
        from .modal import audit_native

        observed = audit_native(root, task_id=key)
        observed["frame_count"] = len(observed.pop("frames",[]))
        result["sensors"] = observed
    return result
