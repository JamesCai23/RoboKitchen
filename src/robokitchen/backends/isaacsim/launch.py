"""One guarded Kit entry point for tasks, native probes, and rendering."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .workload import run


def launch(job, out, **options):
    out.mkdir(parents=True, exist_ok=True)
    if job == "appliances":
        # Avoid accumulating RTX render products across a long scene sequence.
        from robokitchen import data
        from robokitchen.harness.appliances import rooms

        installed = rooms(data.root())
        results = {}
        for offset in range(0, len(installed), 3):
            group = installed[offset : offset + 3]
            _worker(job, out, dict(options, selected=group))
            checks = {
                room: json.loads((out / room / "checks.json").read_bytes())
                for room in group
            }
            results.update(checks)
            (out / "checks.json").write_text(json.dumps(results, indent=2))
        return
    _worker(job, out, options)


def _worker(job, out, options):
    with TemporaryDirectory() as tmp:
        marker = Path(tmp) / "done"
        # The in-episode clock starts after the first camera render. Also bound
        # the process in case Kit stalls before the episode can start.
        limit = options["timeout"] + 180 if job == "agent" else None
        if job == "appliances":
            limit = 540
        if job == "task_checks":
            limit = 150 + len(options["names"]) * (
                900 if options.get("positive") else 90
            )
        result = run(
            [job, str(out.resolve()), str(marker), json.dumps(options)], timeout_s=limit
        )
        if result or not marker.exists():
            raise SystemExit(
                f"Isaac Sim {job} did not complete (exit {result}). See Kit log."
            )
