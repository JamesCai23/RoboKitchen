"""One guarded Kit entry point for tasks, native probes, and rendering."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
from .workload import run


def launch(job, out, **options):
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        marker = Path(tmp) / "done"
        result = run([job, str(out.resolve()), str(marker), json.dumps(options)])
        if result or not marker.exists():
            raise SystemExit(
                f"Isaac Sim {job} did not complete (exit {result}). See Kit log."
            )
