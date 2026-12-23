import csv
import json
import os
from collections import Counter
from pathlib import Path

import fcl

from .storage import digest, fingerprint, read, write


def publish(path, report, source, stage, options, pairs=None):
    external = {
        str(x.realPath): digest(x.realPath)
        for x in stage.GetUsedLayers()
        if x.realPath and Path(x.realPath).is_file()
    }
    summary = {k: v for k, v in report.items() if k not in ("events", "times")}
    rows = report["events"]
    counts = Counter(
        "dynamic" if x["dynamic"] else "static"
        for x in rows
        if not x["allowed"] and x["kind"] not in ("surface", "touch")
    )
    summary.update(
        samples=len(report["times"]),
        range=[report["times"][0], report["times"][-1]],
        dynamic_intervals=counts["dynamic"],
        static_intervals=counts["static"],
        source=str(source),
        source_sha256=digest(source),
        layers=external,
        settings=options,
        fcl=fcl.__version__,
    )
    path.mkdir(exist_ok=False, parents=True)
    if (path / "audit.json").exists():
        raise ValueError("Existing audit")
    write(path / "audit.json", summary)
    if not (path / "raw.json").is_file():
        write(path / "raw.json", report)
    with (path / "events.csv").open("w") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "a",
                "b",
                "body_a",
                "body_b",
                "dynamic",
                "layer",
                "kind",
                "first",
                "last",
                "samples",
                "peak",
                "depth_mm",
                "point_m",
                "allowed",
                "triangles",
                "pairs_at_peak",
                "crossing_length_mm",
            ],
        )
        w.writeheader()
        w.writerows(rows)
    context = os.path.relpath(pairs, path) if pairs else None
    text = json.dumps(
        [summary, rows, context], ensure_ascii=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    engine = Path(__file__).parent
    (path / "index.html").write_text(
        (engine / "template.html").read_text().replace("__DATA__", text)
    )

    files = {
        str(q.relative_to(path)): digest(q) for q in path.rglob("*") if q.is_file()
    }
    write(path / "manifest.json", dict(files=files, digest=fingerprint(files)))
    print(path / "index.html", summary["status"], counts)


def verify(path):
    m = read(path / "manifest.json")
    if m["digest"] != fingerprint(m["files"]):
        raise ValueError("Audit manifest changed")
    for rel, d in m["files"].items():
        if digest(path / rel) != d:
            raise ValueError("Audit changed " + rel)
    s = read(path / "audit.json")
    for f, d in {**s["layers"], s["source"]: s["source_sha256"]}.items():
        if digest(f) != d:
            raise ValueError("Scene changed " + f)
    return s
