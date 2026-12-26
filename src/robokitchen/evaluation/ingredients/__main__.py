"""Offline review of robot task references, sensor windows and ingredient traces."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from robokitchen import tasks
from robokitchen.harness.suite import digest

from . import cooklab, traces

REGISTRY = Path(__file__).with_name("videos.yaml")


def references(keys, path=REGISTRY):
    registry = yaml.safe_load(path.read_text())
    sources = registry["sources"]
    result = {}
    for item in registry["links"]:
        source = sources[item["source"]]
        url = source.get("url")
        file = source.get("file")
        if (
            bool(file) == bool(url)
            or (file and (Path(file).name != file or not file.endswith(".mp4")))
            or (url and (urlsplit(url).scheme != "https" or not urlsplit(url).hostname))
        ):
            raise ValueError(f"Invalid source {source}")
        window = item.get("window")
        if window is not None and (
            len(window) != 2
            or not all(type(x) in (int, float) and math.isfinite(x) for x in window)
            or not 0 <= window[0] < window[1]
        ):
            raise ValueError(f"Invalid media interval {window}")
        if not item["gap"].strip() or not source["title"].strip():
            raise ValueError("Document the reference and its limits")
        for key in item["tasks"]:
            if key in result:
                raise ValueError(f"Duplicate video reference for {key}")
            result[key] = dict(
                source=item["source"],
                **source,
                window=window,
                status="segment" if window else "candidate",
                gap=item["gap"],
            )
    mismatch = set(keys) ^ set(result)
    if mismatch:
        raise ValueError(f"Task and reference IDs differ: {sorted(mismatch)}")
    return result


def build(probes=(), real=None, splits=("train", "validation")):
    specs = tasks.catalog()
    refs = references(specs)
    attempts = traces.inspect(probes, tasks.named_catalog()) if probes else {}
    items = {}
    for key, spec in specs.items():
        name = tasks.task_name(key)
        foods = (
            [spec["portion"]]
            if "portion" in spec
            else [v["kind"] for v in spec.get("food", {}).values()]
        )
        items[key] = {
            "name": name,
            "category": spec["category"],
            "foods": foods,
            "definition": digest(spec),
            "video": refs[key],
            "attempts": attempts.get(name, []),
        }
    lab = {k: cooklab.inspect(real, k) for k in splits} if real else {}
    stats = {
        "categories": dict(Counter(v["category"] for v in items.values())),
        "references": dict(Counter(v["status"] for v in refs.values())),
        "sources": len({v["source"] for v in refs.values()}),
        "attempts": sum(map(len, attempts.values())),
        "failed_attempts": sum(not a["goal"] for aa in attempts.values() for a in aa),
        "goals_with_positive_fixture": sum(
            any(a["goal"] for a in aa) for aa in attempts.values()
        ),
    }
    return {"schema": 1, "summary": stats, "tasks": items, "cooklab": lab}


def save(report, out):
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    out.mkdir(parents=True, exist_ok=False)
    (out / "report.json").write_text(payload + "\n")
    with (out / "tasks.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "id",
                "name",
                "category",
                "foods",
                "status",
                "title",
                "source",
                "start_s",
                "end_s",
                "gap",
                "attempts",
                "positive",
                "review",
            ]
        )
        for key, item in report["tasks"].items():
            v = item["video"]
            attempts = item["attempts"]
            flags = {flag for a in attempts for flag in a.get("review", [])}
            writer.writerow(
                [
                    key,
                    item["name"],
                    item["category"],
                    " ".join(item["foods"]),
                    v["status"],
                    v["title"],
                    v.get("url") or v["file"],
                    *(v["window"] or ["", ""]),
                    v["gap"],
                    len(attempts),
                    sum(a["goal"] for a in attempts),
                    " ".join(sorted(flags)),
                ]
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--probes", nargs="+", type=Path, default=[])
    parser.add_argument("--cooklab", type=Path)
    parser.add_argument(
        "--split", choices=("train", "validation", "both"), default="both"
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Select a fresh output directory")
    splits = ("train", "validation") if args.split == "both" else (args.split,)
    report = build(args.probes, args.cooklab, splits)
    save(report, args.out)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
