"""Entry point for the current EN26 registry, distinct from the legacy English suite."""
import argparse
import json
import os
from pathlib import Path

from .catalog import catalog
from .metrics import settings
from .registry import FINAL, IDS, ROOT, public_text, resolve, table


def main():
    cmd = argparse.ArgumentParser(prog="robokitchen-en26")
    cmd.add_argument("--root", type=Path)
    cmd.add_argument("--catalog", action="store_true", help="use packaged briefs without a workspace")
    cmd.add_argument("--task", choices=IDS)
    cmd.add_argument("--mode", choices=("live", "paused"), default="live")
    cmd.add_argument("--text", action="store_true", help="emit only public task text")
    cmd.add_argument("--check", action="store_true", help="check registry, prompt and matched budgets")
    args = cmd.parse_args()
    if args.text and (not args.task or args.check):
        cmd.error("--text requires --task and excludes --check")
    tasks = [args.task] if args.task else IDS
    portable = args.catalog or (args.root is None and "ROBOKITCHEN_EN26_ROOT" not in os.environ
                                and not (ROOT / FINAL / "selected.json").is_file())
    if args.catalog and args.root:
        cmd.error("choose --catalog or --root")
    if portable and args.text:
        cmd.error("full procedures require --root. Omit --text for the packaged brief")
    root = args.root or ROOT
    rows = catalog(tasks) if portable else resolve(root, tasks)
    if args.check:
        for key, row in rows.items():
            if not portable:
                public_text(row, root)
            live, paused = (settings(key, mode) for mode in ("live","paused"))
            if not live.pop("advance_during_deliberation") or paused.pop("advance_during_deliberation") or live != paused:
                raise ValueError(f"{key}: unmatched budgets")
        data = dict(registry_rows=len(rows), clock_conditions=2*len(rows))
        if portable:
            data.update(source="catalog", briefs=len(rows), ingredient_lots=sum(
                len(row["brief"].get("ingredients", [])) for row in rows.values()))
        else:
            pinned = catalog(tasks)
            data.update(source="workspace", prompts=len(rows),
                        ingredient_lots=sum(row["lots"] for row in rows.values()),
                        cooking_sources=sum("film" in row["paths"] for row in rows.values()),
                        revision_changes={
                            key: {"catalog": pinned[key]["revision"], "workspace": row["revision"]}
                            for key, row in rows.items() if row["revision"] != pinned[key]["revision"]
                        })
    elif args.task:
        record = rows[args.task]
        data = public_text(record, root) if args.text else dict(
            record, mode=args.mode, settings=settings(args.task, args.mode))
    elif portable:
        data = {key: {field: row[field] for field in ("kitchen", "title", "revision")}
                for key, row in rows.items()}
    else:
        table(rows)
        return
    print(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
