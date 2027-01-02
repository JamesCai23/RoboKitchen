"""Entry point for the RoboKitchen EN26 task catalog."""
import argparse
import json

from .catalog import catalog, instructions
from .metrics import settings
from .registry import IDS, resolve


def main(argv=None, *, prog="robokitchen-en26"):
    cmd = argparse.ArgumentParser(prog=prog)
    cmd.add_argument("--catalog", action="store_true", help=argparse.SUPPRESS)
    cmd.add_argument("--task", choices=IDS)
    cmd.add_argument("--mode", choices=("live", "paused"), default="live")
    cmd.add_argument("--text", action="store_true", help="emit only public task text")
    cmd.add_argument("--check", action="store_true", help="check registry, prompt and matched budgets")
    args = cmd.parse_args(argv)
    if args.text and (not args.task or args.check):
        cmd.error("--text requires --task and excludes --check")
    tasks = [args.task] if args.task else IDS
    rows = catalog(tasks)
    if args.check:
        from .session import Preparation
        from .task_judge import bind
        resolved = resolve(tasks=tasks)
        for key, row in rows.items():
            for mode in ("live", "paused"):
                prep = Preparation(key, mode)
                bind(prep)
                if prep.row != resolved[key] or prep.text != instructions(key):
                    raise ValueError(f"{key} task or instructions disagree")
            live, paused = (settings(key, mode) for mode in ("live", "paused"))
            if not live.pop("advance_during_deliberation") or paused.pop("advance_during_deliberation") or live != paused:
                raise ValueError(f"{key} unmatched budgets")
        data = dict(registry_rows=len(rows), clock_conditions=2*len(rows), source="catalog",
                    briefs=len(rows), ingredient_lots=sum(r["lots"] for r in resolved.values()))
    elif args.task:
        data = instructions(args.task) if args.text else dict(rows[args.task], mode=args.mode,
                                                             settings=settings(args.task, args.mode))
    else:
        data = {key: {field: row[field] for field in ("kitchen", "title", "revision")}
                for key, row in rows.items()}
    print(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
