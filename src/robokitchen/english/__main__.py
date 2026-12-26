"""Review, validate or independently replay a local English task."""
import argparse
import json
from pathlib import Path

from . import catalog


def main(argv=None):
    parser = argparse.ArgumentParser(prog="robokitchen-en", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    ls = sub.add_parser("list")
    ls.add_argument("--kitchen", choices=[f"{k:02}" for k in range(1,11)])
    ls.add_argument("--cooking", action="store_true")
    show = sub.add_parser("show", help="Read public instructions")
    show.add_argument("id")
    show.add_argument("--recipe", action="store_true")
    check = sub.add_parser("check")
    check.add_argument("--assets", type=Path)
    replay = sub.add_parser("replay", help="Inspect a private, completed trace")
    replay.add_argument("id")
    replay.add_argument("directory", type=Path)
    replay.add_argument("--sensors", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "list":
        for key in catalog.keys():
            if (args.kitchen and not key.startswith(args.kitchen)) or (args.cooking and len(key)!=4):
                continue
            print(key, catalog.identifier(key), catalog.get(key)["title"], sep="  ")
        return
    if args.command == "show":
        result = catalog.instruction(args.id, args.recipe)
    elif args.command == "check":
        result = catalog.check(args.assets)
    else:
        from .replay import replay
        result = replay(args.id, args.directory, sensors=args.sensors)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
