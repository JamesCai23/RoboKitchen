"""One command-line entry point for the EN26 task suite."""
import argparse
import json
import sys

from .en26 import IDS
from .en26.__main__ import main as list_tasks
from .en26.catalog import reset_path
from .en26.card import prompt


def main():
    argv = sys.argv[1:]
    if argv and argv[0] == "run":
        from .runtime.host import main as run
        return run(argv[1:])
    if not argv or argv[0] == "tasks":
        args = argv[1:]
        if args and not args[0].startswith("-"):
            args.insert(0, "--task")
        return list_tasks(args, prog="robokitchen tasks")
    parser = argparse.ArgumentParser(prog="robokitchen")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("run", help="operate or demonstrate a task in Isaac Sim")
    commands.add_parser("tasks", help="list the 80 tasks or inspect a task by ID")
    card = commands.add_parser("prompt", help="read the full task prompt, including time limits")
    card.add_argument("id", choices=IDS)
    card.add_argument("--mode", choices=("live", "paused"), default="live")
    scene = commands.add_parser("scene", help="print the local reset path for one task")
    scene.add_argument("id", choices=IDS)
    commands.add_parser("fetch", help="download the matched Hugging Face release")
    args = parser.parse_args(argv)
    if args.command == "prompt":
        print(prompt(args.id, args.mode), end="")
    elif args.command == "scene":
        print(reset_path(args.id))
    elif args.command == "fetch":
        from .data import fetch
        print(json.dumps(fetch(), indent=2))


if __name__ == "__main__":
    main()
