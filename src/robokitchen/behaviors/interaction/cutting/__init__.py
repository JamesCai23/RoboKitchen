"""Physical diagnostics shared by preparation and offline video."""

import json
from pathlib import Path

CFG = json.loads(Path(__file__).with_name("fixture.json").read_text())


def variants():
    for kind in CFG["samples"]:
        for tool, warm in (("turner", False), ("turner", True), ("knife", False)):
            yield f"{kind}-{'warm' if warm else 'cold'}-{tool}", kind, tool, warm
