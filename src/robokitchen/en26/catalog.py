"""Portable task briefs, separate from the complete workspace instructions."""
from .registry import HERE, IDS, check, config, read


def catalog(tasks=IDS):
    data = read(HERE / "catalog.json")
    check(set(data) == set(IDS), "catalog mismatch")
    result = {}
    for task in tasks:
        row = data[task]
        brief = row["brief"]
        fields = {"goal", "start"}
        if "C" in task:
            fields |= {"ingredients", "batch"}
            check(brief["ingredients"] and all(
                item["name"] and item["unit"] and item["quantity"] > 0
                for item in brief["ingredients"]), f"{task}: missing dose")
        check(set(brief) == fields and row["revision"], f"{task}: invalid brief")
        result[task] = dict(config(task), revision=row["revision"], brief=brief)
    return result

def instructions(task):
    """Return the complete published task, without the evaluator or its thresholds."""
    check(task in IDS, "Unknown task ID")
    row = read(HERE / "tasks" / task / "instructions.json")
    brief = catalog([task])[task]["brief"]
    check(brief == {name: row[name] for name in brief}, f"{task} instruction mismatch")
    return row


def reset_path(task):
    """Resolve the stage from the matching, locally installed dataset."""
    from ..data import asset_path

    row = catalog([task])[task]
    index = read(asset_path("scenes/en26/index.json"))
    record = index["tasks"][task]
    check(index["build"] == row["build"] and record["revision"] == row["revision"]
          and record["scene"] == row["reset"], f"{task} reset mismatch")
    return asset_path(row["reset"])
