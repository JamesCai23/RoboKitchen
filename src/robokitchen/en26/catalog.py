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
