"""Read-only EN26 bindings. The CLI writes only to stdout."""
import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("ROBOKITCHEN_EN26_ROOT", HERE.parents[2])).expanduser().resolve()
FINAL = Path("authority/final")
IDS = tuple(f"{i:02d}{suffix}" for i in range(1, 11)
            for suffix in ("C1", "C2", "C3", "C4", "C5", "E", "M", "P"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


PROTOCOL = read(HERE / "protocol.json")
# A source checkout and a wheel use the same files, with no second catalog.
_source = HERE.parents[2] / "tasks"
TASKS = (_source if HERE.parent.parent.name == "src" and
         (HERE.parents[2] / "pyproject.toml").is_file() else HERE.parent / "tasks")
BUDGET = {key: PROTOCOL[key] for key in ("review_s", "simulation_budget_s", "wall_budget_s")}
check(BUDGET == dict(review_s=600, simulation_budget_s=10800, wall_budget_s=14400)
      and PROTOCOL["budget_rule"] == "first_of_simulation_or_wall_including_release",
      "invalid EN26 trial limits")


def config(task):
    check(task in IDS, f"Unknown EN26 ID {task}")
    cfg = read(TASKS / task / "config.json")
    check(cfg["task_id"] == task and cfg["kitchen"] == task[:2], f"{task} config ID")
    check(cfg["protocol"] == PROTOCOL["version"] and cfg["budget"] == BUDGET,
          f"{task} timing differs from the active protocol")
    return cfg


def link(root, cfg, selected, aligned, scene):
    """Join by identity and actual file content, never by similarly named old tasks."""
    key, kitchen = cfg["task_id"], cfg["kitchen"]
    revision = selected["revision"]
    refs = Path("workspaces") / key / "references"
    folder = FINAL / "scenes" / key
    override = FINAL / "tasks" / key / "override"
    active = override if (root / override / "contract.json").is_file() else refs.parent
    cooking = "C" in key
    source = active / "references" / ("recipe.json" if cooking else "operation.json")
    contract = active / "contract.json"
    initial = read(root / folder / "initial.json")
    check(aligned["id"] == key and aligned["kitchen"] == selected["kitchen"] == kitchen,
          f"{key} kitchen/identity drift")
    check(revision == aligned["revision"] == scene["revision"] == initial["revision"],
          f"{key} mixed alignment, scene or initial revision")
    check(selected["payload"] == aligned["payload"] == scene["source"],
          f"{key} different runtime and reset sources")
    check(Path(aligned["source"]) == source and Path(aligned["contract"]) == contract,
          f"{key} stale recipe or contract override")
    check(Path(selected["scene"]) == Path("scenes") / key / "scene.usda" and
          Path(scene["scene"]) == Path(key) / "scene.usda" and
          scene["base"] == f"base/kitchen_{kitchen}/scene.usda" and
          selected["entry"] == f"tasks/{key}/run.sh" and
          aligned["entry"] == str(FINAL / selected["entry"]) and
          selected["scene_runtime"] == f"scenes/{key}/run.sh", f"{key} cross-task path")
    lane = root / FINAL / "tasks" / key
    payload = Path(selected["payload"])
    for name, field in (("source", "payload"), ("short-source", "short_payload")):
        file = lane / name
        value = file.read_text().strip() if file.is_file() else ""
        check(value == (selected.get(field) or ""), f"{key} stale launcher {name}")
        if value:
            path = Path(value)
            check(any(path.is_relative_to(base) for base in
                      (refs.parent / "work", Path("authority/candidates") / key, FINAL / key))
                  and ".." not in path.parts and (root / path / "task").is_dir(),
                  f"{key} unexpected payload {path}")
    links = {
        "scene": folder / "scene.usda", "initial": folder / "initial.usdc",
        "base": FINAL / "scenes" / scene["base"], "entry": FINAL / selected["entry"],
        "scene_entry": FINAL / selected["scene_runtime"], "payload_entry": payload / "run.sh",
        "execute": FINAL / "tasks" / key / "execute.sh",
        "contract": contract, "source": source, "inventory": refs / "inventory.json",
        "parts": refs / "parts.json", "state_targets": refs / "states.json",
        "visual_targets": refs / "looks.json", "assets": refs / "targets.json",
        "instructions": FINAL / "alignment" / (key + ".md")
    }
    if selected.get("short_payload"):
        links["window_payload_entry"] = Path(selected["short_payload"]) / "run.sh"
    if cooking:
        links["film"] = refs / "refvideo" / (key + ".mp4")
        links["quantities"] = source.with_name("quantities.json")
        check(aligned["film"] == str(links["film"]), f"{key} reference swap")
    for path in links.values():
        check((root / path).is_file() and (root / path).stat().st_size, f"{key} missing {path}")
    for name in ("entry", "scene_entry"):
        check(re.search(r'/run\.sh"\s+' + key + r'\s+"\$@"', (root / links[name]).read_text()),
              f"{key} launcher targets different task")
    usd = (root / links["scene"]).read_text()
    for tag, value in (("revision", revision), ("task", key), ("kitchen", "kitchen_" + kitchen)):
        check(f'robokitchen:{tag} = "{value}"' in usd, f"{key} USD {tag} drift")
    check("@./initial.usdc@" in usd, f"{key} missing initial layer")
    if not scene["kitchen_reference"]:
        check(f"@../{scene['base']}@" in usd, f"{key} wrong kitchen sublayer")
    for asset in re.findall(r"@([^@]+)@", usd):
        check((root / folder / asset).is_file(), f"{key} missing USD layer {asset}")

    spec, recipe = read(root / contract), read(root / source)
    check(spec["id"] == key and spec["title"] == cfg["title"], f"{key} wrong task version")
    check(spec["timing"]["control_hz"] == 20, f"{key} control rate")
    stages = [stage["id"] for stage in spec["checkpoints"]]
    check(stages[0] == "reset" and stages[-1] == ("served" if cooking else "released")
          and stages[1:] == cfg["progress_milestones"] and len(set(stages)) == len(stages),
          f"{key} changed progress milestones")
    if cooking:
        check(all(recipe[k] == spec[k] for k in
                  ("id", "title", "batch", "initial", "ingredients", "seasonings"))
              and recipe["steps"] == spec["recipe_steps"], f"{key} recipe/contract mismatch")
        doses = {**recipe["ingredients"], **recipe["seasonings"]}
        quantities = read(root / links["quantities"])["lots"]
        check(doses.keys() == quantities.keys() and
              all((v["quantity"], v["unit"]) == (quantities[k]["quantity"], quantities[k]["unit"])
                  for k, v in doses.items()), f"{key} amount drift")
    else:
        check(all(recipe[k] == spec[s] for k, s in
                  (("start", "initial"), ("procedure", "operations"), ("measurements", "measurements")))
              and spec["finish"].startswith(recipe["goal"]), f"{key} operation/contract mismatch")
    return dict(cfg, revision=revision, title_zh=aligned["title"],
                timing_scope=cfg["timing_scope"], export_mode=scene["export_mode"],
                release_s=spec["timing"]["release_s"], lots=len(doses) if cooking else 0,
                paths={k: str(v) for k, v in links.items()})


def resolve(root=ROOT, tasks=IDS):
    root = Path(root)
    final = root / FINAL
    check((final / "selected.json").is_file(), "Set ROBOKITCHEN_EN26_ROOT to the EN26 task workspace")
    selected = read(final / "selected.json")
    aligned = read(final / "alignment/index.json")["tasks"]
    scenes = read(final / "scenes/index.json")
    check(set(IDS) == set(selected) == set(aligned) == set(scenes), "EN26 ID drift")
    result = {k: link(root, config(k), selected[k], aligned[k], scenes[k]) for k in tasks}
    check(selected == read(final / "selected.json") and
          aligned == read(final / "alignment/index.json")["tasks"] and
          scenes == read(final / "scenes/index.json"), "Selection changed during read. Retry.")
    return result


def public_text(record, root=ROOT):
    """Only natural language and recipe amounts. No private paths, scores or telemetry."""
    recipe = read(Path(root) / record["paths"]["source"])
    if "C" not in record["task_id"]:
        return dict(goal=recipe["goal"], start=recipe["start"],
                    procedure=record.get("public_procedure", recipe["procedure"]))
    def dose(name, obj):
        item = dict(name=name.replace("_", " "), quantity=obj["quantity"], unit=obj["unit"])
        if obj.get("estimated"):
            item["estimated"] = True
        if obj["status"] != "required":
            item["preparation"] = obj["status"]
        return item
    replacements = {
        " Flag a firm centre for review.": "", " as filmed": "", "the filmed ": "the ",
        " as in the film": "", " from the movie": "",
        " Account for wash water and discarded matter.": "",
        "Trim crusts and account for them.": "Set the trimmed crusts aside.",
        "Account for remaining filling.": "Keep the remaining filling separate.",
        " Measure uptake, drips and remaining bath separately.": " Let the stack drip and keep the excess bath separate.",
    }
    def clean(step):
        for old, new in replacements.items():
            step = step.replace(old, new)
        return step
    steps = [clean(step) for step in recipe["steps"]]
    for original, revised in record.get("public_edits", {}).items():
        check(sum(step.count(original) for step in steps) == 1,
              f"{record['task_id']} outdated instruction edit")
        steps = [step.replace(original, revised) for step in steps]
    return dict(goal=recipe["title"], batch=recipe["batch"], start=recipe["initial"],
                ingredients=[dose(k, v) for group in ("ingredients", "seasonings")
                             for k, v in recipe[group].items()],
                steps=steps)


def table(registry):
    out = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    out.writerow(("task", "kitchen", "title", "title_zh", "revision", "simulation_budget_s",
                  "wall_budget_s", "milestones", "lots", "timing_scope", "preview",
                  "scene", "entry", "source", "film_candidate", "contract", "payload_entry",
                  "window_payload_entry"))
    for k, row in registry.items():
        out.writerow((k, row["kitchen"], row["title"], row["title_zh"], row["revision"],
                      row["budget"]["simulation_budget_s"], row["budget"]["wall_budget_s"],
                      len(row["progress_milestones"]), row["lots"], row["timing_scope"],
                      row["export_mode"], *(row["paths"].get(n, "") for n in
                      ("scene", "entry", "source", "film", "contract", "payload_entry",
                       "window_payload_entry"))))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--task", choices=IDS)
    cli.add_argument("--text", action="store_true")
    opts = cli.parse_args()
    records = resolve(opts.root, [opts.task] if opts.task else IDS)
    if opts.text and not opts.task:
        cli.error("--text requires --task")
    if opts.task:
        data = records[opts.task]
        print(json.dumps(public_text(data, opts.root) if opts.text else data,
                         ensure_ascii=False, indent=2))
    else:
        table(records)
