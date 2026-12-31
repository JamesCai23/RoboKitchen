"""Public task text derived from the same files used by the evaluator."""
from .catalog import instructions
from .registry import config


def prompt(task, mode=None):
    if mode not in (None, "live", "paused"):
        raise ValueError("Choose live or paused")
    cfg = config(task)
    data = instructions(task)
    budget = cfg["budget"]
    title = cfg["title"]
    lines = [
        f"# {task} · {title}",
        "",
        f"Kitchen {cfg['kitchen']} · " + ("Cooking" if "C" in task else "Kitchen operation"),
        "",
        "## Goal", "", data["goal"], "",
        "## Time limits", "",
        f"Review for up to **{budget['review_s'] // 60} minutes** before control. You can start early.",
        f"At control start you have **{budget['simulation_budget_s'] // 3600} hours of Sim Time** and "
        f"**{budget['wall_budget_s'] // 3600} hours of Wall Time**. The first limit reached ends the task.",
        f"Allow {cfg['release_s']:g} {'second' if cfg['release_s'] == 1 else 'seconds'} "
        "for the final unassisted hold. Wall Time includes reasoning, tools, actions and waits.",
        "",
    ]
    if mode != "paused":
        lines.append("- **Live** advances the simulation during reasoning and tool use.")
    if mode != "live":
        lines.append("- **Paused** freezes the simulation while you reason or use non-motion tools.")
    lines += ["", "Motion, explicit waits and the final hold run at 1×. The kitchen clock shows Sim Time.",
              "", "## Start", "", data["start"], ""]
    if "ingredients" in data:
        lines += ["## Ingredients", "", str(data["batch"]), "",
                  "| Ingredient | Quantity | Preparation |", "| --- | ---: | --- |"]
        for item in data["ingredients"]:
            name = item["name"]
            qty = f"{item['quantity']:g} {item['unit']}"
            if item.get("estimated"):
                qty += " (estimated)"
            lines.append(f"| {name} | {qty} | {item.get('preparation', '')} |")
        lines += [""]
    steps = data["steps"] if "steps" in data else data["procedure"]
    if isinstance(steps, str):
        steps = [steps]
    lines += ["## Procedure", ""]
    lines += [f"{i}. {step}" for i, step in enumerate(steps, 1)]
    return "\n".join(lines) + "\n"
