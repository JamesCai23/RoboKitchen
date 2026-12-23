"""Task discovery never imports Kit or opens an asset."""

from importlib import import_module
from pathlib import Path
import json
import yaml

ROOT = Path(__file__).parent


def catalog():
    return {
        p.parent.name: yaml.safe_load(p.read_text())
        for p in sorted(ROOT.glob("*/config.yaml"))
    }


def config(name):
    specs = catalog()
    if name not in specs:
        raise ValueError(f"Unknown task {name!r}")
    return specs[name]


def run(name, app, stage, out, policy=None):
    """Invoke an instruction policy or the task's assisted reference controller."""
    spec = config(name)
    provider = import_module(f"{__name__}.{name}.runtime")
    if policy:
        module, method = policy.split(":")
        fn = getattr(import_module(module), method)

        def controller(obs):
            return fn(spec["instruction"], obs)
    else:
        controller = None
    provider.run(app, stage, out, spec, controller)
    manifest = dict(
        schema_version=1,
        task=name,
        instruction=spec["instruction"],
        controller=policy or "assisted_reference",
        scene=spec["scene"],
        action=spec["action"],
    )
    (out / "episode.json").write_text(json.dumps(manifest, indent=2) + "\n")


def identify(folder):
    """Support previously archived recordings without guessing from a folder name."""
    header = folder / "episode.json"
    if header.exists():
        data = json.loads(header.read_text())
        name = data["task"]
        spec = config(name)
        if data["schema_version"] != 1 or any(
            data[k] != spec[k] for k in ("scene", "instruction", "action")
        ):
            raise ValueError("Episode and task configuration disagree")
        return name
    if (folder / "summary.json").is_file():
        if (folder / "pieces.csv").exists():
            return "skillet_mix"
        if (folder / "clock.csv").exists() and (
            folder / "zucchini-cold-knife.npz"
        ).exists():
            return "fracture"
    raise ValueError(f"No completed task or legacy recording in {folder}")


def evaluate(folder):
    """Re-evaluate from observations. Never trust a prior success flag."""
    name = identify(folder)
    if name == "fracture":
        raise ValueError(
            "Material controls have no robot instruction. Use video for this directory."
        )
    spec = config(name)
    evaluator = import_module(f"{__name__}.{name}.evaluator").Evaluator(spec)
    report = dict(task=name, **evaluator.evaluate(folder))
    (folder / "evaluation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report
