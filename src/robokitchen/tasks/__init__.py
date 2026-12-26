"""Numbered robot tasks. Resolve legacy names only at the registry boundary."""

import os
import re
from copy import deepcopy
from functools import cache
from importlib import import_module
from pathlib import Path

import yaml

ROOT = Path(__file__).parent


def discover(root):
    """Keep identity separate from the scored definition and its historical digest."""
    definitions, names = {}, {}
    for path in sorted(root.rglob("robot.yaml")):
        key = path.parent.relative_to(root).as_posix()
        if not re.fullmatch(r"(?!00)[0-9]{2}/(?!00)[0-9]{2}", key):
            raise ValueError(f"Expected tasks/SS/TT/robot.yaml at {path}")
        spec = yaml.safe_load(path.read_text())
        name = spec.pop("name", None)
        if not isinstance(name, str) or not re.fullmatch("[a-z][a-z0-9_]*", name):
            raise ValueError(f"Invalid task name at {path}")
        if name in names:
            raise ValueError(f"Duplicate task name {name}")
        if spec.get("scene") != f"scenes/kitchen_{key[:2]}/scene.usda":
            raise ValueError(f"Task {key} and scene disagree")
        names[name] = key
        definitions[key] = spec
    return definitions, names


@cache
def _catalog_with_meals(enabled):
    specs, names = discover(ROOT)
    if enabled:
        added, labels = discover(ROOT.parent / "meals")
        if specs.keys() & added.keys() or names.keys() & labels.keys():
            raise ValueError("Conflicting local task identifier or name")
        specs.update(added)
        names.update(labels)
    return specs, names


def _registry():
    return _catalog_with_meals(os.getenv("ROBOKITCHEN_MEALS") == "1")


def catalog():
    """Public mapping from SS/TT to independent copies of robot definitions."""
    return deepcopy(_registry()[0])


def named_catalog():
    """Slug-keyed view for the existing controller and old recording formats."""
    specs, names = _registry()
    return {name: deepcopy(specs[key]) for name, key in names.items()}


def identifier(value):
    specs, names = _registry()
    key = names.get(value, value)
    if key not in specs:
        raise ValueError(f"Unknown robot task {value!r}")
    return key


def task_name(value):
    key = identifier(value)
    return next(name for name, path in _registry()[1].items() if path == key)


def load_evaluator(value):
    path = identifier(value).replace("/", ".")
    if not (ROOT / identifier(value) / "robot.yaml").is_file():
        return import_module(f"robokitchen.meals.{path}.evaluator")
    return import_module(f"{__name__}.{path}.evaluator")
