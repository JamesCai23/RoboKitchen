"""English task identities, public instructions and private evidence contracts."""
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import math
import re

import yaml

ROOT = Path(__file__).parent
SLOTS = ("C1", "C2", "C3", "C4", "C5", "P", "M", "E")
INDEX = {f"{room:02}{slot}": f"{room:02}/{number:02}"
         for room in range(1, 11) for number, slot in enumerate(SLOTS, 16)}
ALIASES = {number: key for key, number in INDEX.items()}


def keys():
    """Stable order. Each kitchen has five recipes and three operations."""
    return tuple(INDEX)


def key_for(value):
    if not isinstance(value, str):
        raise ValueError("Expected an English task ID")
    key = ALIASES.get(value, value)
    if key not in INDEX:
        raise ValueError(f"Unknown English task {value!r}")
    return key


def identifier(value):
    """01–10 and 11–15 remain reserved for earlier definitions."""
    return INDEX[key_for(value)]


@lru_cache(maxsize=80)
def _read(key):
    path = ROOT / "tasks" / INDEX[key] / "robot.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data["id"] != key or data["scene"] != f"scenes/kitchen_{key[:2]}/scene.usda":
        raise ValueError(f"Inconsistent identity at {path}")
    return data


def specification(value):
    """Internal reset, controls and evidence contract. Never used as a model prompt."""
    return deepcopy(_read(key_for(value)))


def get(value):
    """Reference registry row. Paths are logical private media identifiers."""
    spec = specification(value)
    key = spec["id"]
    row = {k: spec[k] for k in ("id", "category", "title", "instruction")}
    row["kitchen"] = key[:2]
    if spec["category"] == "cooking":
        row.update(recipe=f"recipes/{key}.json", video=f"videos/{key}.mp4")
    else:
        row.update({k: spec[k] for k in ("initial", "procedure", "equipment")})
    return row


def instruction(value, recipe=False):
    """Only public text may cross the model boundary."""
    spec = specification(value)
    result = {f: spec[f] for f in ("title", "instruction")}
    if recipe:
        result["procedure"] = spec["procedure"]
        if "ingredients" in spec:
            result["ingredients"] = [{k: row[k] for k in ("kind", "quantity", "unit")}
                                     for row in spec["ingredients"]]
    return result


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(payload=None):
    """Validate task identity, criteria and optionally the complete candidate dataset."""
    from .recipe_policy.review import _rules
    from .operation_policy.contracts import validate_catalog

    expected = {ROOT / "tasks" / code / "robot.yaml" for code in INDEX.values()}
    actual = set((ROOT / "tasks").rglob("robot.yaml"))
    if actual != expected or len(INDEX) != 80 or len(ALIASES) != 80:
        raise ValueError("Unexpected or missing task package")
    rules = _rules()
    mismatches = validate_catalog(get)
    if mismatches:
        raise ValueError(f"Operation orders diverge from the catalog: {mismatches}")
    assets = set()
    urls = set()
    videos = set()
    names = set()
    controls = 0
    for key in keys():
        s = specification(key)
        if s["name"] in names or not re.fullmatch("[a-z][a-z0-9_]*", s["name"]):
            raise ValueError(f"Invalid or repeated name in {key}")
        names.add(s["name"])
        if not (ROOT / "tasks" / INDEX[key] / "evaluator.py").is_file():
            raise ValueError(f"Missing evaluator in {key}")
        if not s["instruction"] or not s["procedure"] or not s["goal"]["type"]:
            raise ValueError(f"Missing task text or objective in {key}")
        if s["control_hz"] != 20 or len(s["parking_m"]) != 3 or any(
            not math.isfinite(x) for x in [*s["parking_m"], s["heading_rad"]]
        ):
            raise ValueError(f"Invalid reset in {key}")
        if s["max_calls"] < 1 or not (0 < s["hold_ticks"] < s["max_steps"] <= s["timeout_s"] * 20):
            raise ValueError(f"Invalid episode budget in {key}")
        if not s["negative_cases"] or any(not n["action"] or not n["expected"] for n in s["negative_cases"]):
            raise ValueError(f"Missing negative intervention in {key}")
        controls += len(s["negative_cases"])
        assets.update(s["asset_ids"])
        if key in rules:
            r = rules[key]
            if r["title"] != s["title"] or s["ingredients"] != r["lots"]:
                raise ValueError(f"Recipe mismatch in {key}")
            ref = s["reference"]
            if ref["url"] != r["source"]["recipe_url"] or not re.fullmatch("[0-9a-f]{64}",ref["video_sha256"]):
                raise ValueError(f"Video or source mismatch in {key}")
            urls.add(ref["url"])
            videos.add(ref["video_sha256"])
        elif s["category"] != "kitchen_operation":
            raise ValueError(f"Unregistered cooking task {key}")
    if (len(urls), len(videos), len(rules), controls) != (50, 50, 50, 81):
        raise ValueError("English edition cardinality changed")
    binding = json.loads((ROOT / "bindings.json").read_text())
    assets.update(binding["room"].values())
    out = {"tasks": len(INDEX), "cooking": len(rules), "operations": len(INDEX)-len(rules),
           "negative_cases": controls, "distinct_references": len(videos),
           "referenced_assets": len(assets), "verified_files": None}
    if payload is not None:
        root = Path(payload).resolve(strict=True)
        manifest = root / "manifest.json"
        sha = _digest(manifest)
        if sha != binding["manifest_sha256"]:
            raise ValueError("The payload does not match this edition")
        records = json.loads(manifest.read_bytes())["files"]
        required = {f"assets/{identity}/{suffix}" for identity in assets
                    for suffix in ("metadata.json", "model.usdc")}
        required.update(_read(k)["scene"] for k in keys())
        if missing := required - records.keys():
            raise ValueError(f"Absent models or rooms: {sorted(missing)}")
        for rel, expected_file in records.items():
            path = root / rel
            if (not path.resolve().is_relative_to(root) or not path.is_file()
                    or path.stat().st_size != expected_file["bytes"] or _digest(path) != expected_file["sha256"]):
                raise ValueError(f"Bad payload file: {rel}")
        out.update(verified_files=len(records), manifest_sha256=sha)
    return out
