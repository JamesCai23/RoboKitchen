"""Bind released task code to the corresponding OpenUSD room and model inventory."""
import json
import os
from pathlib import Path
import shutil
import subprocess

from robokitchen.data import asset_path
from .models import place_studies
from robokitchen.en26.registry import PROTOCOL, TASKS, check, config, read


def inspect(task):
    """Resolve one revision before starting Kit. Reject mixed installations."""
    cfg = config(task)
    record = read(asset_path(cfg["station"]))
    index = read(asset_path("scenes/en26/index.json"))
    entry = index["tasks"][task]
    check(index.get("schema") == 3 and index.get("robot_solver") == {
        "position_iterations": 64, "velocity_iterations": 8,
    }, "Robot physics and scene data must match. Run 'robokitchen fetch'.")
    record = dict(record, robot_solver=index["robot_solver"], initial=entry["initial"])
    label = cfg["build"]
    room = f"kitchen_{task[:2]}"
    folder = Path("scenes/en26") / task
    check(PROTOCOL["build"] == label == record["build"] == index["build"]
          and record["task"] == task and record["kitchen"] == entry["kitchen"] == room
          and record["revision"] == entry["revision"] == cfg["revision"]
          and entry["scene"] == cfg["reset"] == str(folder / "scene.usda")
          and entry["station"] == cfg["station"] == str(folder / "station.json"),
          f"Task, scene and runtime are from different releases ({task})")
    base = f"scenes/{room}/scene.usda"
    choices = {"room_with_dynamic_layer": base, "task_with_room": cfg["reset"]}
    check(choices.get(record["composition"]) == record["stage"]
          and record["robot"] == "robots/aloha_tracer2/mobile.usdc", "Unexpected scene path")
    for name in (record["stage"], entry["initial"], base, cfg["reset"], record["robot"]):
        asset_path(name)
    for model in record["model_ids"]:
        check(Path(model).name == model and model not in (".", ".."), "Invalid model name")
        asset_path(f"assets/{model}")
    module = TASKS / task
    for rel in ("behavior.py", "criteria.json", "instructions.json", "physics"):
        if not (module / rel).exists():
            raise FileNotFoundError(module / rel)
    return record, cfg["physics"]


def _link(target, local):
    target = Path(target).resolve(strict=True)
    local.parent.mkdir(parents=True, exist_ok=True)
    local.symlink_to(target, target_is_directory=target.is_dir())


def eigen_include():
    """Find one Eigen installation for all native task modules."""
    setting = os.environ.get("EIGEN3_INCLUDE_DIR")
    roots = [setting] if setting else [
        "/usr/include/eigen3",
        "/usr/local/include/eigen3",
        "/opt/en26/native/include/eigen3",
    ]
    headers = ("Core", "Dense", "Geometry", "src/Core/util/Macros.h")
    for root in roots:
        path = Path(root).expanduser().resolve()
        if all((path / "Eigen" / header).is_file() for header in headers):
            return str(path)
    raise FileNotFoundError("Set EIGEN3_INCLUDE_DIR to the directory containing the Eigen 3.4 headers.")


def compile_model(payload, recipe):
    """Compile the model inside this episode. Compiled binaries are never distributed."""
    output = payload / recipe["output"]
    flags = ["-std=c++17", "-O3", "-fPIC", "-shared", "-ffp-contract=off"]
    if recipe.get("avx2"):
        flags.append("-mavx2")
    if recipe.get("openmp"):
        flags.extend(["-fopenmp", "-fno-math-errno"])
    subprocess.run(["c++", *flags, *recipe["sources"], "-o", str(output)],
                   cwd=payload, check=True)


def place(task, work):
    """Give the solver its own writable files. The installed package and asset tree stay read-only."""
    record, physics = inspect(task)
    module = TASKS / task
    room = asset_path(f"scenes/{record['kitchen']}")
    stage = asset_path(record["stage"])
    refs = work.parent / "references"
    models = refs / "runtime/assets"
    models.mkdir(parents=True)
    # Geometry constructors may resolve references from the payload or the task root.
    _link(refs, work / "references")
    _link(room, refs / "runtime/scenes" / record["kitchen"])
    _link(asset_path("materials"), refs / "runtime/materials")
    _link(asset_path("robots"), refs / "runtime/robots")
    for model in record["model_ids"]:
        _link(asset_path(f"assets/{model}"), models / model)
    place_studies(task, refs, asset_path, _link)
    code = work / "adapter"
    code.mkdir()
    shutil.copyfile(module / "behavior.py", code / "behavior.py")
    if (module / "components").is_dir():
        shutil.copytree(module / "components", code, dirs_exist_ok=True)
    payload = work / "model" / "payload"
    shutil.copytree(module / "physics", payload, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    scene = asset_path(f"scenes/en26/{task}")
    files = scene / "files"
    for src in (files / "payload", scene / "dynamics"):
        if not src.is_dir():
            continue
        for p in src.rglob("*"):
            if not p.is_file():
                continue
            relative = p.relative_to(src)
            if p.suffix.lower() not in {".usda", ".usd", ".usdc", ".jpg", ".png", ".jpeg",
                                        ".mdl", ".exr", ".hdr", ".npz", ".json", ".xml", ".txt"}:
                raise ValueError(f"Unexpected data type {relative}")
            dest = payload / relative
            if not dest.exists():
                _link(p, dest)
    if (module / "parameters.json").exists():
        params = read(module / "parameters.json")
        for name, value in params.items():
            check(name in {"contract", "recipe", "quantities", "operation", "inventory",
                           "targets", "states", "parts", "looks"}, "Unknown solver input")
            target = (refs.parent if name == "contract" else refs) / (name + ".json")
            target.write_text(json.dumps(value, allow_nan=False))
    attachments = scene / "attachments"
    if attachments.is_dir():
        for p in attachments.rglob("*"):
            if p.is_file():
                if p.suffix not in {".usdc", ".usda", ".png"}:
                    raise ValueError("Unsupported scene attachment")
                _link(p, code / p.relative_to(attachments))
    if physics.get("build"):
        compile_model(payload, physics["build"])
    return record, physics, room, stage, payload
