"""Versioned local data contract. No network activity on import."""

import hashlib
import json
import os
from pathlib import Path

DATASET = "JamesCai678/RoboKitchen"
REVISION = "dac3205f5779f4bb399a734ca36f7c94a0ac94ec"
MANIFEST = "0642f3ec35796a8cbf3d2a0f997ae77e5a7aaa84a3707adbf8bcb01d4afb4cfd"


def root():
    return (
        Path(os.environ.get("ROBOKITCHEN_ASSETS", f"~/.cache/robokitchen/{REVISION}"))
        .expanduser()
        .resolve()
    )


def asset_path(relative):
    """Resolve dataset paths, including the original flat object library."""
    base = root()
    rel = Path(relative)
    p = base / rel
    # Keep native paths and existing installations usable. The directory
    # index lets clients pass old asset IDs without scanning all models.
    if (
        not p.exists()
        and len(rel.parts) >= 2
        and rel.parts[0] == "assets"
        and ".." not in rel.parts
    ):
        index = base / "assets" / "library" / "index.json"
        if index.is_file():
            directory = json.loads(index.read_bytes())["models"].get(rel.parts[1])
            if directory:
                library = base / "assets" / "library"
                candidate = (base / directory).joinpath(*rel.parts[2:])
                if not candidate.resolve().is_relative_to(library.resolve()):
                    raise ValueError("Invalid library entry")
                p = candidate
    if not p.exists():
        raise FileNotFoundError(
            f"Missing {p}. Run 'robokitchen fetch' or set ROBOKITCHEN_ASSETS before starting."
        )
    return p


def fetch():
    from huggingface_hub import snapshot_download

    snapshot_download(
        DATASET, repo_type="dataset", revision=REVISION, local_dir=root(), max_workers=3
    )
    return verify()


def verify():
    raw = asset_path("manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST:
        raise ValueError(f"Manifest does not match {DATASET}@{REVISION}")
    entries = json.loads(raw)["files"]
    errors = []
    for rel, row in entries.items():
        file = root() / rel
        if not file.is_file() or file.stat().st_size != row["bytes"]:
            errors.append(rel)
            continue
        with file.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != row["sha256"]:
                errors.append(rel)
    if errors:
        raise ValueError("Missing or modified files " + ", ".join(errors))
    return dict(revision=REVISION, root=str(root()), verified=len(entries))


def check_stages():
    from pxr import Usd, UsdUtils

    result = {}
    for f in sorted(root().rglob("*.usd*")):
        if f.suffix not in (".usd", ".usdc", ".usda"):
            continue
        layers, files, missing = UsdUtils.ComputeAllDependencies(str(f))
        if missing:
            raise ValueError((f, missing))
        for path in [layer.realPath for layer in layers] + files:
            if not Path(path).resolve().is_relative_to(root()):
                raise ValueError((f, path))
        stage = Usd.Stage.Open(str(f))
        if not stage:
            raise ValueError(f)
        result[str(f.relative_to(root()))] = sum(1 for _ in stage.Traverse())
    return result
