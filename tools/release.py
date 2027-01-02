"""Local repository and dataset checks. Never uploads or changes a release pin."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOTS = {"assets", "materials", "robots", "scenes"}
FORMATS = {
    ".usd",
    ".usda",
    ".usdc",
    ".png",
    ".jpg",
    ".jpeg",
    ".npz",
    ".xml",
    ".yaml",
    ".json",
    ".mdl",
    ".urdf",
    ".md",
    ".txt",
    ".obj",
    ".stl",
    ".glb",
    ".mtl",
    ".exr",
    ".hdr",
    ".webp",
}
ARCHIVE = "scenes/kitchen_01/pi1/simulation.mp4"


def code_files(files):
    blocked = (FORMATS - {".yaml", ".json", ".md", ".txt"}) | {
        ".mp4",
        ".wav",
        ".npy",
        ".usdz",
        ".pt",
        ".pth",
        ".bin",
        ".zip",
        ".pyc",
        ".so",
    }
    bad = [
        p
        for p in files
        if Path(p).suffix.lower() in blocked
        or Path(p).parts[0] in DATA_ROOTS | {"runs", "output", "authoring", ".env"}
    ]
    if bad:
        raise ValueError(
            f"Keep payloads, credentials and artifacts outside GitHub: {bad}"
        )


def code():
    names = (
        subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=ROOT,
        )
        .decode()
        .split("\0")
    )
    code_files(filter(None, names))
    print("GitHub file boundary OK")


def inventory(root):
    entries = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if rel.parts[0] in {".git", ".cache"}:
            continue
        if p.is_symlink():
            raise ValueError(f"Symlink in dataset: {rel}")
        if p.is_dir() or rel.as_posix() == "manifest.json":
            continue
        name = rel.as_posix()
        if name not in {
            "README.md",
            "AGENTS.md",
            ".gitattributes",
            "assets/Fruits360-LICENSE",
            ARCHIVE,
        } and (
            rel.parts[0] not in DATA_ROOTS
            or len(rel.parts) < 3
            or p.suffix.lower() not in FORMATS
        ):
            raise ValueError(f"Unexpected payload: {name}")
        with p.open("rb") as stream:
            if stream.read(44).startswith(
                b"version https://git-lfs.github.com/spec/v1"
            ):
                raise ValueError(f"Unresolved LFS object: {name}")
            stream.seek(0)
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        entries[name] = {"bytes": p.stat().st_size, "sha256": digest}
    return entries


def check(root, write=False, usd=False):
    root = root.resolve(strict=True)
    target = root / "manifest.json"
    if target.is_symlink():
        raise ValueError("Manifest cannot be a symlink")
    spec = json.loads(target.read_bytes())
    if spec.get("version") != 1:
        raise ValueError("Unsupported dataset contract")
    entries = inventory(root)
    if spec.get("scene") not in entries or not spec["scene"].startswith("scenes/"):
        raise ValueError("Missing scene entry point")
    for name, old in spec["files"].items():
        if name.startswith("scenes/kitchen_01/pi1/") and entries.get(name) != old:
            raise ValueError("Archived replay changed")
    if write:
        from robokitchen import data

        if root == data.root():
            raise ValueError("Use a separate candidate directory")
        spec["files"] = entries
        tmp = target.with_suffix(".tmp")
        with tmp.open("x") as out:
            json.dump(spec, out, indent=2)
            out.write("\n")
        tmp.replace(target)
    if entries != spec["files"]:
        mismatch = [
            k
            for k in entries.keys() | spec["files"].keys()
            if entries.get(k) != spec["files"].get(k)
        ]
        raise ValueError(f"Manifest mismatch: {sorted(mismatch)}")
    if usd:
        from robokitchen import data

        os.environ["ROBOKITCHEN_ASSETS"] = str(root)
        print(f"Resolved {len(data.check_stages())} USD stages")
    print(
        len(entries),
        "files. Manifest SHA-256",
        hashlib.sha256(target.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("code")
    for name in ("check", "manifest"):
        cmd = sub.add_parser(name)
        cmd.add_argument("root", type=Path)
        cmd.add_argument("--usd", action="store_true")
    args = parser.parse_args()
    if args.command == "code":
        code()
    else:
        check(args.root, args.command == "manifest", args.usd)
