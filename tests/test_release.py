import json
import runpy
from pathlib import Path

import pytest

tool = runpy.run_path(str(Path(__file__).parents[1] / "tools/release.py"))


def test_boundary():
    tool["code_files"](["src/robokitchen/harness/runtime.py", "docs/harness.md"])
    for name in (
        "foo.usdc",
        "data/m.urdf",
        "runs/trace.json",
        "assets/a.png",
        "materials/food/config.yaml",
    ):
        with pytest.raises(ValueError):
            tool["code_files"]([name])


def test_candidate(tmp_path, monkeypatch):
    monkeypatch.setenv("ROBOKITCHEN_ASSETS", str(tmp_path / "other"))
    scene = tmp_path / "scenes/test/scene.usda"
    scene.parent.mkdir(parents=True)
    scene.write_text("#usda 1.0")
    meta = tmp_path / "manifest.json"
    meta.write_text(
        json.dumps({"version": 1, "scene": "scenes/test/scene.usda", "files": {}})
    )
    check = tool["check"]
    check(tmp_path, write=True)
    check(tmp_path)
    (tmp_path / "AGENTS.md").write_text("new")
    with pytest.raises(ValueError, match="mismatch"):
        check(tmp_path)
    check(tmp_path, write=True)
    scene.write_text("changed")
    with pytest.raises(ValueError, match="mismatch"):
        check(tmp_path)
    (tmp_path / "bad.py").write_text("pass")
    with pytest.raises(ValueError, match="Unexpected"):
        check(tmp_path, write=True)
    (tmp_path / "bad.py").unlink()
    monkeypatch.setenv("ROBOKITCHEN_ASSETS", str(tmp_path))
    with pytest.raises(ValueError, match="separate"):
        check(tmp_path, write=True)
