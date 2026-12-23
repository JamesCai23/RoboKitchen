import hashlib
import json

import pytest
from robokitchen import data


def test_reject_corruption(tmp_path, monkeypatch):
    monkeypatch.setenv("ROBOKITCHEN_ASSETS", str(tmp_path))
    meta = json.dumps(
        dict(
            files={"test.bin": dict(bytes=3, sha256=hashlib.sha256(b"abc").hexdigest())}
        )
    ).encode()
    monkeypatch.setattr(data, "MANIFEST", hashlib.sha256(meta).hexdigest())
    (tmp_path / "manifest.json").write_bytes(meta)
    sample = tmp_path / "test.bin"
    sample.write_bytes(b"abc")
    assert data.verify()["verified"] == 1
    sample.write_bytes(b"bad")
    with pytest.raises(ValueError, match="test.bin"):
        data.verify()
    (tmp_path / "manifest.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="Manifest"):
        data.verify()


def test_release_layers():
    from robokitchen.renderers.visual.replay import inspect

    files = data.check_stages()
    assert files["scenes/kitchen_01/scene.usda"] > 4000
    assert inspect()["frames"] == 1079
    for name in ("mushroom", "eggplant", "zucchini", "wok", "skillet", "spatula"):
        assert files[f"assets/{name}/model.usdc"] > 0
