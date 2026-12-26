import json
import shutil

import pytest

from robokitchen import data
from robokitchen.english.cook import assets
from robokitchen.english.cook._bindings import MODELS


def test_identical_geometry_keeps_separate_entry_points(tmp_path):
    from pxr import Usd

    root = data.root() / "assets"
    shared = {}
    for key in MODELS:
        meta = json.loads((root / key / "metadata.json").read_bytes())
        if "geometry_asset" in meta:
            shared[key] = meta["geometry_asset"]
    assert len(shared) == 15
    assert not set(shared) & set(shared.values())
    assets.configure()
    try:
        for key, source in shared.items():
            path, info = assets.model(key)
            original, old = assets.model(source)
            assert info["geometry_sha256"] == old["sha256"]
            assert info["asset_id"] == key
            entry = Usd.Stage.Open(path)
            full = Usd.Stage.Open(original)
            assert entry.GetDefaultPrim() and not entry.GetCompositionErrors()
            assert entry.Flatten(False).ExportToString() == full.Flatten(False).ExportToString()
        for name in (key, source):
            shutil.copytree(root / name, tmp_path / "assets" / name)
        assets.configure(tmp_path)
        (tmp_path / "assets" / source / "model.usdc").write_bytes(b"changed geometry")
        with pytest.raises(ValueError, match="shared geometry"):
            assets.model(key)
    finally:
        assets.configure()
