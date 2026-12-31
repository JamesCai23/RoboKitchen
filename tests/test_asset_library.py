"""Check the grouped dataset and pre-grouping paths without changing the release."""

import json

import pytest

from robokitchen import data


def test_flat_and_grouped_models(tmp_path, monkeypatch):
    monkeypatch.setenv("ROBOKITCHEN_ASSETS", str(tmp_path))
    index = tmp_path / "assets/library/index.json"
    where = "assets/library/operations/06M/en_06m_rust80"
    asset = tmp_path / where / "model.usdc"
    asset.parent.mkdir(parents=True)
    asset.write_bytes(b"example")
    old = "assets/en_06m_rust80"
    index.write_text(json.dumps({"models": {"en_06m_rust80": where}}))
    assert data.asset_path(old) == asset.parent
    assert data.asset_path(old + "/model.usdc") == asset
    assert data.asset_path(where + "/model.usdc") == asset
    with pytest.raises(FileNotFoundError):
        data.asset_path(old + "/absent.usdc")
    with pytest.raises(FileNotFoundError):
        data.asset_path("assets/missing-asset")
    (tmp_path / old).mkdir()
    assert data.asset_path(old) == tmp_path / old
    index.unlink()
    assert data.asset_path(old) == tmp_path / old


def test_bad_asset_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("ROBOKITCHEN_ASSETS", str(tmp_path))
    index = tmp_path / "assets/library/index.json"
    index.parent.mkdir(parents=True)
    index.write_text(json.dumps({"models": {"bad": "assets/library/../other"}}))
    with pytest.raises(ValueError):
        data.asset_path("assets/bad")


@pytest.mark.skipif(not (data.root() / "assets/library/index.json").is_file(), reason="requires downloaded models")
def test_all_grouped_models():
    index = json.loads(data.asset_path("assets/library/index.json").read_bytes())
    assert len(index["models"]) == 699
    assert len(set(index["models"].values())) == 699
    for name, directory in index["models"].items():
        assert data.asset_path(directory).name == name
        for member in ("model.usdc", "metadata.json"):
            assert data.asset_path(f"assets/{name}/{member}") == data.asset_path(
                f"{directory}/{member}"
            )
