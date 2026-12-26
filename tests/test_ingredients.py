import numpy as np
import pytest
import yaml

from robokitchen import tasks
from robokitchen.evaluation.ingredients import cooklab, traces
from robokitchen.evaluation.ingredients.__main__ import build, references, save


def test_reference_coverage(tmp_path):
    d = build()
    assert set(d["tasks"]) == set(tasks.catalog())
    assert d["tasks"]["01/03"]["video"]["source"] == "pi_cut"
    assert set(d["summary"]["references"]) == {"segment", "candidate"}
    assert d["summary"]["attempts"] == 0
    save(d, tmp_path / "test")
    with pytest.raises(FileExistsError):
        save(d, tmp_path / "test")


def test_bad_reference_window_or_id(tmp_path):
    p = tmp_path / "registry.yaml"
    item = {"tasks": ["01/01"], "source": "x", "gap": "No drain test", "window": [1, 1]}
    r = {"sources": {"x": {"file": "clip.mp4", "title": "Tap"}}, "links": [item]}
    for mode in ("window", "duplicate", "missing"):
        if mode == "duplicate":
            item["window"] = [0, 1]
            item["tasks"].append("01/01")
        if mode == "missing":
            item["tasks"] = ["01/02"]
        p.write_text(yaml.safe_dump(r))
        with pytest.raises(ValueError):
            references(["01/01"], p)


def test_sensor_guards(tmp_path):
    with pytest.raises(ValueError):
        cooklab.inspect(tmp_path, "test")
    x = cooklab.interpolate([(1, 11), (3, 13), (7, 17)], np.arange(9))
    np.testing.assert_allclose(
        x, [np.nan, 11, 12, 13, np.nan, np.nan, np.nan, 17, np.nan]
    )
    assert (
        cooklab.masked_temperature(np.array([[15, 18, 200]]), np.array([[1, 1, 0]]))
        == 16.5
    )
    with pytest.raises(ValueError):
        cooklab.masked_temperature(np.zeros((1, 1)), np.zeros((1, 1)))
    assert cooklab.audio_features(np.zeros((100, 2)), 10)["rms"] == 0
    with pytest.raises(ValueError):
        cooklab.audio_features(np.array([1.0, np.inf]), 10)
    with pytest.raises(ValueError):
        traces.inside(tmp_path, "../bad")


def test_20s_window_excludes_gaps():
    t = np.arange(22, dtype=float)
    assert cooklab.max_rise(t, t * 2) == 40.0
    assert cooklab.max_rise(t[:18], t[:18]) is None
    assert cooklab.max_rise(t / 2, t, 2) is None
    assert cooklab.max_rise(np.delete(t, 8), np.delete(t, 8)) is None
    a = t.copy()
    a[10] = np.nan
    assert cooklab.max_rise(t, a) is None


def test_energy_and_kinetics():
    profile = {
        "grams": 10,
        "cp_J_gK": 4,
        "water": 0.75,
        "internal_W_K": 0.08,
        "contact_W_K": 0.4,
        "soft_Ks": 200,
        "brown_Ks": 500,
        "char_Ks": 700,
    }
    first = {
        "on": True,
        "pan_C": 122.0,
        "core_C": 22.0,
        "surface_C": 22.0,
        "water_g": 0.0,
        "moisture_g": 7.5,
        "dwell_s": 0.0,
        "brown": 0.0,
        "char": 0.0,
        "soft": 0.0,
    }
    second = dict(first, dwell_s=0.05, surface_C=22 + 2 / (0.38 * 40))
    assert traces.replay(profile, [first, second], 20)["consistent"]
    assert not traces.replay(profile, [first, dict(second, core_C=25)], 20)[
        "consistent"
    ]
    with pytest.raises(ValueError):
        traces.check_series([dict(first, brown=0.3), second])
