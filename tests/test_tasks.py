"""Task discovery, trace integrity, negative controls and video dispatch, without Kit."""

import json
from importlib import import_module
import pytest

from robokitchen import tasks, video


def header(out, name):
    spec = tasks.config(name)
    (out / "episode.json").write_text(
        json.dumps(
            dict(
                task=name,
                controller="test",
                **{
                    k: spec[k]
                    for k in ("schema_version", "instruction", "scene", "action")
                },
            )
        )
    )
    return spec


def test_catalog():
    entries = tasks.catalog()
    assert {"preparation", "cooking", "cleanup"} <= {
        e["category"] for e in entries.values()
    }
    for name, spec in entries.items():
        assert spec["instruction"] and spec["initial_state"] and spec["evaluation"]
        assert spec["robot_api_call_limit"] > 0 and spec["control_hz"] > 0
        assert (tasks.ROOT / name / "runtime.py").is_file()
        cls = import_module(f"robokitchen.tasks.{name}.evaluator").Evaluator
        assert callable(cls(spec).evaluate)


def test_policy_contract(tmp_path, monkeypatch):
    from robokitchen.tasks.clean_kitchen import runtime

    def runner(app, stage, folder, spec, controller):
        assert controller(dict(step=3)) == spec["instruction"] + "3"

    monkeypatch.setattr(runtime, "run", runner)
    monkeypatch.setattr(
        runtime, "act", lambda text, obs: text + str(obs["step"]), raising=False
    )
    tasks.run("clean_kitchen", None, None, tmp_path, runtime.__name__ + ":act")
    assert tasks.identify(tmp_path) == "clean_kitchen"
    f = tmp_path / "episode.json"
    f.write_text(json.dumps(dict(json.loads(f.read_text()), task="slice_zucchini")))
    with pytest.raises(ValueError, match="disagree"):
        tasks.identify(tmp_path)


def cleanup(out):
    spec = header(out, "clean_kitchen")
    first = dict(
        step=0,
        burners_W=[800, 0, 600, 0],
        degrees=dict(fridge=91, freezer=91),
        drain=0,
        flow_ml_s=70,
        supplied_ml=300,
        drained_ml=0,
        volume_ml=300,
        overflow_ml=0,
        missed_ml=0,
        airborne_ml=0,
    )
    last = dict(
        first,
        burners_W=[0] * 4,
        degrees=dict(fridge=1, freezer=1),
        drain=1,
        flow_ml_s=0,
        drained_ml=293,
        volume_ml=7,
    )
    return [first] + [
        dict(last, step=i + 1) for i in range(spec["robot_api_call_limit"])
    ]


def test_cleanup_checks_hold_and_start(tmp_path):
    rows = cleanup(tmp_path)
    f = tmp_path / "states.json"
    f.write_text(json.dumps(rows))
    assert tasks.evaluate(tmp_path)["success"]
    rows[-4]["flow_ml_s"] = 12
    rows[-3]["degrees"] = dict(fridge=0, freezer=12)
    rows[-2]["burners_W"] = [0, 0, 0, 33]
    rows[-2]["drain"] = 0
    f.write_text(json.dumps(rows))
    result = tasks.evaluate(tmp_path)
    assert not result["success"] and sum(result["checks"].values()) == 1
    rows[0]["burners_W"] = [0] * 4
    f.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="initialized"):
        tasks.evaluate(tmp_path)


def test_cleanup_rejects_missing_water_and_ticks(tmp_path):
    rows = cleanup(tmp_path)
    f = tmp_path / "states.json"
    rows[-1]["volume_ml"] = 0
    f.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="Unbalanced"):
        tasks.evaluate(tmp_path)
    rows.pop(1)
    f.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="Missing"):
        tasks.evaluate(tmp_path)


def test_cut_requires_supported_split_and_release(tmp_path):
    spec = header(tmp_path, "slice_zucchini")
    rows = [
        dict(
            t=i / spec["control_hz"],
            bodies=1 if i < 20 else 2,
            applied_N=6 if i == 18 else 0,
            limit_N=9 if i == 18 else 0,
            support_N=3,
            water_residual_kg=0,
            energy_residual_J=0,
        )
        for i in range(1, 1 + spec["robot_api_call_limit"])
    ]
    result = dict(
        entities=2,
        bonds_removed=7,
        split=dict(tick=20, area_mm2=10, inventory_jump=0, volume_error_m3=0),
    )

    def evaluate():
        (tmp_path / "summary.json").write_text(
            json.dumps(dict(result=result, samples=rows))
        )
        return tasks.evaluate(tmp_path)

    assert evaluate()["success"]
    rows[-1]["limit_N"] = 4
    assert not evaluate()["checks"]["released"]
    rows[-1]["limit_N"] = 0
    rows[17]["support_N"] = 0
    assert not evaluate()["checks"]["supported_contact"]
    result["split"] = None
    assert not evaluate()["checks"]["single_split"]


def test_video_routes_legacy_and_pi1(tmp_path, monkeypatch):
    from robokitchen.backends.isaacsim import launch

    calls = []
    monkeypatch.setattr(
        launch, "launch", lambda job, path, **opts: calls.append((job, path, opts))
    )
    (tmp_path / "summary.json").touch()
    (tmp_path / "pieces.csv").touch()
    assert video.publish(tmp_path, preview=True) == tmp_path / "draft"
    video.publish("pi1", out=tmp_path, preview=True)
    assert calls == [
        ("skillet", tmp_path, dict(preview=True)),
        ("pi1", tmp_path, dict(frames=[0, 539, 1078])),
    ]
    with pytest.raises(ValueError, match="1078"):
        video.publish("pi1", frames=[1079], out=tmp_path)
    with pytest.raises(ValueError, match="pi1"):
        video.publish(tmp_path, frames=[0])


def test_material_controls_are_not_tasks(tmp_path):
    for f in ("clock.csv", "summary.json", "zucchini-cold-knife.npz"):
        (tmp_path / f).touch()
    assert tasks.identify(tmp_path) == "fracture"
    with pytest.raises(ValueError, match="Material controls"):
        tasks.evaluate(tmp_path)
