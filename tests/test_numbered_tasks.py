"""Keep numbered identities stable across the CLI, physical probes and the judge."""

import argparse
import json
import runpy
import sys
from pathlib import Path

import pytest

from robokitchen import cli, tasks
from robokitchen.harness import cli as agent
from robokitchen.harness.suite import check, digest


def test_numbered_catalog():
    specs = tasks.catalog()
    old = tasks.named_catalog()
    assert len(specs) == len(old) == 50
    assert check(specs)["definitions"] == {
        tasks.identifier(key): digest(spec) for key, spec in old.items()
    }
    for key, s in specs.items():
        ss, tt = key.split("/")
        name = tasks.task_name(key)
        assert key == tasks.identifier(name)
        assert s == old[name]
        assert s["scene"] == f"scenes/kitchen_{ss}/scene.usda"
        assert (
            s["category"]
            == (["pick_place"] + ["prep"] * 3 + ["cook"] * 4 + ["cleanup"] * 2)[
                int(tt) - 1
            ]
        )
        assert tasks.load_evaluator(key) is tasks.load_evaluator(name)
        assert (
            Path(tasks.load_evaluator(key).__file__)
            == tasks.ROOT / key / "evaluator.py"
        )
    specs["01/01"]["food"].clear()
    assert tasks.catalog()["01/01"]["food"]


@pytest.mark.parametrize(
    "value",
    [
        "1/01",
        "00/09",
        "01/1",
        "01/11",
        "01/../09",
        "../tasks/01/01",
        "skillet_mix",
        "01/09/evaluator",
    ],
)
def test_no_path_guessing(value):
    with pytest.raises(ValueError):
        tasks.load_evaluator(value)


def test_parse_without_launch(capsys, monkeypatch):
    parser = argparse.ArgumentParser()
    agent.add(parser.add_subparsers())
    for name in ("close_fridge", "01/09"):
        args = parser.parse_args(
            [
                "agent",
                name,
                "--backend",
                "script",
                "--runner-python",
                "python",
                "--out",
                "out",
            ]
        )
        assert args.robot_task == "close_fridge"
        monkeypatch.setattr(sys, "argv", ["robokitchen", "tasks", name])
        cli.main()
        assert json.loads(capsys.readouterr().out) == tasks.catalog()["01/09"]
    monkeypatch.setattr(
        sys, "argv", ["robokitchen", "tasks", "--scene", "02", "--category", "cook"]
    )
    cli.main()
    lines = capsys.readouterr().out.splitlines()
    assert [x.split()[1] for x in lines] == ["02/05", "02/06", "02/07", "02/08"]


def test_create_and_reject_collisions(tmp_path):
    create = runpy.run_path(str(Path(__file__).parents[1] / "tools/new_task.py"))[
        "create"
    ]
    s = tasks.catalog()["01/01"]
    s["instruction"] = "Move the green slice, leaving the mushroom still."
    s["goal"]["targets_m"]["green"] = [0.103, -0.07]
    create("transfer", s, tmp_path, scene="01", task_id="14")
    assert tasks.discover(tmp_path) == ({"01/14": s}, {"transfer": "01/14"})
    with pytest.raises(FileExistsError):
        create("transfer_two", s, tmp_path, task_id="14")
    with pytest.raises(ValueError):
        create("transfer_two", s, tmp_path, task_id="../")
    f = tmp_path / "01/14/robot.yaml"
    f.write_text(f.read_text().replace("kitchen_01", "kitchen_03"))
    with pytest.raises(ValueError, match="disagree"):
        tasks.discover(tmp_path)
