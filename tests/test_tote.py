"""Offline tests of the tote protocol. No GPU or Kit is needed."""

from dataclasses import asdict
import json
import sys

import numpy as np
import pytest
from PIL import Image
from scipy.spatial.transform import Rotation
from robokitchen import cli, video
from robokitchen.evaluation.tote import (
    AXES,
    CASES,
    GROUPS,
    HZ,
    PARTS,
    classify,
    evaluate,
    inside,
    section,
    sustained,
    validate_load,
)
from robokitchen.scenes.kitchen.tote import topology


def box():
    # Floor, walls and a free rim. A separate triangle represents the handle.
    pts = np.array(
        [
            [x, y, z]
            for z in (0.0, 0.15, 0.32)
            for x, y in ((-0.06, -0.12), (0.06, -0.12), (0.06, 0.12), (-0.06, 0.12))
        ]
    )
    faces = [[0, 1, 2], [0, 2, 3]]
    for base in (0, 4):
        for i in range(4):
            a = base + i
            b = base + (i + 1) % 4
            faces.extend([[a, b, a + 4], [a + 4, b, b + 4]])
    pts = np.vstack([pts, [[0.0, -0.13, 0.34], [0, 0.13, 0.34], [0.01, 0, 0.4]]])
    return pts, np.array([*faces, [12, 13, 14]]), np.array([0] * 12 + [-2, 2, 1])


def test_boundary_and_deformed_container():
    x, f, t = box()
    rim, cap = topology(f, t)
    assert sorted(rim) == [8, 9, 10, 11]
    markers = np.array(
        [[0.0, 0.0, 0.12], [0.12, 0, 0.16], [0.02, 0.02, 0.33], [0, 0.02, -0.01]]
    )

    def check():
        return inside(np.vstack((x, x[rim].mean(0))), cap, markers).tolist()

    assert check() == [True, False, False, False]
    x[:, 2] *= 0.30
    assert not any(check())
    with pytest.raises(ValueError):
        topology(np.vstack((f, f[0])), t)


def test_tip_does_not_imply_collapse():
    x, faces, tags = box()
    rim, _ = topology(faces, tags)
    rot = Rotation.from_euler(
        "x", np.linspace(0, 150, 24)[:, None], degrees=True
    ).as_matrix()
    origin = np.asarray([2, 1, 0.75])
    world = x @ rot.transpose(0, 2, 1) + origin
    local = (world - origin) @ rot
    stats = section(local, rim, [0, 1, 2, 3], [4, 5], [6, 7])
    np.testing.assert_allclose(stats["opening_cm2"], 288.0)
    np.testing.assert_allclose(stats["height_mm"], 320.0)
    ratios = {k.split("_")[0] + "_ratio": v / v[0] for k, v in stats.items()}
    result = classify(
        dict(**ratios, tilt_deg=np.linspace(0, 150, 24), z_m=np.full(24, 0.75))
    )
    assert result == dict(
        collapse=None, local_fold=None, tip=10, off_table=None, squeezed=None
    )
    assert sustained([True] * 7) is None
    assert sustained([True] * 7 + [False] + [True] * 8) == 8


def test_effort_schedule():
    assert len(PARTS) == len(set(PARTS)) == 27
    assert len(GROUPS) == 14
    for name, case in CASES.items():
        assert (
            case.steps % case.stride == 0 and case.start % 2 == case.stride % 2 == 0
        ), name
        load = np.zeros((case.steps, 3))
        if case.duration:
            with pytest.raises(ValueError):
                validate_load(case, load)
            a, b = case.start, case.start + case.duration
            if case.kind in ("squeeze", "press"):
                direction = (
                    AXES[:, 1] if case.kind == "squeeze" else np.array([0, 0, -1])
                )
                load[a : b - 36] = case.newtons * direction
                load[b - 36 : b] = -5 * direction
            else:
                load[a:b] = np.array(case.axis) * case.newtons
        validate_load(case, load)
        load[0, 1] = 0.1
        with pytest.raises(ValueError, match="outside"):
            validate_load(case, load)


def test_offline_replay_tracks_exit_without_tipping(tmp_path):
    trial = tmp_path / "lift24-01"
    (trial / "frames").mkdir(parents=True)
    case = CASES["lift24"]
    info = dict(
        schema=1,
        hz=HZ,
        profile="live",
        revision="synthetic",
        groups=GROUPS,
        trials={trial.name: asdict(case)},
    )
    (tmp_path / "tote.json").write_text(json.dumps(info))
    x, faces, tags = box()
    rest = x @ AXES.T
    samples = 1 + case.steps // 2
    cloth = np.broadcast_to(rest, (samples, *rest.shape)).copy()
    pose = np.zeros((samples, len(PARTS) + 1, 3, 4))
    pose[:, :, :, :3] = np.eye(3)
    pose[:, :, :, 3] = [0.3, 1.0, 0.75]
    cloth += pose[:, 0, None, :, 3]
    pose[:, 1:, 2, 3] += 0.12
    # One linked segment protrudes, then a different, whole object exits.
    pose[70:, 1, 0, 3] += 0.21
    pose[75:, PARTS.index("banana") + 1, 0, 3] += 0.21
    forces = np.zeros((case.steps, 3))
    forces[120:126, 2] = 24
    np.savez(
        trial / "motion.npz",
        rest=rest,
        tags=tags,
        faces=faces,
        cloth=cloth,
        poses=pose,
        offsets=np.zeros((len(PARTS), 3)),
        masses=np.ones(len(PARTS)) * 0.1,
        forces=forces,
    )
    report = evaluate(tmp_path)["trials"][trial.name]
    assert report["check"] == dict(
        shape=True, upright=True, retained=False, floor_bound=True
    )
    assert report["below_rim"] == report["final_out"] == ["banana"]
    items = json.loads((trial / "result.json").read_text())["contents"]
    assert items["zucchini"]["first_partial_s"] == pytest.approx(70 / 30, abs=0.0001)
    assert items["zucchini"]["first_out_s"] is None
    assert items["banana"]["first_out_s"] == 2.5
    assert (tmp_path / "summary.csv").exists()
    Image.new("RGB", (64, 36)).save(trial / "frames/00000.jpg")
    assert (video.publish(str(tmp_path), preview=True) / "lift24-01.jpg").exists()
    info["trials"][trial.name]["newtons"] = 15
    (tmp_path / "tote.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="modified"):
        evaluate(tmp_path)


@pytest.mark.parametrize(
    "invalid",
    [
        ["--repeat", "0"],
        ["--tote", "drag24", "drag24"],
        ["--tote", "missing"],
        ["--tote", "--repeat", "0"],
    ],
)
def test_reject_bad_plans(monkeypatch, invalid):
    monkeypatch.setattr(sys, "argv", ["robokitchen", "verify", *invalid])
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert e.value.code == 2


def test_moving_wall_vs_open_mouth():
    from robokitchen.evaluation.tote import crossing

    x, f, t = box()
    rim, cap = topology(f, t)
    p = np.array([0.01, 0.02, 0.08])
    for end, zone in (
        ([0.01, 0.02, -0.1], "floor"),
        ([0.01, 0.02, 0.55], "mouth"),
        ([0.2, 0.02, 0.08], "wall"),
    ):
        assert crossing(np.stack([x, x]), np.stack([p, end]), rim, cap, x) == zone
        assert (
            crossing(np.stack([x, x + p - end]), np.stack([p, p]), rim, cap, x) == zone
        )


def test_pull_is_local_and_bounded():
    from robokitchen.scenes.kitchen.tote import pull

    p = np.array([[-0.08, 0.12, 0.3], [0.03, -0.1, 0.4], [0, 0, 0.0]])
    h = 1 / 120
    np.testing.assert_allclose(pull(p, p, p[:2], 70, h), 0)
    targets = p[:2] + [[0.4, 0, 0.7], [0, 0, 0.01]]
    f = pull(p, p, targets, 70, h)
    np.testing.assert_allclose(np.linalg.norm(f, axis=1), [35, 2.9])
    np.testing.assert_allclose(pull(p + 3, p + 3, targets + 3, 70, h), f)
    prev = p.copy()
    prev[2, 2] -= h * 0.1
    assert np.all(pull(p, prev, targets, 70, h)[:, 2] < f[:, 2])


def test_individual_grip_efforts_cannot_cancel_or_hide_an_overload():
    from robokitchen.evaluation.tote import check_grips

    case = CASES["transfer"]
    trace = np.zeros((2 * case.steps, 2, 3))
    i = 2 * case.start
    trace[i, :, 2] = 20
    forces = trace.reshape(case.steps, 2, 2, 3).mean(1).sum(1)
    check_grips(case, forces, trace)
    trace[i, :, 2] = [36, 4]
    with pytest.raises(ValueError, match="Per-handle"):
        check_grips(case, forces, trace)
    trace[i, :, 2] = 20
    trace[0, :, 0] = [1, -1]
    with pytest.raises(ValueError, match="Per-handle"):
        check_grips(case, forces, trace)


def test_placement_requires_carry_retention_and_stable_rest():
    from robokitchen.evaluation.tote import placed

    case = CASES["transfer"]
    n = 1 + case.steps // 2
    path = np.zeros((n, 3))
    path[105:] = 0.105 * AXES[:, 0]
    lift, outside, tilt = np.zeros((3, n))
    lift[100:112] = 65

    def ok():
        return placed(case, path, lift, outside, tilt)[0]

    assert ok()
    for values, idx, value in (
        (lift, 100, 55),
        (lift, 110, 301),
        (outside, 81, 1),
        (tilt, 150, 35),
    ):
        old = values[idx]
        values[idx] = value
        assert not ok()
        values[idx] = old
    path[-1, 0] += 0.008
    assert not ok()
    path[-15:] = 0
    assert not ok()
    assert placed(CASES["handle"], path, lift, outside, tilt)[0]


@pytest.mark.parametrize("profile", [None, "live", "original"])
def test_protocol_selects_live_controller(monkeypatch, tmp_path, profile):
    import robokitchen.evaluation.tote as audit

    launched = {}
    monkeypatch.setattr(cli.data, "verify", lambda: {})
    monkeypatch.setattr(cli, "launch", lambda *a, **kw: launched.update(kw))
    monkeypatch.setattr(audit, "evaluate", lambda path: None)
    argv = ["robokitchen", "verify", "--tote", "--out", str(tmp_path)]
    if profile:
        argv.extend(["--profile", profile])
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    assert ("handle" in launched["names"]) == (profile != "original")
    assert launched["profile"] == ("original" if profile == "original" else "webbing")
