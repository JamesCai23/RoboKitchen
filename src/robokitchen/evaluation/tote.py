"""Offline geometry and motion audit for a carried cloth container."""

from dataclasses import dataclass, asdict
import csv
import json
import numpy as np
from robokitchen.scenes.kitchen.tote import topology, AXES

HZ = 60
GROUPS = {
    "zucchini": [f"zucchini_{i:02d}" for i in range(12)] + ["squash_tip"],
    "lemon": ["lemon_00", "lemon_01"],
    **{
        n: [n]
        for n in (
            "apple_1",
            "banana",
            "hot_sauce",
            "cleaner",
            "red_cleaner",
            "juice",
            "pasta",
            "tissue",
            "can_0",
            "can_1",
            "can_2",
            "can_3",
        )
    },
}
PARTS = sum(GROUPS.values(), [])


@dataclass(frozen=True)
class Case:
    kind: str
    newtons: float = 0
    duration: int = 0
    recovery: int = 180
    axis: tuple = (0, 0, 1)
    dx: float = 0
    dy: float = 0
    ramp: int = 30
    empty: bool = False
    stride: int = 6
    start: int = 120

    @property
    def steps(self):
        return self.start + self.duration + self.recovery


CASES = {
    "rest": Case("rest", recovery=60 * 58, stride=60),
    "unstitched": Case("unstitched", recovery=480, stride=12),
    "empty": Case("rest", empty=True, recovery=60 * 10, stride=30),
    "lift24": Case("pulse", 24, 6),
    "lift65": Case("pulse", 64.8, 6),
    "single24": Case("single", 24, 36),
    "pair24": Case("pair", 24, 36),
    "pair50": Case("pair", 50, 36),
    "carry50": Case("pair", 50, 90),
    "carry80": Case("pair", 80, 90),
    "handle": Case("grasp", 70, 240),
    "transfer": Case("transport", 70, 300),
    "side12": Case("pulse", 12, 18, axis=(1, 0, 0)),
    "side35": Case("pulse", 35, 18, axis=(1, 0, 0)),
    "drag24": Case("drag", 24, 60, dx=0.02, dy=-0.11),
    "drag80": Case("drag", 80, 60, dx=0.02, dy=-0.11),
    "press8": Case("press", 8, 108),
    "press30": Case("press", 30, 108),
    "squeeze5": Case("squeeze", 5, 108),
    "squeeze25": Case("squeeze", 25, 108),
    "hold25": Case("squeeze", 25, 216),
    "slow80": Case("drag", 80, 120, dx=0.02, dy=-0.11, ramp=100),
    "empty25": Case("squeeze", 25, 108, empty=True),
}


def inside(x, faces, points):
    """Ray parity on the instantaneous capped cloth, independent of winding."""
    # Generic ray avoids the seams and shared edges of axis-aligned meshes.
    basis = np.array([[1.0, -0.12731, 0.25321], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    corners = (x @ basis)[faces]
    lower = corners.min(1)
    upper = corners.max(1)
    hits = []
    for pt in points @ basis:
        possible = (
            (upper[:, 0] > pt[0])
            & (upper[:, 1] >= pt[1])
            & (lower[:, 1] <= pt[1])
            & (upper[:, 2] >= pt[2])
            & (lower[:, 2] <= pt[2])
        )
        a, b, c = corners[possible].transpose(1, 0, 2)
        v, w = b - a, c - a
        q = pt - a
        det = v[:, 1] * w[:, 2] - v[:, 2] * w[:, 1]
        inv = np.divide(1.0, det, where=abs(det) > 1e-14, out=np.zeros_like(det))
        s = (q[:, 1] * w[:, 2] - q[:, 2] * w[:, 1]) * inv
        t = (v[:, 1] * q[:, 2] - v[:, 2] * q[:, 1]) * inv
        crossing = (
            (inv != 0)
            & (s >= 0)
            & (t >= 0)
            & (s + t <= 1)
            & (s * v[:, 0] + t * w[:, 0] > q[:, 0])
        )
        hits.append(bool(crossing.sum() % 2))
    return np.asarray(hits, bool)


def section(x, rim, base, front, back):
    v = x[:, rim]
    heights = v[:, :, 2] - np.median(x[:, base, 2], axis=1)[:, None]
    poly = v[:, :, :2]
    area = 0.5 * np.abs(
        np.sum(
            poly[:, :, 0] * np.roll(poly[:, :, 1], -1, axis=1)
            - poly[:, :, 1] * np.roll(poly[:, :, 0], -1, axis=1),
            axis=1,
        )
    )
    width = np.median(x[:, back, 1], axis=1) - np.median(x[:, front, 1], axis=1)
    return dict(
        height_mm=heights.mean(1) * 1000,
        low_mm=np.percentile(heights, 10, axis=1) * 1000,
        opening_cm2=area * 1.0e4,
        width_mm=width * 1000,
    )


def sustained(mask, count=8):
    # Earliest frame of a run of consecutive true observations.
    if len(mask) < count:
        return None
    index = np.flatnonzero(
        np.convolve(np.asarray(mask, int), np.ones(count, int), "valid") == count
    )
    return int(index[0]) if len(index) else None


def classify(bag):
    tipped = bag["tilt_deg"] >= 60
    collapsed = (bag["height_ratio"] < 0.70) | (bag["opening_ratio"] < 0.50)
    return dict(
        collapse=sustained(collapsed),
        local_fold=sustained(bag["low_ratio"] < 0.65),
        tip=sustained(tipped),
        off_table=sustained(bag["z_m"] < 0.60),
        squeezed=sustained(bag["width_ratio"] < 0.70),
    )


def save_csv(path, cols):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(zip(*cols.values(), strict=True))


def vectors(a, name):
    return {f"{name}_{l}": np.round(a[:, j], 6) for j, l in enumerate("xyz")}


def first_time(i):
    return None if i is None else round(i * 2 / HZ, 4)


def crossing(cloth, centers, rim, faces, rest):
    """Classify the marker exit in one interval under linear interpolation.

    Relative triangle vertices are affine in time. The marker is in their
    plane when their scalar triple product vanishes. Keep barycentric hits.
    """
    mesh = np.concatenate((cloth, cloth[:, rim].mean(axis=1, keepdims=True)), axis=1)
    triangles = (mesh - centers[:, None])[:, faces]
    candidates = ((triangles.min((0, 2)) <= 0) & (triangles.max((0, 2)) >= 0)).all(1)
    zones = set()
    for idx in np.flatnonzero(candidates):
        start, end = triangles[:, idx]
        change = end - start
        a, b, c = start
        x, y, z = change
        n0, n1, n2 = np.cross(a, b), np.cross(a, y) + np.cross(x, b), np.cross(x, y)
        for t in np.roots([n2 @ z, n1 @ z + n2 @ c, n0 @ z + n1 @ c, n0 @ c]):
            if abs(t.imag) > 1.0e-7 or not 0 <= t.real <= 1:
                continue
            u, v, w = start + t.real * change
            uv, _, rank, _ = np.linalg.lstsq(
                np.stack([v - u, w - u], axis=1), -u, rcond=None
            )
            if rank < 2 or uv.min() < -1.0e-6 or uv.sum() > 1.000001:
                continue
            ids = faces[idx]
            if len(rest) in ids:
                zones.add("mouth")
            elif rest[ids, 2].max() < 0.02:
                zones.add("floor")
            else:
                zones.add("wall")
    return zones.pop() if len(zones) == 1 else "uncertain"


def items(out, case, data, local, rim, surface, rot, origin, at):
    if case.empty:
        return {}, np.zeros(len(local), int), None
    poses = data["poses"][:, 1 : 1 + len(PARTS)]
    rs = poses[:, :, :3, :3]
    centers = poses[:, :, :, 3] + np.einsum("tnij,nj->tni", rs, data["offsets"])
    q = (centers - origin[:, None]) @ rot
    flags = np.array(
        [
            inside(np.vstack((x, x[rim].mean(0))), surface, points)
            for x, points in zip(local, q)
        ]
    )
    result = {}
    step = np.arange(len(q)) * 2
    lost = np.zeros(len(q), int)
    rows = []
    from scipy.spatial.transform import Rotation as Rot

    rel = rot.transpose(0, 2, 1)[:, None] @ rs
    for name, parts in GROUPS.items():
        ids = [PARTS.index(k) for k in parts]
        w = data["masses"][ids]
        world = np.average(centers[:, ids], axis=1, weights=w)
        pos = np.average(q[:, ids], axis=1, weights=w)
        travel = np.linalg.norm(pos - pos[at], axis=1)
        speed = np.linalg.norm(np.gradient(world, 2 / HZ, axis=0), axis=1)
        part = ids[len(ids) // 2]
        angle = (
            Rot.from_matrix(rel[:, part] @ rel[at, part].T).magnitude() * 180 / np.pi
        )
        inside_count = flags[:, ids].sum(axis=1)
        outside = inside_count == 0
        lost += outside
        left = sustained(outside)
        partial = sustained(inside_count < len(ids))
        height = world[:, 2] - world[at, 2]
        # Conservative flag only. A segment below every mouth vertex on both
        # sides of an exit is unlikely to have passed through the opening.
        below = False
        crossings = {}
        if left is not None and left > 0:
            window = slice(left - 1, left + 1)
            for part_id in ids:
                if flags[left - 1, part_id]:
                    crossings[PARTS[part_id]] = crossing(
                        data["cloth"][window],
                        centers[window, part_id],
                        rim,
                        surface,
                        data["rest"],
                    )
            below = bool(
                (
                    q[window][:, ids, 2].max(1) + 0.03 < local[window][:, rim, 2].min(1)
                ).all()
            )
        # The diagnostic distinguishes full exit from a single projecting end.
        result[name] = dict(
            mass_g=round(float(w.sum() * 1000), 1),
            first_out_s=first_time(left),
            first_partial_s=first_time(partial),
            out_before_force=bool(outside[at - 7 : at + 1].all()),
            out_at_end=bool(outside[-8:].all()),
            below_rim_exit=below,
            crossing_by_part=crossings,
            low_world_height=bool((world[:, 2] < 0.3).any()),
            min_world_z_m=round(float(world[:, 2].min()), 4),
            below_floor_s=first_time(sustained(world[:, 2] < -0.10)),
            peak_relative_mm=round(float(travel[at:].max() * 1000), 1),
            end_relative_mm=round(float(travel[-1] * 1000), 1),
            rise_mm=round(float(height[at:].max() * 1000), 1),
            peak_speed_m_s=round(float(speed[at:].max()), 3),
            rotation_deg=round(float(angle[at:].max()), 1),
        )
        rows.append(
            dict(
                step=step,
                time_s=step / HZ,
                item=[name] * len(step),
                **vectors(world, "world_m"),
                **vectors(pos, "bag_m"),
                shift_mm=travel * 1000,
                speed_m_s=speed,
                turn_deg=angle,
                inside_segments=inside_count,
                parts=np.full(len(q), len(ids)),
            )
        )
    save_csv(
        out / "items.csv",
        {key: np.concatenate([r[key] for r in rows]) for key in rows[0]},
    )
    return result, lost, np.average(centers[:, :, 2], axis=1, weights=data["masses"])


def validate_load(case, forces):
    """Reject empty, clipped, missing, late, or misdirected actuator traces."""
    if forces.shape != (case.steps, 3) or not np.isfinite(forces).all():
        raise ValueError("Invalid input samples")
    start = case.start
    stop = start + case.duration
    if np.any(forces[:start]) or np.any(forces[stop:]):
        raise ValueError("Load outside test interval")
    if not case.duration:
        return
    actual = forces[start:stop]
    if case.kind in ("drag", "transport", "grasp"):
        peak = np.linalg.norm(actual, axis=1).max()
        if not 0.05 < peak <= case.newtons + 0.01:
            raise ValueError("Missing or excessive drag load")
    elif case.kind in ("press", "squeeze"):
        direction = AXES[:, 1] if case.kind == "squeeze" else np.array([0, 0, -1])
        if not np.allclose(actual[:-36], case.newtons * direction) or not np.allclose(
            actual[-36:], -5 * direction
        ):
            raise ValueError("Invalid platen push or return")
    elif not np.allclose(actual, case.newtons * np.array(case.axis)):
        raise ValueError("Incorrect force pulse")


def check_grips(case, forces, trace):
    """Check both actuator efforts before averaging over a control interval."""
    if trace.shape not in ((case.steps, 2, 3), (case.steps * 2, 2, 3)):
        raise ValueError("Incomplete grip trace")
    split = trace.reshape(case.steps, -1, 2, 3)
    if (
        not np.isfinite(trace).all()
        or np.linalg.norm(trace, axis=2).max() > case.newtons * 0.5 + 0.001
        or np.any(split[: case.start])
        or np.any(split[case.start + case.duration :])
        or not np.allclose(split.mean(1).sum(1), forces)
    ):
        raise ValueError("Per-handle forces do not match the recording")


def placed(case, origin, lift, outside, tilt):
    """Require a sustained loaded lift, gentle limits, and a stable landing."""
    start = case.start // 2
    end = (case.start + case.duration) // 2
    landing = origin[-15:]
    at_rest = landing.mean(0)
    move = at_rest - origin[start]
    goal = 0.105 * AXES[:, 0]
    error = np.linalg.norm(move - goal)
    # A dragged handle has no precise XY endpoint. Only the transport
    # controller has an explicit placement target.
    ok = (
        sustained(lift[start:end] >= 60, 12) is not None
        and np.max(lift) < 300
        and not np.any(outside)
        and np.max(tilt) < 30
        and abs(move[2]) < 0.010
        and np.max(np.linalg.norm(landing - at_rest, axis=1)) < 0.005
    )
    return bool(ok and (case.kind != "transport" or error < 0.035)), move, error


def evaluate_case(out, case):
    with np.load(out / "motion.npz") as file:
        data = dict(file)
    samples = 1 + case.steps // 2
    bodies = (
        1
        + (0 if case.empty else len(PARTS))
        + {
            "squeeze": 2,
            "press": 1,
            "pair": 2,
            "transport": 2,
            "grasp": 2,
            "single": 1,
        }.get(case.kind, 0)
    )
    poses = data["poses"]
    forces = data["forces"]
    cloth = data["cloth"]
    if (
        poses.shape != (samples, bodies, 3, 4)
        or forces.shape != (case.steps, 3)
        or cloth.shape != (samples, *data["rest"].shape)
        or not all(np.isfinite(x).all() for x in data.values())
    ):
        raise ValueError(f"Incomplete or nonfinite trace {out}")
    validate_load(case, forces)
    if case.kind in ("transport", "grasp"):
        trace = data["hand_trace"]
        # Initial recordings also contain the 12 unloaded viewer startup ticks.
        if len(trace) == 2 * (case.steps + 12) and not np.any(trace[:24]):
            trace = trace[24:]
        check_grips(case, forces, trace)
        save_csv(
            out / "handles.csv",
            dict(
                time_s=np.arange(len(trace)) * case.steps / (HZ * len(trace)),
                **vectors(trace[:, 0], "front_N"),
                **vectors(trace[:, 1], "back_N"),
            ),
        )
    if not case.empty and (
        data["masses"].shape != (len(PARTS),) or np.any(data["masses"] <= 0)
    ):
        raise ValueError("Invalid payload")
    times = np.arange(samples) * 2 / HZ
    at = case.start // 2
    end = (case.start + case.duration) // 2
    origin = poses[:, 0, :, 3]
    rot = poses[:, 0, :, :3] @ AXES
    local = (cloth - origin[:, None]) @ rot
    rest = data["rest"] @ AXES
    tags = data["tags"]
    rim, surface = topology(data["faces"], tags)
    base = rest[:, 2] < 0.005
    band = (
        (abs(rest[:, 0]) < 0.07)
        & (abs(rest[:, 2] - 0.15) < 0.035)
        & np.isin(tags, [0, 3])
    )
    mask = (rim, base, band & (rest[:, 1] < 0), band & (rest[:, 1] > 0))
    ref = section(rest[None], *mask)
    bag = section(local, *mask)
    for label, tag in (("front", -2), ("back", 2)):
        patch = local[:, tags == tag].mean(1)
        bag.update(vectors(patch, label + "_handle_m"))
    for key in ref:
        bag[key.split("_")[0] + "_ratio"] = bag[key] / ref[key][0]
    bag["tilt_deg"] = np.degrees(np.arccos(np.clip(rot[:, 2, 2], -1, 1)))
    bag["z_m"] = origin[:, 2]
    bag["x_m"] = origin[:, 0]
    bag["y_m"] = origin[:, 1]
    bag["step"] = np.arange(samples) * 2
    bag["time_s"] = times
    bag["shift_mm"] = np.linalg.norm((origin - origin[at])[:, :2], axis=1) * 1000
    mag = np.linalg.norm(forces, axis=1)
    bag["load_N"] = np.r_[0, mag.reshape(-1, 2).max(axis=1)]
    save_csv(
        out / "forces.csv",
        dict(
            step=np.arange(case.steps),
            time_s=np.arange(case.steps) / HZ,
            **vectors(forces, "force_N"),
            magnitude_N=mag,
        ),
    )
    if case.kind in ("single", "pair", "transport", "grasp"):
        for i, label in enumerate(
            ["front", "back"][: 1 if case.kind == "single" else 2]
        ):
            grip = poses[:, 1 + len(PARTS) + i, :, 3]
            bag[label + "_speed_m_s"] = np.linalg.norm(
                np.gradient(grip, 2 / HZ, axis=0), axis=1
            )
            bag[label + "_travel_mm"] = (grip[:, 2] - grip[at, 2]) * 1000
            tag = 2 if i else -2
            faces = data["faces"]
            edges = np.stack([faces, np.roll(faces, 1, axis=1)], axis=-1).reshape(-1, 2)
            edges = edges[np.isin(tags[edges], (tag, tag // 2)).all(1)]
            a, b = np.unique(np.sort(edges, axis=1), axis=0).T
            ratios = np.linalg.norm(cloth[:, a] - cloth[:, b], axis=2) / np.linalg.norm(
                rest[a] - rest[b], axis=1
            )
            bag[label + "_edge_p95"] = np.percentile(ratios, 95, axis=1)
            gap = np.linalg.norm(cloth[:, tags == tag].mean(1) - grip, axis=1)
            bag[label + "_gap_mm"] = gap * 1000
            if gap.max() > 0.03:
                raise ValueError(f"Detached {label} grip, inspect the attachment")
    if case.kind == "squeeze":
        gap = (poses[:, -1, :, 3] - poses[:, -2, :, 3]) @ AXES[:, 1] - 0.016
        bag["pad_gap_mm"] = 1000 * gap
        if gap[at] - gap.min() < 0.05:
            raise ValueError("Jaws did not approach")
    if case.kind == "press":
        bag["pad_height_mm"] = 1000 * (poses[:, -1, 2, 3] - 0.009 - 0.75)
        if np.ptp(bag["pad_height_mm"]) < 50:
            raise ValueError("Press did not approach")

    goods, lost, payload_z = items(
        out, case, data, local, rim, surface, rot, origin, at
    )
    bag["outside"] = lost
    if payload_z is not None:
        bag["payload_rise_mm"] = (payload_z - payload_z[at]) * 1000
        bag["joint_rise_mm"] = np.minimum(
            bag["payload_rise_mm"], (origin[:, 2] - origin[at, 2]) * 1000
        )
    save_csv(out / "bag.csv", bag)
    # Never merge a loss of shape with the orientation of the whole container.
    events = classify(bag)
    classes = {key: first_time(frame) for key, frame in events.items()}
    report = dict(
        first_s=classes,
        payload_kg=0 if case.empty else round(float(data["masses"].sum()), 4),
        applied_peak_N=round(float(mag.max()), 3),
        input_reference={
            "squeeze": "per jaw",
            "press": "top plate",
            "single": "front clip",
            "pair": "both clips",
            "drag": "viewer pick",
            "transport": "both clips",
            "grasp": "both clips",
        }.get(case.kind, "insert"),
        impulse_norm_Ns=round(float(mag.sum() / HZ), 3),
        max_tilt_deg=round(float(bag["tilt_deg"].max()), 2),
        rise_mm=round(float((origin[at:, 2].max() - origin[at, 2]) * 1000), 2),
        horizontal_mm=round(float(bag["shift_mm"][at:].max()), 2),
        initial_out=[k for k, v in goods.items() if v["out_before_force"]],
        exited=[k for k, v in goods.items() if v["first_out_s"] is not None],
        final_out=[k for k, v in goods.items() if v["out_at_end"]],
        below_rim=[k for k, v in goods.items() if v["below_rim_exit"]],
        low_world_height=[k for k, v in goods.items() if v["low_world_height"]],
        below_floor=[k for k, v in goods.items() if v["below_floor_s"] is not None],
        recovery_mm=round(
            float(
                bag["width_mm"][-15:].mean() - bag["width_mm"][at - 7 : at + 1].mean()
            ),
            2,
        ),
        contents=goods,
    )
    for key in [
        "height_mm",
        "low_mm",
        "opening_cm2",
        "width_mm",
        "height_ratio",
        "opening_ratio",
        "width_ratio",
        "pad_height_mm",
        "pad_gap_mm",
    ]:
        if key not in bag:
            continue
        arr = bag[key]
        report[key] = {
            k: round(float(x), 4)
            for k, x in dict(
                before=arr[at - 7 : at + 1].mean(),
                min=arr[at:].min(),
                final=arr[-15:].mean(),
            ).items()
        }
    if payload_z is not None:
        report["peak_joint_rise_mm"] = round(float(bag["joint_rise_mm"][at:].max()), 2)
    for key in bag:
        if (
            key.endswith(("_travel_mm", "_gap_mm", "_edge_p95", "_speed_m_s"))
            and key != "pad_gap_mm"
        ):
            report[key] = round(float(bag[key].max()), 3)
    if case.duration:
        report["load_start_s"] = case.start / HZ
        report["load_end_s"] = end * 2 / HZ - (
            0.6 if case.kind in ("press", "squeeze") else 0
        )
        report["release_s"] = end * 2 / HZ
    report["check"] = dict(
        shape=events["collapse"] is None and events["local_fold"] is None,
        upright=events["tip"] is None and events["off_table"] is None,
        retained=not report["exited"],
        floor_bound=not report["below_floor"],
    )
    if case.kind in ("single", "pair", "transport", "grasp"):
        # Distinguish lifting the handles from carrying the payload.
        report["check"]["carried"] = (
            sustained(
                (bag["joint_rise_mm"][at:] >= 30)
                & (lost[at:] == 0)
                & (bag["tilt_deg"][at:] < 60)
            )
            is not None
        )
    if case.kind in ("grasp", "transport"):
        passed, move, error = placed(
            case, origin, bag["joint_rise_mm"], lost, bag["tilt_deg"]
        )
        report["check"]["placed"] = passed
        report["landing_delta_mm"] = (move * 1000).round(2).tolist()
        if case.kind == "transport":
            report["placement_error_mm"] = round(float(error * 1000), 2)
    (out / "result.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


def evaluate(folder):
    info = json.loads((folder / "tote.json").read_text())
    if (
        info["profile"]
        not in ("live", "original", "wide", "seams", "balanced", "webbing")
        or info["schema"] != 1
        or info["hz"] != HZ
        or info["groups"] != GROUPS
        or not info["trials"]
    ):
        raise ValueError("Unexpected tote recording schema")
    cases = {}
    for name, params in info["trials"].items():
        key, _, rep = name.rpartition("-")
        if (
            key not in CASES
            or not rep.isdecimal()
            or params != json.loads(json.dumps(asdict(CASES[key])))
        ):
            raise ValueError(f"Unknown or modified tote test {name}")
        r = evaluate_case(folder / name, CASES[key])
        cases[name] = {k: v for k, v in r.items() if k != "contents"}
        print(name, r["check"], "outside", r["final_out"], flush=True)
    report = dict(
        schema=info["schema"],
        profile=info["profile"],
        revision=info["revision"],
        trials=cases,
    )
    with (folder / "summary.csv").open("w", newline="") as f:
        table = csv.writer(f)
        table.writerow(
            [
                "trial",
                "profile",
                "applied_peak_N",
                "reference",
                "max_tilt_deg",
                "rise_mm",
                "horizontal_mm",
                "peak_joint_rise_mm",
                "carried",
                "placed",
                "placement_error_mm",
                "min_height_mm",
                "min_p10_mm",
                "min_opening_cm2",
                "min_width_mm",
                "final_width_change_mm",
                "collapse_s",
                "local_fold_s",
                "tip_s",
                "off_table_s",
                "squeezed_s",
                "initial_out",
                "exited",
                "below_rim",
                "final_out",
                "below_floor",
            ]
        )
        for name, r in cases.items():
            table.writerow(
                [
                    name,
                    info["profile"],
                    r["applied_peak_N"],
                    r["input_reference"],
                    r["max_tilt_deg"],
                    r["rise_mm"],
                    r["horizontal_mm"],
                    r.get("peak_joint_rise_mm"),
                    r["check"].get("carried"),
                    r["check"].get("placed"),
                    r.get("placement_error_mm"),
                    *[
                        r[k]["min"]
                        for k in ("height_mm", "low_mm", "opening_cm2", "width_mm")
                    ],
                    r["recovery_mm"],
                    *[
                        r["first_s"][k]
                        for k in (
                            "collapse",
                            "local_fold",
                            "tip",
                            "off_table",
                            "squeezed",
                        )
                    ],
                    *[
                        " ".join(r[k])
                        for k in (
                            "initial_out",
                            "exited",
                            "below_rim",
                            "final_out",
                            "below_floor",
                        )
                    ],
                ]
            )
    (folder / "evaluation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report
