"""Observations from visible surfaces. No IDs, depth or solver state leave this module."""

import numpy as np
from scipy.spatial import cKDTree


def surface_map(
    depth, instances, labels, camera, surfaces, stride=4, *, sample_counts=None
):
    """Sample only frontmost modeled pixels. Project to the metal grid in material coordinates."""
    h, w = depth.shape
    sample = np.s_[stride // 2 :: stride, stride // 2 :: stride]
    z, ids = depth[sample], instances[sample]
    out = np.zeros(z.shape, np.uint16)
    eye, basis, f = camera
    for path, center, rotation, pan in surfaces:
        visible = [
            int(key)
            for key, v in labels.items()
            if isinstance(v, str) and (v == path or v.startswith(path + "/"))
        ]
        if not visible:
            continue
        rows, cols = np.nonzero(np.isin(ids, visible) & np.isfinite(z) & (z > 0))
        if not rows.size:
            continue
        x = (cols * stride + stride // 2 + 0.5 - w / 2) / f
        y = (h / 2 - rows * stride - stride // 2 - 0.5) / f
        rays = np.column_stack([x, y, np.ones_like(x)]) @ np.asarray(basis)
        local = (eye - center + rays * z[rows, cols, None]) @ rotation
        tree = getattr(pan, "material_tree", None)
        if tree is None:
            tree = cKDTree(pan.xyz)
        distance, index = tree.query(local)
        valid = distance <= pan.h
        if hasattr(pan, "spec"):
            valid &= np.linalg.norm(local[:, :2], axis=1) <= pan.spec["radius_m"]
        if sample_counts is not None:
            sample_counts[path] = int(np.count_nonzero(valid))
        kelvin = pan.T[index[valid]] + 273.15
        out[rows[valid], cols[valid]] = np.clip(np.rint(kelvin * 100), 1, 65535).astype(
            np.uint16
        )
    return out


def thermal_preview(raw):
    """Black means unmeasured. Linear false color from blue (0 C) to yellow (250 C)."""
    x = np.clip((raw.astype(float) * 0.01 - 273.15) / 250, 0, 1)
    rgb = np.stack(
        [
            np.minimum(2 * x, 1),
            0.2 + 0.8 * np.maximum(2 * x - 1, 0),
            np.maximum(1 - 2 * x, 0),
        ],
        axis=-1,
    )
    rgb[raw == 0] = 0
    return np.rint(255 * rgb).astype(np.uint8)


def microphone(t):
    """Disabled stereo sensor. No samples or estimated playback."""
    return {
        "available": False,
        "sample_rate_hz": 48000,
        "channels": 2,
        "encoding": "pcm_s16le",
        "start_s": max(0, t - 1),
        "end_s": t,
        "gap_s": 0.0,
        "path": None,
    }
