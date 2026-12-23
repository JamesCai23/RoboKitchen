"""Detached render inputs. Consumers may retain frames without advancing physics."""

import numpy as np


def snapshot(env):
    b = env.b
    d = env.d
    f = d.f
    v = f.v
    fields = {
        "pos": b.pos,
        "rot": b.Q,
        "where": b.where,
        "tip": b.tip,
        "tool": b.last_tip is not None,
        "scale": f.scale,
        "coat": f.sum(f.coat),
        "fields": np.stack([v.water / v.water0, v.soft, v.brown, v.char], axis=1),
        "attached": d.attached,
        "season": d.season,
        "oil": d.oil.depth,
        "water": d.water.depth,
        "pressure": b.press,
        "metal": d.pan.T,
    }
    if f.patch is not None:
        fields["offset_m"] = f.patch.u
    return {
        name: np.array(value, dtype=np.float32, copy=True)
        for name, value in fields.items()
    }
