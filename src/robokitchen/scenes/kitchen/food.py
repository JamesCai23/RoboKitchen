import numpy as np

from robokitchen.behaviors.cooking.quality import quality


def read(deck, kind):
    if hasattr(deck, "s"):
        s = deck.s
        v, faces, mid, n = s.v, s.faces, s.core, s.n
        weights = s.area
    else:
        v, n = deck.v, deck.n
        faces = deck.face.reshape(n, 2, -1)
        mid = (faces[:, 0] + faces[:, 1]) // 2
        weights = deck.area.reshape(n, -1)
    area = weights / weights.sum(1, keepdims=True)
    core = (v.soft[mid] * area).sum(1)
    outer = (v.soft[faces] * area[:, None]).sum(2)
    brown = (v.brown[faces] * area[:, None]).sum(2)
    dark = v.char[faces]
    damage = np.sqrt((dark**2 * area[:, None]).sum(2))
    loss = 1 - v.water.reshape(n, -1).sum(1) / v.water0.reshape(n, -1).sum(1)
    score, mix, center = quality(
        kind, core, outer.mean(1), loss, brown.mean(1), damage.max(1)
    )
    return {
        "score": score,
        "weights": mix,
        "core_ready": center,
        "core_soft": core,
        "core_C": (v.T[mid] * area).sum(1),
        "water_loss": loss,
        "face_brown": brown,
        "face_soft": outer,
        "face_char": damage,
        "peak_char": dark.max((1, 2)),
    }
