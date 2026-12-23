"""Select a transfer cohort without controlling any in-flight pose."""

import numpy as np

from robokitchen.solvers.contact.batch import PAN, PLATE, RESERVE


def transfer(batch, name):
    slices = batch.spec.half
    ids, destination = {
        "load": (slices, PAN),
        "reserve": (slices & (batch.where == PAN), RESERVE),
        "mushrooms": (~slices, PAN),
        "return": (batch.where == RESERVE, PAN),
        "plate": (batch.where == PAN, PLATE),
    }[name]
    batch.release(
        np.flatnonzero(ids),
        destination,
        extra_height=0.046 if name == "return" else 0.0,
    )
