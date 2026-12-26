"""Kit-free private recipe specifications for the English Isaac workers.

All fields other than publisher/card references and sourced windows are
fixture design estimates. Temperatures are solver targets, not food safety
guidance. A plan is not evidence of a successful physical trajectory.
"""
from __future__ import annotations
import json
from copy import deepcopy

from ._priority import DATA as _P
from ._one_two import DATA as _A
from ._three_four import DATA as _B
from ._five_six import DATA as _C
from ._seven_eight import DATA as _D
from ._nine_ten import DATA as _E

from .._bindings import BINDINGS
_DATA = {**_P, **_A, **_B, **_C, **_D, **_E}


def keys():
    return sorted(_DATA)



def get(key):
    plan=deepcopy(_DATA[key])
    doc=BINDINGS[key]
    plan.update(id=key,title=doc['title'],source=deepcopy(doc['source']),
                estimates='Nominal masses, colors and control targets are simulation parameters.')
    return plan
