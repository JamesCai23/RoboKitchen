"""Mixed skillet task on the existing kitchen runtime."""

from pathlib import Path

import yaml

from robokitchen.scenes.kitchen import Controls, KitchenRuntime

TASK = Path(__file__).parent
CFG = yaml.safe_load((TASK / "recipe.yaml").read_text())
CFG["target"] = yaml.safe_load((TASK / "config.yaml").read_text())["evaluation"]
NZ, NM = CFG["counts"]
N = NZ + NM
DT = 1 / CFG["thermal_hz"]
__all__ = ["Controls", "KitchenRuntime"]
