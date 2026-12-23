"""World coordinates in the r0010 kitchen. Yaw is counterclockwise from +X."""

import numpy as np

from robokitchen.renderers.audio.spatial import Emitter, Hood

SEATS = {
    "stove": ([-0.70, -1.03, 1.46], np.pi),
    "fridge": ([-0.58, -2.28, 1.49], np.pi),
    "table": ([0.50, -2.00, 1.32], -0.61),
}
HOOD = np.array([-1.60, -0.815, 1.60])


class KitchenAudio:
    def __init__(self, stage=None):
        self.hood = HOOD
        if stage is not None:
            from pxr import UsdGeom

            hood = stage.GetPrimAtPath("/World/over_range")
            bounds = (
                UsdGeom.BBoxCache(0, ["default", "render"])
                .ComputeWorldBound(hood)
                .ComputeAlignedRange()
            )
            if not bounds.IsEmpty():
                self.hood = np.array(bounds.GetMidpoint())
                self.hood[2] = bounds.GetMin()[2]
        self.pan = Emitter()
        self.motor = Hood()
        self.vent = Emitter()

    def step(self, pcm, origin, flow, seat):
        receiver = SEATS[seat]
        food = self.pan.step(pcm.mean(1), origin, *receiver)
        draft = self.vent.step(self.motor.step(len(pcm), flow), self.hood, *receiver)
        return 0.92 * np.tanh(1.42 * (food + draft))
