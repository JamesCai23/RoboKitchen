"""Kitchen_01 only. Suspend the resting cloth in its anonymous session layer."""

import numpy as np
import carb
from pxr import PhysicsSchemaTools, Sdf, UsdPhysics

from robokitchen.scenes.kitchen.tote import GRIPS, PARTS, AXES

BODIES = (*PARTS, "tote_insert")
LOCAL = frozenset("/World/" + n for n in (*BODIES, *GRIPS, "tote"))
RIG = (
    "insert_stitches",
    *("pinch_" + g for g in GRIPS),
    *(f"tension_{g}_{i}" for g in GRIPS for i in range(2)),
    *GRIPS,
    "tote/sim_mesh",
)


class IdleTote:
    """Conservative optimization for an intact, loaded bag resting on its table.

    Do not change any grocery API, collisions, physics rates or appliance state.
    Suspend only the deformable rig. PhysX sleep is reversible on contact.
    """

    def __init__(self, kitchen):
        self.k = kitchen
        self.sleeping = False
        self.last = None
        self.quiet = 0.0
        self.check_at = kitchen.t + 2.5
        self.events = []
        self.ids = tuple(PhysicsSchemaTools.sdfPathToInt("/World/" + n) for n in BODIES)
        self.origin = np.asarray(
            kitchen.stage.GetPrimAtPath("/World/tote")
            .GetAttribute("xformOp:translate")
            .Get()
        )

    def _switch(self, active):
        stage = self.k.stage
        actors = [stage.GetPrimAtPath("/World/" + n) for n in RIG]
        root = stage.GetPrimAtPath("/World/tote")
        enabled = root.GetAttribute("omniphysics:deformableBodyEnabled")
        # Leaving sim_mesh active when disabling the deformable can create an
        # overlapping rigid collider. Change the mesh and its bindings atomically.
        with Sdf.ChangeBlock():
            for a in actors[::-1] if active else actors:
                a.SetActive(active)
            enabled.Set(active)
        self.sleeping = not active

    def wake(self, reason):
        if self.sleeping:
            self._switch(True)
            # Picks immediately read both grip poses, before the next simulate call.
            self.k.sim.flush_changes()
            for body in self.ids:
                self.k.sim.wake_up(self.k.sid, body)
            self.events.append((self.k.t, reason))
        self.check_at = self.k.t + 2.5
        self.quiet = 0.0
        self.last = None

    def _intrusion(self):
        found = False

        def hit(contact):
            nonlocal found
            path = contact.rigid_body
            if path and path not in LOCAL:
                prim = self.k.stage.GetPrimAtPath(path)
                if prim and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    found = True
            return not found

        self.k.query.overlap_box(
            carb.Float3(0.36, 0.36, 0.32),
            carb.Float3(*(self.origin + [0, 0, 0.24]).tolist()),
            carb.Float4(0.0, 0.0, 0.0, 1.0),
            hit,
        )
        return found

    def update(self, external=False):
        k = self.k
        if external or (k.grab and k.grab[0] in LOCAL):
            self.wake("external")
            return
        if self.sleeping:
            if not all(k.sim.is_sleeping(k.sid, body) for body in self.ids):
                self.wake("contact")
            elif self._intrusion():
                self.wake("approach")
            return
        if k.t + 1e-8 < self.check_at:
            return
        self.check_at = k.t + 0.1
        poses = [k.read(n) for n in BODIES]
        pos, rot = map(np.stack, zip(*poses))
        local = (pos[:-1] - pos[-1]) @ AXES
        # The optimized island must still be in its original load and pose.
        if (
            np.linalg.norm(pos[-1] - self.origin) > 0.015
            or np.max(abs(rot[-1] - np.eye(3))) > 0.06
            or np.any(abs(local - [0, 0, 0.17]) > [0.224, 0.157, 0.19])
            or self._intrusion()
        ):
            self.last = None
            self.quiet = 0.0
            return
        if self.last:
            p, r, t = self.last
            quiet = np.max(abs(pos - p)) < 0.003 and np.max(abs(rot - r)) < 0.075
            self.quiet = self.quiet + k.t - t if quiet else 0.0
        self.last = pos, rot, k.t
        if self.quiet < 0.60:
            return
        self._switch(False)
        self.events.append((k.t, "sleep"))
