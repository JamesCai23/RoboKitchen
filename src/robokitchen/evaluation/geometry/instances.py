"""Expand single-level point instances without changing the user's stage.

Instance IDs survive array reordering. USD computes the instancer-local poses,
including the prototype root transform, orientation, scale, and motion samples.
A single transform array is shared by all prototypes for one sample time.
"""

from dataclasses import dataclass

import numpy as np
from pxr import Usd
from pxr import UsdGeom as G
from pxr import UsdPhysics as P


def ancestors(prim):
    while prim and not prim.IsPseudoRoot():
        yield prim
        prim = prim.GetParent()


class Placements:
    def __init__(self, prim):
        self.pi = G.PointInstancer(prim)
        self.root = prim
        self.targets = self.pi.GetPrototypesRel().GetForwardedTargets()
        self.last = None
        self.dynamic = any(
            a.ValueMightBeTimeVarying() for a in prim.GetAttributes()
        ) or any(
            G.Xformable(p).TransformMightBeTimeVarying()
            or G.Imageable(p).GetVisibilityAttr().ValueMightBeTimeVarying()
            for p in ancestors(prim)
            if p.IsA(G.Xformable)
        )
        self.lookup = {}

    def keys(self, t):
        indices = self.pi.GetProtoIndicesAttr().Get(t)
        ids = self.pi.GetIdsAttr().Get(t)
        if indices is None:
            raise ValueError("missing protoIndices")
        if ids is None or not len(ids):
            ids = range(len(indices))
        if len(indices) != len(ids) or len(set(ids)) != len(ids):
            raise ValueError("missing or duplicate instance ids")
        if any(i < 0 or i >= len(self.targets) for i in indices):
            raise ValueError("prototype index out of range")
        return list(zip(ids, indices))

    def members(self, times):
        changes = (
            self.pi.GetIdsAttr().ValueMightBeTimeVarying()
            or self.pi.GetProtoIndicesAttr().ValueMightBeTimeVarying()
        )
        return sorted(
            {key for t in (times if changes else times[:1]) for key in self.keys(t)}
        )

    def sample(self, cache, t):
        if t == self.last:
            return
        keys = self.keys(t)
        mask = self.pi.ComputeMaskAtTime(t)
        if mask and len(mask) != len(keys):
            raise ValueError("mask size mismatch")
        matrices = (
            self.pi.ComputeInstanceTransformsAtTime(
                t, t, G.PointInstancer.IncludeProtoXform, G.PointInstancer.IgnoreMask
            )
            if keys
            else []
        )
        if len(matrices) != len(keys):
            raise ValueError("instance transform size mismatch")
        self.lookup = {key: i for i, key in enumerate(keys) if not mask or mask[i]}
        self.transforms = np.asarray(matrices)
        self.parent = np.asarray(cache.GetLocalToWorldTransform(self.root))
        image = G.Imageable(self.root)
        self.visible = image.ComputeVisibility(
            t
        ) != "invisible" and image.ComputePurpose() in ("default", "render")
        self.last = t


@dataclass
class Instance:
    group: Placements
    key: tuple
    prototype: Usd.Prim

    def path(self, p):
        suffix = str(p.GetPath())[len(str(self.prototype.GetPath())) :]
        return f"{self.group.root.GetPath()}/instances/id_{self.key[0]}/prototype_{self.key[1]}{suffix}"

    def owner(self, p):
        for ancestor in ancestors(p):
            if ancestor.HasAPI(P.RigidBodyAPI):
                return self.path(ancestor)
            if ancestor == self.prototype:
                break
        return next(
            (
                str(a.GetPath())
                for a in ancestors(self.group.root)
                if a.HasAPI(P.RigidBodyAPI)
            ),
            None,
        )

    def transform(self, p, cache, t):
        self.group.sample(cache, t)
        i = self.group.lookup.get(self.key)
        if i is None:
            return None
        rel, reset = cache.ComputeRelativeTransform(p, self.prototype)
        if reset:
            raise ValueError("resetXformStack inside point prototype")
        return (np.asarray(rel) @ self.group.transforms[i] @ self.group.parent).T.copy()


def geometry(stage, times, skipped):
    """Prototype descendants under a PointInstancer are definition-only."""
    source = Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
    it = iter(source)
    for p in it:
        if p.IsA(G.PointInstancer):
            it.PruneChildren()
            try:
                placements = Placements(p)
                members = placements.members(times)
                targets = []
                for path in placements.targets:
                    root = stage.GetPrimAtPath(path)
                    if not root or not root.IsActive():
                        raise ValueError(
                            "inactive or missing point prototype " + str(path)
                        )
                    rows = []
                    proto = iter(Usd.PrimRange(root, Usd.TraverseInstanceProxies()))
                    for piece in proto:
                        if piece.IsA(G.PointInstancer):
                            skipped[str(piece.GetPath())] = "nested PointInstancer"
                            proto.PruneChildren()
                        elif piece.IsA(G.Gprim):
                            rows.append(piece)
                    targets.append((root, rows))
                for key in members:
                    root, rows = targets[key[1]]
                    item = Instance(placements, key, root)
                    for piece in rows:
                        yield piece, item
            except (TypeError, ValueError, RuntimeError) as exc:
                skipped[str(p.GetPath())] = str(exc)
        elif p.IsA(G.Gprim):
            yield p, None
