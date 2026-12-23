"""Read evaluated USD geometry into metre-based oriented solids or triangle BVHs."""

import fcl
import mapbox_earcut as ear
import numpy as np
import trimesh as tm
from pxr import UsdGeom as G
from pxr import UsdPhysics as P


def triangles(p, t):
    m = G.Mesh(p)
    vertices = np.array(m.GetPointsAttr().Get(t), dtype=float)
    ids = np.array(m.GetFaceVertexIndicesAttr().Get(t))
    counts = np.array(m.GetFaceVertexCountsAttr().Get(t))
    holes = set(m.GetHoleIndicesAttr().Get(t) or [])
    if (
        not len(counts)
        or counts.sum() != len(ids)
        or min(counts) < 3
        or ids.min() < 0
        or ids.max() >= len(vertices)
    ):
        raise ValueError("invalid topology")
    if np.all(counts == 3) and not holes:
        return vertices, ids.reshape(-1, 3)
    fs = []
    a = 0
    for j, n in enumerate(counts):
        poly = ids[a : a + n]
        a += n
        if j in holes:
            continue
        if n == 3:
            fs.append(poly)
            continue
        v = vertices[poly]
        normal = np.cross(v, np.roll(v, -1, axis=0)).sum(axis=0)
        uv = np.delete(v, np.argmax(abs(normal)), axis=1)
        indices = ear.triangulate_float64(uv, np.array([n], dtype="uint32")).reshape(
            -1, 3
        )
        fs.extend(poly[indices])
    return vertices, np.asarray(fs, dtype=np.int32)


def hull(v):
    """Cook a collision-only convex polytope with outward triangle winding."""
    from scipy.spatial import ConvexHull, QhullError

    try:
        ch = ConvexHull(v)
    except QhullError as exc:
        raise ValueError("degenerate collision hull") from exc
    # FCL uses the mean of the provided points as an interior reference.
    # Drop coincident and interior samples including unused mesh vertices.
    points = np.ascontiguousarray(v[ch.vertices], dtype=np.float64)
    index = np.zeros(len(v), dtype=np.int32)
    index[ch.vertices] = np.arange(len(points))
    faces = index[ch.simplices]
    a, b, c = points[faces].transpose(1, 0, 2)
    reverse = np.einsum("ij,ij->i", np.cross(b - a, c - a), ch.equations[:, :3]) < 0
    faces[reverse] = faces[reverse, ::-1]
    packed = np.column_stack([np.full(len(faces), 3), faces]).astype(np.int32).ravel()
    return fcl.Convex(points, len(faces), packed)


def tree(v, f):
    if len(f) == 0 or not np.isfinite(v).all():
        raise ValueError("empty or invalid mesh")
    b = fcl.BVHModel()
    b.beginModel(len(f), len(v))
    b.addSubModel(np.ascontiguousarray(v), np.ascontiguousarray(f, dtype=np.int32))
    b.endModel()
    return b


AXES = {"X": np.eye(3)[:, [1, 2, 0]], "Y": np.eye(3)[:, [2, 0, 1]], "Z": np.eye(3)}


def family(p):
    if p.IsA(G.Mesh):
        return "Mesh"
    if p.GetTypeName() in ("Cube", "Sphere", "Cylinder", "Capsule", "Cone"):
        return str(p.GetTypeName())
    raise ValueError("unsupported schema " + str(p.GetTypeName()))


def parents(p):
    while p and not p.IsPseudoRoot():
        yield p
        p = p.GetParent()


def attr(p, name, t, default):
    a = p.GetAttribute(name)
    return a.Get(t) if a else default


class Shape:
    def __init__(self, prim, meters, layers=3, use_hull=False, instance=None):
        self.instance = instance
        self.layers = layers
        self.use_hull = use_hull
        self.p = prim
        self.path = str(prim.GetPath())
        self.meters = meters
        self.kind = family(prim)
        chain = list(parents(prim))
        self.owner = next(
            (str(q.GetPath()) for q in chain if q.HasAPI(P.RigidBodyAPI)), None
        )
        self.animated = any(
            G.Xformable(q).TransformMightBeTimeVarying()
            for q in chain
            if q.IsA(G.Xformable)
        )
        self.rebuild = any(
            a and a.ValueMightBeTimeVarying()
            for a in [
                prim.GetAttribute(n)
                for n in (
                    "points",
                    "faceVertexCounts",
                    "faceVertexIndices",
                    "holeIndices",
                    "axis",
                    "radius",
                    "size",
                    "height",
                )
            ]
        )
        self.masks = any(
            q.IsA(G.Imageable)
            and G.Imageable(q).GetVisibilityAttr().ValueMightBeTimeVarying()
            for q in chain
        ) or bool(
            prim.HasAPI(P.CollisionAPI)
            and P.CollisionAPI(prim).GetCollisionEnabledAttr().ValueMightBeTimeVarying()
        )
        if instance is not None:
            self.path = instance.path(prim)
            self.owner = instance.owner(prim)
            self.masks = self.masks or instance.group.dynamic
        self.animated = self.animated or self.rebuild or self.masks
        self.matrix = None
        self.local = None
        self.mask = 0
        self._solid = None
        self.obj = None
        self.mesh = False
        self.convex = None
        self.enabled = True

    def refresh(self, cache, t, mode):
        p = self.p
        prev = self.mask
        if self.matrix is None or self.masks:
            im = G.Imageable(p)
            show = im.ComputeVisibility(t) != "invisible" and im.ComputePurpose() in (
                "default",
                "render",
            )
            physics = bool(
                p.HasAPI(P.CollisionAPI)
                and P.CollisionAPI(p).GetCollisionEnabledAttr().Get(t)
            )
            self.mask = (int(show) + 2 * physics) & mode & self.layers
        if self.instance is None:
            matrix = np.asarray(cache.GetLocalToWorldTransform(p)).T.copy()
        else:
            matrix = self.instance.transform(p, cache, t)
            if matrix is None:
                self.mask = 0
                self.matrix = None
                return prev != 0
            if not self.instance.group.visible:
                self.mask &= 2
        if (
            not self.rebuild
            and self.matrix is not None
            and np.array_equal(self.matrix, matrix)
            and prev == self.mask
        ):
            return False
        self.matrix = matrix
        if self.mask == 0:
            return True
        linear = matrix[:3, :3] * self.meters
        self.origin = matrix[:3, 3] * self.meters
        if not np.isfinite(matrix).all():
            raise ValueError("nonfinite transform")
        if self.kind in ("Capsule", "Cone", "Cylinder"):
            linear = linear @ AXES[attr(p, "axis", t, "Z")]
        size = np.linalg.norm(linear, axis=0)
        if min(size) < 1e-12:
            raise ValueError("zero scale")
        rot = linear / size
        gram = rot.T @ rot
        shear = not np.allclose(gram, np.eye(3), atol=2e-6)
        if not shear:
            if np.linalg.det(rot) < 0:
                rot[:, 0] *= -1
            scale = np.diag(rot.T @ linear)
            bake = np.diag(scale)
        else:
            rot = np.eye(3)
            bake = linear
        self.rot = rot
        if (
            self.local is None
            or self.rebuild
            or not np.allclose(bake, self.local, rtol=2e-6, atol=1e-10)
        ):
            self.local = bake
            self._solid = None
            r = float(attr(p, "radius", t, 1.0))
            h = float(attr(p, "height", t, 2.0))
            w = float(attr(p, "size", t, 2.0))
            if min(w, r, h) <= 0:
                raise ValueError("invalid dimension")
            kind = self.kind
            self.mesh = True
            if not shear and kind == "Cube":
                extent = w * size * 0.5
                self.geom = fcl.Box(*(2 * extent))
                self.mesh = False
            elif (
                not shear
                and kind == "Sphere"
                and np.allclose(size, size[0], atol=1e-12)
            ):
                extent = r * size
                self.geom = fcl.Sphere(extent[0])
                self.mesh = False
            elif (
                not shear
                and kind in ("Capsule", "Cylinder", "Cone")
                and np.isclose(size[0], size[1], atol=1e-12)
                and (kind != "Capsule" or np.isclose(size[0], size[2], atol=1e-12))
                and not (kind == "Cone" and np.linalg.det(linear) < 0)
            ):
                radius = r * size[0]
                height = h * size[2]
                self.geom = getattr(fcl, kind)(radius, height)
                extent = np.array(
                    [radius, radius, height / 2 + (radius if kind == "Capsule" else 0)]
                )
                self.mesh = False
            if self.mesh:
                if kind == "Mesh":
                    v, f = triangles(p, t)
                else:
                    model = {
                        "Sphere": lambda: tm.creation.icosphere(
                            subdivisions=2, radius=r
                        ),
                        "Cube": lambda: tm.creation.box(extents=[w] * 3),
                        "Cylinder": lambda: tm.creation.cylinder(radius=r, height=h),
                        "Capsule": lambda: tm.creation.capsule(height=h, radius=r),
                        "Cone": lambda: tm.creation.cone(
                            radius=r, height=h
                        ).apply_translation([0, 0, -h / 2]),
                    }[kind]()
                    v, f = model.vertices, model.faces
                self.v = v @ bake.T
                self.f = f
                if self.use_hull:
                    self.geom = hull(self.v)
                    self.mesh = False
                else:
                    self.geom = tree(self.v, self.f)
                lo = self.v.min(axis=0)
                hi = self.v.max(axis=0)
                self.center = (hi + lo) * 0.5
                self.extent = (hi - lo) * 0.5
            else:
                self.center = np.zeros(3)
                self.extent = extent
            self.obj = fcl.CollisionObject(self.geom)
        self.obj.setTransform(fcl.Transform(np.ascontiguousarray(rot), self.origin))
        center = self.origin + self.rot @ self.center
        radius = abs(self.rot) @ self.extent
        self.lo, self.hi = center - radius, center + radius
        return True

    def solid(self):
        if self._solid is None:
            m = tm.Trimesh(vertices=self.v, faces=self.f, process=False)
            self._solid = m if m.is_watertight else False
        return self._solid

    def inside_sample(self, other):
        if (
            not self.mesh
            or self.rebuild
            or np.any(self.lo > other.lo + 1e-9)
            or np.any(self.hi < other.hi - 1e-9)
        ):
            return None
        m = self.solid()
        if m is False:
            return None
        point = other.origin + (
            other.rot @ other.v[0] if other.mesh or other.use_hull else 0
        )
        if m.contains([(point - self.origin) @ self.rot])[0]:
            return point

    def embedded(self, other):
        # Estimate a lower bound from actual opposing mesh vertices in the solid.
        if self.mesh or not other.mesh:
            return 0.0
        q = (other.v @ other.rot.T + other.origin - self.origin) @ self.rot
        e = self.extent
        if self.kind == "Cube":
            d = (e - abs(q)).min(1)
        elif self.kind == "Sphere":
            d = e[0] - np.linalg.norm(q, axis=1)
        elif self.kind == "Cylinder":
            d = np.minimum(e[0] - np.linalg.norm(q[:, :2], axis=1), e[2] - abs(q[:, 2]))
        else:
            return 0.0
        return max(0.0, float(max(d)))


def separation_bound(a, b):
    """Upper bound on minimum translation for convex primitives, in metres.

    In nearly coplanar contacts EPA can choose the long axis of a very thin
    solid. A translation making either enclosing oriented box disjoint always
    separates the original solids. Test all six face normals. Use distance
    between opposite support planes, including when one contains the other.
    """
    rotation = a.rot.T @ b.rot
    delta = b.origin - a.origin
    # Many meshes have a pivot far from their local bounding box.
    if getattr(a, "use_hull", False):
        delta = delta - a.rot @ a.center
    if getattr(b, "use_hull", False):
        delta = delta + b.rot @ b.center
    extent = abs(rotation)
    d0 = a.extent + extent @ b.extent - abs(a.rot.T @ delta)
    d1 = b.extent + extent.T @ a.extent - abs(b.rot.T @ delta)
    return max(0.0, float(min(d0.min(), d1.min())))


def narrow(a, b, tol):
    result = fcl.CollisionResult()
    n = fcl.collide(
        a.obj,
        b.obj,
        fcl.CollisionRequest(num_max_contacts=8, enable_contact=True),
        result,
    )
    if not n:
        for outer, inner in [(a, b), (b, a)]:
            point = outer.inside_sample(inner)
            if point is not None:
                return "contained", None, point
        return None
    if not result.contacts:
        return "surface", None, None
    if a.mesh or b.mesh:
        d = max(a.embedded(b), b.embedded(a))
        return (
            ("embedded" if d > tol else "surface"),
            d if d > tol else None,
            result.contacts[0].pos,
        )
    c = max(result.contacts, key=lambda c: abs(c.penetration_depth))
    depth = abs(float(c.penetration_depth))
    if not np.isfinite(depth):
        return "surface", None, None
    if depth > tol:
        depth = min(depth, separation_bound(a, b))
    return ("penetration" if depth > tol + 1e-9 else "touch"), depth, c.pos
