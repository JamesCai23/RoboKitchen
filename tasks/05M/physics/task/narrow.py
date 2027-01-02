"""Closest surfaces of actual USD colliders in the fetched PhysX frame.

PhysX initial-overlap sweep positions are undefined and the normal may just be
the negative sweep direction. Resolve those candidates before applying a load.
"""
import math
import numpy as np
from pxr import UsdGeom as U, UsdPhysics as P
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from .mesh_contact import MeshSurface


def build(L, path, owner):
    prim = L.stage.GetPrimAtPath(path)
    if not prim:
        return None
    cache = U.XformCache()
    if owner is None:
        matrix = cache.GetLocalToWorldTransform(prim)
    else:
        from .spec import ALL, PATHS
        root = L.stage.GetPrimAtPath(PATHS[ALL[owner]])
        matrix = cache.ComputeRelativeTransform(prim, root)[0]
    transform = np.array(matrix, dtype=float)
    origin = transform[3, :3]
    scale = np.linalg.norm(transform[:3, :3], axis=1)
    axes = transform[:3, :3] / scale[:, None]
    if prim.IsA(U.Cylinder) or prim.IsA(U.Capsule):
        capsule = prim.IsA(U.Capsule)
        shape = U.Capsule(prim) if capsule else U.Cylinder(prim)
        j = 'XYZ'.index(shape.GetAxisAttr().Get())
        axis = axes[j]
        half = scale[j] * shape.GetHeightAttr().Get() / 2
        rad = max(np.delete(scale, j)) * shape.GetRadiusAttr().Get()

        def sample(p):
            d = p - origin
            along = d @ axis
            cap = axis * (along - min(half, max(-half, along)))
            side = d - axis * along
            if capsule:
                delta = side + cap
                length = math.hypot(*delta)
                return length - rad, delta / length if length else axes[(j+1) % 3]
            width = math.hypot(*side)
            radial = side / width if width else axes[(j+1) % 3]
            if abs(along) <= half or width <= rad:
                if abs(along)-half > width-rad:
                    return abs(along)-half, axis if along >= 0 else -axis
                return width-rad, radial
            delta = radial*(width-rad) + cap
            length = math.hypot(*delta)
            return length, delta/length
        sample.analytic=(origin,axis,axes[(j+1)%3],half,rad,bool(capsule))
        return sample

    if prim.IsA(U.Cube):
        half = scale * U.Cube(prim).GetSizeAttr().Get()/2

        def sample(p):
            q = axes @ (p-origin)
            excess = np.abs(q) - half
            j = np.argmax(excess)
            if excess[j] <= 0:
                return excess[j], axes[j] if q[j] >= 0 else -axes[j]
            delta = np.sign(q) * np.maximum(0., excess)
            length = math.hypot(*delta)
            return length, delta @ axes/length
        sample.box = origin, axes, half
        return sample

    if not prim.IsA(U.Mesh):
        return None
    mesh = U.Mesh(prim)
    vertices = np.array(mesh.GetPointsAttr().Get()) @ transform[:3, :3] + origin
    if not prim.HasAPI(P.MeshCollisionAPI) or P.MeshCollisionAPI(prim).GetApproximationAttr().Get() != 'convexHull':
        return MeshSurface(mesh, vertices)
    hull = ConvexHull(vertices)
    normals = hull.equations[:, :3]
    offsets = hull.equations[:, 3]
    faces = hull.simplices
    first = vertices[faces.ravel()]
    edges = vertices[np.roll(faces, -1, axis=1).ravel()] - first
    length2 = np.einsum('ij,ij->i', edges, edges)

    def sample(p):
        gaps = normals @ p + offsets
        j = np.argmax(gaps)
        gap, n = gaps[j], normals[j]
        if gap <= 0 or np.max(normals @ (p - gap*n) + offsets) <= 1.e-10:
            return gap, n
        # If projection onto the nearest supporting plane falls outside
        # the hull, the closest point is on an edge or at a vertex.
        delta = p - first
        t = np.clip(np.einsum('ij,ij->i', delta, edges)/length2, 0., 1.)
        delta -= t[:, None]*edges
        d = delta[np.argmin(np.einsum('ij,ij->i', delta, delta))]
        length = math.hypot(*d)
        return length, d/length if length else n
    sample.convex = normals, offsets, first, edges
    sample.bounds = vertices.min(axis=0), vertices.max(axis=0)
    return sample


ZERO=(0.,0.,0.)
UNIT=((1.,0.,0.),(0.,1.,0.),(0.,0.,1.))
def refine(pump, L, native, pos, velocity, acceleration, duration, radius, travel, candidates=None):
    """Resolve a near-start native sweep against its own collision prim."""
    length = math.hypot(*travel)
    direction = travel / length

    def solve(hit):
        path = str(hit['collision'])
        owner = L.actor_indices.get(str(hit['rigidBody']))
        key = (path, owner)
        if key not in pump.surfaces:
            import time
            start=time.monotonic_ns()
            with L.rim.stage_lock:
                acquired=time.monotonic_ns()
                pump.surfaces[key] = build(L, path, owner)
            pump.late_surfaces.append((L.n,path,owner,acquired-start,time.monotonic_ns()-acquired))
        sample = pump.surfaces[key]
        if sample is None:
            return hit
        if hasattr(sample,'analytic') or hasattr(sample,'convex') or hasattr(sample,'box'):
            if not hasattr(sample,'section'):
                from . import _wash
                sample.section=_wash.Section(sample)
            origin,axes=(ZERO,UNIT) if owner is None else (L.p[owner,:3],L.axes[owner])
            answer=sample.section.solve(pos,velocity,acceleration,duration,radius,origin,axes,owner is not None)
            if answer is None:return None
            if answer is not False:
                time,distance,gap,n,centre=answer
                point=centre-distance*n
                result=dict(hit,position=point,normal=n,elapsed=time,gap=gap,
                    distance=0. if not time else max(0.,min(length,float((centre-pos)@direction))))
                if owner is not None:
                    wx,wy,wz=L.w[owner]
                    x,y,z=point-origin
                    result['surface_v']=L.v[owner]+np.array([wy*z-wz*y,wz*x-wx*z,wx*y-wy*x])
                return result
            # For a non-convergent case retain the reference path and its
            # ordinary versus initial-overlap rejection rules.
        triangles = isinstance(sample, MeshSurface)
        if triangles:
            # A plane on a concave surface need not support the whole mesh.
            # The closest distance can close at most at the relative speed
            # of the parcel and the fastest material point.
            bound = max(math.hypot(*velocity), math.hypot(*(velocity + acceleration*duration)))
            if owner is not None:
                reach = math.hypot(*np.maximum(abs(sample.bounds[0]), abs(sample.bounds[1])))
                bound += math.hypot(*L.v[owner]) + reach*math.hypot(*L.w[owner])
        time = 0.
        for _ in range(96 if triangles else 16):
            centre = pos + velocity*time + .5*acceleration*time*time
            if owner is None:
                distance, n = sample(centre)
            else:
                origin, axes = L.p[owner,:3], L.axes[owner]
                if triangles:
                    age = duration-time
                    origin = origin - age*L.v[owner]
                    axes = Rotation.from_rotvec(-age*L.w[owner]).as_matrix() @ axes
                distance, n = sample((centre-origin) @ axes)
                n = axes @ n
            gap = distance - radius
            if gap <= .000002:
                point = centre-distance*n
                result = dict(hit, position=point, normal=n, elapsed=time, gap=float(gap),
                              distance=max(0., min(length, float((centre-pos)@direction))))
                if owner is not None:
                    result['surface_v'] = L.v[owner]+np.cross(L.w[owner],point-origin)
                return result
            if triangles:
                if gap > bound*(duration-time):
                    return None
                time += gap/bound
                continue
            v = float((velocity + acceleration*time) @ n)
            a = float(acceleration @ n)
            disc = v*v - 2*a*gap
            if disc <= 0. or (v >= 0. and a >= 0.):
                return None
            speed = math.sqrt(disc)
            time += 2*gap/(speed-v) if v < 0. else (-v-speed)/a
            if time > duration:
                return None
        # Only an ordinary nonzero sweep has a usable native witness.
        if hit['distance'] < .000002:
            raise ArithmeticError(f'Near-contact solve did not converge on {path}, gap={gap}, t={time}')
        return hit

    result = solve(native)
    if result is not None and result['distance'] == 0.:
        return result
    # Refinement can move the first hit behind another wire. Keep all the
    # other candidates from the same finite-radius native sweep.
    if candidates is None:
        candidates = alternatives(pump.query, str(native['collision']), radius, pos.tolist(), travel)
    for row in candidates.values():
        other = solve(row) if row['distance'] < .00025 else row
        if other is not None and (result is None or other['distance'] < result['distance']):
            result = other
    return result if result is not None else {'hit': False}


def alternatives(query, original, radius, pos, travel):
    # PhysX takes float vectors. Keep the same double normalization up to that call.
    length = math.hypot(*travel)
    direction = [x/length for x in travel]
    candidates = {}
    def visit(hit):
        path = str(hit.collision)
        # The fetched-pose arm is replaced by its continuous sweep in Pump.fly.
        if path.startswith('/World/sprayArm/'):
            return True
        if path != original:
            actor = getattr(hit, 'rigid_body', None)
            if actor is None:
                actor = '/World/' + path.split('/')[2]
            row = dict(hit=True, distance=float(hit.distance), position=list(hit.position),
                       normal=list(hit.normal), collision=path, rigidBody=str(actor))
            if path not in candidates or row['distance'] < candidates[path]['distance']:
                candidates[path] = row
        return True
    query.sweep_sphere_all(radius, pos, direction, length, visit, True)
    return candidates
