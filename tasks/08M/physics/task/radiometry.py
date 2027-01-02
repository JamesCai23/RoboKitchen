"""First-interface radiometry for the three transmitting shadow meshes.

Their direct-light approximation omits them from RTX depth and ID. Read the
same live USD triangles as RGB, including changes to the pinch-off topology.
No ray through a nearer vessel, cloth or other scene surface is replaced.
"""
import ctypes as ct
from pathlib import Path
import numpy as np

# Sparse witness for each ray that changes the native depth/instance pair.
# source indexes physics.jsonl route (Beads) or flight (Flow_*), zero based.
RAY = np.dtype([('pixel','<u4'), ('prim','<u4'), ('triangle','<u4'), ('source','<u4'),
                ('z','<f4'), ('rtx_id','<u4'), ('rtx_z','<f4'), ('xyz','<f4',(3,3))])


def topology(mesh):
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    assert np.all((counts == 3) | (counts == 4)) and counts.sum() == indices.size
    # Hydra's fan split on the exact 0-2 diagonal used for volume quadrature.
    starts = np.cumsum(counts) - counts
    first = indices[starts[:,None] + (0,1,2)]
    second = indices[starts[counts == 4,None] + (0,2,3)]
    return np.ascontiguousarray(np.vstack((first,second)), dtype=np.int32)


class WaterRays:
    def __init__(self, surfaces):
        self.scene = surfaces
        self.fixed = {}
        self.cap_size = surfaces.caps.n * surfaces.caps.q
        fn = ct.CDLL(str(Path(__file__).with_name('first_hit.so'))).first_hit
        def array(dtype):
            return np.ctypeslib.ndpointer(dtype=dtype, flags='C_CONTIGUOUS')
        fn.argtypes = (array('f4'),ct.c_int,array('i4'),ct.c_int,array('f8'),ct.c_double,
                       ct.c_int,ct.c_int,ct.c_uint32,array('f4'),array('u4'),array('i4'))
        fn.restype = None
        self.trace = fn

    def meshes(self, fluid):
        s = self.scene
        for src in ('jug','cup'):
            if src in s.active:
                yield ('flow',src), s.streams[src], src in s.separate, None
        if fluid.route:
            yield ('beads','pad'), s.pools, False, self.cap_size * len(fluid.route)

    def sample(self, camera, fluid, native_z, native_id):
        active = list(self.meshes(fluid))
        if not active:
            return native_z, native_id, np.empty(0, dtype=RAY)
        lookup = {part:i for i,part in camera.droplets.items()}
        pose = np.ascontiguousarray(camera.world[camera.previous], dtype=np.float64)
        depth, ids = native_z.copy(), native_id.copy()
        hit = np.full(depth.shape, -1, dtype=np.int32)
        geometry = {}
        for part,mesh,detached,size in active:
            prim = lookup[part]  # native table may change when drops separate
            points = np.ascontiguousarray(mesh.GetPointsAttr().Get(), dtype=np.float32)[:size]
            if detached:
                triangles = topology(mesh)
            else:
                if part not in self.fixed:
                    self.fixed[part] = topology(mesh)
                triangles = self.fixed[part]
            if size is not None:
                # The cap mesh has spare, zeroed slots and all-quad faces.
                # Each half of the fan array follows physical route order.
                per_cap = (self.scene.caps.q-2)*self.scene.caps.n
                halves = triangles.reshape(2,-1,3)
                triangles = halves[:,:len(fluid.route)*per_cap].reshape(-1,3)
            assert points.shape[1:] == (3,) and triangles.min() >= 0 and triangles.max() < len(points)
            self.trace(points,len(points),triangles,len(triangles),pose,camera.fx,
                       depth.shape[1],depth.shape[0],prim,depth,ids,hit)
            geometry[prim] = (points,triangles,detached)

        v,u = np.where(hit >= 0)
        result = np.empty(len(v),dtype=RAY)
        result['pixel'] = v*depth.shape[1]+u
        result['prim'],result['triangle'],result['z'] = ids[v,u],hit[v,u],depth[v,u]
        result['rtx_id'],result['rtx_z'] = native_id[v,u],native_z[v,u]
        for prim,(points,triangles,detached) in geometry.items():
            sel = result['prim'] == prim
            if not np.any(sel): continue
            verts = triangles[result['triangle'][sel]]
            result['xyz'][sel] = points[verts]
            part,src = camera.droplets[prim]
            if part == 'beads':
                result['source'][sel] = verts[:,0] // self.cap_size
            else:
                # Disconnected droplets are emitted newest first. On the
                # continuous sheet sample the advected piecewise-constant
                # field at the intersection, in the solver's world frame.
                flight = np.array([i for i,d in enumerate(fluid.drops) if d[4] == src])
                if detached:
                    result['source'][sel] = flight[::-1][verts[:,0] // self.scene.breakup.size]
                else:
                    xyz = camera.unproject(v[sel],u[sel],depth)
                    centers = np.array([fluid.drops[i][0] for i in flight])
                    near = np.argmin(np.sum((xyz[:,None]-centers)**2,axis=2),axis=1)
                    result['source'][sel] = flight[near]
        return depth, ids, result
