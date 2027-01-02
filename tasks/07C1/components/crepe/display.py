"""Single writer for dynamic visual attributes in /World/Recipe.

The stage and all mesh references belong to one episode. PhysX writes body
transforms only. Never cache a pose, temperature field, or collider attribute.
"""
from pxr import Gf, Vt
import numpy as np


def points(v):
    return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(v, np.float32).reshape(-1, 3))


def integers(v):
    return Vt.IntArray.FromNumpy(np.ascontiguousarray(v, np.int32).reshape(-1))


class Display:
    def __init__(self):
        self.paths = {}
        self.visibility = {}
        self.previous = {}
        self.vertex = set()
        self.topology = {}
        self.constant = set()

    def show(self, mesh, visible):
        key = id(mesh)
        path = self.paths.get(key)
        if path is None:
            path = self.paths[key] = str(mesh.GetPath())
        if self.visibility.get(path) == visible:
            return
        token = 'inherited' if visible else 'invisible'
        mesh.GetVisibilityAttr().Set(token)
        self.visibility[path] = visible

    def put(self, mesh, kind, attr, value):
        # Compare in the actual authored type. No tolerance on movement,
        # skin, film indices, normals, colours or any other sensor input.
        key = (id(mesh), kind)
        prior = self.previous.get(key)
        if prior is not None and prior == value:
            return
        attr.Set(value)
        self.previous[key] = value

    def geometry(self, mesh, v):
        self.put(mesh, 'xyz', mesh.GetPointsAttr(), points(v))

    def color(self, mesh, v):
        if id(mesh) not in self.vertex:
            mesh.GetDisplayColorPrimvar().SetInterpolation('vertex')
            self.vertex.add(id(mesh))
        self.put(mesh, 'color', mesh.GetDisplayColorAttr(), points(v))

    def roughness(self, mesh, attr, v):
        self.put(mesh, 'roughness', attr,
                 Vt.FloatArray.FromNumpy(np.ascontiguousarray(v, np.float32).ravel()))

    def tint(self, mesh, rgb):
        if id(mesh) not in self.constant:
            mesh.CreateDisplayColorAttr().Set([Gf.Vec3f(*rgb)])
            self.constant.add(id(mesh))

    def flow(self, mesh, centers, radii, white=False):
        # The two native winding orders differ. Preserve the original
        # angular sampling, seam, counts and triangle/quad indices.
        n = len(centers)
        pts = np.asarray(centers)[:, None, :] + np.asarray(radii)[:, None, None] * CIRCLE
        self.geometry(mesh, pts)
        if self.topology.get(id(mesh)) != n:
            i = np.arange((n-1)*16, dtype=np.int32)
            j = i + 1
            j[15::16] -= 16
            f = np.column_stack((i, i+16, j+16, j) if white else (i, j, j+16, i+16))
            mesh.GetFaceVertexCountsAttr().Set(integers(np.full(len(i), 4, dtype=np.int32)))
            mesh.GetFaceVertexIndicesAttr().Set(integers(f))
            self.topology[id(mesh)] = n
        self.show(mesh, True)


theta = np.arange(16) * np.pi / 8.
CIRCLE = np.stack((np.cos(theta), np.sin(theta), theta*0), axis=1)
