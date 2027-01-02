"""Signed closest points on the authored USD triangle collision surfaces."""
import math
import numpy as np


def _triangles(mesh, vertices):
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    ids = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    first = np.cumsum(counts) - counts
    # Preserve the USD quad diagonal. Folded sheet end caps can be concave,
    # so a fan across one of those polygons would fill part of the opening.
    faces = [ids[first[counts <= 4, None] + [0, 1, 2]],
             ids[first[counts == 4, None] + [0, 2, 3]]]
    for offset, count in zip(first[counts > 4], counts[counts > 4]):
        from mapbox_earcut import triangulate_float64
        ring = ids[offset:offset+count]
        p = vertices[ring] - vertices[ring[0]]
        area = np.cross(p, np.roll(p, -1, axis=0)).sum(axis=0)
        axis = np.argmax(abs(area))
        xy = np.ascontiguousarray(p[:, [(axis+1) % 3, (axis+2) % 3]])
        tri = triangulate_float64(xy, np.array([count], dtype='uint32')).reshape(-1, 3)
        faces.append(ring[tri if area[axis] > 0 else tri[:, ::-1]])
    return np.vstack(faces)


def _dot(a, b):
    return np.einsum('...i,...i->...', a, b)


class MeshSurface:
    """Cache in world coordinates for fixed parts, rigid-local for moving ones."""
    def __init__(self, mesh, vertices):
        self.bounds = vertices.min(0), vertices.max(0)
        ids = _triangles(mesh, vertices)
        xyz = vertices[ids]
        area = np.cross(xyz[:, 1]-xyz[:, 0], xyz[:, 2]-xyz[:, 0])
        size = np.linalg.norm(area, axis=1)
        keep = size > 1.e-18
        if not keep.any():
            raise ValueError(f'Empty collision surface {mesh.GetPath()}')
        self.xyz = xyz[keep]
        self.normal = area[keep] / size[keep, None]
        # Orient the boundary of a closed pressing independently of its
        # authored winding. An open sheet has two accessible sides.
        edges = np.stack((ids[keep], np.roll(ids[keep], -1, axis=1)), axis=2)
        _, counts = np.unique(np.sort(edges.reshape(-1, 2), axis=1), axis=0, return_counts=True)
        self.closed = bool(np.all(counts == 2))
        if self.closed and _dot(self.xyz[:, 0]-vertices[0], area[keep]).sum() < 0:
            self.normal *= -1
        self.edges = np.roll(self.xyz, -1, axis=1) - self.xyz
        self.length2 = _dot(self.edges, self.edges)
        self.inward = np.cross(area[keep, None, :], self.edges)

    def __call__(self, p):
        # A projection inside a triangle wins over its edges. Outside, test
        # all three bounded segments including their endpoints.
        offset = p - self.xyz
        inside = (_dot(self.inward, offset) >= 0.).all(axis=1)
        height = _dot(self.normal, offset[:, 0])
        t = np.clip(_dot(offset, self.edges) / self.length2, 0., 1.)
        delta = offset - t[:, :, None] * self.edges
        dist2 = _dot(delta, delta)
        edge = dist2.argmin(axis=1)
        rows = np.arange(len(edge))
        best = np.where(inside, height**2, dist2[rows, edge])
        j = best.argmin()
        d = height[j]*self.normal[j] if inside[j] else delta[j, edge[j]]
        distance = math.hypot(*d)
        if distance < 1.e-12:
            # At exact contact there is no separation vector. Use the
            # incident face normals, never the incoming sweep direction.
            normal = self.normal[best < 1.e-24].sum(0)
            length = math.hypot(*normal)
            return 0., normal/length if length else self.normal[j]
        if self.closed and np.all(p >= self.bounds[0]) and np.all(p <= self.bounds[1]):
            # Solid angle distinguishes the solid from the aperture of a
            # gasket, even when the closest feature is a shared vertex.
            a, b, c = (-offset / np.linalg.norm(offset, axis=2, keepdims=True)).transpose(1, 0, 2)
            angle = np.arctan2(_dot(a, np.cross(b, c)), 1.+_dot(a, b)+_dot(b, c)+_dot(c, a))
            if abs(angle.sum()) > math.pi:
                distance = -distance
        return distance, d / distance
