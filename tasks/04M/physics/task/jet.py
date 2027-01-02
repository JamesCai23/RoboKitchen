"""Register native first-hit depth to material stations on the published jet."""
import numpy as np
from . import jet_bounds


def surface_coordinate(points, arc, hit, tolerance):
    # Same wrapping quads and two end polygons as Live.publish. Include
    # the caps even when the camera looks straight down a detached strand.
    rings = np.arange(len(points)).reshape(len(arc), -1)
    a, d = rings[:-1].ravel(), rings[1:].ravel()
    b, c = np.roll(rings, -1, axis=1)[:-1].ravel(), np.roll(rings, -1, axis=1)[1:].ravel()
    def cap(indices):
        return np.column_stack((np.full(len(indices)-2, indices[0]), indices[1:-1], indices[2:]))
    triangles = np.vstack((np.c_[a,b,c], np.c_[a,c,d], cap(rings[0,::-1]), cap(rings[-1])))
    xyz = points.astype(float)[triangles]
    p, f = jet_bounds.candidates(xyz, hit, tolerance)
    x, y, z = xyz[f].transpose(1,0,2)
    e, g, h = y-x, z-x, hit[p]-x
    normal = np.cross(e,g)
    def dot(v,w):
        return np.einsum('ij,ij->i', v, w)
    area2 = np.maximum(dot(normal,normal), 1.e-36)
    u = dot(normal,np.cross(h,g))/area2
    v = dot(normal,np.cross(e,h))/area2
    weights = np.c_[1.-u-v,u,v]
    s = arc[triangles[f]//rings.shape[1]]
    uv = dot(s,weights)
    dist2 = np.where((weights >= 0.).all(axis=1), dot(normal,h)**2 / area2, np.inf)
    # Native depth may fall just off a triangle at a silhouette or a
    # nonplanar quad diagonal. Also consider the nearest points on its edges.
    for i,j in ((0,1),(1,2),(2,0)):
        edge = xyz[f,j] - xyz[f,i]
        rel = hit[p] - xyz[f,i]
        t = np.clip(dot(rel,edge)/np.maximum(dot(edge,edge),1.e-24), 0., 1.)
        delta = rel - t[:,None]*edge
        err = dot(delta,delta)
        use = err < dist2
        uv[use] = s[use,i] + t[use]*(s[use,j]-s[use,i])
        dist2[use] = err[use]
    best = np.full(len(hit),np.inf)
    np.minimum.at(best, p, dist2)
    on_surface = (dist2 == best[p]) & (dist2 <= tolerance[p]**2)
    station = np.full(len(hit),np.nan)
    station[p[on_surface]] = uv[on_surface]
    return station, np.sqrt(best)


def measure(L, eye, rays, focal_px, depth, pixels, temperature):
    """Write visible jet samples only. Unresolved samples retain zero."""
    v,u = np.nonzero(pixels & np.isfinite(depth) & (depth > 0))
    water = L.water
    if not len(u) or not water.parcels:
        return {}
    z = depth[v,u].astype(float)
    hits = eye + rays[v,u]*z[:,None]
    # A single native RGB pixel footprint, never a thermal-pixel dilation.
    station,error = surface_coordinate(L.surface_points['jet'], water.jet_arc, hits, z/focal_px)
    ok = np.isfinite(station)
    owners = np.searchsorted(water.jet_boundaries, station[ok])
    ids = np.asarray([row[4] for row in water.parcels])[owners]
    heat = np.asarray([row[3] for row in water.parcels])[owners]
    temperature[v[ok],u[ok]] = np.rint((heat+273.15)*100).astype('<u2')
    return dict(uv_birth=np.column_stack((u[ok],v[ok],ids)), residual_m=error[ok],
                unresolved=int(pixels.sum()-ok.sum()))
