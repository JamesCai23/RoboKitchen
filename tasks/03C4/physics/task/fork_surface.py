"""03C4 cut ends and exposed myosepta. All positions are body-local metres."""
import numpy as np


def fork_view(h):
    # Look along the near shoulder into the slit, clear of the upright handle.
    # Track the same material location during approach, rocking and withdrawal.
    fish = max(h.kitchen.fish, key=lambda f: f.top[..., 2].max())
    i, j, _ = fish.summary()['probe_uvw_index']
    seam = fish.cut.edges[max(1, j)]
    point = fish.cut.xyz(np.asarray((i + .5) / fish.shape[0]),
                         np.asarray(seam), np.asarray(1.))
    point[0] -= np.clip(point[0], -.0045, .0045)
    target = h.world(fish.key, point + [0., -.003, -.004])
    # Roll to a second, steeper inspection angle while the fork is carried
    # away. Use actual handle travel, so the first view is held during rocking.
    travel=np.linalg.norm((h.get('fork')-target)[:2])
    swing=np.clip((travel-.042)/.145,0.,1.)
    angle=np.deg2rad(39.+32.*swing*swing*(3.-2.*swing))
    offset = h.R(fish.key) @ (.143*np.array([-.575*np.cos(angle), -.818*np.cos(angle), np.sin(angle)]))
    return target, offset, 57.


def exposed_fibres(f, mesh, shift, emitted=None, *, pigmented=False):
    """Refine the existing two walls before grain attachment and ray registration.

    Shift is the signed half-opening already interpolated from Fillet.pry.
    Leave the y separation, topology, temperature and force response unchanged.
    """
    from .fibrils import flesh,direction
    if not pigmented:flesh(f,mesh,emitted)
    if not f.gap.any() or not f.work.any():
        return
    if emitted is None:
        ids = np.flatnonzero(np.abs(shift) > 2.e-6)
    else:
        ids = emitted[np.abs(shift[emitted]) > 2.e-6]
    if not len(ids):
        return
    # Interpolate the coagulated fraction on the vertex's own flake. Mixing
    # temperature or set across the newly exposed plane would hide a cold side.
    weights = f.coefficients[ids, :8].reshape(-1, 4, 2).sum(axis=2)
    cell = f.lookup[ids, 12:16]
    cooked = np.sum(f.set.ravel()[cell] * weights, axis=1)
    dry = np.sum(f.dry.ravel()[cell] * weights, axis=1)
    delta = shift[ids]
    # Width of the peeled lip measured from the actual opened interface.
    t = np.where(delta > 0., f.local[ids], 1. - f.local[ids])
    width = f.cut.length * np.diff(f.cut.edges)[mesh.block[ids]]
    u, v, w = mesh.uvw[ids].T
    flow = f.cut.fan(u, v, w)
    strand = f.cut.strand(u, v, w)
    bands = .5 + .5 * np.sin(strand * .71 + 1.13 * flow)
    fine = (.5 + .5 * np.cos(strand + .65 * flow)) ** 3
    lip = np.exp(-(t * width / (.0013 + .0011 * bands)) ** 2)
    peel = cooked ** 2 * lip * (-np.expm1(-np.abs(delta) / .00048))
    # Irregular upturned fibre ends. Taper into the unbroken sheet with depth.
    # One edge lifts more as its opposing face is exposed. No added solids.
    bend = np.where(delta > 0., .52, .19) + .17 * bands + .12 * fine
    mesh.xyz[ids, 2] += np.abs(delta) * peel * bend * w ** 3
    # Fresh moist flesh between the pale protein bundles retains pink grain.
    strand_white = np.clip(.49 + .32 * bands + .19 * fine + .08 * flow, 0., 1.)
    # The interior's water reservoir drives refractive shimmer and rose
    # transmission. Dry sheets scatter more white light and lose specular sheen.
    moist=np.clip(1.-dry,0.,1.)
    thin,clump,striation=direction(f.cut,u,v,w)
    strands=np.clip(.40*thin+.52*clump+.36*striation+.15*strand_white-.16,0.,1.)
    fresh = np.array([.70, .133, .058]) + strands[:,None] * [.30, .60, .57]
    fresh += (1.-moist[:, None]) * (1. - fresh) * .19
    mesh.rgb[ids] += peel[:, None] * (fresh - mesh.rgb[ids])
    mesh.rough[ids] += peel * (.064 + .24 * dry + .077 * thin - mesh.rough[ids])


class KnifeRim:
    """Blend normals only across the original cut rim, as in plate24.

    Distances follow each portion. Exclude hidden paired walls from the
    neighbourhood so no normal can bridge an opened myoseptum.
    """
    def __init__(self, f):
        from scipy.spatial import cKDTree
        m = f.base
        u, v, w = m.uvw.T
        cut = f.cut
        edge = np.minimum(np.minimum(u, 1. - u) * cut.width,
                          np.minimum(w, 1. - w) * cut.height)
        radius = np.hypot(edge, np.minimum(v, 1. - v) * cut.length)
        outside = np.unique(m.face[~f.inside])
        self.ids = outside[radius[outside] < .0026]
        shell = outside[radius[outside] < .0055]
        _, unique = np.unique(np.rint(m.xyz[shell] * 1.e6), axis=0, return_index=True)
        shell = shell[unique]
        dist, k = cKDTree(m.xyz[shell]).query(m.xyz[self.ids], k=16)
        self.source = shell[k]
        self.alpha = (.81 * np.exp(-.5 * (radius[self.ids] / .00108) ** 2))[:, None]
        weights = np.exp(-.5 * (dist / .00106) ** 2)
        weights[dist > .0026] = 0.
        self.weights = (weights / weights.sum(axis=1, keepdims=True)).astype('f4')

    def apply(self, normals):
        avg = np.einsum('ij,ijk->ik', self.weights, normals[self.source])
        n = normals[self.ids] * (1. - self.alpha) + self.alpha * avg
        normals[self.ids] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1.e-10)

def lip_profile(f):
    """Static factors of exposed_fibres, including both possible peel directions."""
    from .fibrils import direction
    u,v,w=f.base.uvw.T
    flow=f.cut.fan(u,v,w)
    strand=f.cut.strand(u,v,w)
    bands=.5+.5*np.sin(strand*.71+1.13*flow)
    fine=(.5+.5*np.cos(strand+.65*flow))**3
    width=f.cut.length*np.diff(f.cut.edges)[f.base.block]
    def lip(t):return np.exp(-(t*width/(.0013+.0011*bands))**2)
    white=np.clip(.49+.32*bands+.19*fine+.08*flow,0.,1.)
    thin,clump,striation=direction(f.cut,u,v,w)
    strands=np.clip(.40*thin+.52*clump+.36*striation+.15*white-.16,0.,1.)
    return np.column_stack((lip(f.local),lip(1.-f.local),
        (.52+.17*bands+.12*fine)*w**3,(.19+.17*bands+.12*fine)*w**3,strands,thin))
