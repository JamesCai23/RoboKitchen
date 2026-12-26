"""Partial fan cuts induced by native knife contact against a supported batch.

A depth field evolves from contact load and tool travel in material coordinates.
The underlying hull stays intact. No exposed interior cutting interface or
detached slice is claimed. It cannot on its own validate a physical deep cut.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from ..bodies import Part
from ..wet.utensil import Guide

KNIFE = 'ParingKnife'
N = 8
WIDTH,DEPTH,H = .043,.030,.065
CENTRES = np.array([(x,y) for x in (-.046,.046) for y in (-.101,-.034,.034,.101)])
BANDS = np.linspace(-.031,.031,13)


def layout():
    parts = [Part(f'ENWholePotato{i}',187.5,.036,H,(.92,.73,.41),'potato') for i in range(N)]
    return parts,np.c_[CENTRES,np.full(N,.5*H+.0008)]


def body(i):
    from robokitchen.english.cook.bridge.mesh import _surface
    theta = np.arange(48)*np.pi/24
    y,z = np.cos(theta),np.sin(theta)
    rings = []
    for u in np.linspace(-.998,.998,189):
        f = np.sqrt(1.-u*u)
        height = np.maximum(-H*.5,(H*.555)*f*z-H*.055)
        rings.append(np.c_[u*WIDTH+0*y,DEPTH*f*y*(.976+.014*np.sin(i+u*8.)),height])
    rings = np.asarray(rings)
    v,f = _surface(rings)
    return v,f,rings[::6,::4].reshape(-1,3)


def paint(p,index,brush=None):
    from pxr import UsdGeom
    from ..surface import upload
    raw,faces = p.original
    x,y,z = raw.T
    v = raw.copy()
    # Thermal expansion opens a crease only where the measured load has
    # irreversibly yielded the material.
    d = np.zeros_like(x)
    for offset,depth in zip(BANDS,p.kerf):
        if depth>.00001:
            d = np.maximum(d, np.exp(-((x-offset)/(.00055+.0013*p.set_frac))**2)*depth)
    top = np.clip((z+.006)/.027,0.,1.)
    v[:,2] = z-d*top
    p.xyz = v
    skin = np.tile([.925,.724,.398],(len(x),1))
    freckles = np.cos(145*x+index)*np.sin(172*y+2*index)*np.cos(38*z-index)
    skin[freckles>.68] = [.74,.385,.218]
    skin *= (1.+np.random.default_rng(882+index).normal(0,.045,len(x)))[:,None]
    slit = np.clip(d/.005,0.,1.)*top
    skin *= 1.-.42*slit[:,None]
    dye = (p.brown*.75*np.clip(.8+top*.2,0.,1.))[:,None]
    colour = np.clip(skin*(1.-dye)+[.315,.148,.05]*dye,0.,1.)
    mesh = UsdGeom.Mesh(p.color.GetAttr().GetPrim())
    rgb=colour**2.2
    if brush is not None:
        rgb=brush.colour(p,index,rgb)
    upload(mesh,v,faces,rgb)


class Contact:
    def __init__(self):
        self.depth = np.zeros((N,len(BANDS)))
        self.energy = np.zeros_like(self.depth)
        self.prev = [None]*N

    def sample(self,row,parts):
        knife = row['tools'][KNIFE]
        rotation = Rotation.from_quat(knife['quat']).as_matrix()
        edge = np.asarray(knife['xyz_m'])+rotation@np.array([.075,-.016,-.009])
        for i,(p,item) in enumerate(zip(parts,row['pieces'],strict=True)):
            mat = Rotation.from_quat(item['quat']).as_matrix()
            local = mat.T@(edge-item['xyz'])
            old = self.prev[i]
            self.prev[i] = local
            pair = '/'.join(sorted([KNIFE,p.name]))
            if old is None or pair not in row['contacts']:
                continue
            j,pt = row['contacts'][pair]
            hit = mat.T@(np.asarray(pt)-item['xyz'])
            if float((mat.T@rotation)[2,1])<.90 or hit[2]<.003 or abs(hit[1])>.026:
                continue
            band = int(abs(BANDS-local[0]).argmin())
            if abs(BANDS[band]-local[0])>.0026 or abs(hit[0]-local[0])>.004:
                continue
            # The cutting work comes from weighted tangential sliding under
            # measured normal load. A static contact has zero shearing work.
            shear = max(0.,abs(local[1]-old[1])-.0001)
            work = max(j/.05-.20,0.)*shear
            self.energy[i,band] += work
            self.depth[i,band] = min(.045,self.energy[i,band]/.60)
        engaged = self.depth>=.012
        n = engaged.sum(axis=1)
        separations = [v for mask in engaged for v in np.diff(BANDS[mask])]
        return dict(fan_count=int(sum(n>=12)),min_cuts_per_fan_count=int(n.min()),
                    min_base_mm=float((H-self.depth.max())*1000.),
                    cut_spacing_median_mm=float(np.median(separations)*1000.) if separations else 0.,
                    cut_up_count=int(sum(a and p['nz']>.9 for a,p in zip(n>=12,row['pieces']))))


def cut(t,limit=None):
    """Press across pairs using a measured pose and a single knife actuator."""
    g = Guide(t,KNIFE,.179,[-.026,0.,-.004],[.117,.019,.017],8.7)
    start,orientation = g.pos.copy(),g.rot.copy()
    g.go(t,'lift_knife',start+[0.,0.,.195])
    for ids in ((0,1),(2,3),(4,5),(6,7)):
        sign = 1. if ids[0]%4==0 else -1.
        facing = Rotation.from_euler('ZX',[90.*sign,90.],degrees=True).as_matrix()
        g.go(t,'align_knife',g.pos.copy(),facing)
        for u in BANDS[:limit]:
            mid = np.mean([t.pos(t.plan.parts[i].name) for i in ids],axis=0)
            cap = .555*H*np.sqrt(1.-(u/WIDTH)**2)-.055*H
            tip = mid + [u,0.,cap-.016]-facing@np.array([.075,-.016,-.009])
            g.go(t,'approach_cut',tip+[0.,0.,.06],duration=.58)
            g.go(t,'load_edge',tip+[0.,-.006,0.],duration=.52)
            g.go(t,'draw_edge',tip+[0.,.006,0.],duration=.44)
            g.go(t,'draw_edge',tip+[0.,-.006,0.],duration=.44)
            g.go(t,'lift_edge',tip+[0.,0.,.06],duration=.55)
        g.go(t,'clear_food',g.pos+[0.,0.,.10])
    g.go(t,'stow_knife',start+[0.,0.,.195],orientation)
    g.go(t,'stow_knife',start)
    t.wait(.8,'settle')
