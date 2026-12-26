"""Closed geometry whose footprint and colour follow each measured film state."""
from functools import lru_cache
import numpy as np


@lru_cache(maxsize=12)
def _grid(i):
    from scipy.spatial import Delaunay
    from .appearance import crumb
    from scipy.spatial import cKDTree
    # Greedy Poisson disk thinning. No integer grid or staggered row
    # survives in the sampled positions or the interpolation stencil.
    rng=np.random.default_rng(13571+i)
    radius=.939*np.sqrt(rng.random(13200))
    angle=rng.uniform(-np.pi,np.pi,len(radius))
    xy=np.c_[radius*np.cos(angle),radius*np.sin(angle)]
    candidates=cKDTree(xy).query_pairs(.020,output_type='ndarray')
    neighbours=[[] for _ in xy]
    for ia,ib in candidates:
        neighbours[ia].append(ib)
    keep=np.ones(len(xy),bool)
    for j,later in enumerate(neighbours):
        if keep[j] and later:
            keep[later]=False
    n=175
    gaps=rng.uniform(.64,1.34,n)
    a=np.cumsum(gaps)*2*np.pi/gaps.sum()
    rim_xy=np.c_[np.cos(a),np.sin(a)]
    disk=np.vstack((xy[keep],.965*rim_xy))
    m=len(disk)
    top=Delaunay(disk).simplices.copy()
    faces=[top[:,::-1],top+m]
    last=np.arange(m-n,m)
    for nxt in [np.arange(2*m+n*j,2*m+n*(j+1)) for j in range(3)]+[np.arange(2*m-n,2*m)]:
        faces.extend([np.c_[last,np.roll(last,-1),nxt],np.c_[nxt,np.roll(last,-1),np.roll(nxt,-1)]])
        last=nxt
    f=np.vstack(faces)
    xy=np.vstack([disk,disk,rim_xy*.989,rim_xy,rim_xy*.991])
    side=np.r_[np.zeros(m),np.ones(m),np.zeros(n),np.full(n,.5),np.ones(n)]
    t=np.arctan2(xy[:,1],xy[:,0])
    r=np.linalg.norm(xy,axis=1)
    # A few folded parts of the edge rise more than the intervening
    # irregular hem. No fixed lobes or repeated angular frequency.
    knots=rng.uniform(-np.pi,np.pi,31)
    scales=rng.uniform(.035,.35,len(knots))
    waves=np.exp((np.cos(t[:,None]-knots)-1.)/scales**2)
    lip=waves@rng.normal(size=len(knots))
    lip-=lip.mean()
    lip/=max(1.,abs(lip).max())
    lift=waves@rng.uniform(.1,.9,len(knots))
    lift=lift/lift.max()
    xy*=1.+(.036*lip*r**3)[:,None]
    rough,pigment_factor=crumb(i,xy[:,0],xy[:,1],side)
    z=(.5-np.power(.5-side,2)*.09)*(side*2.-1.)
    v=np.c_[xy,z]
    rim=r**10*(.10+.96*lift)
    return v,f,side,rim,rough,pigment_factor


def surface(i,film,upper_exposed=True):
    grid,tri,side,rim,rough,factor=_grid(i)
    v=grid.copy()
    v[:,:2]*=.061*film.wet**.5
    h=film.height
    v[:,2]=-.002 + h*(.5+grid[:,2])
    set_frac=film.set_frac
    v[:,2]+=.00034*set_frac*rough*(2.*side-1.)
    # Drying causes the free rim to curl towards the exposed face. Impose
    # no curl where another pancake is resting on it.
    turned=film.side_s[1]>0.
    v[:,2]+=float(upper_exposed)*(.0026 if not turned else -.0026)*rim*set_frac
    if turned:
        v[:,2]+=.004-h
    temp=film.temp[0]+side*(film.temp[1]-film.temp[0])
    brown=film.brown[0]+side*(film.brown[1]-film.brown[0])
    from .appearance import tint
    return v,tri,tint(brown,set_frac,rim,rough,factor),temp


def draw(plan,t):
    from pxr import UsdGeom
    from ..surface import upload
    from .batter import BASE,name,pulse
    for i,part in enumerate(plan.parts[BASE:]):
        f=plan.process.films[i]
        free=all(pulse(t.row,name(i),p.name)<1.e-9 for p in plan.parts[BASE+i+1:])
        # Geometry belongs to the moving actor. Only its local shape and
        # pigment invalidate mesh data. Temperature is sampled every frame.
        shape=(free,f.wet,f.height,f.set_frac,f.side_s[1]>0.)
        dye=(f.set_frac,*f.brown)
        if getattr(part,'skin_state',None)==(shape,dye):
            side=_grid(i)[2]
            part.field=f.temp[0]+side*(f.temp[1]-f.temp[0])
            continue
        v,tri,rgb,field=surface(i,f,free)
        mesh=UsdGeom.Mesh(t.k.stage.GetPrimAtPath('/World/'+part.name+'/surface'))
        if not hasattr(part,'skin_state'):
            upload(mesh,v,tri,rgb)
        else:
            # Each deposited film reuses its own fixed topology. Writing
            # invariant face indices every frame triggers a Hydra rebuild.
            from ..bodies import vectors
            if shape!=part.skin_state[0]:
                mesh.CreatePointsAttr().Set(vectors(v))
                mesh.CreateExtentAttr().Set(vectors([v.min(0),v.max(0)]))
                mesh.CreateNormalsAttr().Set(vectors(normals(v,tri)))
            if dye!=part.skin_state[1]:
                mesh.CreateDisplayColorAttr().Set(vectors(rgb))
        part.skin_state=(shape,dye)
        part.xyz=v
        part.field=field


def normals(v,tri):
    """Same corner-major order as surface.upload, using weighted sums."""
    a,b,c=v[tri].transpose(1,0,2)
    fn=np.cross(b-a,c-a)
    index=tri.T.ravel()
    n=np.stack([np.bincount(index,weights=np.tile(f,3),minlength=len(v)) for f in fn.T],axis=1)
    n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1.e-15)
    return n
