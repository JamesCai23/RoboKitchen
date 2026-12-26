"""03C2 local geometry and albedo. No image overlays or task-dependent colours."""
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import Delaunay

from ..bodies import vectors
from ..surface import upload
from . import toast_loaf as s
from .fry_dip import LIMIT


def superellipse(xy):
    return np.sum(abs(xy)**12,axis=1)**(1./12.)


def crumb(i):
    """A rounded, trimmed bread sheet with irregular alveoli and a closed rim.

    Both faces and the torn sides share their boundary vertices. Convex
    collision envelopes are unchanged. The largest pores depress the surface.
    """
    rng=np.random.default_rng(5600+i)
    n=132
    t=np.arange(n)*(2*np.pi/n)
    d=np.c_[np.cos(t),np.sin(t)]
    d/=superellipse(d)[:,None]
    side=np.r_[0.,.012,np.linspace(.042,.958,14),.988,1.]
    scale=np.r_[.955,.984,np.full(len(side)-4,.996),.984,.955]
    xy=d[None,:,:]*scale[:,None,None]
    xy[2:-2]+=rng.normal(0.,.0032,xy[2:-2].shape).clip(-.008,.008)
    xyz=np.concatenate([xy,np.tile(side[:,None,None],(1,n,1))],axis=-1)
    verts=[xyz.reshape(-1,3)]
    a=np.arange(n*(len(side)-1))
    b=np.where(a%n==n-1,a+1-n,a+1)
    faces=[np.c_[a,b,b+n],np.c_[a,b+n,a+n]]
    for top in range(2):
        # The interior points are disordered, including along the four corners.
        w=43
        uv=(np.indices((w,w)).reshape(2,-1).T+rng.uniform(.055,.945,(w*w,2)))/w*1.86-.93
        uv=uv[superellipse(uv)<.935]
        boundary=xy[-1 if top else 0]
        tri=Delaunay(np.vstack((boundary,uv))).simplices
        mapping=np.r_[np.arange(n)+(len(side)-1)*top*n,np.arange(len(uv))+sum(map(len,verts))]
        faces.append(mapping[tri if top else tri[:,::-1]])
        verts.append(np.c_[uv,np.full(len(uv),top)])
    unit=np.vstack(verts)
    faces=np.vstack(faces)
    rad=superellipse(unit[:,:2])
    z=unit[:,2]
    def field(k):
        grid=rng.standard_normal((k,k,max(4,k//2)))
        coords=(.5*unit+[.5,.5,0.]).T*(np.array(grid.shape)[:,None]-1)
        return map_coordinates(grid,coords,order=1,mode='nearest')
    grain=rng.normal(0.,1.,len(z))
    cloud=field(8)
    rough=field(20)
    pore=np.clip((grain+.42*rough-1.16)*.81,0.,1.)
    # The visual surface lies within 0.65 mm of the physical contact face.
    v=(unit-[0.,0.,.5])*[s.XY/2,s.XY/2,s.H]
    h=(.00013*cloud+.000088*rough-.00042*pore).clip(-.00065,.00031)
    v[:,2]+=h*(2*z-1)*np.clip((.97-rad)*25,0.,1.)
    v[:,:2]*=1.-(.011*pore*np.clip((rad-.96)*33.,0.,1.))[:,None]
    value=(.977+.029*cloud+.044*rough-.172*pore)
    tint=np.clip(value[:,None]*[.998,.939,.814],0.,1.)
    edge=np.clip((rad-.776)*4.4,0.,1.)
    spots=1.+.38*cloud+.35*rough+.077*grain+.61*edge
    return v,faces,tint,z,spots.clip(.16,2.8)


def install(stage,p,i):
    from pxr import UsdGeom
    p.xyz,faces,p.tint,z,p.rough=crumb(i)
    p.outer=0 if i<4 else 1
    p.depth=z if not p.outer else 1.-z
    p.side=(z+p.outer)*.5
    mesh=UsdGeom.Mesh(stage.GetPrimAtPath('/World/'+p.name+'/surface'))
    upload(mesh,p.xyz,faces,p.tint**2.2)
    p.color=mesh.CreateDisplayColorPrimvar('vertex')


def albedo(p,f):
    """Translate the local exposed-face coating and pigment into reflectance.

    The two faces and centre keep their measured thermal states. Colour
    texture varies with local porosity without altering the sensor field.
    """
    j=p.outer
    saturation=1.-.72*p.depth
    wet=np.clip(f.egg_g[j]/LIMIT*saturation,0.,1.)[:,None]
    gold=np.array([.994,.725,.122])
    base=p.tint*(1.-.86*wet)+gold*.86*wet
    stain=-np.expm1(-np.maximum(0.,f.pigment[j])*3.85*p.rough*(1.-.42*p.depth))
    toasted=base*(1.-stain[:,None])+np.array([.427,.161,.045])*stain[:,None]
    return np.clip(toasted,0.,1.)**2.2


def paint(parts,heat):
    for p,f in zip(parts,heat,strict=True):
        p.field=f.C[p.outer]*(1.-p.depth)+f.C[2]*p.depth
        p.color.Set(vectors(albedo(p,f)))


def spreader(stage,usd):
    """Pressure-loaded peanut applicator. Rated 64 g in a 63.5 ml chamber."""
    from pxr import UsdGeom
    from .kitchen import cylinder,loft
    from ..couscous.shape import solid,box
    from robokitchen.english.cook.bridge.native import _hull
    steel=(.51,.546,.551)
    face=box([0.,0.,0.],[.025,.029,.006])
    stem=cylinder(.007,.003,.017)
    barrel=cylinder(.020,.017,.089)
    obj,_=solid(stage,s.SPATULA,s.PARK,s.TARE+s.LOAD,[face,stem,barrel],
        [steel,steel,(.19,.061,.017)],(0.,0.,.046),(.000132,.000139,.000041),usd)
    pieces=[_hull(face),loft([(.006,.003),(.007,.005),(.007,.013),(.011,.017)]),
            loft([(.012,.017),(.018,.018),(.020,.021),(.020,.025),(.0197,.026),
                  (.0197,.078),(.020,.079),(.020,.083),(.0188,.084),(.0188,.086),
                  (.018,.088),(.012,.089)])]
    v=np.vstack([m for m,_ in pieces])
    faces=np.vstack([f+sum(len(m) for m,_ in pieces[:j]) for j,(_,f) in enumerate(pieces)])
    color=np.tile(steel,(len(v),1))
    color[v[:,2]>.018]=[.044,.217,.206]
    color[(v[:,2]>.025)&(v[:,2]<.079)]=[.541,.238,.052]
    color[(v[:,2]>=.086)]=steel
    upload(UsdGeom.Mesh(obj.GetChild('surface')),v,faces,color)


def crust(stage,p,i):
    """The baked perimeter stays attached to each recovered strip."""
    from pxr import UsdGeom
    from robokitchen.english.cook.bridge.mesh import _surface
    rng=np.random.default_rng(9400+i)
    w,h=s.HALF[i]
    n=34
    t=np.arange(n)*(2*np.pi/n)
    contour=np.c_[np.cos(t),np.sin(t)]
    contour/=np.sum(abs(contour)**6,axis=1,keepdims=True)**(1./6.)
    length=max(w,h)
    u=np.r_[-1.,np.linspace(-.995,.995,round(length*830)),1.]
    radius=np.minimum(1.,1.-.12*(abs(u)>.995))
    xx=np.tile(u[:,None],(1,n))*length
    yy,zz=(contour[None,:,:]*radius[:,None,None]*[min(w,h),s.H/2]).transpose(2,0,1)
    v,f=_surface(np.stack((xx,yy,zz) if w>h else (-yy,xx,zz),axis=2))
    light=rng.normal(0.,.064,len(v))
    short=(v[:,1] if w>h else v[:,0])*(-1. if i%2==0 else 1.)
    baked=np.clip(.28+short/.005+2.2*(abs(v[:,2])/s.H)**2,0.,1.)[:,None]
    color=np.clip(([.942,.844,.674]*(1.-baked)+[.716,.383,.095]*baked)*(1.+light[:,None]),0.,1.)**2.2
    upload(UsdGeom.Mesh(stage.GetPrimAtPath('/World/'+p.name+'/surface')),v,f,color)
    p.xyz=v


def milk(track,depth):
    """Split the landed dose into a porous fraction and a visible viscous trail.

    A broad spread wets up to 4 mm of effective pore depth. The remaining
    glaze follows actual nozzle impacts. This is a rendering closure only.
    Integrate on triangle areas to retain each measured charge in ml.
    """
    x=np.linspace(-.030,.030,68)
    step=x[1]-x[0]
    u,v=np.meshgrid(x,x)
    film=np.zeros_like(u)
    for x0,y0,ml in track:
        k=np.exp(-((u-x0)**2+(v-y0)**2)/.000017)
        film+=ml*1.e-6*k/(k.sum()*step**2)
    # Approximate the fraction permeating the bread surface rather than
    # making a 3 cm tall ridge when the tip pauses. No liquid is created.
    dose=sum(c for _,_,c in track)
    absorbed=min(.73*dose,4.e-3*1.e6*.060**2)
    visible=(dose-absorbed)*1.e-6
    h=-np.expm1(-film/.013)
    grid=np.arange(h.size).reshape(h.shape)
    a,b,c,d=[z.ravel() for z in [grid[:-1,:-1],grid[1:,:-1],grid[1:,1:],grid[:-1,1:]]]
    faces=np.vstack([np.c_[a,b,c],np.c_[a,c,d]])
    faces=faces[h.ravel()[faces].min(axis=1)>.009]
    if not len(faces):
        return None
    ids,ix=np.unique(faces,return_inverse=True)
    ix=ix.reshape(-1,3)
    weights=h.ravel()[ids]
    norm=weights[ix].sum()*step**2/6.
    # Broaden a stationary discharge before it builds an implausible column.
    if visible/norm>.008:
        from scipy.ndimage import gaussian_filter
        h=gaussian_filter(h,8.0)
        h+=.14
        grid_faces=np.vstack([np.c_[a,b,c],np.c_[a,c,d]])
        ids=np.arange(h.size)
        weights=h.ravel()
        ix=grid_faces
        norm=weights[ix].sum()*step**2/6.
    z=weights*visible/norm
    points=np.c_[u.ravel()[ids],v.ravel()[ids],-depth-z]
    tint=np.array([.997,.897,.631])*(.91+.09*weights[:,None])
    return points,ix,tint,absorbed
