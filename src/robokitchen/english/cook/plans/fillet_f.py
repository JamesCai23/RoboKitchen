"""Independent 03C4 F display study. Same contact hull and measured state as D.

The physical carrier and thermal constitutive laws remain external. Material
coordinates populate the end cuts, side faces and underside with actual mesh
vertices. No image or scene plane is pasted onto the geometry. The appearance
change uses the oil film, measured shell set, moisture loss, opacity, browning
and local fork seam. This module never commands a body or edits scoring data.
"""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree
from . import fillet_surface as old
from .fillet_finish import advance as advance

REFERENCE_SECONDS=(6.8,10.1,13.5,20.3,23.6,27.,30.4)
DIMS=(47,171,31)


def lattice(i):
    """One closed shell with shared edge vertices and short, varied diagonals."""
    ids=np.full(DIMS,-1,np.int32)
    for axis in range(3):
        for side in (0,-1):
            idx=[slice(None)]*3
            idx[axis]=side
            ids[tuple(idx)]=1
    u=np.argwhere(ids==1)
    ids[tuple(u.T)]=np.arange(len(u))
    rng=np.random.default_rng(28053+i)
    cells=[]
    for axis in range(3):
        for side in (0,-1):
            m=ids.take(side,axis=axis)
            if axis==1:
                m=m.T
            ring=np.stack([m[:-1,:-1],m[1:,:-1],m[1:,1:],m[:-1,1:]],axis=-1).reshape(-1,4)
            if side==0:
                ring=ring[:,::-1]
            pick=rng.random(len(ring))>.5
            ring[pick]=np.roll(ring[pick],1,axis=1)
            cells.extend((ring[:,[0,1,2]],ring[:,[0,2,3]]))
    q=u.astype(float)
    # Vary the two tangent coordinates, never the common outer coordinate.
    q+=rng.uniform(-.197,.197,q.shape)*((u>0)&(u<np.asarray(DIMS)-1))
    q=2.*q/(np.asarray(DIMS)-1)-1.
    # A millimetric bevel rolls across the shoulders, including triple corners.
    radius=np.array([.185,.041,.246])
    w=(np.abs(q)+radius-1.).clip(0.)/radius
    s=1./np.maximum(1.,np.linalg.norm(w,axis=1))
    q+=np.sign(q)*radius*w*(s[:,None]-1.)
    return q,np.vstack(cells)


def mesh(i):
    """Portray the tapered curved belly while preserving the original C collision."""
    local,tri=lattice(i)
    u,v,w=local.T
    h=(w+1.)*.5
    a=old.LENGTH[i]*.5
    width,offset,thick=old.belly(i,v)
    # Preserve the reference's hand-cut bias and a narrower shoulder on one
    # side. The across-height drift makes the section visibly oblique.
    sign=(-1.,1.,1.,-1.)[i]
    negative=np.maximum(-v,0.)**6
    positive=np.maximum(v,0.)**4
    x=offset+width*u*(1.-.089*np.abs(v)**24-.042*(h-.33)**2)
    x+=.00095*sign*(h-.32)+.00034*np.sin(12.*v+2.7*h+i)*u
    x+=.00019*np.sin(31.*v+6.*h+.7*i)*u
    y=a*v+u*([.006,-.0025,.0028,.005][i]*negative+.0021*positive)
    y+=np.abs(v)**10*(.00056*np.sin(5.9*u+.8*i)-.0006*np.cos(3.1*u+i)
                       +.0017*sign*(h-.43)+.0011*v*(1.-u*u))
    # Curved crown and a thigh that thins toward the tail. The underside
    # remains at the support level and cannot sag into the ceramic carrier.
    crown=1.018-.063*u*u-.028*sign*u-.052*np.abs(u)**8-.079*abs(v)**19
    crown+=.018*np.cos(8.2*v+2.3*u+.58*i)+.009*np.sin(22.*v-4.*u+i)
    z=thick*h*crown-.015
    wave=.00013*np.sin(26.*v+7.*h+2*u+i)+.00008*np.sin(127.*v-11.*u+3*h+.7*i)
    groove=old.septa(i,x,y)
    z+=np.clip((h-.58)/.35,0.,1.)*(wave-.00029*groove)
    p=np.column_stack([x,y,z])
    _,_,proxy=old.shape(i)
    return p,tri,proxy


def fields(p,i):
    """Fillet-local fibres, fat, seasoning and roughness on all cut surfaces."""
    xyz=p.original[0]
    x,y,z=xyz.T
    v=y/(.5*old.LENGTH[i])
    width,offset,thick=old.belly(i,np.clip(v,-1.,1.))
    u=(x-offset)/width
    h=np.clip((z+.015)/thick,0.,1.)
    p.upper=np.clip((h-.755)/.154,0.,1.)
    face=np.clip((np.abs(v)-.928)/.045,0.,1.)
    side=np.clip((np.abs(u)-.81)/.143,0.,1.)
    sign=(-1.,1.,1.,-1.)[i]
    depth=(1.-h)*thick
    # Sweep oblique muscle partitions through the actual thickness. On the
    # end cuts, a second family bends around an off-centre myotome.
    shell=old.septa(i,x+depth*.35*sign,y-.67*depth)
    arc=(z+.0052*sign*u+.0028*u*u+.0021*np.sin(3.7*u+4.9*h+i)
         +.00057*np.sin(16.*u+5.1*h+1.4*i))
    end_phase=arc/(.0083+.00035*i)
    end_septa=np.exp(-((end_phase-np.rint(end_phase))/.098)**2)
    s=(y+.0096*sign*u+.0019*np.cos(6.1*v-3.8*u+i)-.7*depth)/.0108
    s+=.126*np.sin(11.*v+1.7*u+i)
    mid=np.exp(-((s-np.rint(s))/.064)**2)*np.exp(-(v/.59)**4)
    longitudinal=.52*shell+.29*np.maximum(mid,.6*shell)
    fat=(1.-face)*np.maximum(longitudinal,.28*mid)+face*(.53*end_septa+.14*shell)
    fatigue=.81+.113*np.cos(202.*y+165.*x+5.2*h+i)+.084*np.sin(107.*y-216.*x+i)
    fat=np.clip(fat*fatigue,0.,1.)
    p.fibre=contour=(.44+.56*p.upper+.13*face*(1.-p.upper))*fat+.084*(1.-p.upper)*mid
    rng=np.random.default_rng(15331+i)
    # Separate short grain from larger marbled areas along the cut.
    coarse=(.51*np.sin(151.*x-109.*y+168.*z+.77*i)+.27*np.cos(286.*y+76.*z+i)
            +.22*np.sin(131.*y-123.*x-269.*z+i))
    short=.52*np.cos(792.*y+553.*x-310.*z+i)+.48*np.sin(679.*x-1360.*z+453.*y+i)
    p.fleck=.59*coarse+.23*short+.18*rng.normal(size=len(h))
    core=np.clip(.71+.18*p.fleck+.055*sign*u-.09*v-.047*side,.3,1.)
    raw=np.c_[.932+.036*core,.34+.095*core,.147+.078*core]
    raw+=p.fleck[:,None]*[.07,.09,.06]
    raw+=(.93*contour)[:,None]*([.995,.861,.793]-raw)
    line=np.exp(-((h-.14-.028*coarse)/.094)**2)*side
    raw+=(.29*line)[:,None]*([.76,.368,.225]-raw)
    # Staggered pale streaks on a moist loin. Do not stretch a single pale
    # rim vertex across an otherwise empty front polygon.
    p.raw=raw
    hot=np.c_[.916+.064*core,.523+.107*core,.376+.112*core]
    hot+=p.fleck[:,None]*[.073,.082,.074]
    hot+=(.68*contour)[:,None]*([.998,.887,.801]-hot)
    hot+=(.10*line)[:,None]*([.921,.63,.539]-hot)
    p.hot=hot
    pockets=np.clip((.42+.60*p.fleck+.25*np.sin(280.*y+109.*x+i))**2,0.,1.)
    rim=np.exp(-((h-.784-.081*coarse)/.137)**2)*np.maximum(side,.68*face)
    p.fringe=np.clip((.77*rim+.27*contour+.34*line)*pockets,0.,1.)
    p.ridge=(.00059*(.59*coarse+.41*short)-.00047*contour)*p.upper
    p.glaze=np.clip(.65+.31*p.fleck-.065*line,0.,1.)*p.upper
    p.regions=np.clip(((v+1.)*6).astype(int),0,11)
    p.exposed=(p.upper>.36)&(abs(v)<.95)
    # Pepper and salt each occupy small, irregular patches. Existing measured
    # longitudinal brush bins gate their appearance.
    def spots(count,ranges):
        center=np.column_stack([np.clip(rng.normal(0.,.008,count),-.016,.016),rng.uniform(-.063,.063,count)])
        distance,j=cKDTree(center).query(xyz[:,:2])
        radius=rng.uniform(*ranges,size=count)[j]
        return np.clip((1.22-distance/radius)*1.62,0.,1.)
    p.pepper_amount=spots(135,(.00042,.00101))
    p.salt_amount=spots(112,(.00032,.00082))
    p.scorch=(.45+.45*p.upper+.16*np.maximum(side,face)
              +.24*short+.11*coarse-.14*contour)
    p.shell_set=p.fork_seen=0.
    p.fork_at=None
    p.cached=None


def prepare(stage,root,p,i):
    old.prepare(stage,root,p,i)
    fields(p,i)


def appearance(p):
    """Display only. Every irreversible response reads existing measurements."""
    v,faces=p.original
    xyz=v.copy()
    wet=p.film[p.regions]&p.exposed
    set_at_surface=p.shell_set*(.39+.29*p.upper)
    set_at_core=p.opacity*(.61-.29*p.upper)
    steam=min(1.,p.vapor/(.012*p.grams))
    white=p.fringe*p.shell_set*(.21+.35*p.opacity+.44*steam)
    rgb=p.raw+(set_at_surface+set_at_core)[:,None]*(p.hot-p.raw)
    rgb+=white[:,None]*([1.,.922,.833]-rgb)
    rgb*=1.-(wet*p.glaze)[:,None]*[.012,.109,.143]
    dry=np.clip((p.brown-.022)/.84,0.,1.)
    pigment=np.clip(dry*p.scorch,0.,1.)
    crust=np.clip((pigment-.04)*1.7,0.,1.)
    char=np.clip((pigment-.56)*2.8,0.,1.)
    rgb+=crust[:,None]*([.604,.259,.088]-rgb)
    rgb+=char[:,None]*([.116,.049,.031]-rgb)
    rgb*=1.+(dry*.16*p.fleck)[:,None]
    rgb+=(wet*p.pepper_amount)[:,None]*([.126,.067,.033]-rgb)
    rgb+=(wet*p.salt_amount)[:,None]*([.983,.937,.901]-rgb)
    rib=(.58*p.shell_set+.42*p.opacity)*p.ridge
    xyz[:,2]+=np.clip(rib+.00063*white-.00045*p.upper*dry,-.0011,.0011)
    if p.fork_at is not None and p.seam>0.:
        x,y=(v[:,:2]-p.fork_at[:2]).T
        line=y+.19*x+.00076*np.sin(257.*x)
        patch=np.exp(-(line/.0063)**2-(x/.0102)**2)*p.upper
        flap=patch*(.25+.75/(1.+np.exp(np.clip(-line/.00074,-40.,40.))))
        xyz[:,2]+=p.seam*flap
        rgb+=(patch*(.19+.47*np.exp(-(line/.00135)**2)))[:,None]*([1.,.805,.688]-rgb)
    coat=float(p.film.mean())
    rough=.55-.18*coat+.108*p.shell_set+.239*dry
    specular=(.021+.158*coat*(1.-.61*p.shell_set))*(1.-.95*dry)
    return xyz,np.clip(rgb,0.,1.)**2.2,float(rough),float(specular)


def paint(p):
    from pxr import UsdGeom
    from ..surface import upload
    state=(round(float(p.opacity),3),round(float(p.shell_set),3),
           round(min(1.,p.vapor/(.012*p.grams)),3),round(float(p.brown),3),
           round(float(p.seam),5),p.film.tobytes())
    if p.cached==state:
        return
    p.cached=state
    p.xyz,c,rough,coat=appearance(p)
    p.roughness.Set(rough)
    p.coat.Set(coat)
    upload(UsdGeom.Mesh(p.color.GetAttr().GetPrim()),p.xyz,p.original[1],c)
