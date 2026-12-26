"""Local surface geometry for the crepe, lemon and caster sugar.

Appearance only. No change to ingredients, bodies, colliders, tool positions,
temperature, evaporation, coagulation, browning or success predicates.
"""
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree


def _noise(x,y,k,rng):
    p=rng.normal(size=(k+6,k+6))
    coords=(np.stack((x,y))+1.)*(.5*k)+2.
    return map_coordinates(p,coords,order=3,mode='reflect')


def _scatter(x,y,rng,density,length):
    # Spatial correlation from random sites avoids colour-axis FFT peaks.
    sites=rng.uniform(-1.16,1.16,(density,2))
    value=rng.normal(size=density)
    lengths=length*rng.uniform(.70,1.44,density)
    d,ix=cKDTree(sites).query(np.c_[x,y],k=min(11,density))
    kernel=np.exp(-.5*(d/lengths[ix])**2)
    return (kernel*value[ix]).sum(1)/np.maximum(.00001,(kernel**2).sum(1)**.5)


def crumb(i,x,y,side):
    """Soft asymmetric contact patches, fine porous relief and one folded lip."""
    rng=np.random.default_rng(5307+37*i)
    x,y=x.ravel(),y.ravel()
    angle=rng.uniform(-np.pi,np.pi)
    u=x*np.cos(angle)+y*np.sin(angle)
    v=y*np.cos(angle)-x*np.sin(angle)
    body=_scatter(u,v,rng,65,.144)
    small=_scatter(x,y,rng,740,.044)
    fleck=_scatter(x,y,rng,2395,.023)
    # Source frames at 71–76 s have a single golden contact region and
    # a few darker, elongated patches. Thermal intensities remain the
    # two measured face states and are never painted with these fields.
    x0,y0=rng.uniform(-.105,.105,2)
    radius=np.hypot(.92*(u-x0),1.05*(v-y0))
    fade=np.clip((radius+.047*body+.014*small-.22)/.80,0.,1.)
    fade=fade*fade*(3.-2.*fade)
    band=np.exp(-((u+.038*small-.35)/.34)**2-((v+.016*fleck+.13)/.22)**2)
    patch=np.exp(-((u+.046*small+.547)/.123)**2-((v+.11*body-.205)/.206)**2)
    flecks=rng.normal(size=len(x))
    pits=np.clip(flecks-2.,0.,1.6)
    creases=np.abs(_scatter(u,v*1.9,rng,310,.056))
    ridges=np.exp(-((creases+.04*fleck)/.21)**2)
    rough=np.clip(.19*body+.14*small+.155*fleck+.31*ridges-.58*pits,-1.1,1.05)
    # Keep the exposed surface smooth before coagulation. Heat-dependent
    # contrast, rather than geometry, reveals local release from the pan.
    micro=.034*small+.043*fleck+.031*flecks+.064*ridges+.134*pits
    toasted=.15+1.07*(1.-fade)+.115*body+.32*band+.76*patch
    multiplier=np.clip(toasted*(1.+micro)+side*.07*small,.06,2.1)
    return rough,multiplier


def tint(brown,set_frac,rim,rough,multiplier):
    """A piece stays pale until actual face-specific browning develops."""
    pigment=np.clip(brown*multiplier,0.,1.)[:,None]
    raw=np.array([.993,.878,.653])+set_frac*np.array([.005,.029,.075])
    toasted=np.array([.886,.541,.237])
    dark=np.array([.364,.145,.044])
    blend=np.minimum(pigment/.48,1.)
    colour=raw*(1.-blend)+toasted*blend
    blend=np.maximum(0.,(pigment-.45)/.55)
    colour=colour*(1.-blend)+dark*blend
    colour*=1.+set_frac*(.039*rough-.014*rim)[:,None]
    return np.clip(colour,0.,1.)**2.2


def citrus(index):
    """A rind, pith and moist irregular citrus cells on both cut faces."""
    from robokitchen.english.cook.bridge.mesh import _surface
    rng=np.random.default_rng(301+index)
    theta=np.linspace(-.644,.644,72)
    theta+=np.sin(np.arange(72)*2.24+index)*.0014
    edge=1.+.012*np.sin(theta*4.7+index*2.09)+.008*np.cos(theta*11.7+index*.72)
    contour=np.vstack([[.023,-.017],np.c_[np.cos(theta)*edge,np.sin(theta)*edge],[.023,.017]])
    face=np.r_[np.linspace(.073,.831,14),.864,.885,.902,.941,.956]
    profile=[(r,-.5) for r in face]+[(.986,-.476),(1.,-.43),(1.,-.24),
             (1.,.041),(1.,.22),(.996,.425),(.987,.476)]+[(r,.5) for r in face[::-1]]
    verts=[];colours=[]
    boundaries=np.array([-.640,-.152,.403,.641])+rng.uniform(-.048,.048,4)
    for r,z in profile:
        x=contour*.034*r
        radial=np.linalg.norm(x,axis=1)/.034
        cut=np.abs(np.arctan2(x[:,1],x[:,0])[:,None]-
                   (boundaries+.026*np.sin(4*r+np.arange(4))))*radial[:,None]
        membrane=np.exp(-(cut.min(axis=1)/.021)**2)
        if r<=.885:
            membrane=np.maximum(membrane,np.exp(-((radial-.058)/.064)**2))
            seed=rng.uniform(size=len(x))
            vesicles=.65*np.cos(theta*114.+r*5.7)+.35*np.sin(theta*67.-r*10.4+index)
            flesh=np.tile([.998,.824,.339],(len(x),1))
            flesh[:,1:]+=(.040*np.r_[0.,vesicles,0.]+.087*(seed-.5))[:,None]*[.7,1.8]
            c=(1.-membrane[:,None])*flesh+membrane[:,None]*[1.,.973,.775]
            if index in (0,3) and z>0:
                seed=np.exp(-((x[:,0]-.010-.001*index)/.0023)**2-((x[:,1]-.001)/.0013)**2)
                c=(1.-seed[:,None])*c+seed[:,None]*[.993,.972,.857]
            dz=.00017*(seed-.5)+.00009*(membrane-.2)
        elif r<=.956:
            c=np.tile([1.,.964,.764],(len(x),1))
            c+=rng.normal(0.,.014,c.shape)
            dz=rng.uniform(-.00004,.00004,len(x))
        else:
            c=np.tile([.979,.72,.075],(len(x),1))
            c[:,1]+=.036*rng.normal(size=len(x))
            dz=rng.uniform(-.00007,.00007,len(x))
            x*=rng.uniform(.997,1.003,(len(x),1))
        x[:,0]-=.021
        verts.append(np.c_[x,.017*z+dz])
        colours.append(np.clip(c,0.,1.)**2.2)
    v,f=_surface(np.array(verts))
    return v,f,np.vstack(colours)


def caster():
    """One packed sugar portion with a granular surface and a broken crown.

    The visible crystal clusters are relief within the existing compact
    portion. They are not independent grains or a separately movable mass.
    """
    from scipy.spatial import Delaunay
    rng=np.random.default_rng(6804)
    n=96
    theta=np.arange(n)*(2.*np.pi/n)
    boundary=np.c_[np.cos(theta),np.sin(theta)]
    y,x=np.mgrid[-.96:.97:.038,-.96:.97:.044]
    x[1::2]+=.022
    x+=rng.uniform(-.008,.008,x.shape)
    y+=rng.uniform(-.007,.007,y.shape)
    inside=x*x+y*y<.927**2
    top=np.vstack((np.c_[x[inside],y[inside]],.957*boundary))
    m=len(top)
    faces=[Delaunay(top).simplices.copy()]
    last=np.arange(m-n,m)
    for j in range(5):
        nxt=np.arange(m+j*n,m+(j+1)*n)
        faces.extend([np.c_[nxt,np.roll(nxt,-1),last],np.c_[last,np.roll(nxt,-1),np.roll(last,-1)]])
        last=nxt
    faces.append(np.c_[last,np.full(n,m+5*n),np.roll(last,-1)])
    f=np.vstack(faces)
    xy=np.vstack([top,boundary*.993,boundary,boundary*.986,boundary*.973,boundary*.91,[[0.,0.]]])
    r=np.linalg.norm(xy,axis=1)
    angle=np.arctan2(xy[:,1],xy[:,0])
    lip=1.+.038*np.sin(angle*3.+.45)+.033*np.cos(angle*7.+.2)+.018*np.sin(angle*13.)
    ripple=rng.normal(0.,1.,len(xy)).clip(-1.8,1.8)
    rough=_noise(xy[:,0],xy[:,1],8,rng)
    x,y=(.014*xy*(lip+.018*ripple)[:,None]).T
    z=np.r_[.0078-.0038*r[:m]**2.4,np.repeat([.003,.001,-.002,-.0065,-.0085],n),-.0085]
    h=z+np.clip((z+.0085)*400.,0.,1.)*(rough*.00028+ripple*.00023)
    v=np.c_[x,y,h]
    value=np.clip(.928+.029*rough+.048*ripple,.74,1.)[:,None]
    tint=value*np.array([1.,.995,.975])
    # Partly embedded clusters share the original compact rigid portion.
    pos=v[rng.choice(np.arange(m),size=425,replace=False)]
    corners=np.array([[1.,0.,0.],[0.,1.,0.],[-1.,0.,0.],[0.,-1.,0.],[0.,0.,1.]])
    scale=rng.uniform(.00019,.00048,(len(pos),1,3))
    pts=corners*scale
    pts[:,4,:2]+=rng.uniform(-.00016,.00016,(len(pos),2))
    pts+=pos[:,None]
    tri=np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4],[2,1,0],[0,3,2]])
    faces=tri[None]+(len(v)+np.arange(len(pos))*5)[:,None,None]
    shades=rng.uniform(.802,1.,(len(pos)*5,1))*np.array([1.,.996,.989])
    return np.vstack([v,pts.reshape(-1,3)]),np.vstack([f,faces.reshape(-1,3)]),np.vstack([tint,shades])**2.2


def update(stage,part,shape):
    """Update only the render mesh of the existing dynamic body."""
    from pxr import UsdGeom
    from ..surface import upload
    v,faces,tint=shape
    mesh=UsdGeom.Mesh(stage.GetPrimAtPath('/World/'+part.name+'/surface'))
    upload(mesh,v,faces,tint)
    part.xyz=v
