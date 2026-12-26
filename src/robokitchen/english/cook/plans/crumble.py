"""Layered apple crumble. Metric cuts and grains on one cohesive load.

The 200 mm dish has two 10 mm courses of cut apple and an uneven layer
of sandy topping with distinct clumps and oat flakes. Their shared contact
envelope does not certify previous chopping or butter rubbing.
"""
from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import ConvexHull,cKDTree
from scipy.spatial.transform import Rotation

from .tray_surface import rectangular_grid
from .roasting import rounded

COUNT=2450
OATS=128


def on_surface(top,faces,xy):
    """Barycentric height of the nearest containing grid triangle."""
    tris=top[faces]
    tree=cKDTree(tris[:,:,:2].mean(axis=1))
    values=[]
    for offset in range(0,len(xy),2048):
        q=xy[offset:offset+2048]
        lookup=tree.query(q,k=12)[1]
        a,b,c=tris[lookup].transpose(2,0,1,3)
        e=b-a
        f=c-a
        delta=q[:,None,:]-a[:,:,:2]
        det=e[:,:,0]*f[:,:,1]-e[:,:,1]*f[:,:,0]
        u=(delta[:,:,0]*f[:,:,1]-delta[:,:,1]*f[:,:,0])/det
        v=(e[:,:,0]*delta[:,:,1]-e[:,:,1]*delta[:,:,0])/det
        margin=np.minimum(np.minimum(u,v),1.-u-v)
        if margin.max(1).min()<-1.e-7:
            raise ValueError('grain beyond bed')
        h=a[:,:,2]+u*e[:,:,2]+v*f[:,:,2]
        values.append(h[np.arange(len(q)),margin.argmax(1)])
    return np.concatenate(values)


def grains(seed,top,faces):
    """A closed deformed icosahedron per clump or flattened oat flake."""
    n=COUNT+OATS
    golden=.5*(1.+np.sqrt(5.))
    base=np.asarray([np.roll([0.,x,y*golden],j) for j in range(3) for x in (-1.,1.) for y in (-1.,1.)])
    base/=np.linalg.norm(base,axis=1,keepdims=True)
    shape=ConvexHull(base)
    triangles=shape.simplices.copy()
    a,b,c=base[triangles].transpose(1,0,2)
    negative=(np.cross(b-a,c-a)*shape.equations[:,:3]).sum(axis=1)<0.
    triangles[negative]=triangles[negative,::-1]
    rng=np.random.default_rng(seed)
    diameter=np.clip(rng.lognormal(np.log(.0026),.45,n),.00105,.0076)
    scale=(.5*diameter[:,None])*rng.uniform(.67,1.26,(n,3))
    scale[COUNT:]=rng.uniform([.0026,.00125,.00016],[.0043,.00192,.00042],(OATS,3))
    rotation=Rotation.random(n,random_state=rng).as_matrix()
    rotation[COUNT:]=Rotation.from_euler('xyz',rng.uniform([-.61,-.48,-3.14],[.61,.48,3.14],(OATS,3))).as_matrix()
    lozenge=base[None,:,:]*scale[:,None,:]*rng.uniform(.77,1.19,(n,len(base),1))
    lozenge=lozenge@rotation
    # Precisely intersect the exposed triangles, including thin oat flakes.
    # A portion must cross the local surface to avoid floating or buried grains.
    xy=rng.uniform(-.091,.091,(n,2))
    coords=lozenge[:,:,:2]+xy[:,None,:]
    heights=on_surface(top,faces,coords.reshape(-1,2)).reshape(n,-1)
    d=heights-lozenge[:,:,2]
    z=.59*d.max(axis=1)+.41*d.min(axis=1)
    v=lozenge+np.c_[xy,z][:,None,:]
    f=triangles[None,:,:]+len(base)*np.arange(n)[:,None,None]
    return v.reshape(-1,3),f.reshape(-1,3),diameter[:COUNT]


def slices():
    """Two layers of pale wedge cuts, with curved ends and a narrow green edge."""
    from robokitchen.english.cook.bridge.mesh import _surface
    rng=np.random.default_rng(706)
    chunks=[]
    faces=[]
    tones=[]
    for tier in range(2):
        for i in range(4):
            for j in range(8):
                k=j if i%2==0 else 7-j
                center=np.array([-.072+.048*i,-.084+.024*k,-.0167+.0104*tier])
                spin=Rotation.from_euler('z',np.pi/2.*tier)
                n=24
                a=2.*np.pi*np.arange(n)/n
                x=np.sign(np.cos(a))*np.abs(np.cos(a))**.55
                y=np.sign(np.sin(a))*np.abs(np.sin(a))**.48
                r=np.array([.83,.99,1.,.965,.81,.33])[:,None]
                z=np.array([-.005,-.0041,.0028,.004,.0048,.005])[:,None]
                px=r*x*rng.uniform(.0229,.0239)
                py=r*y*rng.uniform(.0102,.01145)*(1.-.093*x)+.0009*(1.-x*x)*r
                pz=z+.00015*np.sin(3*a+.5*i)
                rings=np.stack((px,py,pz),axis=-1)
                points,tris=_surface(rings)
                v=spin.apply(points+center)
                tones.append(np.where((points[:,1]>.009)[:,None],[.72,.754,.268],[.979,.886,.598])
                             *rng.uniform(.88,1.045))
                faces.append(tris+len(points)*len(chunks))
                chunks.append(v)
    return np.vstack(chunks),np.vstack(faces),np.vstack(tones)


def mesh(p):
    rng=np.random.default_rng(192)
    nx,ny=163,161
    v,f,n,rim=rectangular_grid(.0976,.0976,.008,p.height,nx,ny,612,floor=-.0012)
    # Independent scales for the uneven bed, buttery mounds and loose sand.
    heights=np.zeros((ny,nx))
    for sigma,scale in [(16.,.00115),(4.4,.00108),(1.,.00091),(.22,.00052)]:
        field=gaussian_filter(rng.normal(size=heights.shape),sigma)
        heights+=scale*(field-field.mean())/field.std()
    heights=np.clip(heights,-.0055,.0053)
    v[:n,2]=.0182+heights.ravel()
    v[rim,2]-=.0015
    grain,tri,dia=grains(992,v[:n],f[:2*(nx-1)*(ny-1)])
    fruit,t,skin=slices()
    p.bed_end=len(v)
    p.fruit_start=len(v)+len(grain)
    p.sand_count=n
    p.grain_diameter_mm=dia*1000.
    p.food_kind=np.r_[np.zeros(len(v),int),np.ones(COUNT*12,int),np.full(OATS*12,2),np.full(len(fruit),3)]
    f=np.vstack([f,tri+len(v),t+p.fruit_start])
    v=np.vstack([v,grain,fruit])
    x,y,z=v.T
    raw=np.tile([.956,.818,.614],(len(v),1))
    # The granule tint is shared across each tiny closed surface.
    raw[p.bed_end:p.fruit_start]*=np.repeat(rng.uniform(.76,1.13,(COUNT+OATS,1)),12,axis=0)
    raw[p.food_kind==2]=[.956,.778,.519]
    raw[p.fruit_start:]=skin
    raw*=rng.normal(1.,.045,(len(v),1))
    p.crumb_tint=raw
    p.crisp=np.clip(.81+.093*np.sin(92.*x-24.*y)+.084*np.cos(117.*y+13.*x)
        +.21*np.maximum(abs(x),abs(y))**6/.098**6+31.*(z-.017)+rng.normal(0.,.048,len(v)),.30,1.37)
    p.crumb_col=None
    p.apple_vapor=p.sand_vapor=0.
    p.dry_surface=True
    p.field=np.full(len(v),22.)
    # The tray and tools contact the bulk envelope. Individual crumbs and
    # cut faces are separate closed meshes in the cohesive cooked portion.
    hull=np.vstack((rounded(.096,.096,.012,-.022,5),rounded(.097,.097,.011,.017,5),
                    v[:n:251]))
    return v,f,hull


def colour(p):
    p.field=np.where(p.food_kind==3,p.core,p.C)
    q=(round(float(p.brown),4),round(float(p.set_frac),4),round(float(p.sand_vapor),2))
    if p.crumb_col==q:
        return None
    p.crumb_col=q
    c=p.crumb_tint.copy()
    fruit=p.fruit_start
    # Topping browns independently of the water-rich apple layer.
    bake=np.clip(p.brown*p.crisp[:fruit],0.,1.)[:,None]
    dry=min(1.,p.sand_vapor/24.)
    c[:fruit]*=np.array([1.,1.-.064*dry,1.-.154*dry])
    c[:fruit]+=bake*([.576,.256,.064]-c[:fruit])
    c[fruit:]+=(.56*p.set_frac)*([.846,.492,.132]-c[fruit:])
    return np.clip(c,0.,1.)**2.2


def advance(p,air_J,tray_J,loss_J,dt,capacity,latent):
    """Two moisture reservoirs. Tray contact heats apples, air heats crumbs.

    The total thermal capacity follows the common oven convention. The
    temperature-equilibrating conductance is estimated for a porous topping.
    """
    shared=.85*dt*(p.C-p.core)
    p.C+=(air_J-loss_J-shared)/(.4*capacity)
    p.core+=(tray_J+shared)/(.6*capacity)
    # Nominal dry-layer water from butter (16%) and flour (10%).
    sand=min(max(0.,p.C-100.)*.4*capacity/latent,max(0.,35.1-p.sand_vapor))
    apple=min(max(0.,p.core-100.)*.6*capacity/latent,max(0.,.82*575.-p.apple_vapor))
    p.C-=sand*latent/(.4*capacity)
    p.core-=apple*latent/(.6*capacity)
    p.apple_vapor+=apple
    p.sand_vapor+=sand
    return apple+sand
