"""Metric top grids for rectangular loads. No radial fans on exposed surfaces."""
from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter

STYLES={'crumble','banana_loaf','dimpled_bread','brownie','marbled_batter'}


def rectangular_grid(a,b,r,h,nx,ny,seed,floor=None):
    """Rounded rectangular grid with bounded interior jitter and closed sides."""
    rng=np.random.default_rng(seed)
    y,x=np.mgrid[-1.:1.:complex(0,ny),-1.:1.:complex(0,nx)]
    x=x.copy()
    y=y.copy()
    x[1:-1,1:-1]+=rng.uniform(-.41,.41,(ny-2,nx-2))/(nx-1)
    y[1:-1,1:-1]+=rng.uniform(-.41,.41,(ny-2,nx-2))/(ny-1)
    x*=a
    y*=b
    dx,dy=np.maximum(0.,np.abs(x)-a+r),np.maximum(0.,np.abs(y)-b+r)
    k=np.maximum(dx,dy)/np.maximum(np.hypot(dx,dy),1.e-14)
    x+=np.sign(x)*dx*(k-1.)
    y+=np.sign(y)*dy*(k-1.)
    index=np.arange(ny*nx).reshape(ny,nx)
    p=index[:-1,:-1].ravel()
    q=p+1
    lower=p+nx
    other=lower+1
    # Alternate diagonals independently to remove the directional highlights
    # from a single fan pattern. Triangle winding is consistent throughout.
    face1=np.stack([np.c_[p,q,other],np.c_[p,other,lower]],1)
    face2=np.stack([np.c_[p,q,lower],np.c_[q,other,lower]],1)
    idx=rng.random(len(p))>.5
    face1[idx]=face2[idx]
    rim=np.r_[index[0,:-1],index[:-1,-1],index[-1,:0:-1],index[:0:-1,0]]
    lid=nx*ny
    base=lid+np.arange(len(rim))
    z0=-.5*h if floor is None else floor
    z=np.zeros_like(x)+.5*h
    v=np.c_[x.ravel(),y.ravel(),z.ravel()]
    bottom=v[rim]*[.984,.984,0.]+[0.,0.,z0]
    vertices=np.vstack([v,bottom,[0.,0.,z0]])
    edge=np.c_[rim,base,np.roll(rim,-1)]
    flank=np.c_[np.roll(rim,-1),base,np.roll(base,-1)]
    cap=np.c_[np.full_like(base,len(vertices)-1),np.roll(base,-1),base]
    faces=np.vstack([face1.reshape(-1,3),edge,flank,cap])
    return vertices,faces,lid,rim


def surface(p,s,i):
    if p.group=='crumble':
        from . import crumble
        return crumble.mesh(p)
    seed=1768+i
    rng=np.random.default_rng(seed)
    a,b=s.a*.001,s.b*.001
    nx,ny=int(2.*a/.00175)+1,int(2.*b/.00175)+1
    v,f,n,rim=rectangular_grid(a,b,.012,p.height,nx,ny,seed)
    x,y=v[:n,0]/a,v[:n,1]/b
    k=np.maximum(abs(x),abs(y))
    texture=gaussian_filter(rng.normal(0.,1.,(ny,nx)),1.1).ravel()
    lip=np.clip((k-.895)/.105,0.,1.)**2
    if p.group=='banana_loaf':
        # Raised loaf crown with irregular centre fissure. Heights are
        # authored in the same frame as the collision sample.
        crack=y+.053*np.sin(8*x)+.030*np.sin(21*x)+.034*texture
        v[:n,2]-=.0055*y*y+.003*x*x+.0026*lip
        v[:n,2]-=.0041*np.exp(-(crack/.074)**2)*np.clip(1.-x**8,0.,1.)
        v[:n,2]+=.0011*texture+rng.normal(0.,.000245,n)
        p.crack=np.r_[np.exp(-(crack/.105)**2),np.zeros(len(v)-n)]
    else:
        v[:n,2]+=.0007*texture-.0021*lip+rng.normal(0.,.00013,n)
    hull=np.vstack((v[n:-1:6],v[rim[::6]],v[:n:11]))
    return v,f,hull


def matte(stage,root,rough=.87):
    """Retain vertex colour with a dry, broad reflectance lobe."""
    from pxr import Sdf,UsdShade as S
    path=str(root.GetPath())+'/bakedSurface'
    material=S.Material.Define(stage,path)
    shader=S.Shader.Define(stage,path+'/surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    reader=S.Shader.Define(stage,path+'/colour')
    reader.CreateIdAttr('UsdPrimvarReader_float3')
    T=Sdf.ValueTypeNames
    reader.CreateInput('varname',T.String).Set('displayColor')
    shader.CreateInput('diffuseColor',T.Color3f).ConnectToSource(reader.CreateOutput('result',T.Float3))
    shader.CreateInput('metallic',T.Float).Set(0.)
    shader.CreateInput('roughness',T.Float).Set(float(rough))
    shader.CreateInput('ior',T.Float).Set(1.34)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    S.MaterialBindingAPI.Apply(root.GetChild('surface')).Bind(material)
