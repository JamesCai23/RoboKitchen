"""Numerical kernels for the same sensor rays and full resolution surface mesh."""
from pathlib import Path
import ctypes as ct,os,subprocess
import numpy as np
from functools import lru_cache
@lru_cache(None)
def lib():
    src=Path(__file__).parent
    out=Path(os.environ.get('EN26_TRIAL_ROOT',src.parents[1])).resolve()
    so=out/'oat.so'
    subprocess.run(['g++','-O3','-march=native','-fno-math-errno','-ffp-contract=off','-std=c++17',
                   '-fopenmp','-shared','-fPIC',str(src/'crust.cpp'),str(src/'project.cpp'),str(src/'thermal.cpp'),'-o',str(so)],
                   check=True,env=dict(os.environ,TMPDIR=str(out)))
    k=ct.CDLL(str(so))
    k.crust.argtypes=[ct.c_int]*2+[ct.c_void_p]*11
    k.crust.restype=k.map_tri.restype=None
    k.map_tri.argtypes=[ct.c_int]*2+[ct.c_void_p]*3+[ct.c_int]+[ct.c_void_p]*5+[ct.c_int]
    k.oven_step.argtypes=[ct.c_double]*3
    k.oven_step.restype=ct.c_double
    k.thermal.argtypes=[ct.c_int]*8+[ct.c_double]*4+[ct.c_void_p]*7
    k.thermal.restype=None
    return k
@lru_cache(None)
def maps():
    from surface import field
    return np.ascontiguousarray([field(i,2) for i in [57,58,59,62,64,54,65]],dtype='f')
@lru_cache(None)
def axis(nx):
    return np.sin(np.linspace(-np.pi/2,np.pi/2,nx))
def exterior(b,low,high):
    from soda import CUTS
    ny=max(36,int(232*(high-low)/.21))
    nx=277
    top,color,sole,under=[np.empty((ny,nx,3),'f') for _ in range(4)]
    col=np.empty((ny,nx),'B')
    u=axis(nx)
    y=np.linspace(low,high,ny)
    i=len(b.cuts)
    cutting=i<len(CUTS) and b.stage=='cut'+str(i)
    s=np.array([b.radius,b.height,b.heat.crack,b.kerf[i] if cutting else 0,
        CUTS[i] if cutting else 0,b.added['wholemeal_flour']/250,b.dry,b.hyd,
        b.added['buttermilk']/515,b.heat.gas,b.adhere,b.groove.max()],dtype='d')
    lib().crust(ny,nx,*[v.ctypes.data for v in (s,u,y,maps(),b.groove,b.heat.brown,top,color,sole,under,col)])
    return top,color,sole,under,col

def project(mats,camera,f):
    # Project heterogeneous surfaces only. Retain nearest triangle and depth.
    depth=np.full((162,288),1000,'f')
    temp=np.zeros_like(depth)
    part=np.zeros(depth.shape,'i')
    tri=np.full(depth.shape,-1,'i')
    K=np.array([[f,0,-576],[0,-f,-324],[0,0,-1.]])
    M=K@np.linalg.inv(camera.T)[:3]
    codes={}
    for name,(p,idx,T,local) in mats.items():
        if np.isscalar(T):continue
        code=len(codes)+1
        codes[name]=code
        P=np.ascontiguousarray(M if local is None else M@local.T,dtype='f')
        lib().map_tri(len(p),len(idx),p.ctypes.data,idx.ctypes.data,T.ctypes.data,code,
                      *(v.ctypes.data for v in (P,depth,temp,part,tri)),0)
    return depth,temp,part,tri,codes

def integrate(b,count,defer_air=False):
    """One synchronous solve, with GIL released for the previous exposure's delivery."""
    h=b.heat
    inside=b.inside and b.ontray
    bake=b.stage=='bake' and inside
    cool=b.stage=='cool' and b.cover
    if defer_air and (count!=1 or b.inside or b.ontray or b.onrack or b.cover or not b.in_bowl):
        raise RuntimeError('Appliance coupling requires synchronous integration')
    s=np.array([h.air,h.tray,h.rack,h.linen,h.gas,h.crack,h.loss,h.inJ,h.q,h.steam,h.hot,h.cool],dtype='d')
    arrays=(h.weights,h.mass,h.T,h.water,h.set,h.brown,s)
    lib().thermal(count,*map(int,(inside,b.ontray,b.onrack,b.cover,bake,cool,defer_air)),b.dial,b.oven_angle,b.score,b.hyd,
                  *(v.ctypes.data for v in arrays))
    h.air,h.tray,h.rack,h.linen,h.gas,h.crack,h.loss,h.inJ,h.q,h.steam,h.hot,h.cool=s.tolist()
    if b.hyd>.01:
        from soda import G
        h.co2=G['bicarbonate']*44/84*.68*h.gas
