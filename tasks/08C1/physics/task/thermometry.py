from pathlib import Path
from functools import lru_cache
import os, ctypes as ct, subprocess
import numpy as np

@lru_cache(None)
def library():
    root=Path(os.environ.get('EN26_TRIAL_ROOT',Path.cwd())).resolve()
    so=root/'kitchen08.so'
    subprocess.run(['g++','-O3','-march=native','-std=c++17','-ffp-contract=off','-fno-math-errno','-fPIC','-shared',
                    str(Path(__file__).with_name('project.cpp')),'-o',str(so)],check=True,env=dict(os.environ,TMPDIR=str(root)))
    lib=ct.CDLL(str(so))
    lib.map_tri.argtypes=[ct.c_int]*2+[ct.c_void_p]*9+[ct.c_int]
    lib.bounds24.argtypes=[ct.c_int]+[ct.c_void_p]*3
    lib.bounds24.restype=None
    lib.bounds.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p]
    lib.grains.argtypes=[ct.c_int]+[ct.c_void_p]*11
    lib.bed_samples.argtypes=[ct.c_int]+[ct.c_void_p]*3+[ct.c_double]*2+[ct.c_void_p]*2
    lib.column_grains.argtypes=[ct.c_int]+[ct.c_void_p]*6
    lib.footprint.argtypes=[ct.c_int]*2+[ct.c_void_p]*4
    lib.canopy.argtypes=[ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]
    lib.tissue.argtypes=[ct.c_int]+[ct.c_void_p]*3+[ct.c_double]*4+[ct.c_void_p]*3
    lib.place.argtypes=[ct.c_int]+[ct.c_void_p]*3
    lib.reach.argtypes=[ct.c_int]*2+[ct.c_void_p]*5
    for fn in (lib.tissue,lib.place,lib.map_tri,lib.bounds,lib.grains,lib.bed_samples,lib.column_grains,lib.footprint,lib.reach,lib.canopy):
        fn.restype=None
    return lib

def extent(p):
    e=np.empty((2,3),'f')
    library().bounds(len(p),p.ctypes.data,e.ctypes.data)
    return e

def projection(cal,meshes):
    cv=cal['basis']*[ [1.],[-1.],[1.] ]
    K=np.array([[cal['fx'],0,576],[0,cal['fy'],324],[0,0,1.]])
    P=np.ascontiguousarray(K@np.column_stack((cv,-cv@cal['eye'])),dtype='f')
    depth=np.full((162,288),np.inf,'f')
    heat=np.zeros_like(depth)
    part=np.zeros(depth.shape,'H')
    tri=np.full(depth.shape,-1,'i')
    index={}
    offset=0
    fn=library().map_tri
    for key,(p,f,c,t,i,ext) in meshes.items():
        index[key]=[offset,offset+len(f)]
        if len(f):
            # Conservative frustum rejection for thermal rays only.
            mid=ext.mean(0)
            radius=np.abs(P[:,:3])@((ext[1]-ext[0])*.5)
            ctr=P[:,:3]@mid+P[:,3]
            lo=ctr-radius
            hi=ctr+radius
            if hi[2]>.009 and hi[0]>=0 and hi[1]>=0 and lo[0]<1152*hi[2] and lo[1]<648*hi[2]:
                fn(len(p),len(f),*(a.ctypes.data for a in (p,f,t,i,P,depth,heat,part,tri)),offset)
        offset+=len(f)
    return dict(projection=P,surface_z=depth,temperature_C=heat,part=part,tri=tri),index

def registered(fields,depth):
    hit=fields['surface_z']
    valid=(fields['part']>0)&np.isfinite(depth)&np.isfinite(hit)&(depth>0)
    valid[valid]=np.abs(hit[valid]-depth[valid])<.0015
    ck=np.zeros(depth.shape,'<u2')
    ck[valid]=np.rint((fields['temperature_C'][valid].astype('d')+273.15)*100)
    fields['temperature_C'][~valid]=np.nan
    fields['part'][~valid]=0
    fields['tri'][~valid]=-1
    fields['surface_z'][~valid]=np.inf
    return ck
