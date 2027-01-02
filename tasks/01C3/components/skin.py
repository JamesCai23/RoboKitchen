"""Small optional geometry kernel. Geometry is never a control input."""
import ctypes as ct
from pathlib import Path
import os,subprocess,tempfile
import numpy as np

def bind(t):
    t.vertices=None
    t.sparse_thermal=None
    src=Path(__file__).parent/'skin.cpp'
    if not src.exists():return
    # The runtime copy is private and writable. Never write a binary to
    # the payload. The SDK-only test runs under CPU_ROOT.
    root=Path(os.environ.get('CPU_ROOT',str(src.parent)))
    try:
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            out=Path(tmp)/'skin.so'
            subprocess.run(['c++','-std=c++17','-fPIC','-shared','-O3','-ffp-contract=off',
                '-fno-fast-math',str(src),'-o',str(out)],check=True,timeout=25,
                env=dict(os.environ,TMPDIR=tmp,CLANG_MODULE_CACHE_PATH=tmp))
            lib=ct.CDLL(str(out))
            kernel=lib.vertices
            t.all_vertices=lib.parts
            t.all_vertices.argtypes=[ct.c_int]+[ct.c_void_p]*9
            t.all_vertices.restype=None
            sparse=lib.sparse_thermal
            sparse.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*4
            sparse.restype=ct.c_int
            kernel.argtypes=[ct.c_int]+[ct.c_void_p]*8
            kernel.restype=None
    except (OSError,subprocess.SubprocessError) as exc:
        print('01C3 array skin fallback',exc,flush=True)
        return
    t.sparse_thermal=sparse
    # Check the local NumPy reduction order on nondegenerate, deterministic
    # test operands before using the kernel. These never enter the scene.
    rnd=np.random.default_rng(615)
    st=np.arange(1920,dtype=np.int64)%6
    xyz=np.zeros((6,3));rot=rnd.normal(size=(6,3,3));local=rnd.normal(size=(len(st),3))
    a=np.empty_like(local);b=np.empty_like(local);e=np.empty((2,3))
    kernel(len(st),st.ctypes.data,xyz.ctypes.data,rot.ctypes.data,local.ctypes.data,
           local.ctypes.data,a.ctypes.data,b.ctypes.data,e.ctypes.data)
    ref=np.einsum('ijk,ik->ij',rot[st],local)
    if not (np.array_equal(a,ref) and np.array_equal(b,ref)):
        print('01C3 platform array skin fallback',flush=True)
        return
    t.vertices=kernel

def map_skin(t,i,st,local,normals):
    kernel=t.vertices
    if kernel is not None:
        # All topology comes from the selected fixed station map. Local
        # positions can also be supplied by the pulled-vein solver.
        if (st.ndim!=1 or st.size==0 or st.dtype!=np.int64 or not st.flags.c_contiguous
            or st.min()<0 or st.max()>=6 or t.rot.shape!=(14,6,3,3) or t.xyz.shape!=(14,6,3)
            or local.shape!=normals.shape or local.shape!=(st.size,3)
            or any(x.dtype!=np.float64 or not x.flags.c_contiguous for x in (local,normals,t.xyz,t.rot))):
            kernel=None
    if kernel is not None:
        w=np.empty_like(local);nw=np.empty_like(normals);bounds=np.empty((2,3))
        kernel(len(st),st.ctypes.data,t.xyz[i].ctypes.data,t.rot[i].ctypes.data,
               local.ctypes.data,normals.ctypes.data,w.ctypes.data,nw.ctypes.data,bounds.ctypes.data)
        return w,nw,bounds
    matrix=t.rot[i,st]
    w=t.xyz[i,st]+np.einsum('ijk,ik->ij',matrix,local)
    return w,np.einsum('ijk,ik->ij',matrix,normals),[w.min(0),w.max(0)]

class Body:
    """Static vertex indices only. All positions and temperature fields are live."""
    def __init__(self,row):
        self.cuts=np.cumsum([0]+[len(a.station) for a,_,_,_ in row],dtype=np.int64)
        self.regions=[slice(int(j),int(k)) for j,k in zip(self.cuts,self.cuts[1:])]
        self.station=np.ascontiguousarray(np.concatenate([a.station for a,_,_,_ in row]),np.int64)
        self.layer=np.ascontiguousarray(np.concatenate([a.layer for a,_,_,_ in row]),np.int64)
        self.local=np.ascontiguousarray(np.concatenate([x for _,x,_,_ in row]),float)
        self.normals=np.ascontiguousarray(np.concatenate([x for _,_,x,_ in row]),float)
        n=self.cuts[-1]
        if (self.station.shape!=(n,) or self.layer.shape!=(n,) or self.station.min()<0 or
            self.station.max()>=6 or self.layer.min()<0 or self.layer.max()>=5 or
            self.local.shape!=(n,3) or self.normals.shape!=(n,3) or
            any(len(x)!=len(p.station) or len(y)!=len(x) for p,x,y,_ in row)):
            raise ValueError('invalid selected anatomy')
    def map(self,t,i):
        w=np.empty_like(self.local);nw=np.empty_like(w)
        extent=np.empty((len(self.regions),2,3))
        t.all_vertices(len(self.regions),self.cuts.ctypes.data,self.station.ctypes.data,t.xyz[i].ctypes.data,
            t.rot[i].ctypes.data,self.local.ctypes.data,self.normals.ctypes.data,
            w.ctypes.data,nw.ctypes.data,extent.ctypes.data)
        return w,nw.astype('f'),extent.astype('f')

def setup(t):
    t.paths_by_i=[[str(prim.GetPath())for _,_,_,prim in row] for row in t.skin]
    t.bodies=[Body(row) for row in t.skin] if t.vertices is not None else None
