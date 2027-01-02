"""Exact, optional CPU acceleration for world-space OpenUSD points."""
from pathlib import Path
import os,tempfile,ctypes as C,subprocess
import numpy as np
from pxr import Vt

def vectors(n):
    # Exactly the same private fresh allocation policy as selected 105 fast.py.
    owner=Vt.Vec3fArray(n)
    a=np.asarray(owner)
    if (isinstance(a.base,memoryview) and a.base.obj is owner and a.dtype==np.float32 and
        a.shape==(n,3) and a.strides==(12,4) and a.flags.aligned):return a
    return np.empty((n,3),'f')

def owner(a):
    if isinstance(a.base,memoryview) and isinstance(a.base.obj,Vt.Vec3fArray):
        v=a.base.obj
        if a.shape==(len(v),3) and a.strides==(12,4) and np.asarray(v).ctypes.data==a.ctypes.data:
            return v
    return Vt.Vec3fArray.FromNumpy(a)

class Map:
    def __init__(self,host):
        self.lib=None
        src=Path(__file__).with_suffix('.cpp').resolve()
        if not src.is_file():return
        try:
            with tempfile.TemporaryDirectory(dir=getattr(host,'root',src.parent)) as d:
                out=Path(d)/'transform.so'
                subprocess.run(['c++','-std=c++17','-fPIC','-shared','-O3','-ffp-contract=off',
                                '-fno-fast-math','-march=native',str(src),'-o',str(out)],
                    env=dict(os.environ,TMPDIR=d,CLANG_MODULE_CACHE_PATH=d),timeout=35,check=True)
                lib=C.CDLL(str(out))
                for f,n in ((lib.material,4),(lib.rigid,5),(lib.order,3)):
                    f.argtypes=[C.c_int,C.c_int]+[C.c_void_p]*n
                    f.restype=None
        except (OSError,subprocess.SubprocessError) as exc:
            print("04C3 affine NumPy fallback",exc,flush=True)
            return
        # Each multiplication is calibrated separately. No fast-math or
        # tolerance-based comparison. Unsupported BLAS layouts keep NumPy.
        self.world_order=self.select(lib,False)
        self.local_order=self.select(lib,True)
        self.lib=lib
        print("04C3 affine choices",self.local_order,self.world_order,flush=True)
    @staticmethod
    def select(lib,transposed):
        rng=np.random.default_rng(625)
        modes={0,1}
        for n in (924,1376,1408,2975,5981,10591,13363,31900):
            v=rng.normal(size=(n,3))
            t=rng.normal(size=(3,3))
            ref=v@t if transposed else v@t.T
            mat=np.ascontiguousarray(t.T if transposed else t)
            out=np.empty_like(v)
            for mode in list(modes):
                lib.order(mode,n,v.ctypes.data,mat.ctypes.data,out.ctypes.data)
                if not np.array_equal(ref,out):modes.remove(mode)
            if not modes:return None
        return min(modes)
    def local(self,x,origin,rot):
        if self.lib is None or self.local_order is None or x.dtype!=np.float64 or x.size<2304:
            return origin+x@rot
        v=np.ascontiguousarray(x.reshape(-1,3))
        t=np.ascontiguousarray(rot.T,dtype=float)
        p=np.ascontiguousarray(origin,dtype=float)
        assert t.shape==(3,3) and p.shape==(3,)
        out=np.empty(x.shape,np.float32)
        self.lib.material(self.local_order,len(v),v.ctypes.data,t.ctypes.data,p.ctypes.data,out.ctypes.data)
        return out
    def world(self,x,p,r):
        if self.lib is None or self.world_order is None or len(x)<768:return (x-p)@r.T+p
        assert x.dtype==np.float32 and x.shape==(len(x),3) and x.flags.c_contiguous
        t=np.ascontiguousarray(r,dtype=float)
        a=np.ascontiguousarray(p,dtype=float)
        assert t.shape==(3,3) and a.shape==(3,)
        out=vectors(len(x))
        bb=np.empty((2,3),'f')
        self.lib.rigid(self.world_order,len(x),x.ctypes.data,t.ctypes.data,a.ctypes.data,out.ctypes.data,bb.ctypes.data)
        return out,bb
