"""Prepare current USD point, colour and roughness arrays in a single pass."""
import ctypes as ct
import os
from pathlib import Path
import subprocess
from functools import lru_cache
import numpy as np
from spec import W,L,H

@lru_cache(None)
def kernel():
    src=Path(__file__).with_suffix('.cpp')
    root=Path(os.environ.get('EN26_TRIAL_ROOT',src.parents[2])).resolve()
    so=root/'crumb.so'
    cmd=['g++','-std=c++17','-O3','-march=native','-fno-math-errno','-ffp-contract=off',
         '-shared','-fPIC',str(src),'-o',str(so)]
    print('CRUMB_BUILD',*cmd,flush=True)
    subprocess.run(cmd,check=True,env=dict(os.environ,TMPDIR=str(root)))
    update=ct.CDLL(str(so)).crumb
    update.argtypes=[ct.c_int]*5+[ct.c_void_p]*12
    update.restype=ct.c_int
    return update


class Crumb:
    def __init__(self,region,base,albedo,grain,world):
        self.region=region
        self.count=n=len(base)
        arrays=tuple(np.ascontiguousarray(a,dtype='d') for a in (base,albedo,grain,world[:,0]))
        assert [a.shape for a in arrays]==[(n,3),(n,3),(n,),(n,)]
        self.inputs=arrays
        self.outputs=tuple(np.full(shape,np.nan,dtype='f') for shape in ((n,3),(n,3),n))
        self.seams=np.empty((n,4),'d')
        self.args=(n,*region)
        self.source=tuple(a.ctypes.data for a in arrays)
        self.destination=tuple(a.ctypes.data for a in (self.seams,*self.outputs))
        self.update=kernel()
        self.key=self.bonds=None
        self.dirty=0
        self.cut=region[1]==0 and (region[2]>0)==(region[0]%2==0)
        self.near=region[1]<2 and np.any(abs(world[:,0])<.002)

    def evaluate(self,state,fields,layers,drag):
        i,axis,sign=self.region
        f=axis*2+int(sign>0)
        s=state[i,f]
        seam=tuple((layers[j],drag[j//2] if self.near else None)
                   for j in (i-2,i) if 0<=j<6)
        rebuild=self.bonds!=seam
        # A dry internal face has no setting-dependent displacement or
        # dampness. Its neighbours only colour the torn vertical margin.
        key=(s[3+f],s[9+f],s[15] if self.cut or s[3+f] else 0.,s[16],
             s[5:9].tobytes() if self.cut else None,s[11:15].tobytes() if self.cut else None)
        if not rebuild and self.key==key:return 0
        self.dirty |= self.update(*self.args,rebuild,*self.source,s.ctypes.data,*fields,*self.destination)
        self.key=key
        self.bonds=seam
        return 1


class Bread:
    """Local material meshes only. No camera, Kit or live physics in worker jobs."""
    def __init__(self,art,pool):
        self.pool=pool
        self.faces={r:Crumb(r,art.raw_surface[r],c,g,w) for r,(_,c,g,w) in art.faces.items()}
        self.attributes={r:(g.GetPointsAttr(),g.GetDisplayColorAttr(),art.roughness[r])
                         for r,(g,*_) in art.faces.items()}
        self.groups=[list(self.faces.values())[j::3] for j in range(3)]
        self.height_scale=np.repeat([1.29,1.08,1.29,1.],2)[:,None,None]*W*.5*L/961
        self.layers=[None]*6
        self.revisions=[0]*6
        self.heights=np.zeros((8,31,31))
        self.jobs=[]
        self.tick=None

    @staticmethod
    def build(group,state,heights,adhesion,shear,layers,drag):
        fields=tuple(a.ctypes.data for a in (heights,adhesion,shear))
        return sum(face.evaluate(state,fields,layers,drag) for face in group)

    def prepare(self,tick,m):
        if self.jobs:
            if self.tick!=tick:raise RuntimeError(('unsynchronized crumb state',self.tick,tick))
            return
        # The height buffer is read-only until all jobs are joined. Reuse
        # its exact material coordinates across rigid lifts and cooling.
        for j in range(6):
            key=(m.spread[j].tobytes(),m.adhesion[j//2])
            if self.layers[j]!=key:
                self.layers[j]=key
                self.revisions[j]+=1
                self.heights[j]=m.spread[j]*1e-6/self.height_scale[j]
        state=np.empty((8,6,17),'d')
        state[:,:,:3]=[W,L,H]
        state[:,:,3:9]=m.absorbed[:,None,:]
        state[:,:,9:15]=m.brown[:,None,:]
        state[:,:,15]=m.set_fraction
        state[:,:,16]=m.wet
        adhesion=m.adhesion.copy()
        shear=m.shear.copy()
        assert adhesion.shape==(3,) and shear.shape==(3,24) and adhesion.dtype==shear.dtype==np.float64
        drag=tuple(a.tobytes() for a in shear)
        self.tick=tick
        self.jobs=[self.pool.submit(self.build,group,state,self.heights,adhesion,shear,
                                    tuple(self.revisions),drag) for group in self.groups]

    def join(self):
        count=sum(j.result() for j in self.jobs)
        self.jobs=[]
        return count

    def publish(self,tick):
        from pxr import Vt
        if not self.jobs or tick!=self.tick:raise RuntimeError('missing current bread mesh')
        counts=[self.join(),0,0,0]
        for region,face in self.faces.items():
            if not face.dirty:continue
            for j,attr in enumerate(self.attributes[region]):
                if face.dirty & (1<<j):
                    dtype=Vt.FloatArray if j==2 else Vt.Vec3fArray
                    if not attr.Set(dtype.FromNumpy(face.outputs[j])):raise RuntimeError(('USD write',region,j))
                    counts[j+1]+=1
            face.dirty=0
        return counts
