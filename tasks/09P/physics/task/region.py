"""09P two-region optical thermometry on a registered 288 by 162 ray grid."""
import ctypes as ct
from pathlib import Path
import subprocess
import tempfile

import numpy as np


class Thermometer:
    def __init__(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            path=Path(tmp)/'regions.so'
            source=Path(__file__).with_suffix('.cpp')
            subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off','-fPIC',
                            '-shared',str(source),'-o',str(path)],check=True)
            self.lib=ct.CDLL(str(path))
        self.run=self.lib.project_regions
        self.run.argtypes=[ct.c_void_p]*10+[ct.c_int]
        self.run.restype=ct.c_int

    def __call__(self,depth,body,surface,pose,temperature,cut,eye,world_to_camera,u,v):
        q=pose[:,3:]
        up=np.column_stack((2*(q[:,0]*q[:,2]+q[:,1]*q[:,3]),
                            2*(q[:,1]*q[:,2]-q[:,0]*q[:,3]),
                            1.-2*(q[:,0]**2+q[:,1]**2)))
        camera_up=up@world_to_camera.T
        offset=np.einsum('ij,ij->i',eye-pose[:,:3],up)-cut
        codes=np.rint((temperature+273.15)*100.).astype('<u2')
        arrays=(depth,body,surface,camera_up,offset,codes,u,v)
        dtypes=('f4','i2','?','f8','f8','u2','f8','f8')
        n=len(pose)
        expected=((162,288),)*3+((n,3),(n,),(n+1,2),(288,),(162,))
        for array,dtype,shape in zip(arrays,dtypes,expected):
            if array.shape!=shape or array.dtype!=np.dtype(dtype) or not array.flags.c_contiguous:
                raise ValueError(('Unexpected thermal layout',array.shape,array.dtype,shape,dtype))
        thermal=np.empty((162,288),dtype='<u2')
        material=np.empty(162*288,dtype='i2')
        size=self.run(*(a.ctypes.data for a in (*arrays,thermal,material)),n)
        if size<0:raise ValueError('Unexpected material index')
        return thermal,material[:size]


from functools import lru_cache


@lru_cache(maxsize=1)
def compiled():
    return Thermometer()


class Inventory:
    def __init__(self,geometry,food,boxes):
        self.run=compiled().lib.inventory
        self.run.argtypes=[ct.c_void_p]*7+[ct.c_int,ct.c_int]
        self.run.restype=None
        self.ids=np.ascontiguousarray(geometry.food_ids,dtype='i4')
        self.vertices=np.ascontiguousarray(np.vstack([geometry.hulls[k] for k in food]),dtype='f8')
        self.offsets=np.cumsum([0]+[len(geometry.hulls[k]) for k in food],dtype='i4')
        self.planes=np.ascontiguousarray([np.column_stack((n,c)) for n,_,c in
                                        (geometry.inner_planes[b] for b in boxes)],dtype='f8')
        self.bounds=np.empty((len(food),2),dtype='f8')
        self.ptrs=tuple(a.ctypes.data for a in (self.ids,self.vertices,self.offsets,self.planes,self.bounds))
        if self.planes.shape!=(3,36,4) or [geometry.L.index[b] for b in boxes]!=[0,1,2]:
            raise ValueError('09P wall or box layout')
        self.n=len(geometry.L.index)
        if min(self.ids)<0 or max(self.ids)>=self.n or self.vertices.shape!=(self.offsets[-1],3):
            raise ValueError('09P hull layout')

    def measure(self,pose,frames,box_index):
        if pose.shape!=(self.n,7) or frames.shape!=(self.n+1,3,3) or box_index not in (0,1,2):
            raise ValueError('09P pose layout')
        for a in (pose,frames):
            if a.dtype!=np.float64 or not a.flags.c_contiguous:raise ValueError('non-contiguous pose')
        self.run(pose.ctypes.data,frames.ctypes.data,*self.ptrs,len(self.ids),box_index)
        return self.bounds

class PaperBonds:
    """Batch the ticket reactions while retaining all 8 loads per bond."""
    def __init__(self, L, tags, clips, mass):
        self.run=compiled().lib.paper_bonds
        self.run.argtypes=[ct.c_void_p]*9+[ct.c_double,ct.c_int]
        self.run.restype=None
        self.tags=tags
        self.indices={k:L.index[k] for k in (*tags,*clips)}
        self.masses={k:mass[k] for k in tags}
        self.masses.update({k:sum(L.masses[p] for p in (k,*jaws)) for k,jaws in clips.items()})
        self.patch={k:np.concatenate([a.ravel() for a in L.bond_patches[k]]) for k in tags}
        self.ids=np.empty((len(tags),2),dtype='i4')
        self.offsets=np.empty((len(tags),3))
        self.weights=np.empty((len(tags),2))
        self.patches=np.empty((len(tags),24))
        self.loads=np.empty((len(tags),25))
        self.ptrs=tuple(a.ctypes.data for a in (self.ids,self.offsets,self.weights,self.patches,self.loads))
        self.pairs=None
        self.size=len(L.index)

    def update(self,L):
        pairs=tuple((top,L.latches[top]) for top in self.tags if top in L.latches)
        if not pairs:return
        if pairs!=self.pairs:
            for i,(top,base) in enumerate(pairs):
                self.ids[i]=self.indices[base],self.indices[top]
                self.weights[i]=self.masses[top],self.masses[base]
                self.patches[i]=self.patch[top]
            self.pairs=pairs
        for i,(top,base) in enumerate(pairs):
            self.offsets[i]=L.lock_offsets[top]
        arrays=(L.pose,L.geometry.frames,L.rate,L.spin)
        for a,shape in zip(arrays,[(self.size,7),(self.size+1,3,3),(self.size,3),(self.size,3)]):
            if a.dtype!=np.float64 or a.shape!=shape or not a.flags.c_contiguous:
                raise ValueError('Unexpected reaction field layout')
        self.run(*(a.ctypes.data for a in arrays),*self.ptrs,L.dt,len(pairs))
        for (top,base),out in zip(pairs,self.loads):
            if out[0]>.010:
                del L.latches[top]
                continue
            for point,load in out[1:].reshape(4,2,3):
                L.force(top,load,point)
                L.force(base,-load,point)
