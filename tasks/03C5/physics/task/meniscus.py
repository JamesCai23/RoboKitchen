"""Recompute every changed optical plate from the hydraulic support."""
import ctypes as ct
import numpy as np
from kernels import c, weights, smooth, fine
from model import sat, plates

class Work(ct.Structure):
    _fields_=[(x,ct.c_void_p) for x in ('bulk','head','wet','coat','skin','base','area',
        'depth','height','thick','ids','tri','edge','lengths','points')]+[('scale',ct.c_double)]
c.films.argtypes=[ct.POINTER(Work),ct.c_int,ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]
c.films.restype=None
axis=np.linspace(-.096,.096,193)
N=193**2

class Grids:
    def __init__(self):
        self.seed=None
        self.fields=np.empty((5,193,193))
        self.ids=np.empty(2*N,'i')
        self.tri=np.empty((10*N,3),'i')
        self.edge=np.empty((3*N,2),'i')
        self.lengths=np.empty(3,'i')
        self.points=np.empty((2*N,3))
    def job(self,key,f,skin):
        if key[:2]!=self.seed:
            bulk=fine(f.bed.z)
            h=fine(f.h)
            head=smooth(bulk+h,1.38)
            coat=smooth(h,1.08)
            wet=sat((coat-.000042)/.00049)
            self.constants=bulk,head,wet*wet*(3-2*wet),coat
            self.seed=key[:2]
        assert skin.shape==(193,193) and skin.dtype==np.float64 and skin.flags.c_contiguous
        return Work(*(x.ctypes.data for x in (*self.constants,skin,*self.fields,self.ids,
            self.tri,self.edge,self.lengths,self.points)),1.)
    def pack(self):
        m,_,n=self.lengths
        if not n:return
        depth=1-np.exp(-self.fields[4].ravel()[self.ids[:2*n]%N]/.00092)
        color=np.array([.49,.31,.128])+depth[:,None]*np.array([.445,.55,.548])
        return self.points[:2*n].copy(),self.tri[:m].copy(),color

def interfaces(s,b):
    if not hasattr(s,'grids'):s.grids={}
    changes={}
    for i,f in enumerate(b.films):
        if not f.ids:continue
        key=(f.h.tobytes(),f.bed.z.tobytes(),f.vol.sum(),s._skin[i].tobytes())
        if i not in s._plates or key!=s._plates[i][0]:
            if i not in s.grids:s.grids[i]=Grids()
            changes[i]=key
    if changes:
        n=len(changes)
        args=(Work*n)(*(s.grids[i].job(key,b.films[i],s._skin[i]) for i,key in changes.items()))
        centers=plates[list(changes)]
        for phase,sigma in enumerate((1.16,1.62,None)):
            if phase:
                for job,(i,key) in zip(args,changes.items()):
                    job.scale=key[2]/(s.grids[i].fields[phase+1].sum()*1.e-6)
            kernel=weights(sigma) if sigma else axis
            c.films(args,n,phase,kernel.ctypes.data,len(kernel)//2,axis.ctypes.data,centers.ctypes.data)
        for i,key in changes.items():
            values=s.grids[i].pack()
            if values:s._plates[i]=key,*values
            else:s._plates.pop(i,None)
    for i,f in enumerate(b.films):
        if f.ids and i in s._plates:s.mesh('creamFilm',*s._plates[i][1:],b.creamT[i])
