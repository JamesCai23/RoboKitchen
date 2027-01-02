"""Vertical jet sampled on the same moving surface grids used by Finish.build."""
import numpy as np
import ctypes as ct
from pathlib import Path
import weakref
lib=ct.CDLL(str(Path(__file__).with_name("surface.so")))
P=ct.c_void_p
lib.build.argtypes=[P,ct.c_int];lib.build.restype=P
lib.free_tree.argtypes=[P];lib.free_tree.restype=None
lib.trace_batch.argtypes=[P,P,ct.c_int,P,P,P,P,P,ct.c_int,ct.c_double,P,P]
lib.trace_batch.restype=None
from .model import HOTIP

BASIN = .714
# Equal area quadrature. A centre cell and three annuli, 6k cells on ring k.
def ring(n, radius, phase=0.):
    a = (np.arange(n) + phase) * (2*np.pi/n)
    return np.column_stack((np.cos(a), np.sin(a))) * radius

DISK = np.vstack(([0., 0.], *(ring(6*k, np.sqrt((1+3*k*k)/37), .25*k)
                               for k in range(1, 4))))
# The stream has 23 sides with one repeated seam column.
RIM = ring(23, 1.)
FULL = np.vstack((DISK,RIM))
N = len(DISK)

def profile(flow, time, u):
    return .004*np.sqrt(flow/109.)*(1-.19*u+.037*np.sin(u*80.+time*58.))

class Surface:
    def __init__(self, food):
        faces = []
        for patch in food['parts']:
            # Exteriors of the intact lots only. Inside faces cannot take a dose.
            if patch.name not in ('peel','lenticel','rind','papilla','calyx','stalk','pith'):
                continue
            p = patch.p
            a,b,c,d = p[:-1,:-1],p[:-1,1:],p[1:,1:],p[1:,:-1]
            for corners in ((a,b,c),(a,c,d)):
                faces.append(np.stack(corners, axis=-2).reshape(-1,3,3))
        tri=np.ascontiguousarray(np.concatenate(faces),dtype=np.float64)
        self.tree=lib.build(tri.ctypes.data,len(tri))
        weakref.finalize(self,lib.free_tree,self.tree)
        self.extent=np.linalg.norm(tri,axis=2).max()

class Jet:
    def __init__(self, food):
        self.surfaces = [Surface(f) for f in food]
        self.trees = (P*len(self.surfaces))(*(s.tree for s in self.surfaces))
        self.radii = np.array([s.extent for s in self.surfaces])

    def trace(self, task, p, rim=False):
        radius = profile(task.flow, task.d.time, 1.)
        xy = HOTIP[:2]+radius*(FULL if rim else DISK)
        xy=np.ascontiguousarray(xy,float)
        top = np.full(len(xy), BASIN)
        owner = np.full(len(xy), -1, dtype=int)
        rotations=task.d.xmat
        ids=task.ii
        if not (p.dtype==rotations.dtype==np.float64 and ids.dtype==np.int64 and
                p.flags.c_contiguous and rotations.flags.c_contiguous and ids.flags.c_contiguous):
            raise ValueError('Noncontiguous jet input')
        lib.trace_batch(self.trees,self.radii.ctypes.data,len(self.surfaces),p.ctypes.data,
                        rotations.ctypes.data,ids.ctypes.data,HOTIP.ctypes.data,xy.ctypes.data,
                        len(xy),radius,top.ctypes.data,owner.ctypes.data)
        return np.column_stack((xy,top)),owner
