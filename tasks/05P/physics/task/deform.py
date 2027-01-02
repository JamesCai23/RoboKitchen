"""Fixed material grids. Only native body pose and current stroke, water and fracture drive the points."""
import ctypes as ct
import os,subprocess
from pathlib import Path
from .channel import *

def build(directory):
    target=directory/'deform.so'
    subprocess.run(['c++','-shared','-std=c++17','-O3','-ffp-contract=off','-fPIC',str(Path(__file__).with_suffix('.cpp')),'-o',str(target)],check=True)
    lib=ct.CDLL(str(target))
    fn=lib.deform
    board=lib.board
    board.argtypes=[ct.c_void_p]*9+[ct.c_double]*2
    board.restype=ct.c_int
    def solve(t,F,normal,friction):
        arrays=(t.p,t.v,t.rot,t.C,t.mass,t.wet,F,normal,friction)
        if not all(x.dtype==np.float64 and x.flags.c_contiguous for x in arrays):return False
        return bool(board(*(a.ctypes.data for a in arrays),1/240,BY))
    fn.board=solve
    normals=lib.lattice_normals
    normals.argtypes=[ct.c_int]*3+[ct.c_void_p]*2
    normals.restype=None
    fn.normals=normals
    fn.argtypes=[ct.c_int]*5+[ct.c_double]*5+[ct.c_void_p]*5
    fn.restype=None
    return fn

constant=np.array([BEVEL,LENGTH,PLUG_SET,WALL,BORE_SET,R],'d')
class Surface:
    def __init__(self,kernel,i,x,c,n=None):
        self.i=int(i)
        self.f=int(i)//10
        self.plug=int(int(i)%10>=8)
        self.split=SPLIT if i%10==8 else -SPLIT
        self.film=int(n is not None)
        self.normal=np.zeros(3) if n is None else np.ascontiguousarray(n,'d')
        self.center=np.ascontiguousarray(c,'d')
        self.base=np.ascontiguousarray(x,'d')
        self.out=np.empty(x.shape,'f')
        self.previous=np.ascontiguousarray(self.base-self.center,'f')
        self.pointers=[u.ctypes.data for u in (constant,self.base,self.center,self.normal,self.out)]
        self.fn=kernel
    def mesh(self,t,tip):
        h=H[self.f]
        # Native cutter position is measured separately for each actor.
        wall=np.linalg.norm(tip[:2])<WALL
        self.fn(len(self.base),self.plug,self.film,int(t.severed[self.f,0]),int(wall),
                h,tip[2],t.damage[self.f,0],min(.000015,t.wet[self.i]/(1000*.0038)),self.split,*self.pointers)
        return self.out

    def changed_points(self,t,tip):
        # At rest the pressure model can affect only a few regions of a
        # given actor. Do not dirty a mesh whose actual float32 input agrees.
        data=self.mesh(t,tip)
        if np.array_equal(data,self.previous):return None
        self.previous[:]=data
        return data
