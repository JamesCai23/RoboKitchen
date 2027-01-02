import numpy as np
import ctypes
from pathlib import Path
class Leaves:
 def __init__(self,mesh,lib):
  self.fn=ctypes.CDLL(str(lib)).surfaces
  self.fn.restype=None
  self.fn.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*14
  self.r=mesh.rows;self.c=mesh.cols
  self.const=[np.ascontiguousarray(arg,dtype=np.float64)for arg in (
    mesh.tip,mesh.side+mesh.skew,mesh.arch,mesh.relief,mesh.profile,
    .005*np.sin(np.pi*mesh.t)-.002*mesh.t)]
  assert all(x.shape==(16,self.r,self.c) for x in self.const)
  self.y,self.h,self.th=(np.empty_like(self.const[0])for _ in range(3))
  self.v,self.n=(np.empty((2,16,self.r,self.c,3))for _ in range(2))
  self.box=np.empty((16,2,3),np.float32)
 def fill(self,mesh,food):
  state=np.column_stack([np.ravel(q) for q in (food.fold,food.angle,food.water,food.in_basket,mesh.volume,food.mass)]).astype('d')
  root=np.ascontiguousarray(food.root,'d')
  assert state.shape==(16,6) and root.shape==(16,3)
  arr=[*self.const,root,state,self.y,self.h,self.th,self.v,self.n,self.box]
  self.fn(self.r,self.c,*(x.ctypes.data for x in arr))
  mesh.thickness=self.th
  return self.v[0],self.v[1],self.n[0],self.n[1],self.box
