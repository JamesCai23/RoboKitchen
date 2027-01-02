"""Evaluate independent tissue patches together. Only the Kit thread authors USD."""
import ctypes as c
from pathlib import Path
import math
import numpy as np
from . import ceramic
from .material import PLATE

_lib=c.CDLL(str(Path(__file__).with_name('libfinish.so')))
_batch=_lib.finish_batch
_batch.argtypes=[c.c_int,c.c_void_p,c.c_void_p]
_batch.restype=None

class Pieces:
    def __init__(self,meshes):
        self.meshes=meshes
        self.n=len(meshes)
        assert all([x[2] for x in items]==[True,False] for items in meshes)
        counts=[[len(x[3]) for x in items] for items in meshes]
        assert all(c==counts[0] for c in counts)
        self.ends=np.cumsum([0]+counts[0],dtype=np.int32)
        # One setup copy, packed as full-length planes. The geometry loop
        # streams XYZ, texture and coating without touching pigment data.
        self.data=np.empty((self.n,int(self.ends[-1])*14),'d')
        for row,items in zip(self.data,meshes):
            row[:]=np.concatenate([np.concatenate([x[k] for x in items]).ravel()
                                   for k in (3,5,6,4,7,8)])
        self.params=np.empty((self.n,21),'d')
        self.params[:,16:]=ceramic.BED,ceramic.RIM,ceramic.RISE,ceramic.STEP,math.cos(ceramic.STEP*.5)
        self.points=np.empty((self.n,self.ends[-1],3),'d')
        self.transmission=np.empty_like(self.points)
        # Hold owners for the previous immutable planes until the next
        # comparison completes. Values published into USD are never recycled.
        self.plane=[[None]*4 for _ in meshes]
        self.counts=tuple(map(int,counts[0]))*2
        self.flags=np.zeros((self.n,2),np.int32)
        self.last=[None]*self.n
        self.pose=[None]*self.n
        self.ptr=np.zeros((self.n,13),np.uintp)
        for i in range(self.n):
            self.ptr[i,:5]=[a.ctypes.data for a in (self.ends,self.data[i],self.params[i],
                                                      self.points[i],self.transmission[i])]
        self.args=(self.n,self.ptr.ctypes.data,self.flags.ctypes.data)

    def evaluate(self,gel,brown,dry,thickness,m,w,allocate):
        retired=[]
        active=[]
        self.flags.fill(0)
        for i in range(self.n):
            args=(gel[i],brown[i],dry[i],thickness[i])
            pose=None
            if w is not None and m.coat[i]>0:
                centre=w.pose[i,:3]-PLATE
                if centre[2]<=.113 and np.linalg.norm(centre[:2])<=.18:
                    pose=w.pose[i].tobytes()
                    self.params[i,4:13]=w.rot[i].ravel()
                    self.params[i,13:16]=centre
            old=self.last[i]
            color=args!=old
            if not color and self.pose[i]==pose:continue
            reshape=old is None or args[0]!=old[0] or args[2:]!=old[2:]
            # Off the plate the SIMD path goes straight to the renderer's
            # float32 plane. Refresh the double workspace on first seating.
            if pose is not None and self.pose[i] is None:reshape=True
            film=old is None or args[3]!=old[3]
            move=reshape or self.pose[i]!=pose
            self.params[i,:4]=args
            self.flags[i,0]=int(color)+2*int(reshape)+4*int(film)+8*(pose is not None)+16*int(move)+32*(old is None)
            row=self.ptr[i]
            row[5:9]=row[9:13]
            for k in range(0 if color else 2,4 if move else 2):
                retired.append(self.plane[i][k])
                self.plane[i][k],row[9+k]=allocate(self.counts[k])
            self.last[i]=args
            self.pose[i]=pose
            active.append(i)
        if active:_batch(*self.args)
        # Until here the native comparison reads the previous output.
        retired.clear()
        return active

    def publish(self,active,colour,updates,props):
        for i in active:
            bits=int(self.flags[i,1])
            while bits:
                flag=bits & -bits
                slot,j=divmod(flag.bit_length()-1,2)
                value=self.plane[i][2*slot+j]
                if isinstance(value,np.ndarray):value=colour(value)
                updates.append((props[i][j][slot],value))
                bits-=flag
