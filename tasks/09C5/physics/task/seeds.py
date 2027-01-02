"""Ballistic 3 mg seeds; swept contacts with native convex food in its current frame."""
import numpy as np
from .material import TRAY
from .candidates import Candidates

class Seeds:
    def __init__(self,w,rng,count=6000):
        self.w=w;self.rng=rng;self.count=count;self.n=0;self.owner=np.full(count,-2)
        self.x=np.zeros((count,3));self.v=self.x.copy();self.local=self.x.copy();self.hit=0.
        self.planes=[]
        self.attached={}
        for hull in w.scene.hulls:
            eq=np.unique(np.round(hull.equations,6),axis=0)
            self.planes.append(eq)
        self.candidates=Candidates(self)
    def emit(self,p,n):
        n=min(n,self.count-self.n);sl=slice(self.n,self.n+n)
        self.x[sl]=p+self.rng.normal(0,[.009,.009,.002],(n,3))
        self.v[sl]=self.rng.normal(0,[.079,.079,.036],(n,3))
        self.n+=n;return n
    def step(self,mat):
        w=self.w;self.hit=0.
        if not self.n:return
        film=mat.film_m
        free=np.flatnonzero(self.owner[:self.n]==-2)
        if len(free):self.candidates.begin(w)
        for _ in range(5):
            if not len(free):break
            self.v[free,2]-=.0981;self.x[free]+=.01*self.v[free]
            # Same five swept tests, but points already on the liner or a
            # bite cannot hit a new facet. Resolve in original piece order.
            free=np.ascontiguousarray(free,dtype=np.int64)
            for i,(p,r,eq) in enumerate(zip(w.pose,w.rot,self.planes)):
                if mat.coat[i]<=1e-6:continue
                ids=self.candidates.nearby(i,free,.00068+film[i])
                if not len(ids):continue
                local=(self.x[ids]-p[:3])@r
                ds=local@eq[:,:3].T+eq[:,3]
                face=ds.argmax(1);dep=ds[np.arange(len(ids)),face];support=.00068+film[i];inside=dep<support;hit=ids[inside]
                if len(hit):
                    self.local[hit]=local[inside]+(support-dep[inside,None])*eq[face[inside],:3]
                    self.attached[i]=None
                    self.owner[hit]=i;self.hit+=float(np.sum(abs(self.v[hit,2])))*3e-6
            ids=free[self.owner[free]==-2]
            tray=(abs(self.x[ids,0]-TRAY[0])<.169)&(abs(self.x[ids,1]-TRAY[1])<.116)
            support=np.where(tray,TRAY[2]+.0028,.9157)
            landed=self.x[ids,2]<support;j=ids[landed]
            self.hit+=float(np.sum(abs(self.v[j,2])))*3e-6
            self.x[j,2]=support[landed];self.owner[j]=-1
            free=ids[~landed]
        for i,ids in self.attached.items():
            if ids is None:
                ids=self.attached[i]=np.flatnonzero(self.owner[:self.n]==i)
            self.x[ids]=self.local[ids]@w.rot[i].T+w.pose[i,:3]
