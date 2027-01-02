"""Stationary, force-bearing food-to-food stacks rooted in the real catch."""
import numpy as np
from .spec import PATH,SCRAPS

class Support:
    base='/World/Catch/Base'
    def __init__(self,radii,sleeping=None):
        self.sleeping=sleeping
        self.radius=np.asarray(radii)
        self.index={PATH[k]:i for i,k in enumerate(SCRAPS)}
        self.load={}
        self.step=0
        self.held=[]
        self.time=0.

    def observe(self,h,poses,v,w,contacts):
        self.step+=1
        self.time+=h
        speeds=np.linalg.norm(v,axis=1)+self.radius*np.linalg.norm(w,axis=1)
        self.still=speeds<.012
        # A single ballistic touchdown cannot establish a resting stack.
        grouped={}
        for a,b,x,n,J,sep,c0,c1 in contacts:
            if abs(n[2])<.5 or n[2]*J[2]<=0 or not -.0004<=sep<=.00048:continue
            # PhysX impulse and normal are signed for actor zero.
            if n[2]<0:a,b,c0,c1=b,a,c1,c0
            i=self.index.get(a)
            if i is None or c0!=a+'/hull' or not self.still[i]:continue
            if b==c1==self.base:j=-1
            else:
                j=self.index.get(b)
                if j is None or j==i or c1!=b+'/hull' or not self.still[j]:continue
                if poses[i,2]<=poses[j,2]+.0003:continue
            edge=(i,j)
            grouped[edge]=grouped.get(edge,0.)+abs(J[2])/h
        for key,prior in tuple(self.load.items()):
            i,j=key
            if not self.still[i] or j>=0 and not self.still[j] or (self.time-prior[0]>.18 and
                    (self.sleeping is None and self.time-prior[0]>1.25 or
                     self.sleeping is not None and not (self.sleeping(i) and (j<0 or self.sleeping(j))))):
                del self.load[key]
                continue
            for k,snapshot in ((i,prior[4]),(j,prior[5])):
                if k<0:continue
                d=poses[k]-snapshot
                drift=float(d[:3]@d[:3])+4*self.radius[k]**2*float(d[3:]@d[3:])
                if drift>(.012*h+.000002 if key in grouped else .00001)**2:
                    del self.load[key];break
            else:
                if key not in grouped:
                    # Sleep stops the impulse stream. Keep a recent witness
                    # only within the 10-micrometre stationary envelope of
                    # both bodies and never refresh its source timestamp.
                    self.load[key]=(prior[0],self.step,prior[2]+h,*prior[3:])
        for (i,j),reaction in grouped.items():
            if reaction<.00005:continue
            prev=self.load.get((i,j))
            dwell=h+(prev[2] if prev and prev[1]==self.step-1 else 0.)
            self.load[i,j]=(self.time,self.step,dwell,reaction,poses[i].copy(),poses[j].copy() if j>=0 else None)

    def resolve(self,base,enclosed):
        # Require independent floor confirmation for the bottom body as well
        # as sufficient measured load on every link in the same chain.
        held=np.zeros(len(base),bool)
        evidence=[]
        ordered=sorted(self.load.items(),key=lambda item:-item[1][3])
        for _ in range(len(base)):
            updated=False
            for (i,j),(t,_,dwell,F,*_) in ordered:
                if held[i] or not enclosed[i] or not self.still[i] or dwell<.018:continue
                if j==-1:
                    if not base[i]:continue
                elif not held[j]:continue
                held[i]=updated=True
                evidence.append(dict(child=SCRAPS[i],support=SCRAPS[j] if j>=0 else self.base,
                    age_s=self.time-t,dwell_s=dwell,vertical_mN=F*1000,
                    asleep_confirmed=bool(self.sleeping and self.time-t>.18)))
            if not updated:break
        self.held=evidence
        return held & ~base
