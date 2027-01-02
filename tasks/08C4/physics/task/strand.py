"""Material coordinates of individual noodles in the mass-bearing section solver."""
import numpy as np
from model import ptr,B
THREADS=5

class Filaments:
 def __init__(self,k):
  rng=np.random.default_rng(2908)
  self.groups=[];pieces=[];n=k.n
  self.egg=np.flatnonzero(n[:,8]==1)
  total=0
  for tag in np.unique(n[self.egg,9]):
   idx=np.flatnonzero(n[:,9]==tag)
   count=1+int(1.35*(len(idx)-1))
   # Nonuniform end positions and pitch. Retain the same fibres when soaked.
   s=np.linspace(0,1,count)[None,:]
   rand=lambda lo,hi:rng.uniform(lo,hi,(THREADS,1))
   left=rand(-.33,2.65);right=rand(-.33,2.65)
   t=left+(len(idx)-1-left-right)*s
   lo=np.clip(np.floor(t).astype(int),0,len(idx)-2)
   m=np.zeros((THREADS,count,16))
   m[:,:,0]=idx[lo];m[:,:,1]=t-lo
   m[:,0,2]=1;m[:,-1,3]=1
   m[:,1:,4]=np.diff(t,axis=1)*rand(.01025,.01115)
   m[:,:,5]=rand(.00084,.00105)
   # Stratify dry material across the section without annular arrays.
   ang=rand(0,2*np.pi)+t*rand(-.35,.35)
   radial=.00285*np.sqrt((rng.permutation(THREADS)[:,None]+.5)/THREADS)
   base=n[idx[lo],:3]*(1-m[:,:,1:2])+n[idx[lo+1],:3]*m[:,:,1:2]
   out=base-k.b[B,:3];out[:,:,2]=0;out/=np.linalg.norm(out,axis=-1,keepdims=True)
   m[:,:,6:9]=out*(radial*np.cos(ang))[...,None]
   m[:,:,8]=radial*np.sin(ang)
   # Different curl axes, sizes and wavelengths for each length. Contact,
   # hydration and oil release these strains in the relative motion solve.
   # The longer fold and the tighter crimp need not share an axis.
   # Store both in the original radial/vertical section. The mechanical
   # solve transports the material frame as the parent length tumbles.
   end=1+.32*(np.exp(-12*s)+np.exp(-12*(1-s)))
   for low,high,amp in ((.29,.58,.0135),(.71,1.25,.0068)):
    phase=rand(0,2*np.pi)+t*rand(low,high)+.52*np.sin(.18*t+rand(0,2*np.pi))
    bend=rand(.45*amp,amp)*np.sin(phase)*end
    axis=rand(0,2*np.pi)+t*rand(-.21,.21)
    m[:,:,9:12]+=out*(bend*np.cos(axis))[...,None]
    m[:,:,11]+=bend*np.sin(axis)
   self.groups.append((slice(total,total+count*THREADS),count))
   total+=count*THREADS;pieces.append(m.reshape(-1,16))
  self.f=np.concatenate(pieces)
  self.index=(self.f[:,0]+(self.f[:,1]>=.5)).astype('i')
  self.p=np.empty((total,3))
  self.step(k,True)
 def step(self,k,start=False):
  if not start and k.static & (1<<B) and k.m[10]==0:return
  k.lib.drape(ptr(self.f),ptr(self.p),len(self.f),int(start),ptr(k.n),ptr(k.b))
