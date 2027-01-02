"""Precompute surface texture coordinates only. Apply heat and moisture live."""
import ctypes as ct
from pathlib import Path
import numpy as np
from .geometry import noise
from .solver import M,INITIAL,KIND,HI,LO
from .film import D as ptr
shade=ct.CDLL(str(Path(__file__).with_name('patina.so'))).patina
shade.argtypes=[ct.c_int,ptr]+[ct.c_double]*5+[ptr]
shade.restype=None
def colours(self,n,region,p,c):
    k=self.k;i=k.ix[n];v=k.h[i];d=k.b[i]
    if d[KIND] not in (1,2):return c
    inside=region=='Inside';j=0 if region=='FaceA' else 1
    meat=d[KIND]==2
    key=(n,region)
    if key not in self.textures:
        grain=c.mean(1)/max(.001,c.mean())
        pos=p+k.records[n][2];seed=12 if i<17 else 46 if i<25 else 72
        macro=noise(pos,[.013,.008,.004],seed)
        meso=noise(pos,[.0042,.0037,.0033],seed+2)
        fleck=noise(pos,[.0014,.0017,.0014],seed+3)
        t=np.empty((len(p),11));t[:,:3]=c;t[:,3]=grain
        t[:,4]=.76+(.32*macro+.34*meso+.29*fleck)+.42*(1.-grain)
        t[:,5]=.077*macro+.048*fleck
        t[:,6]=np.clip((abs(p[:,2])-.007)/.008,0,1)**2 if inside and meat else 1.
        t[:,7]=1+(.038*meso+.047*fleck)
        t[:,8]=p[:,2];t[:,9]=0.
        t[:,10]=np.clip(.81+.27*meso-.3*fleck,0,1)
        self.textures[key]=t
    t=self.textures[key]
    den=v[13 if inside else 12+2*j] if meat else 0.
    film=min(1.,max(0.,v[7]*1.48)) if meat and inside else 0.
    beta=(v[3]+v[4])*.205 if meat and inside else v[3+j]*(.37 if inside else 1.)
    wet=[0.,0.]
    if not meat and (k.bound[i,0]>0 or k.bound[i,1]>0):
        capacity=.122*d[INITIAL]
        wet=(min(1.,max(0.,k.bound[i,0]/capacity)),min(1.,max(0.,k.bound[i,1]/capacity)))
        span=d[LO]+d[HI]
        if self.cache.get(('span',key))!=span:
            t[:,9]=np.clip(.5+t[:,8]/span,0,1)
            self.cache['span',key]=span
    # The same region may be requested by both dry mesh and wet prim.
    signature=(den,beta,film,*wet,d[LO],d[HI])
    slot=('pigment',key)
    old=self.cache.get(slot)
    if old is not None and old[0]==signature:return old[1]
    out=np.empty(c.shape)
    shade(len(p),t,den,beta,film,*wet,out)
    self.cache[slot]=signature,out
    return out
