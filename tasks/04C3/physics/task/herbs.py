"""Continuous perilla coordinates; only cut strips can relax into the bundle."""
from functools import lru_cache
import numpy as np

# Preserve the support point used by the previous bundle contact solver.
foot=np.array([0.010614317645955862, -0.0027226311141304604, 0.0])
U,V=7,50

@lru_cache(None)
def strips():
    layers=[]
    u,v=np.meshgrid(np.linspace(0,1,U),np.linspace(0,1,V),indexing='ij')
    for j in range(4):
        rng=np.random.default_rng(628+j)
        n=24
        def r():return rng.uniform(-1,1,(n,1,1))
        along=(np.arange(n)[:,None,None]+.5)/n
        length=(.055+.004*r())*np.sin(np.pi*along)**.64
        # Integrate a strip by its tangent; end arc length follows leaf width.
        phase=np.pi*r()
        theta=np.pi*r()+(.85+.7*r())*np.sin(v*5+phase)+r()*4*(v-.5)
        pitch=.59*np.sin(v*(5+2*r())+phase)+.43*r()-.51*(v-.5)
        tangent=np.stack((np.cos(theta)*np.cos(pitch),np.sin(theta)*np.cos(pitch),np.sin(pitch)),axis=-1)
        centre=np.cumsum(tangent,axis=2)*length[...,None]/V
        centre-=centre.mean(axis=2,keepdims=True)
        centre[...,0]+=.016*r()
        centre[...,1]+=.008*r()
        # Curl the cross-section, then twist around the strip axis.
        twist=phase+v*(3.8+2*r())+.79*np.sin(v*10+phase)+1.02*(u-.5)
        width=(u-.5)*(.00253+.00035*r())*(.21+.79*np.sin(np.pi*v)**.21)*(1+.09*np.sin(51*v+phase))
        dx=-np.sin(theta)*np.cos(twist)-np.cos(theta)*np.sin(pitch)*np.sin(twist)
        dy=np.cos(theta)*np.cos(twist)-np.sin(theta)*np.sin(pitch)*np.sin(twist)
        dz=np.cos(pitch)*np.sin(twist)
        pts=centre+width[...,None]*np.stack((dx,dy,dz),axis=-1)
        # Tucked edges and springy ends give a loosely interwoven mound.
        pts[...,0]=.040*np.tanh(pts[...,0]/.040)
        pts[...,1]=.016*np.tanh(pts[...,1]/.016)
        z=pts[...,2]
        z-=z.min(axis=(1,2),keepdims=True)
        z+=.0012*j+.0028*(1+r())
        z[:3]-=z[:3].min(axis=(1,2),keepdims=True)
        if j==0:
            ii=np.unravel_index(np.argmin(z[0]),z[0].shape)
            pts[0]+=foot-pts[0][ii]
        layers.append(pts)
    return np.array(layers)
