"""One polygonal cavity for the steel, the free surface and the discharge law.
Coordinates are metres from the centre of the underside. +x is the pouring edge.
"""
import numpy as np
from math import pi, sin, cos

RINGS = 128
DENSITY = 1.01  # soup g/mL
DOSE = 210.0   # g, working load, subordinate to available soup and hydraulic inflow
INNER = np.array([(0,1.6),(46.5,1.6),(52,2.45),(56,4.35),(58.4,7),
                  (59.9,10.8),(60.6,15),(61,22.5)],float)*.001
OUTER = np.array([(0,0),(46.5,0),(52.5,.95),(56.8,3.14),(59.55,6.22),
                  (61.22,10.35),(62,14.84),(62.45,21.6),(62.29,22.17),
                  (61.9,22.5)],float)*.001
PROFILE = np.vstack((OUTER, INNER[::-1]))
R,H = INNER[-1]
r,z = INNER.T
# Integrate the actual regular polygons, including the chordal deficit.
CAP = float(RINGS*sin(2*pi/RINGS)/6*1e6 * np.diff(z)@(r[:-1]**2+r[1:]**2+r[1:]*r[:-1]))
assert CAP*DENSITY > DOSE

theta = np.arange(RINGS)*(2*pi/RINGS)
wall = np.stack(np.broadcast_arrays(r[:,None]*np.cos(theta),r[:,None]*np.sin(theta),
                                     z[:,None]),axis=-1)
# Outward normals of the enclosed liquid, including a temporary flat lid.
a=wall[:-1].reshape(-1,3)
b=np.roll(wall[:-1],-1,axis=1).reshape(-1,3)
d=wall[1:].reshape(-1,3)
e=np.roll(wall[1:],-1,axis=1).reshape(-1,3)
A=np.vstack((a,b,wall[-1]))
B=np.vstack((b,e,np.roll(wall[-1],-1,axis=0)))
C=np.vstack((d,d,np.broadcast_to([0,0,H],wall[-1].shape)))
normal=np.cross(B-A,C-A)*(1.e6/6)
offset=(normal*A).sum(1)

def section(angle):
    """Volume and boundary of a horizontal cut through the posed inner facets."""
    up=np.array([-sin(angle),0.,cos(angle)])
    levels=np.stack((A@up,B@up,C@up))
    low,mid,high=np.sort(levels,axis=0)
    factor=normal@up
    lip=H*up[2]+R*up[0]
    def below(height):
        # The signed tetrahedra have an apex in the cut plane. On each
        # triangle the surviving area is a quadratic in the cut height.
        span=high-low
        f=np.where(height<mid,
            (height-low)**2 / np.maximum(1e-28,span*(mid-low)),
            1-(high-height)**2 / np.maximum(1e-28,span*(high-mid)))
        f=np.where(height>=high,1.,np.where(height<=low,0.,f))
        return float(np.clip((offset-height*factor)@f,0.,CAP))
    def outline(volume):
        lo,hi=low.min(),lip
        if hi<=lo or volume<=0:return None
        if volume < below(lip)-1.e-7:
            for _ in range(34):
                h=(lo+hi)*.5
                if below(h)<volume:lo=h
                else:hi=h
        # Intersections with the horizontal rings and longitudinal edges.
        # Each quad is planar. The convex boundary is sorted in world azimuth.
        endpoints=np.concatenate((wall[1:],np.roll(wall,-1,axis=1)))
        start=np.concatenate((wall[:-1],wall))
        l=start@up
        u=endpoints@up
        mask=(l<hi)^(u<hi)
        p=start[mask]+(endpoints-start)[mask]*((hi-l[mask])/(u-l)[mask])[:,None]
        if len(p)<3:return None
        q=p-p.mean(0)
        return p[np.argsort(np.arctan2(q[:,1],q[:,0]*up[2]-q[:,2]*up[0]))]
    return lip,below,outline

def retained(angle):
    if angle<=0:return CAP
    if angle>=pi/2:return 0.
    lip,below,_=section(angle)
    return below(lip)

def gap(angle):
    return min((R-rr)*sin(angle)+(zz-H)*cos(angle) for rr,zz in PROFILE)
