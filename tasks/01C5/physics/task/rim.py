"""Unilateral support of the slotted turner on turned vessel profiles (metres).
Constrain vertical travel along the hand guide. It takes the lateral reaction
and torque. The fixture is free in Z. Use the very same steel as USD.
"""
from functools import lru_cache
from math import pi, cos
import numpy as np

# Countersunk pan bottom, slope changes, rolled lip, outside and base.
PAN=[(.001,-.010),(.141,-.010),(.159,-.002),(.167,.015),(.173,.046),
     (.172,.048),(.169,.048),(.165,.023),(.151,.003),(.142,0),(.001,0)]
FACETS=144
def dish(r,h):
    return [(.0001,0),(.76*r,0),(.85*r,.003),(.961*r,h-.003),(.965*r,h),(.986*r,h+.001)]

def envelope(profile,n):
    a=np.array(profile,dtype=float)
    # The polygon apothem is a lower bound on the opening in every azimuth.
    a[:,0]*=cos(pi/n)
    return a
pan_inner=envelope(PAN[6:][::-1],FACETS)
plate_inner=envelope(dish(.149,.012),80)

@lru_cache(None)
def edge_indices():
    from .shapes import steel
    f=steel()[1]
    edges=np.concatenate((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]))
    return np.unique(np.sort(edges,axis=1),axis=0).T

def clearance(pts,centre,profile):
    # On each straight mesh edge the chord between endpoint radii
    # bounds the actual radius from above. On the triangle, the resulting
    # piecewise-affine vertical gap reaches its minimum at a corner or an
    # intersection of a profile break with an edge. This includes the
    # underside, the bridge and both sides of every real opening.
    q=pts-centre
    r=np.hypot(q[:,0],q[:,1])
    z=q[:,2]
    x,h=profile.T
    gap=z-np.interp(r,x,h)
    i=gap.argmin()
    value=float(gap[i])
    point=pts[i]
    a,b=edge_indices()
    # Only downward changes of profile slope can create interior minima.
    slopes=np.diff(h)/np.diff(x)
    for j in 1+np.where(np.diff(np.r_[slopes,0.])<0.)[0]:
        u=x[j]
        side=r<u
        hit=(side[a]!=side[b]) & (np.minimum(z[a],z[b])-h[j]<value)
        if not hit.any():continue
        l,k=a[hit],b[hit]
        t=(u-r[l])/(r[k]-r[l])
        g=z[l]+(z[k]-z[l])*t-h[j]
        i=g.argmin()
        if g[i]<value:
            value=float(g[i])
            point=pts[l[i]]+t[i]*(pts[k[i]]-pts[l[i]])
    return value,point

def init(m):
    m.guide_impulse=np.zeros(2)
    m.guide_peak=np.zeros(2)
    m.guide_min=[None,None]
    m.guide_loaded=[None,None]
    m.guide_contact_s=np.zeros(2)
    m.guide_work=0.
    m.on_surface=False
    reset(m)

def reset(m):
    m.guide_N=0.
    m.guide_point=None
    m.guide_name=None
    m.guide_gap=[None,None]
    m.guide_hit=0.
    m.guide_rub=0.

def project(m,h,pan,hob):
    from .shapes import steel
    from .turner import frame
    v=steel()[0]@frame(m.handle_angle,m.pitch)+m.spade
    lo=v[:,:2].min(0)
    hi=v[:,:2].max(0)
    rows=[]
    m.guide_gap=[None,None]
    for k,(centre,radius,profile) in enumerate(((pan,.173,pan_inner),(hob,.149,plate_inner))):
        # Include the outer lip on approach and departure. Outside this
        # cylinder only the worktop can support the parked blade.
        d=centre[:2]-np.clip(centre[:2],lo,hi)
        if d@d>radius**2:continue
        g,p=clearance(v,centre,profile)
        rows.append((g,k,p))
    if not rows:
        m.on_surface=False
        return
    gap,k,point=min(rows,key=lambda q:q[0])
    dz=max(0.,.000045-gap)  # 45 micron steel/finish contact allowance
    for val,i,_ in rows:
        m.guide_gap[i]=val+dz
        if m.guide_min[i] is None or m.guide_min[i]>val+dz:m.guide_min[i]=val+dz
    if dz:
        mass=.104
        impulse=mass*dz/h
        load=impulse/h
        m.spade[2]+=dz
        m.spv[2]+=impulse/mass
        m.guide_impulse[k]+=impulse
        m.guide_peak[k]=max(m.guide_peak[k],load)
        m.guide_contact_s[k]+=h
        m.guide_work+=impulse*(m.spv[2]-.5*impulse/mass)
        if load>m.guide_N:
            m.guide_N=load
            m.guide_point=point+[0.,0.,dz]
            m.guide_name=('panwall','turnplate')[k]
        if not m.on_surface:m.guide_hit+=impulse
        m.guide_rub+=.12*impulse*np.linalg.norm(m.spv[:2])
    m.on_surface=bool(dz)

def observe(m):
    return dict(pair=['panwall','turnplate'],gap_m=m.guide_gap,minimum_m=m.guide_min,
                loaded_minimum_m=m.guide_loaded,peak_tick_N=m.guide_N,point_m=m.guide_point,
                surface=m.guide_name,impulse_Ns=m.guide_impulse,peak_N=m.guide_peak,
                touch_s=m.guide_contact_s,impact_Ns=m.guide_hit,rub_J=m.guide_rub,
                work_J=m.guide_work)
