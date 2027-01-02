"""Ladle contact uses the bowl's actual piecewise linear inner profile."""
import math
import numpy as np
from .design import STEM, STEM_R

height=np.linspace(.003,.093,28)
radius=np.sqrt(.026**2+.118*height)
height=np.r_[height,.094]
radius=np.r_[radius,radius[-1]-.001]
# Cup meridians at the tessellated rings and rim, plus stem swept radius.
r=np.linspace(.0001,.042,21)
theta=np.arange(72)*2*np.pi/72
cup=np.array([(u*np.cos(a),u*np.sin(a),.031*(u/.042)**2+lip)
        for lip in (0.,.0012) for u in r for a in theta])
stem=np.vstack([np.linspace(a,b,45) for a,b in zip(STEM,STEM[1:])])
samples=np.vstack([cup,stem])
pad=np.r_[np.zeros(len(cup)),np.full(len(stem),STEM_R)]
# Sagitta of the bowl's polygon between facets. Its vertices are aligned
# with +X and -X, so measure to the nearest actual facet plane.
def wall(l,b):
    c,s=math.cos(l.a),math.sin(l.a)
    x,y,z=samples.T
    dx=x*c+z*s
    dz=z*c-x*s
    h=l.p[2]+dz-b.p[2]
    valid=(h>.003)&(h<.094)
    if not valid.any():return None
    rx=l.p[0]-b.p[0]+dx
    ry=l.p[1]-b.p[1]+y
    ang=(np.floor(np.arctan2(ry,rx)*36/np.pi)+.5)*np.pi/36
    cx,cy=np.cos(ang),np.sin(ang)
    j=np.clip(np.searchsorted(height,h)-1,0,len(height)-2)
    slope=(radius[j+1]-radius[j])/(height[j+1]-height[j])
    apothem=math.cos(math.pi/72)
    norm=np.hypot(1.,slope*apothem)
    gap=((radius[j]+(h-height[j])*slope)*apothem-rx*cx-ry*cy)/norm-pad
    gap[~valid]=np.inf
    i=int(gap.argmin())
    # Symmetric adjacent facets meet at the meridian. Use the resultant
    # there, to keep the load on the centreline of the guided cup.
    if abs(ry[i])<1.e-5:
        n=np.array([-math.copysign(1.,rx[i]),0.,slope[i]])/math.hypot(1.,slope[i])
    else:
        n=np.array([-cx[i],-cy[i],slope[i]*apothem])/norm[i]
    return float(gap[i]),n,np.array([dx[i],y[i],dz[i]])

def reaction(m,l,b,dt,bowl_load):
    if (np.linalg.norm(l.p[:2]-b.p[:2])>.112 or
        not .008<l.p[2]-b.p[2]<.11):return
    hit=wall(l,b)
    if hit is None:return
    g,n,d=hit
    m.rim_min=g if m.rim_min is None else min(g,m.rim_min)
    lever=d[2]*n[0]-d[0]*n[2]
    # Predict the free semi-implicit step including the already applied
    # handle force/torque and scale acceleration. Gravity cancels.
    dv=(l.lastforce-[0,0,m.ladle*.00981-m.displaced*1.055e6*.00981])/l.mass
    dv[2]-=bowl_load/b.mass
    approach=-float(n@(l.v-b.v+dt*dv)+lever*(l.w+dt*l.lasttorque/l.inertia))
    margin=.000065
    if approach*dt<=g-margin:return
    inv=1/l.mass+lever**2/l.inertia+n[2]**2/b.mass
    J=min(5.*dt,max(0.,approach-(g-margin)/dt)/inv)
    if not J:return
    f=J/dt*n
    l.force(f,l.p+d)
    b.force(-f)
    event=dict(time_s=m.t+min(dt,max(0.,(g-margin)/max(1e-8,approach))),
        point_m=(l.p+d).tolist(),normal=n.tolist(),force_N=f.tolist(),gap_m=g,
        approach_m_s=approach,impulse_Ns=J,incident_J=.5*approach**2/inv)
    m.strikes.append(event)
    m.taps.append(event)
    m.signal['tap']=J
    if len(m.strikes)==1:m.event.append(('ladle_wall',event['time_s']))
