"""Common vessel transform for liquid release, geometry and observation."""
import numpy as np
from math import cos, sin, sqrt, pi

def rotation(a):
    return np.array([[cos(a),0,sin(a)],[0,1,0],[-sin(a),0,cos(a)]])

def cup_lip(radius,h):
    # Low side, on the upper inner rolled edge.
    return np.array([.002-radius,0,h+.001])

def pivot(W):
    # Support axis forward of the wok. Tipping raises the lip over the catcher.
    return W+np.array([.198,0,.050])

def emit(s,i,index,local,origin,angle,omega,v0,m,T,target,radius,delay):
    if m<1.e-10:return
    offset=rotation(angle)@local
    p=origin+offset
    edge_v=v0+omega*np.array([offset[2],0,-offset[0]])
    direction=rotation(angle)@([1.,0,.28] if i==9 else [0,0,1.])
    speed=.255 if i==9 else (.193 if i<2 else .176)
    v=edge_v+direction*speed
    dz=p[2]-target[2]
    end=(v[2]+sqrt(v[2]**2+19.62*dz))/9.81
    number=len(s.pours)
    s.pours.append(dict(seq=number,tick=s.tick+1,dt=delay,lot=i,vessel=index,g=m,T_C=T,
        lip_local=local,pivot=origin.copy(),pitch=angle,omega=omega,xyz=p,velocity=v,flight=end))
    s.flow.append([i,p.copy(),v,m,T,-delay,end,number,target,radius])

def advance(s,dt):
    alive=[]
    for rec in s.flow:
        i,p,v,m,T,t,end,seq,target,radius=rec
        step=min(end,t+dt)-max(t,0.)
        rec[5]+=dt
        p+=v*step-[0,0,4.905*step*step];v[2]-=9.81*step
        if rec[5]<end:
            alive.append(rec);continue
        d=np.linalg.norm(p[:2]-target[:2])
        s.arrivals.append(dict(seq=seq,tick=s.tick+1,xyz=p,velocity=v,radial_m=d,margin_m=radius-d,g=m))
        s.fall+=m*.001*abs(v[2])
        if d>radius:s.spilt[i]+=m
        elif i<2:s.powder[i]+=m
        elif i==2:s.oil+=m
        elif i<8:s.jugmass[i-3]+=m
        elif i==9:s.waste+=m
        else:
            s.sauceT=(s.panmass.sum()*s.sauceT+m*T)/(s.panmass.sum()+m)
            s.panmass[i-10]+=m
    s.flow=alive

def cross_section(r,H,a,volume):
    # In the accelerating vessel, use the quasi-static free surface
    # capped by the interior cylinder. Solve the volume in local columns.
    x=np.linspace(-r,r,121)
    y=np.sqrt(np.maximum(0,r*r-x*x))
    c=max(.025,cos(a));sn=sin(a)
    lo,hi=-r,H+r
    for _ in range(21):
        mid=(lo+hi)*.5
        z=np.clip((mid-sn*x)/c,0,H)
        if (2*y*z).sum()*(x[1]-x[0])<volume:lo=mid
        else:hi=mid
    sel=z>0
    return x[sel],y[sel],z[sel]
