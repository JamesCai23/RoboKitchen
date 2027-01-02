"""Sloping-bottom serving ladle. All coordinates in m, liquid density 1 g/ml.
The low +x edge tips down. Retained volume is the cavity BELOW that lip,
not the entire submerged volume. Overlying soup remains part of the bath.
"""
import numpy as np
from math import sin,cos,tan,pi,atan,sqrt

R=.073
H=.024
pitch=.290
skin=.0010
floor_gap=.00065
max_angle=atan(pitch)
N=96
phi=np.arange(N)*2*pi/N
arc=np.cos(phi)
# Broad pressed base rolls into a narrow side and a rounded rim. The pivot
# is the underside centre, so the rear heel is below it when carried level.
def profile(a):
    x=np.cos(a)[None,:]
    r=np.array([0,.067,.070,.072,.0737,.0741,.074,.073,.073,.0715,.069,.067,0])[:,None]
    z=np.array([0,0,.00017,.00053,.0013,0,0,0,.00154,.00119,.00104,.001,.001])[:,None]+pitch*r*x
    z[5:8]=np.array([H-.00061,H,H])[:,None]
    return np.stack((r*x,r*np.sin(a)[None,:],z),axis=-1)
boundary=profile(np.array([0.,pi])).reshape(-1,3)
def heel(a):
    return float(np.min(boundary[:,2]*cos(a)-boundary[:,0]*sin(a)))
def lip(d):
    a=d.tilt
    return d.p+[R*cos(a)+H*sin(a),0,H*cos(a)-R*sin(a)]
def bottom(r,x):
    return pitch*x+np.interp(r,[0,.067,.069,.0715,R],[skin,skin,.00104,.00119,.00154])
# Equal-area quadrature of columns below the horizontal free surface.
rad=R*np.sqrt((np.arange(32)+.5)/32)[:,None]
xx=rad*arc
bottom_z=bottom(rad,xx)
def volume(a,h):
    return pi*R*R*1.e6*np.maximum(0,np.minimum(H,h/cos(a)+xx*tan(a))-bottom_z).mean()
def capacity(a):
    if a>=pi/2:return 0.
    return volume(a,H*cos(a)-R*sin(a))
def height(a,g):
    low=heel(a);high=H*cos(a)+R*abs(sin(a))
    for _ in range(21):
        h=.5*(low+high)
        if volume(a,h)<g:low=h
        else:high=h
    return high
def plan(g,level):
    # Size the stroke by the undisturbed head AFTER pickup. Even without
    # credit for displacement keep the inner rim wet and the heel clear.
    lo=.065;hi=max_angle
    for _ in range(24):
        a=.5*(lo+hi)
        cap=capacity(a)
        depth=H*cos(a)-R*sin(a)-heel(a)+floor_gap
        if cap>g or depth+.0017>level-cap*1e-6/(pi*.108**2):lo=a
        else:hi=a
    a=hi
    cap=capacity(a)
    z=max(floor_gap-heel(a),level-(H*cos(a)-R*sin(a))-.009)
    return a,z,min(g,cap)
def displaced(d,pot,base):
    # Solve the level outside the ladle. Below the low edge the cup
    # excludes both steel and captive liquid from the surrounding bath.
    a=d.tilt
    if d.p[2]-pot[2]>.05+base or a<.04 or a>.34 or np.linalg.norm(d.p[:2]-pot[:2])>.023:
        return base
    c=cos(a);t=tan(a);z=d.p[2]-pot[2]
    top=H-(R-xx)*t
    area_ratio=(R/.108)**2
    h=base
    for _ in range(12):
        h1=base+area_ratio*np.maximum(0,np.minimum(top,(h-z)/c+xx*t)-pitch*xx).mean()
        if abs(h-h1)<1.e-7:break
        h=h1
    return h1
def intake(s,d):
    a=d.tilt;p=lip(d);base=s.still_level()
    H0=s.liquid();head=s.pot[2]+H0-p[2]
    gap=d.p[2]+heel(a)-s.pot[2]
    offset=np.linalg.norm(d.p[:2]-s.pot[:2])
    if a<.06 or a>max_angle+.002 or head<=.00025 or offset>.023 or gap<-.000001:return
    # Integrate the free overflow law along the actual wetted arc. The
    # unloaded surface has up to 0.15 mm of texture away from the meniscus.
    h=np.maximum(0,head-R*sin(a)*(1-arc)-.00018)
    flux=.60*(2/3)*sqrt(2*9.81)*(2*pi*R/N)*np.sum(h**1.5)*1.e6
    before=s.cup.sum()
    available=capacity(a)-before
    dm=min(.05*flux,available,s.stroke_goal-before,s.pan.sum(),
           max(0.,base+s.pot[2]-p[2]-.00025)*pi*.108**2*1e6)
    if dm<=1.e-8:return
    parcel=s.pan*(dm/s.pan.sum())
    s.pan-=parcel;s.cup+=parcel;d.m=.42+s.cup.sum()*.001
    s.ladleT=(before*s.ladleT+dm*s.bulk)/(before+dm)
    s.audio[2]+=dm
    s.intake_g=dm
    s.event('intake',bowl=s.bowl_index,stroke=s.stroke,lip_xyz=p,tilt=a,pan_xyz=s.pot.copy(),
            immersed_arc_m=np.count_nonzero(h)*2*pi*R/N,head_before_m=head,
            head_after_m=s.pot[2]+s.liquid()-p[2],undisplaced_after_m=s.pot[2]+s.still_level()-p[2],
            heel_gap_m=gap,flow_limit_g_s=flux,g=dm,cup_g=s.cup.sum(),capacity_g=available+before,
            pan_g=s.pan.sum(),load_kg=d.m,cup_C=s.ladleT)

def surface(d,g):
    # Intersect the free plane with the pitched floor and flared edge.
    a=d.tilt
    z=height(a,g)/cos(a)
    slope=tan(a)-pitch
    x=np.linspace(-R,R,191)
    depth=z+slope*x
    radius=np.interp(depth,[skin,.00104,.00119,.00154],[.067,.069,.0715,R])
    wet=(depth>skin)&(radius>=abs(x))
    x=x[wet,None]
    if not len(x):return
    y=np.sqrt(np.maximum(0.,radius[wet,None]**2-x*x))*np.linspace(-1,1,49)
    return np.stack(np.broadcast_arrays(x,y,np.minimum(H,z+x*tan(a))),axis=-1)
def annulus(d,p,v,a,x,y):
    # At the ladle the outside bath ends at the wall or rolls over the rim.
    # Lower bath regions under the ladle are hidden by its base.
    dx=R*np.cos(a)
    h=(p[2]-d.p[2]+dx*sin(d.tilt))/cos(d.tilt)
    z=np.clip(h,pitch*dx+.00154,H)
    ox=d.p[0]-p[0]+dx*cos(d.tilt)+z*sin(d.tilt)
    oy=d.p[1]-p[1]+R*np.sin(a)
    return x+(1-v)*ox,y+(1-v)*oy
def overflow(o,s,d,M,c):
    # Curved sheet crossing the wetted rim towards the pool in the cup.
    a=d.tilt
    head=s.pot[2]+s.liquid()-lip(d)[2]
    if head<=0 or not s.intake_g:return
    span=np.arccos(max(-1.,1-head/(R*sin(a))))
    phi=np.linspace(-span,span,60)[None,:]
    t=np.linspace(0,1,13)[:,None]
    x0=R*np.cos(phi);y0=R*np.sin(phi)
    over=np.maximum(0,head-R*sin(a)*(1-np.cos(phi)))/cos(a)
    x=x0*(1-.080*t);y=y0*(1-.080*t)
    pool=height(a,s.cup.sum())/cos(a)+x*tan(a)
    to=np.maximum(bottom(np.hypot(x,y),x),pool)
    z=(H+over)*(1-t*t)+to*t*t
    o.mesh(np.stack((x,y,z),-1),c,113,s.bulk,'wet',d.p,M)
