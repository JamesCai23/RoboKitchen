"""Pitch servo, free surface in the prep ware and mass transport across the opening."""
from .model import *

def size(i):
    return SPEC[i][2], .066 if i in (5,6) else .042 if i in (7,8,9) else .03

# Bulk g / ml. Section profile is the inner contour of anatomy.vessel.
DENS=A([.92,1.21,.82,.8,1.1,1.,1.,1.035,.55,.12,1.21])
@lru_cache(None)
def cavity(i):
    r,H=size(i)
    z=A([.004,.005,.62*H,H-.001,H])
    w=A([.65*r,.73*r,.89*r,r-.003,r-.0027])
    dz=(H-.004)/96
    Z=.004+(np.arange(96)+.5)*dz
    R=np.interp(Z,z,w)
    return z,w,Z,R,dz

def capacity(i,theta):
    # Volume below the low lip from circular segments in vessel coordinates.
    if theta<1.e-5:return np.inf
    if theta>=pi/2:return 0.
    z,w,Z,R,dz=cavity(i)
    u=np.clip((w[-1]-(z[-1]-Z)/math.tan(theta))/R,-1,1)
    return DENS[i]*1.e6*dz*((np.arccos(u)-u*np.sqrt(1-u*u))*R**2).sum()

def rot(theta):
    s,c=sin(theta),cos(theta)
    return A([[c,0,-s],[0,1,0],[s,0,c]])

def transform(mesh,b,i):
    v,f,c,t=mesh
    return v@rot(b.tilt[i])+b.p[C+i],f,c,t

def mouth(i,fill):
    # A viscous sheet pinned at the lower edge, narrowing as head falls.
    r,H=size(i)
    return (r-.0027)*.44*min(1.,(fill/Q[i])**.29)

def charge_surface(i,b,col):
    """Use the actual wall profile. A spilling sheet has its contact line
    at the opening, with slope determined by the remaining charge."""
    from .anatomy import surface,concat
    z,w,Z,R,dz=cavity(i)
    theta=b.tilt[i]
    g=b.stock[i]
    t=SPEC[i][3]
    H=z[-1]
    volume=g*1e-6/DENS[i]
    def segment(x):
        s=np.clip(x/R,-1,1)
        return dz*((np.arccos(s)-s*np.sqrt(1-s*s))*R*R).sum()
    if theta<.005:
        d=np.diff(z)
        dv=pi*d*(w[1:]**2+w[1:]*w[:-1]+w[:-1]**2)/3
        k=min(3,np.searchsorted(dv.cumsum(),volume))
        u=(volume-sum(dv[:k]))/dv[k]
        height=z[k]+d[k]*u
        rho=np.linspace(.0001,np.interp(height,z,w),17)[:,None]
        a=np.arange(60)*2*pi/60
        x,y=rho*np.cos(a),rho*np.sin(a)
        zz=np.full_like(x,height)
        if i not in (0,6):
            zz+=min((height-.004)*.42,.0014)*np.sin(x*460+71*y)*np.cos(325*y)
        return surface(x,y,zz,(.96+.052*np.cos(723*x-422*y))[...,None]*col,t,True,True)
    if g>capacity(i,theta):
        # Shear retards drainage relative to the static horizontal solution.
        xH=w[-1]-mouth(i,g)
        lo,hi=-180.,180.
        for _ in range(28):
            m=(lo+hi)*.5
            if segment(xH+(Z-H)*m)<volume:lo=m
            else:hi=m
    else:
        m=1/math.tan(theta)
        lo,hi=-w[-1],w[-1]+m*H
        for _ in range(28):
            xH=(lo+hi)*.5
            if segment(xH+(Z-H)*m)>volume:lo=xH
            else:hi=xH
    zz=np.linspace(.004,H,190)
    x=xH+(zz-H)*m
    r=np.interp(zz,z,w)
    valid=abs(x)<r
    pieces=[]
    u=np.linspace(-1,1,39)
    if valid.sum()>1:
        y=np.sqrt(r[valid]**2-x[valid]**2)[:,None]*u
        pieces.append(surface(x[valid,None],y,zz[valid,None],col,t,False,True))
    if xH<w[-1]:
        x=np.linspace(max(xH,-w[-1]),w[-1],24)[:,None]
        y=np.sqrt(np.maximum(0,w[-1]**2-x*x))*u
        pieces.append(surface(x,y,H,col,t,False,True))
    if not pieces:
        # Nearly level, thinner than one vertical slice. Sample across x instead.
        x=np.linspace(-w[-1],w[-1],175)[:,None]
        zz=H+(x-xH)/m
        r=np.interp(zz,z,w)
        ok=((abs(x)<r)&(zz>=.004)&(zz<=H)).ravel()
        x=x[ok];zz=zz[ok];r=r[ok]
        y=np.sqrt(r*r-x*x)*u
        pieces.append(surface(x,y,zz,col,t,False,True))
    return concat(*pieces)

LIMIT=.19
def advance_cup(b,i,h,nozzle,sub):
    r,H=size(i)
    k=C+i
    if nozzle is not None:
        duration=nozzle[2]
        b.tip_time[i]+=h
        ref=1.87*smooth(b.tip_time[i]/(.47*duration))
    else:ref=0.
    # Rotation about the horizontal y axis through the base, subject to the
    # gravity moment of the load. Feed forward gravity while the clamp is on.
    I=b.m[k]*(.45*r*r+.32*H*H)
    moment=b.m[k]*9.81*.44*H*sin(b.tilt[i])
    tau=np.clip(I*(1830*(ref-b.tilt[i])-77*b.omega[i])-moment,-LIMIT,LIMIT)
    b.tip_tau[i]=tau
    b.omega[i]+=h*(tau+moment)/I
    b.tilt[i]+=h*b.omega[i]
    b.tip_work[i]+=h*tau*b.omega[i]
    if nozzle is None or b.stock[i]<=0:return
    angle=b.tilt[i]
    excess=b.stock[i]-capacity(i,angle)
    if excess<=0:return
    opening=mouth(i,b.stock[i])
    # Discharge through the open face immediately inside the descending rim.
    # The central streamline is inside the circular segment at z=H.
    local=A([r-.0027-opening*.48,0.,H])
    mat=rot(angle)
    arm=local@mat
    x=b.p[k]+arm
    if x[2]<PAN[2]+.036 or np.linalg.norm(x[:2]-PAN[:2])>.095:return
    v_rim=b.v[k]+b.omega[i]*A([arm[2],0.,-arm[0]])
    # A finite throat under gravity, with a viscosity-limited flux and a
    # minimum capillary slug scale for the last drops.
    head=max(.002,opening)
    speed=.76*math.sqrt(2*9.81*head)
    throat=max(2.5e-5,1.7*head*math.sqrt(2*(r-.0027)*head))
    rate=min(Q[i]/(.54*duration),DENS[i]*1.e6*speed*throat)
    g=min(excess,rate*h)
    if g<=0:return
    rel=mat[2]*speed
    velocity=v_rim+rel
    seed=b.stepno
    if i==9:
        # Different parts of the open throat release loose chopped leaves.
        seed=len(b.pours)
        radial=math.sqrt(max(0.,(r-.0027)**2-local[0]**2))
        lateral=.83*radial*sin(2.399963*seed)
        x[1]+=lateral
        velocity[1]+=lateral*3.5
        velocity[0]+=.058*cos(3.88*seed)
    b.stock[i]-=g
    b.m[k]=(64+b.stock[i])*.001
    b.v[k]-=rel*(g*.001/b.m[k])
    b.omega[i]-=(arm[2]*rel[0]-arm[0]*rel[2])*g*.001/I
    b.flow+=g
    b.drop.append([x.copy(),velocity.copy(),i,g,-1,seed])
    b.lip[i]=x
    b.pours.append(dict(step=b.stepno,time_s=b.phys+(sub+1)*h,lot=i,g=g,angle_rad=angle,
           mouth_m=local,lip_world_m=x,exit_m_s=velocity,head_m=head,spillable_g=excess,
           torque_Nm=tau,work_J=b.tip_work[i],T_C=SPEC[i][3]))
