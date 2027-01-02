"""Control volumes for the shallow ladle, its receiver and both soup bowls.
Integrate vertical columns through the *inside* of the flared shell.
All world-space lengths are metres. Column totals are in ml.
"""
import math
import numpy as np
from stations import DIP_R,DIP_H,DIP_FOOT,GAUGE,PANS,profile

def area_factor(name):
    # r(theta) = r0 * (1 + .017 cos(15 theta)) on serving ware.
    return 1.+.5*.017**2 if name in ('left','right') else 1.

def volume(name,z):
    a,b,base,top=profile(name)
    depth=min(top-base,max(0.,z-base))
    u=a+(b-a)*depth/(top-base)
    return area_factor(name)*math.pi*depth*(a*a+u*a+u*u)*1e6/3

def height(name,ml):
    a,b,base,top=profile(name)
    slope=(b-a)/(top-base)
    return min(top,base+((a**3+3e-6*max(ml,0.)*slope/(math.pi*area_factor(name)))**(1/3)-a)/slope)

def radius(name,z):
    a,b,base,top=profile(name)
    return a+(b-a)*max(0,min(1,(z-base)/(top-base)))

# Equal area rings. The axisymmetric cup only needs the magnitude of tilt.
rho=DIP_R*np.sqrt((np.arange(32)+.5)/32)
az=(np.arange(64)+.5)*math.pi/64
x=rho[:,None]*np.cos(az)
floor=GAUGE+(DIP_H-GAUGE)*np.maximum(0.,(rho[:,None]-DIP_FOOT)/(DIP_R-DIP_FOOT))
weight=volume('ladle',DIP_H)/(DIP_H-floor).sum()/64

def columns(up_z,plane):
    if up_z<=.001:return 0.
    tilt=math.sqrt(max(0.,1.-up_z**2))
    return float(np.maximum(0.,np.minimum(DIP_H,(plane+tilt*x)/up_z)-floor).sum()*weight)

def retention(up_z):
    return columns(up_z,up_z*DIP_H-DIP_R*math.sqrt(max(0.,1.-up_z**2)))

def surface(z_cos,ml):
    # Height of a horizontal plane in the rotating cup. Used by the native
    # surface mesh, including the changing wetted chord during tipping.
    lo,hi=-DIP_R,DIP_H
    for _ in range(15):
        mid=.5*(lo+hi)
        if columns(z_cos,mid)<ml:lo=mid
        else:hi=mid
    return .5*(lo+hi)

def reading(p):
    q=p.rot['ladle']
    up=q.inv().apply([0.,0.,1.])
    sn=float(np.linalg.norm(up[:2]))
    low=-up[:2]/sn if sn>1e-6 else np.array([1.,0.])
    origin=p.pos['ladle']
    lip=origin+q.apply([*(low*DIP_R),DIP_H])
    delta=origin-p.pos['clean']
    heel=min(-DIP_FOOT*sn,DIP_H*up[2]-DIP_R*sn)
    gap=float(delta[2]+heel-.003)
    reach=float(np.linalg.norm(delta[:2])+DIP_R+sn*DIP_H)
    # Outside water occupies only the annulus around the submerged cup.
    # Solve the raised pool height against the displaced outer-shell volume
    # before evaluating the pressure head. A dry cup can displace water too.
    inside=bool(reach<.89*PANS['clean'][3]-.001 and gap>=-.0014 and up[2]>.66)
    displaced=0.
    if inside and delta[2]+heel<p.level('clean'):
        pool=p.ml('clean')
        for _ in range(7):
            plane=height('clean',pool+displaced)-delta[2]
            waterline=(plane+sn*x)/up[2]
            occupied=np.maximum(0.,np.minimum(DIP_H,waterline)-(floor-GAUGE))
            displaced=float(occupied.sum()*weight)
    p.displaced['clean']=displaced
    return dict(displaced_ml=displaced,buoyancy_N=displaced*.00981,lip_m=lip.tolist(),height_m=float(p.pos['clean'][2]+p.level('clean')),
                min_floor_gap_m=gap,cos_tilt=float(up[2]),tilt_rad=float(math.atan2(sn,up[2])),
                envelope_m=reach,inside=inside)

def flood(p,dt):
    # Arm only on a downward wet crossing *inside* the receiver. Once
    # isolated by the lip, the cup can retain at most its gravity fill.
    m=reading(p)
    p.dip=m
    depth=m['height_m']-m['lip_m'][2]
    m.update(head_m=depth,intake_g=0.,backflow_g=0.)
    if not m['inside']:return
    if depth<=0:p.dry_lip=True
    if depth>0 and p.dry_lip:p.wetted=True
    if not p.wetted:return
    u=m['cos_tilt'];sn=math.sqrt(max(0.,1.-u*u))
    held=p.ml('ladle')
    # Hydrostatic free surface, integrated over submerged shell columns.
    # A finite-width weir bounds the inflow before levelling and lift.
    if depth>0:
        width=2*DIP_R*math.sqrt(min(1.,2*depth/max(.0001,DIP_R*sn)))
        speed=math.sqrt(2*9.81*depth)
        flux=.65*width*depth*speed*1e6
        immersed=columns(u,m['height_m']-p.pos['ladle'][2])
        change=min(flux*dt,max(0.,immersed-held))
        if change>0:
            grams=p.take('clean',change*p.f['clean'].sum()/max(.001,p.ml('clean')))
            p.exchange('clean','ladle',grams,p.temp['clean'])
            m['intake_g']=float(grams.sum())
            p.flow.append(('ladle',m['intake_g'],m['lip_m'],speed))
    else:
        extra=held-retention(u)
        if extra>1.e-6:
            grams=p.take('ladle',extra*p.f['ladle'].sum()/held)
            p.exchange('ladle','clean',grams,p.temp['ladle'])
            m['backflow_g']=float(grams.sum())
            p.flow.append(('clean',m['backflow_g'],m['lip_m'],math.sqrt(2*9.81*abs(depth))))

def sheet(up,ml,angles):
    # Intersect the horizontal plane with the actual truncated cone. A fan
    # about a point inside the wetted cross section, even near empty.
    sn=np.linalg.norm(up[:2])
    u=max(float(up[2]),.01)
    plane=surface(u,ml)
    xy=np.stack((np.cos(angles),np.sin(angles)),axis=1)
    low=-up[:2]/max(sn,1e-9)
    r=np.linspace(0,DIP_R,256)
    z=(plane+r*sn)/u
    inside=(z>=GAUGE+np.maximum(0.,r-DIP_FOOT)*(DIP_H-GAUGE)/(DIP_R-DIP_FOOT))&(z<=DIP_H)
    if not inside.any():return np.zeros((65,3),'f')
    center=low*r[inside].mean()
    lo=np.zeros(len(angles));hi=lo+2*DIP_R
    for _ in range(14):
        mid=(lo+hi)*.5;test=center+xy*mid[:,None]
        z=(plane-test@up[:2])/u
        ok=(z>=GAUGE)&(z<=DIP_H)&(np.linalg.norm(test,axis=1)<=DIP_FOOT+(z-GAUGE)*(DIP_R-DIP_FOOT)/(DIP_H-GAUGE))
        lo=np.where(ok,mid,lo);hi=np.where(ok,hi,mid)
    pts=np.vstack((center,center+xy*lo[:,None]))
    return np.column_stack((pts,(plane-pts@up[:2])/u)).astype('f')

def stream(samples,dt):
    # Film thickness from flux and local fall speed. Successive centres are
    # the lip and live ballistically integrated fluid parcels.
    theta=np.arange(16)*math.pi/8
    radial=np.stack((np.cos(theta),np.sin(theta),np.zeros(16)),axis=1)
    pts=[];faces=[]
    for j,(p,ml,t) in enumerate(samples):
        v=math.sqrt(.12**2+2*9.81*(samples[0][0][2]-p[2]))
        radius=min(.012,math.sqrt(ml*1.e-6/(math.pi*dt*v)))
        pts.extend(p+radial*radius*[1.2,.84,1.])
        if j:
            for i in range(16):
                a=16*j+i;b=16*j+(i+1)%16
                faces.extend([a,b,b-16,a-16])
    return np.array(pts,'f'),faces
