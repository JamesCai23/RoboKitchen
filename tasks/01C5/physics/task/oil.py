"""Metered cylinder. SI volume, torque and free-surface coordinates."""
from math import pi,cos,sin,sqrt
import numpy as np
R=.028
base_z=-.020
rim=.016
count=300
unit=.000030/count
# Horizontal strip quadrature over the cylindrical bore.
X=np.linspace(-R,R,97)
dA=2*np.sqrt(np.maximum(0.,R*R-X*X))*(X[1]-X[0])
dA*=pi*R*R/dA.sum()
def rotate(v,angle):
    c,s=cos(angle),sin(angle)
    return np.asarray(v)@np.array([[c,0.,-s],[0.,1.,0.],[s,0.,c]])

def surface(theta,volume):
    c,s=cos(theta),sin(theta)
    # For a tilted cup the available volume below the lowest point
    # of the lip decreases continuously. The excess produces outflow.
    level=rim*c-R*s
    if volume<=0:return level,0.
    if c<.001:return level,volume
    def amount(h):
        return np.dot(dA,np.clip((h+X*s)/c-base_z,0.,rim-base_z))
    excess=max(0.,volume-amount(level))
    if excess:return level,excess
    lo,hi=base_z*c-R*s,level
    for _ in range(17):
        mid=.5*(lo+hi)
        if amount(mid)>volume:hi=mid
        else:lo=mid
    return .5*(lo+hi),0.

def init(m):
    m.tilt=m.tilt_speed=m.drain_credit=0.
    m.oil_level=base_z+count*unit/(pi*R*R)
    m.emitted=0
    m.exit=m.nozzle+np.array([R,0,rim])
    m.oil_first=None
    m.oil_out=0.
    m.drops=np.tile(m.exit,(count,1))
    m.dv=np.zeros_like(m.drops)
    m.poured=np.zeros(count,bool)

def pour(m,t,h,dose,path,grip,D):
    from .mill import oilcup,pan
    target=path(t,(39,oilcup+[0,0,.024]),(39.5,oilcup+[0,0,.156]),
                (40,pan+[-.047,0,.134]),(41.56,pan+[-.047,0,.134]),
                (42.06,oilcup+[0,0,.156]),(42.49,oilcup+[0,0,.024]))
    held=(count-m.emitted)/count*dose*.001
    f=grip(m.nozzle,m.nv,target,.085+held,h)
    m.force('oil_cup',m.nozzle,f,m.nv,h)
    angle=path(t,(39.95,0.),(40.44,1.03),(41.10,1.81),(41.27,1.81),(41.58,0.)).item()
    inertia=(.085+held)*.00056
    torque=float(np.clip(inertia*(1156*(angle-m.tilt)-64*m.tilt_speed),-.012,.012))
    m.tilt_speed+=torque*h/inertia
    m.tilt+=m.tilt_speed*h
    m.force('oil_tilt_Nm',m.nozzle,np.array([0.,torque,0.]),np.array([0.,m.tilt_speed,0.]),h)
    offset=rotate([R,0.,rim],m.tilt)
    m.exit=m.nozzle+offset
    m.oil_level,excess=surface(m.tilt,(count-m.emitted)*unit)
    if excess>0:
        # Effective hydraulic head and a wet rim of finite width.
        head=min(.022,excess/(pi*R*R)*2.2)
        speed=sqrt(2*9.81*head)
        flux=.59*.014*head*speed
        m.drain_credit=min(excess,m.drain_credit+h*flux)
        if cos(m.tilt)<0.:m.drain_credit=min(excess,m.drain_credit+h*max(0.,-cos(m.tilt))*.00020)
        num=min(count-m.emitted,int(m.drain_credit/unit+1e-8))
        if num:
            if not m.emitted:m.oil_first=[t,m.tilt,m.exit.copy()]
            vel=m.nv+m.tilt_speed*np.array([offset[2],0.,-offset[0]])+rotate([.05,0.,.45*speed],m.tilt)
            for _ in range(num):
                m.drops[m.emitted]=m.exit
                m.dv[m.emitted]=vel
                m.emitted+=1
            m.drain_credit-=num*unit
            m.oil_out+=num*dose/count/D
    air=(np.arange(count)<m.emitted)&~m.poured
    m.dv[air,2]-=9.81*h
    m.drops[air]+=m.dv[air]*h
    land=air&(m.drops[:,2]<=pan[2]+.0003)&(np.linalg.norm(m.drops[:,:2]-pan[:2],axis=1)<.142)
    m.poured|=land
    m.film+=land.sum()*dose/count
    m.flow+=land.sum()*dose/count/D

def free_mesh(m,mesh):
    # Surface at the horizontal liquid plane, clipped to the bore and base.
    c,s=cos(m.tilt),sin(m.tilt)
    if c<.01:return
    lo=max(-R,(base_z*c-m.oil_level)/s) if s>1e-7 else -R
    x=np.linspace(lo,R,65)
    x,u=np.meshgrid(x,np.linspace(-1.,1.,19))
    y=np.sqrt(np.maximum(0.,R*R-x*x))*u
    z=(m.oil_level+s*x)/c
    v=rotate(np.c_[x.ravel(),y.ravel(),z.ravel()],m.tilt)+m.nozzle
    return v,mesh.grid(*x.shape,False),mesh.tint([178,139,43],len(v))

def jet(m,mesh):
    # Build the meniscus along consecutive airborne parcel positions.
    air=m.drops[:m.emitted][~m.poured[:m.emitted]][::-1]
    if m.oil_out>0:air=np.vstack([m.exit,air])
    strands=[]
    for line in np.split(air,1+np.flatnonzero(np.linalg.norm(np.diff(air,axis=0),axis=1)>.019)):
        if not len(line):continue
        points=np.unique(line,axis=0,return_index=True)[1]
        points=line[np.sort(points)]
        if len(points)<2:
            strands.append(mesh.lumps(points,[.0024,.0024,.0036],[213,170,47],np.random.default_rng(5),12,7,.02))
            continue
        ang=np.arange(16)*2*pi/16
        radii=np.clip(np.sqrt(unit*len(line)/(pi*max(.001,np.linalg.norm(np.diff(points,axis=0),axis=1).sum()))),.001,.005)
        w=points[:,None,:]+radii*np.c_[np.cos(ang),np.sin(ang),np.zeros(16)][None]
        v=w.reshape(-1,3)
        strands.append((v,mesh.grid(len(w),16)[:,::-1],mesh.tint([204,166,55],len(v))))
    if strands:return mesh.merge(strands)
