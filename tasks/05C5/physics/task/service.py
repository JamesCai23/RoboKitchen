"""Local free surfaces in glass coordinates, and gravity-driven rasps of the 8 g stock."""
import math
import numpy as np
from .material import DT, ROOM, CREAM, FLAKE, CP

GLASS_R=(.032,.044,.078)
BOWL_R=(.034,.110,.091)
CUP_R=(.043,.050,.037)
SHAPES={'white':BOWL_R,'mix':BOWL_R,'sugar':CUP_R,'cream':CUP_R,
        **{'glass'+str(i):GLASS_R for i in range(4)}}

def radius(z,shape):
    r,R,h=shape
    return r+(R-r)*np.clip(z/h,0,1)**.75

def depth(ml,shape):
    r,R,h=shape
    lo,hi=0.,h
    for _ in range(24):
        m=(lo+hi)*.5
        a=(R-r)*(m/h)**.75
        if math.pi*m*(r*r+2*r*a/1.75+a*a/2.5)*1e6<ml:lo=m
        else:hi=m
    return (hi+lo)*.5

def cells(x,y,seed):
    # Fractures of individual membranes, with irregular edges and raised lips.
    # Jitter centres in material space. Limit each open radius to its own cell.
    p=x*336+.21*np.sin(480*y+seed)
    q=y*336+.19*np.cos(390*x-seed)
    ix,iy=np.floor(p),np.floor(q)
    n=np.sin(ix*43.272+iy*19.136+seed)*4312.9
    w=n-np.floor(n)
    nx=np.sin(11.*n)
    ny=np.sin(67.*n)
    d=np.hypot((p-ix-.5-.14*nx)*(1.+.21*ny),(q-iy-.5-.14*ny)*(1.-.11*nx))
    u=d/(.072+.208*w*w)
    return (w>.33)*(np.maximum(0.,1.-u*u)**.62-.16*np.exp(-((u-1.)/.21)**2))

def mousse(v,i,x,y):
    """Height above the base. The same field supports cream, falling chips and the spoon."""
    h=depth(v.ml,GLASS_R)
    r=radius(h,GLASS_R)-.00035
    u=np.hypot(x,y)/r
    phase=2.40*i+.71
    p,q=x*np.cos(phase)+y*np.sin(phase),y*np.cos(phase)-x*np.sin(phase)
    # Two unequal spoon ridges with a trough, then the finer torn films.
    hill=np.exp(-((p-.011)**2/.00012+(q+.002)**2/.00020))
    flank=np.exp(-((p+.015)**2/.00008+(q-.010)**2/.00017))
    wave=np.sin(380*np.hypot(p+.005,q-.006)+2.1*np.sin(88*q+phase))
    film=np.sin(1240*p+np.cos(586*q))*np.sin(839*q-421*p)
    pits=cells(p,q,phase)
    opened=np.exp(-((x-.004)**2+(y+.013)**2)/.00010)*min(1.,v.indent/.003)
    pits=pits*(1.+.57*opened)+.70*opened*cells(q,p,phase+1.77)
    # Relief at real landing sites, set by the height and aeration of each load.
    ridges=0.
    for k,(dx,dy,ml,peak,phi) in enumerate(v.drops):
        a=phase+2.13*k
        xx,yy=x-dx,y-dy
        b,c=xx*np.cos(a)+yy*np.sin(a),yy*np.cos(a)-xx*np.sin(a)
        length=.006+.007*phi
        lobe=np.exp(-((b-.004*np.cos(240*c))**2/(length**2)+c*c/.00028))
        ridges+=min(1.,ml/42.)*peak*(.30+.36*k/max(1,len(v.drops)-1))*(lobe-.11)
    z=.31*v.peak*(hill+.52*flank-.16)+.50*ridges+v.phi*(.00156*wave+.00068*film-.00225*pits)
    z*=np.clip((1-u)*6,0,1)
    z-=v.indent*np.exp(-((x-.004)**2+(y+.013)**2)/.00012)
    if v.footprint is not None:
        center,rx,ry,c,s=v.footprint
        dx,dy=x-center[0],y-center[1]
        z-=v.sag*np.maximum(0.,1.-((c*dx+s*dy)/rx)**2-((c*dy-s*dx)/ry)**2)
    return .004+h+np.minimum(1.,h/.012)*z+.0012*u**16

class Topping:
    """One distinct deposit and its bonded chips. Heights integrate to transferred volume."""
    def __init__(self,i):
        self.i=i
        self.rng=np.random.default_rng(5140+i)
        self.center=np.zeros(2)
        self.turn=self.rng.uniform(-1.4,1.4)
        self.c,self.s=np.cos(self.turn),np.sin(self.turn)
        self.spread=0.
        self.rx=self.ry=self.h=0.
        self.stick_N=self.demand_N=self.compression_m=0.
        self.contact_J=0.
        self.attached=False
        self.falling=[]
        self.fractures=[]
        self.landed=[]
        self.on_cream_g=0.
        self.air_g=0.
        # Midpoint quadrature of the actual asymmetric relief over a unit ellipse.
        a=np.arange(128)*2*math.pi/128
        u=(np.arange(64)[:,None]+.5)/64
        self.integral=float(2*math.pi*np.mean(u*self.relief(u*np.cos(a),u*np.sin(a))))

    def relief(self,p,q):
        r2=p*p+q*q
        lip=np.maximum(0.,1.-r2)
        sweep=.083*np.sin(9*p+4*q*q+self.turn)+.037*np.sin(12*q-4*p*p)
        tip=.13*np.exp(-((p-.48)**2+(q+.1)**2)*12)
        return lip**.67*(1.+sweep+tip+.095*p+.014*np.sin(22*q+6*p))

    def local(self,x,y):
        x,y=x-self.center[0],y-self.center[1]
        return (self.c*x+self.s*y)/self.rx,(self.c*y-self.s*x)/self.ry

    def surface(self,v,x,y):
        base=mousse(v,self.i,x,y)
        if self.h<=0:return base
        return base+self.h*self.relief(*self.local(x,y))

    def land(self,xy,old_g,dm):
        self.center=(self.center*old_g+np.asarray(xy)*dm)/(old_g+dm)

    def support(self,v,cap,curls,acc):
        if not cap.ml:return
        # Area relaxation with a yield-limited spread. Load -> local mousse compression.
        self.spread+=(1.-self.spread)*(-math.expm1(-DT/(.48+.19*cap.eta)))
        k=(cap.ml/15.)**(1/3)*(.89+.11*self.spread)
        self.rx=(.0271+.0014*self.s)*k
        self.ry=(.0213-.0010*self.s)*k
        area=math.pi*self.rx*self.ry
        self.h=cap.ml*1.e-6/(self.integral*self.rx*self.ry)
        weight=(cap.g.sum()+curls.g.sum())*.001
        normal=weight*max(0.,9.81+acc[2])
        self.compression_m=normal/(85.+190.*v.set)
        v.sag=self.compression_m
        v.footprint=(self.center.copy(),self.rx,self.ry,self.c,self.s)
        self.stick_N=area*(28.+165.*v.set)+.25*normal
        self.demand_N=weight*(np.linalg.norm(acc[:2])+max(0.,-9.81-acc[2]))
        self.attached=bool(v.ml>0 and np.linalg.norm(self.center)+self.rx<radius(depth(v.ml,GLASS_R),GLASS_R)
                           and self.demand_N<=self.stick_N)
        if not self.attached:raise RuntimeError(f'cream support lost on glass {self.i}')
        # Conduction across wet contact, convection on exposed skin, conduction into shavings.
        q=area*96.*(cap.skin-v.skin)*DT
        self.contact_J+=q
        v.skin+=q/max(.001,.32*(v.g@CP))
        cap.skin+=(area*10.*(ROOM-cap.skin)*DT-q)/max(.001,cap.g@CP)
        if curls.ml:
            qc=min(.05*DT,.25*(curls.g@CP))*(curls.skin-cap.skin)
            curls.skin-=qc/(curls.g@CP)
            cap.skin+=qc/(cap.g@CP)
            curls.core=curls.skin
        cap.core=cap.skin

    def cut(self,b,relative,speed,travel,plane,normal,work,offset):
        # 1.15 mJ/g effective specific fracture energy, 10 g/m geometric ceiling.
        if normal<=0 or work<=0 or travel<=0 or speed>=0:return 0.
        chips=b.v['curls'+str(self.i)]
        dm=max(0.,min(float(b.shaving),2.-float(chips.g[FLAKE])-self.air_g,
                      10.*float(travel),float(work)/.00115))
        if dm<1.e-10:return 0.
        b.shaving-=dm
        b.grate+=dm/DT
        n=max(1,round(dm/.00103))
        # Reserve the exact mass and departure conditions at the actual
        # substep. Outgoing shards do not feed the next tooth force. Expand
        # the packets together before computing their first ballistic step.
        self.air_g+=dm
        self.fractures.append((n,dm,relative[:2].copy(),plane[:2].copy(),speed,float(plane[2]+.0028),offset))
        return dm

    def emit(self):
        if not self.fractures:return
        # Same PCG stream in packet order: XY, angle, speed, weight. Each
        # packet keeps its own mass normalization, height and flight time.
        total=sum(a[0] for a in self.fractures)
        random=self.rng.random(5*total)
        pts=np.empty((total,2))
        angle=np.empty(total)
        speed=np.empty(total)
        bar=np.empty(total)
        weights=np.empty(total)
        k=0
        for n,dm,origin,plane,vx,z,offset in self.fractures:
            u=random[5*k:5*(k+n)]
            sl=slice(k,k+n)
            pts[sl]=u[:2*n].reshape(n,2)
            angle[sl]=u[2*n:3*n]
            speed[sl]=u[3*n:4*n]
            weights[sl]=u[4*n:]
            bar[sl]=vx
            k+=n
        pts*=np.array([.012,.018])
        pts-=np.array([.006,.009])
        angle=angle*(2*np.pi)-np.pi
        speed=speed*(.213-.072)+.072
        vel=np.column_stack((np.cos(angle),np.sin(angle)))*speed[:,None]
        vel[:,0]+=.25*bar
        weights=weights*(1.52-.48)+.48
        k=0
        for n,dm,origin,plane,vx,z,offset in self.fractures:
            pts[k:k+n]+=origin
            pts[k:k+n]+=plane
            k+=n
        reach=pts+.16*vel
        reach*=np.minimum(1.,.0355/np.maximum(1.e-10,np.linalg.norm(reach,axis=1)))[:,None]
        vel=(reach-pts)/.16
        k=0
        for n,dm,origin,plane,vx,z,offset in self.fractures:
            sl=slice(k,k+n)
            masses=dm*weights[sl]/weights[sl].sum()
            self.falling.append((pts[sl],vel[sl],z,0.,masses,offset))
            k+=n
        self.fractures.clear()

    def fall(self,b,v,curls):
        # All tooth packets land on the same pre-support field this tick.
        # Retain their own flight times and commit impulses and heat in order.
        arrivals=[]
        for xy,vel,z,vz,m,offset in self.falling:
            dt=DT-offset
            arrivals.append((xy+vel*dt,vel,z+vz*dt-4.905*dt**2,vz-9.81*dt,m))
        if not arrivals:return
        contact=self.surface(v,*np.concatenate([row[0] for row in arrivals]).T)
        keep=[]
        start=0
        for xy,vel,z,vz,m in arrivals:
            hit=z<=contact[start:start+len(m)]
            start+=len(m)
            if hit.any():
                pts=xy[hit]
                if (np.linalg.norm(pts,axis=1)>.038).any():raise RuntimeError('chip missed glass')
                dm=float(m[hit].sum())
                old=float(curls.g[FLAKE])
                curls.skin=(old*curls.skin+dm*ROOM)/(old+dm)
                curls.g[FLAKE]+=dm
                self.air_g-=dm
                p,q=self.local(*pts.T)
                self.on_cream_g+=float(m[hit][p*p+q*q<1].sum())
                self.landed.extend(zip(pts[:,0],pts[:,1],m[hit]))
                b.impact+=dm*abs(vz)*.001/DT
                b.chip_load[self.i]+=dm*abs(vz)*.001/DT
            if not hit.all():keep.append((xy[~hit],vel[~hit],z,vz,m[~hit],0.))
        self.falling=keep
        if not keep and abs(self.air_g)>1.e-9:raise ArithmeticError('chip flight ledger')

    def record(self):
        return dict(cream_xy_m=self.center,radii_m=[self.rx,self.ry],relief_m=self.h,
                    compression_m=self.compression_m,adhesion_limit_N=self.stick_N,
                    shear_demand_N=self.demand_N,attached=self.attached,conducted_J=self.contact_J,
                    airborne_g=self.air_g,landed_chips=len(self.landed),on_cream_g=self.on_cream_g)
