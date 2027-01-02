"""SI dynamics, grams for component balances. q=(right, away, up, turn about -Y)."""
import math as m
import numpy as np
from collections import defaultdict
from time import monotonic

H=1/240
G=9.81
ORIGIN=np.array([-.422,-1.853,.91])
CENTRES=np.array([[-.405,0],[-.024,.096],[.351,-.161],[.351,.161]])
DECK=np.array([.025,.071,.009,.009,0.])
TARE=np.array([1.38,.762,.515,.528])
R=np.r_[1:9,11:19]
TRIM=[0,9,10,19]
KN,SH=20,21
PI=m.pi
HALF=PI/2
BASE=.028
SEED=52205
def world(p):
    x,y,z=p[:3]
    return ORIGIN+[-y,x,z]

def section(b,u,a):
    # Common material coordinates on a softly lobed, curved fruit.
    t=u/.061
    r=(.0265+.0010*b+.0014*np.cos(2.4*t-.75)+.00115*t)
    neck=np.clip((-u-.060)/.035,0,1)
    end=np.clip((u-.060)/.024,0,1)
    r*=np.sqrt(np.maximum(.003,1-.99*end**2))*(1-.76*neck**1.6)
    r=r*(1+.029*np.sin(3*a+1.9*b+1.2*t)+.015*np.cos(5*a-.8*t)+.009*np.sin(8*a+2*t+b))
    y=r*np.cos(a)+.00265*np.sin(2*t+b)
    z=r*.977*np.sin(a)
    # rounded lower tangent supported on the cutting board
    lo=(.0265+.001*b+.0014*np.cos(2.4*t-.75)+.00115*t)*.977
    z+=lo-BASE+.0006*np.sin(2*t+3*b)
    z=np.maximum(-BASE,z-.0016*(1-neck)*(1-end))
    return y,z

def layout():
    edges=[]; masses=[]; q=[]; radii=[]
    for b in range(2):
        u=np.linspace(-.060,.060,9)+.00046*np.sin(np.arange(9)*2.7+b*.9)
        e=np.r_[-.095,u,.084]; edges.append(e)
        for j,(lo,hi) in enumerate(zip(e,e[1:])):
            y,z=section(b,np.linspace(lo,hi,17)[:,None],np.linspace(0,2*PI,81))
            area=.5*np.abs((y[:,:-1]*z[:,1:]-z[:,:-1]*y[:,1:]).sum(1))
            masses.append(1e6*(hi-lo)*(.72+.025*b)*area.mean()+(3 if j==0 else 0))
            radii.append(np.hypot(y,z).max())
            q.append([-.405+(hi+lo)/2,(-1+2*b)*.067,.025+BASE,0.])
    return np.array(edges),np.array(masses),np.array(q),np.array(radii)
EDGES,M0,RAW,RAD=layout()
TH=np.diff(EDGES,axis=1).ravel()
MESH=CENTRES[1]+np.array([[(j%4-1.5)*.068,(j//4-1.5)*.068] for j in range(16)])
PARK=np.array([[-.571,0,.025,0],[-.214,-.307,0,0],[-.037,-.218,0,0],[-.037,-.218,.0032,0]])
# Distributed backing, through-thickness fibre and flesh compliances in series.
# A patch deflects independently over each supported section of the folded sheet.
PATCH_K=300.                 # N/m per round
FLESH_C=.00032               # m/N
PAPER_C=.00027               # m/N
FILM_H=.000094               # m, maximum thickness of a relaxed ceramic wet patch

def pendant(g):
    # Half ellipsoid of aspect ratio 1.5, volume pi*r^3.
    r=np.cbrt(g*1.e-6/PI)
    return r,1.5*r

def target(j):
    b,k=divmod(j,8)
    # A centre and a loose ring. Success is evaluated against physical support.
    a=k*2*PI/7+.39*b+.021*m.sin(2*k)
    r=.086+.002*m.sin(k*4+b)
    return CENTRES[2+b]+([r*m.cos(a),r*m.sin(a)] if k else [.002,-.003])

class Batch:
    def __init__(self,case='normal'):
        self.case=case
        self.q=np.vstack((RAW,PARK)); self.v=np.zeros_like(self.q)
        self.zone=np.r_[np.zeros(21,int),4,4,4]
        self.floor=DECK.copy()
        self.mass=np.r_[M0,195.,146.,11.,11.]
        self.bonds=np.ones((2,9),bool)
        self.front=np.zeros((2,9)); self.heights=np.zeros((2,9))
        for b in range(2):
            for j in range(9):
                _,z=section(b,EDGES[b,j+1],np.linspace(0,2*PI,101))
                self.heights[b,j]=self.front[b,j]=z.max()+BASE
        self.work=np.zeros((24,4)); self.peak=np.zeros(24)
        self.exposed=np.zeros((20,2),bool)
        self.now=self.tick=0
        self.loads=np.zeros(4); self.readback=np.zeros(4)
        self.rng=np.random.default_rng(SEED)
        self.salt0=7.5; self.reserve=self.salt0
        self.dust=0.; self.grains=[]; self.fall=[]; self.film=[]; self.runoff=[]
        self.loss=0.; self.bowl=np.zeros(2); self.bowlT=21.
        self.salt=np.zeros((20,4)); self.sol=np.zeros_like(self.salt)
        self.bead=np.zeros_like(self.salt); self.sump=np.zeros_like(self.salt)
        self.matrix=M0[:,None,None]*np.full((20,4,4),.91/16)
        self.free0=self.matrix.copy()
        self.water=self.matrix.copy()
        self.T=np.broadcast_to([18.6,17.8,17.5,18.2],(20,4,4)).copy()
        self.T+=np.arange(20)[:,None,None]*.014
        self.paper=np.zeros((2,8,4,2)); self.paperT=np.full((2,8,4),21.)
        self.wick_xy=np.zeros((2,8,4,2))
        self.pressure=np.zeros(20)
        self.peak_press=np.zeros(20)
        self.press_Ns=np.zeros(20)
        self.press_time=np.zeros(20)
        self.passes=np.zeros(20,int)
        self.uptake=np.zeros((20,4))
        self.wick_log=[]
        self.plate_g=np.zeros_like(self.sump)
        self.plate_C=np.full_like(self.sump,21.2)
        self.plate_xy=np.zeros((*self.sump.shape,2))
        self.plate_id=np.zeros(20,int)
        self.slope=np.zeros((4,2))
        self.bridge_g=np.zeros_like(self.sump)
        self.wet_log=[]
        self.last_contact=np.zeros(20,bool)
        self.impact_log=[]
        self.temp=np.array([21.,20.7,21.2,21.2,21.])
        self.toolT=np.array([20.3,21.,21.,21.])
        self.events=[]; self.signals=[]; self.actions=[]; self.spans=[]
        self.err=0.; self.low=1.; self.gap=1.; self.scrape=0.
        self.blade=0.; self.blot=0.; self.impact=0.; self.active=-1
        self.external=np.zeros(4); self.normal=0.
        self.cutJ=np.zeros_like(self.front); self.peakBlade=0.; self.peakBlot=0.
        self.rewet=0.; self.stack={}; self.fieldtime=0.; self.misses=0
        self.update_mass(); self.initial=self.mass.sum()
        self.rest_load()
        self.native=None
    def update_mass(self):
        self.mass[:20]=M0+(self.water-self.free0).sum((1,2))+(self.salt+self.sol+self.bead+self.sump).sum(1)
        self.mass[SH]=146+self.reserve
        self.mass[22:]=11+self.paper.sum((1,2,3))
    def rest_load(self):
        self.loads[:]=np.bincount(self.zone,self.mass,minlength=6)[:4]*.00981
        self.loads[1]+=(self.bowl.sum()+self.loss)*.00981
        for z in (2,3):
            self.loads[z]+=self.plate_g[self.plate_id==z].sum()*.00981
        self.readback=(TARE*G+self.loads)
    def pulse(self,name,k,x,amount):
        self.signals.append((name,k,float(x),float(amount)))
    def spot(self,i,j):
        a=(j+.5)*HALF+.25*m.cos(i*5)
        return self.q[i,:2]+.017*np.array([m.cos(a),m.sin(a)])
    def sheet_patch(self,p):
        ids=R[(np.abs(self.q[R,:2]-p[:2])<[.132,.066]).all(1)&(self.zone[R]==1)]
        top=self.q[ids,2]+TH[ids]/2
        d=np.maximum(0,top-p[2])
        return ids,d
    def sheets(self,i,p,step):
        ids,d=self.sheet_patch(p)
        if not len(ids):return 0.
        # Local Kelvin-Voigt elements include bending of the flexible backing.
        f=np.maximum(0,PATCH_K*d-.36*self.v[i,2])*(d>0)
        self.pressure[ids]+=f/12
        self.peak_press[ids]=np.maximum(self.peak_press[ids],f)
        self.press_Ns[ids]+=f*H
        self.press_time[ids]+=H*(f>0)
        self.passes[ids]+=(f>0)&~self.last_contact[ids]
        self.last_contact[ids]=(f>0)
        return f.sum()
    def plate_z(self,z,xy):
        return self.floor[z]+(np.asarray(xy)-CENTRES[z])@self.slope[z]
    def wet_plate(self,i,z,k):
        # At first touch the wetting line pins. Integrate the segment squeezed
        # past the glaze into an adherent film. The rest stays on the sponge.
        if not self.sump[i].any():return
        h=self.q[i,2]-TH[i]/2
        if h-self.floor[z]>.004:return
        for j in np.flatnonzero(self.sump[i]>0):
            xy=self.spot(i,j)
            if np.linalg.norm(xy-CENTRES[z])>.122:continue
            gap=max(0.,h-self.plate_z(z,xy))
            initial=self.bridge_g[i,j] or self.sump[i,j]
            _,depth=pendant(initial)
            if gap>=depth:continue
            u=gap/depth
            remain=initial*(1.5*u-.5*u**3) if gap>2.e-6 and self.zone[i]!=z else 0.
            moved=max(0.,self.sump[i,j]-remain)
            if not moved:continue
            old=self.plate_g[i,j]
            if not old:
                self.plate_xy[i,j]=xy
                self.plate_id[i]=z
            self.bridge_g[i,j]=initial if remain else 0.
            self.plate_C[i,j]=(old*self.plate_C[i,j]+moved*self.T[i,j,3])/(old+moved)
            self.plate_g[i,j]+=moved
            self.sump[i,j]-=moved
            self.wet_log.append([self.tick,k,int(i),int(j),int(z),gap,depth,moved,self.plate_C[i,j]])
    def salt_step(self,k,gate):
        # downward aperture on a spring-return dredger. Mass flux from open area.
        if gate and self.reserve>.002 and self.q[SH,2]>.11:
            flux=.58*820*7.2e-7*m.sqrt(2*G*.041)
            self.dust+=H*1e3*flux
            while self.dust>=.0015 and self.reserve>=.0015:
                self.reserve-=.0015; self.dust-=.0015
                x,y,z=self.q[SH,:3]+self.rng.normal(0,[.005,.006,0])
                v=self.v[SH,:2]+self.rng.normal(0,.079,2)
                self.grains.append([x,y,z,*v,-.13])
        if self.grains:
            a=np.array(self.grains)
            a[:,5]-=H*G; a[:,:3]+=a[:,3:]*H
            self.grains=a[a[:,2]>.088].tolist()
            for g in a[a[:,2]<=.088]:
                d=g[:2]-self.q[R,:2]; j=int((d*d).sum(1).argmin()); i=R[j]
                if self.zone[i]==1 and d[j]@d[j] < (RAD[i]-.003)**2:
                    angle=m.atan2(d[j,1],d[j,0])-.25*m.cos(i*5)
                    self.salt[i,int((angle%(2*PI))/HALF)]+=.0015
                else:
                    self.loss+=.0015
                    self.runoff.append(g[:2].copy())
                self.pulse('salt',k,g[0],.0015*abs(g[5]))
    def transport(self,dt):
        # Four angular control volumes, each with four axial diffusion cells.
        T=self.T
        opened=self.exposed[:,1,None]
        exchange=(self.temp[self.zone[:20]] if self.zone[:20].max()<5 else np.full(20,21))[:,None]
        q=dt*.032*np.diff(T,axis=2)
        T[:,:,1:]-=q; T[:,:,:-1]+=q
        T[:,:,0]+=dt*((21-T[:,:,0])*.007+(exchange-T[:,:,0])*.002)*(.4+.6*opened)
        T[:,:,3]+=dt*(exchange-T[:,:,3])*.009
        wet=self.bead
        dissolved=np.minimum(self.salt,dt*(.006*opened+.08*wet))
        self.salt-=dissolved; self.sol+=dissolved
        w=self.water
        f=dt*.039*np.diff(w,axis=2)
        w[:,:,1:]-=f; w[:,:,:-1]+=f
        # Osmotic pressure acts on turgid cells. Depletion lowers permeability.
        concentration=self.sol/(wet+self.sol+.011)
        flow=np.minimum(w[:,:,0],dt*.021*concentration*np.clip(1-(self.free0-w).sum(2)/(.007*M0[:,None]),0,1)*np.maximum(0,(w[:,:,0]/self.free0[:,:,0]-.70)/.30)**2)
        wet+=flow; w[:,:,0]-=flow
        T[:,:,0]-=.015*dissolved+.06*flow
        self.fieldtime+=dt
        down=(self.zone[:20,None]==1)&(self.q[:20,3,None]>1.56)
        out=np.minimum(wet,dt*G*.36*np.maximum(wet-.026,0)*down)
        wet-=out; self.sump+=out
        for i,j in zip(*np.where(self.sump>=.021)):
            self.sump[i,j]-=.021
            # suspended drop detaches through nearest clear mesh opening
            xy=self.spot(i,j)-CENTRES[1]
            xy=(np.floor(xy/.008)+.5)*.008+CENTRES[1]
            self.fall.append([*xy,self.floor[1]-.003,0.,.021,T[i,j,3]])
        remaining=[]
        for drop in self.fall:
            drop[3]-=dt*G; drop[2]+=dt*drop[3]
            if drop[2]<=self.floor[1]-.065:
                self.bowlT=(self.bowlT*self.bowl[0]+drop[4]*drop[5])/(self.bowl[0]+drop[4])
                self.bowl[0]+=drop[4]; self.film.append(drop[:2])
                self.pulse('drop',min(11,round(12*dt)),drop[0],-drop[3]*drop[4])
            else: remaining.append(drop)
        self.fall=remaining
        self.bowlT+=dt*.018*(self.temp[1]-self.bowlT)
        for i in np.flatnonzero(self.pressure>.001):
            s=self.active-22
            if s not in (0,1): continue
            n=np.argmin(((MESH-self.q[i,:2])**2).sum(1))%8
            a=self.paper[s,n]; P=self.pressure[i]
            capacity=.086/(1+max(0,P-.95)*8)
            pull=np.minimum(wet[i],dt*6*min(1,P/.18)*np.maximum(capacity-a[:,0],0))
            push=np.minimum(a[:,0],dt*5*np.maximum(0,a[:,0]-capacity))
            dissolved=pull*self.sol[i]/(wet[i]+.09)
            back=push*a[:,1]/(a[:,0]+1e-9)
            for j in np.flatnonzero(pull>0):
                local=self.spot(i,j)-self.q[self.active,:2]
                self.wick_xy[s,n,j]+=(local-self.wick_xy[s,n,j])*pull[j]/(a[j,0]+pull[j])
            a[:,0]+=pull-push; a[:,1]+=dissolved-back
            self.uptake[i]+=pull-push
            wet[i]+=push-pull; self.sol[i]+=back-dissolved
            self.rewet+=push.sum()
            dT=(self.paperT[s,n]-T[i,:,0])*dt*.55
            self.paperT[s,n]-=dT; T[i,:,0]+=.06*dT
        for z in (2,3):
            ids=np.flatnonzero(self.plate_id==z)
            if not len(ids):continue
            # Glaze and moist flesh equilibrate through the local capillary film.
            film=self.plate_C[ids]
            dm=self.plate_g[ids]
            glaze=(self.temp[z]-film)*dt*1.4
            fruit=(self.T[ids,:,3]-film)*dt*.6*(self.zone[ids,None]==z)
            self.temp[z]-=(dm*glaze).sum()*4.18/(TARE[z]*840.)
            self.T[ids,:,3]-=dm*fruit/np.maximum(.01,self.water[ids,:,3])
            self.plate_C[ids]+=glaze+fruit
        self.update_mass()
        total=self.mass.sum()+self.bowl.sum()+self.plate_g.sum()+len(self.grains)*.0015+sum(d[4] for d in self.fall)+self.loss
        self.err=max(self.err,abs(total-self.initial))
    def floor_at(self,i):
        x,y,z,a=self.q[i]
        if i==KN: return 0,self.floor[0]
        if i>=SH:
            if i>=22 and abs(x+.037)<.014 and abs(y+.218)<.014:
                return 4,.0032 if i==23 and self.q[22,2]<.001 else 0.
            return 4,0.
        r=abs(m.sin(a))*TH[i]/2+abs(m.cos(a))*BASE
        zone=4
        if abs(x+.405)<.183 and abs(y)<.206: zone=0
        for n in (1,2,3):
            d=(x-CENTRES[n,0])**2+(y-CENTRES[n,1])**2
            if d<(.188 if n==1 else .128)**2: zone=n
        h=self.plate_z(zone,[x,y]) if zone in (2,3) else self.floor[zone]
        if a>1.55 and zone in (1,2,3):
            peers=R[(self.zone[R]==zone)&(R!=i)]
            if len(peers):
                gap=np.linalg.norm(self.q[peers,:2]-[x,y],axis=1)-RAD[peers]-RAD[i]
                idx=gap.argmin(); j=peers[idx]
                if z-r<self.q[j,2]+TH[j]/2+.0005: self.gap=min(self.gap,gap[idx])
                if gap[idx]<0:
                    h=self.q[j,2]+TH[j]/2
                    if z-r<=h+.0002: self.stack[int(i)]=int(j)
        return zone,h+r
    def knife(self,desired,k):
        x,y,z,_=self.q[KN]; b=int(y>0)
        d=np.abs(EDGES[b,1:-1]-.405-x); j=d.argmin()
        if d[j]>.00085 or abs(y-RAW[10*b,1])>.016 or not self.bonds[b,j]:return 0.
        pos=z-self.floor[0]; tip=self.front[b,j]
        if pos>tip+1e-7 or self.v[KN,2]>1e-6 or desired>=0:return 0.
        frac=tip/self.heights[b,j]
        resistance=(5.6 if frac>.953 or frac<.046 else 1.5+1.3*m.sin(PI*frac))
        # Plastic cutting law with viscous dissipation. No propagation under threshold.
        rate=min(.24,max(0,-desired-resistance)/23)
        advance=min(tip,H*rate)
        F=min(-desired,resistance+rate*23)
        self.front[b,j]-=advance; self.cutJ[b,j]+=F*advance
        self.blade=max(self.blade,F)
        if advance:
            self.pulse('rind' if resistance>5 else 'pith',k,x,F*advance)
            i=b*10+j
            heat=F*advance*.18
            self.T[i,:,0]+=heat*.03; self.T[i+1,:,3]+=heat*.03
            self.toolT[0]+=heat/96.
        if self.front[b,j]<1e-8:
            self.bonds[b,j]=False
            self.exposed[b*10+j,1]=True;self.exposed[b*10+j+1,0]=True
            self.events.append([self.tick,k,'fracture',b,j,self.cutJ[b,j]])
        return F
    def step(self,actor,goal,drive,gate=False):
        self.tick+=1
        self.signals=[]; self.active=actor
        self.pressure[:]=0; self.blade=self.blot=self.impact=0.
        self.external=np.zeros(4); self.normal=0.
        i=actor
        coast=i<0
        self.rest_load()
        if not coast:
            p=self.q[i]; v=self.v[i]; mass=self.mass[i]*.001
            grounded=self.zone[i]!=5
            transferred=0.
            inertia=mass*(.00027 if i<20 else .002)
            if self.zone[i]<4:self.loads[self.zone[i]]-=mass*G
            self.zone[i]=5
        base=self.loads.copy()
        for k in range(12):
            load=base.copy()
            if not coast:
                if transferred:load[self.plate_id[i]]+=transferred*G
                approach=v[2]
                e=goal-p
                acc=3600*e-114*v
                force=mass*(acc[:3]+[0.,0.,G]) if drive else np.zeros(3)
                torque=np.clip(inertia*acc[3],-.012,.012) if drive else 0.
                limit=({20:14,21:4.5,22:17,23:17}.get(i,1.6))
                if i==KN and e[2]<-.002:
                    force[2]=max(-11.,min(force[2],-1500*abs(e[2])))
                if i>=22 and e[2]<-.001 and goal[2]<.086 and p[2]>.078 and p[2]<.093 and goal[2]>.05: force[2]=max(-13.,e[2]*845)
                norm=m.sqrt(force@force)
                if norm>limit:force*=limit/norm
                self.peak[i]=max(self.peak[i],min(limit,norm))
                F=force.copy(); F[2]-=mass*G
                self.external[:3]+=force/12; self.external[3]+=torque/12
                if i==KN:
                    reaction=self.knife(F[2],k)
                    F[2]+=reaction; load[0]+=reaction
                elif i>=22:
                    contact=self.sheets(i,p,k)
                    F[2]+=contact; load[1]+=contact
                    if contact or (p[2]<.09 and p[2]>.077 and goal[2]>.05 and goal[2]<.09):
                        F[2]=(F[2]-18*v[2])/(1+H*18/mass)
                    self.blot=max(self.blot,contact)
                    if contact and abs(v[2])>.0002:self.pulse('fibre',k,p[0],contact*abs(v[2])*H)
                v[:3]+=H*F/mass
                v[3]+=H*torque/inertia
                if i==KN:v[2]=max(-.26,min(.46,v[2]))
                if i>=22:v[2]=max(-.18,min(.35,v[2]))
                if i==KN and v[2]<0:
                    b=int(p[1]>0); d=np.abs(EDGES[b,1:-1]-.405-p[0]); j=d.argmin()
                    if d[j]<.00085 and self.bonds[b,j]:
                        v[2]=max(v[2],(self.floor[0]+self.front[b,j]-p[2])/H)
                zone,h=self.floor_at(i)
                if p[2]+v[2]*H<=h+1e-10:
                    stop=max(0.,(h-p[2])/H) if h>p[2] else (h-p[2])/H
                    N=max(0.,mass*(stop-v[2])/H)
                    # An impact requires free approach. The constraint impulse
                    # cancelling gravity or static actuator thrust is inaudible.
                    gap=p[2]-h
                    if not grounded and gap>1.e-7 and N>0:
                        speed=m.sqrt(max(0.,min(v[2]**2,approach**2-2*gap*(v[2]-approach)/H)))
                        if speed>.017:
                            impulse=mass*speed
                            self.impact=max(self.impact,impulse)
                            self.pulse('wood' if zone==0 else 'land',k,p[0],impulse)
                            self.impact_log.append([self.tick,k,int(i),int(zone),gap,speed,impulse])
                    if i==KN and drive and goal[2]<.02:self.blade=max(self.blade,N)
                    if zone<4:load[zone]+=N
                    self.normal+=N/12; v[2]=stop
                    slip=m.hypot(*v[:2])
                    v[:2]*=max(0,1-.38*N*H/(mass*slip+1.e-12))
                    self.zone[i]=zone
                else:self.zone[i]=5
                grounded=self.zone[i]!=5
                self.work[i,:3]+=force*v[:3]*H;self.work[i,3]+=torque*v[3]*H
                p+=H*v
                if i<20 and zone in (2,3) and p[3]>1.56 and p[2]<.023:
                    before=self.plate_g[i].sum()
                    self.wet_plate(i,zone,k)
                    dm=(self.plate_g[i].sum()-before)*.001
                    mass-=dm
                    transferred+=dm
                    if dm and not grounded:load[zone]+=dm*G
                if i<20:self.low=min(self.low,p[2]-h)
            if gate or self.grains:self.salt_step(k,gate)
            if self.native:self.native.advance(load)
            self.loads+=(load-base)/12
        if self.native:
            self.native.feedback(self)
        else:self.readback=TARE*G+self.loads
        self.peakBlade=max(self.peakBlade,self.blade); self.peakBlot=max(self.peakBlot,self.blot)
        self.transport(.05)
        self.now=self.tick/20
    def metrics(self):
        pairs=[]
        for k,i in enumerate(R):
            for j in R[:k]:
                if self.zone[i]==self.zone[j] and self.zone[i] in (2,3):
                    pairs.append(max(0,1-np.linalg.norm(self.q[i,:2]-self.q[j,:2])/(RAD[i]+RAD[j])))
        totals=(self.salt+self.sol).sum(1)[R]
        count=[list(map(int,R[self.zone[R]==z])) for z in (2,3)]
        return dict(tick=self.tick,whole_count=int(self.bonds.all(1).sum()),joined_cuts=int(self.bonds.sum()),
            round_count=sum(int(self.exposed[i].all()) for i in R),liquid_ml=self.bowl[0],
            min_salt_g=totals.min(),max_salt_g=totals.max(),knife_N=self.blade,blot_N=self.blot,
            sheet_gain_g=self.paper.sum(),sheet_saturation_pct=100*self.paper[:,:,:,0].sum((1,2)).max()/(.086*32),
            plate_film_g=self.plate_g.sum(),wet_plates_g=[self.plate_g[self.plate_id==z].sum() for z in (2,3)],
            min_blot_Ns=self.press_Ns[R].min(),min_water_uptake_g=self.uptake[R].sum(1).min(),
            blotted=int(((self.press_Ns[R]>0)&(self.uptake[R].sum(1)>0)).sum()),
            rewet_g=self.rewet,surface_water_g=(self.bead+self.sump).sum(),
            sieve_clearance_mm=65.-self.bowl[0]/80,thickness_spread_mm=np.ptp(TH[R])*1000,
            scrap_capture_pct=100*sum(self.mass[i] for i in TRIM if self.zone[i]==0 and abs(self.q[i,0]+.405)>.092)/self.mass[TRIM].sum(),
            max_overlap_pct=100*max(pairs,default=0),plates=count,balance_error_g=self.err,
            velocity_max=np.abs(self.v).max(),load_N=self.loads.tolist(),support_N=self.readback.tolist(),
            min_floor_gap_m=self.low,min_round_gap_m=self.gap,peak_knife_N=self.peakBlade,peak_sheet_N=self.peakBlot,
            surface_C=[self.T[:,:,0].min(),self.T[:,:,0].max()],salt_reserve_g=self.reserve,salt_missed_g=self.loss)
