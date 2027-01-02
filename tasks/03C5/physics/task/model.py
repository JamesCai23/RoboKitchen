"""Bramley crumble. SI dynamics, grams for the batch ledger, degrees Celsius.
All motion instructions below supply loads to finite-mass coordinates.
Food coordinates are relative to their support except in flight."""
import math, json, time
from pathlib import Path
import numpy as np
from math import sin,cos,pi
V=np.array
G=9.81
NPHI,NRHO=45,19
O=V([-.50,-1.96,.91])
ov=V([-1.117,1.223,.4914-.91])
D=V([0.,0.,0.])
T=V([0.,.311,0.])
B=V([-.39,.213,0.])
M=V([.286,.224,0.])
P=V([[-.52,-.075,.018],[-.38,-.075,.018],[-.24,-.075,.018]])
R=V([.041,.0401,.04135])
W=V([-.38,-.228,.018])
plates=V([[.272,-.112,0],[.47,-.112,0],[.272,-.314,0],[.47,-.314,0]])
cups={'sweet':([-.605,.145,0],.043,.040),'flour':([.514,.365,0],.075,.061),
      'sugar':([.609,.204,0],.055,.049),'salt':([.508,.208,0],.026,.025),
      'oats':([.606,.07,0],.035,.028),'cream':([.465,.069,0],.047,.045)}
def xyz(x=0,y=0,z=0):return V([x,y,z],float)
def pose(p,yaw=0,pitch=0):return np.r_[p,float(yaw),float(pitch)]
def rot(a,b=0):
    c,s,C,S=cos(a),sin(a),cos(b),sin(b)
    return V([[c*C,-s,c*S],[s*C,c,s*S],[-S,0,C]])
def point(x,p):return x[:3]+np.asarray(p)@rot(*x[3:]).T
def sat(a):return np.clip(a,0,1)
def ease(a):
    a=max(0,min(1,a));return a*a*(3-2*a)
def route(u,*points):
    i=min(int(u*(len(points)-1)),len(points)-2)
    return points[i]+(points[i+1]-points[i])*ease(u*(len(points)-1)-i)
def js(x):
    if isinstance(x,np.ndarray):return x.tolist()
    return x.item()
def dump(data):return json.dumps(data,default=js,allow_nan=False)

def pathsteps():
    yield 'reset',.6,0
    yield 'dial',1.3,0
    for i in range(3):
        for act,d in [('peel',7.),('bore',2.4),('slice',6.4),('take',2.)]:
            yield act,d,i
    for act,d in [('sweet',2.6),('toss',3.),('fruit',3.6),('flatten',2.3),
                  ('flour',3.),('sugar',2.8),('salt',2.4),('butter',5.5),('pat',2.7),
                  ('rub',8.),('shake',2.),('rerub',4.),('cover',4.),('level',4.),
                  ('press',2.),('rake',3.6),('oats',3.),('tray',2.6),('open',2.),
                  ('load',5.6),('shut',1.8),('bake',300),('off',1.8),('remove',5.6),
                  ('close',1.8),('probe',2.6),('rest',600)]:
        yield act,d,0
    for i in range(4):
        yield 'scoop',6.2,i
        yield 'pour',3.4,i
    # Unpowered run ends on measured support. This is a failure guard.
    yield 'release',12.,0

class Body:
    def __init__(self,p,m,limit=28,r=.06):
        self.home=pose(p);self.x=self.home.copy();self.v=np.zeros(5)
        self.m=m; self.I=m*r*r;self.limit=limit;self.peak=0;self.work=0.
        self.f=np.zeros(5);self.reaction=0.;self.gap=0
    def step(self,goal,floor=0,load=0,dt=1/240):
        # vertical payload included in the effective inertia; soft contacts resist insertion.
        mass=self.m
        a=-self.v*86+(goal-self.x)*1950
        a[2]+=G
        f=a[:3]*mass
        f*=min(1,self.limit/(np.linalg.norm(f)+1e-12))
        tau=np.clip(a[3:]*self.I,-self.limit*.056,self.limit*.056)
        self.f[:3]=f;self.f[3:]=tau
        self.peak=max(self.peak,np.linalg.norm(f))
        self.v[:3]+=dt*f/mass;self.v[2]+=dt*(load/mass-G)
        self.v[3:]+=dt*tau/self.I
        self.x+=dt*self.v
        if self.x[2]<floor:
            self.reaction=max(0,-self.v[2])*mass/dt
            self.x[2]=floor;self.v[2]=max(0.,self.v[2])
        self.work+=dt*max(0.,self.f@self.v)
        self.gap=max(self.gap,np.linalg.norm(goal[:3]-self.x[:3]))

    def coast(self,floor):
        """Unpowered, inelastic support, with contact-limited sliding friction."""
        self.f.fill(0.)
        impulse=0.;loss=0.
        dt=1/240
        for _ in range(12):
            self.v[2]-=G*dt
            self.x+=dt*self.v
            if self.x[2]<=floor:
                vn=max(0.,-self.v[2])
                impulse+=self.m*vn
                loss+=.5*self.m*vn*vn
                self.x[2]=floor
                self.v[2]+=vn
                self.v[:2]*=max(0.,1-.43*vn/(motion(self.v[:2])+1.e-14))
                speed=motion(self.v[3:])
                self.v[3:]*=max(0.,1-.32*vn*math.sqrt(self.m/self.I)/(speed+1.e-14))
                if not self.v.any():break
        self.reaction=impulse/.05
        return impulse,loss

class Bake:
    # One column per wedge, 10 mesoscopic crumb aggregates per column.
    def __init__(self,g):
        self.g=g
        self.ta=np.full(48,19.); self.tc=np.full(480,21.)
        self.am=np.repeat(V([194.,182.,199.])/16,16)
        self.aw=self.am*.852;self.sucrose=np.zeros(48)
        self.cw=np.full(480,(175*.12+110*.16)/480)
        self.vapA=np.zeros(48);self.vapC=np.zeros(480);self.juice=np.zeros(48)
        self.soft=np.zeros(48);self.gold=np.zeros(480)
        self.dry=g.uniform(.70,1.31,480);self.melt=np.zeros(480)
        self.exposure=np.ones(480);self.heat=0;self.bubble=0.;self.wall=21.;self.pan=21.;self.energy=0.
        self.bake=self.rest=0
    def heatstep(self,air,dt,exposed,served):
        a,c=self.ta,self.tc
        # cp in J/(g K), K in W/K. Six directions lumped into local top, bottom,
        # apple-crumb interface and adjacent cells. Latent sink limited by available water.
        portion=served.astype(float)
        wallK=2.1 if air>80 else 1.
        qb=wallK*(air-self.wall)
        base=(self.wall-a)*(.031+.021*exposed)*(1-portion)
        edge=(air-a)*(.003+.012*exposed+.074*portion)
        top=(air-c)*(.00285*self.dry*self.exposure+.00045)
        joint=(c-np.repeat(a,10))*.00138
        ca=(self.am-self.aw-self.juice-self.vapA)*1.68+(self.aw+self.juice)*4.18+1.30*self.sucrose
        cc=(395.5/480-self.cw-self.vapC)*1.82+self.cw*4.18
        self.wall+=(qb-base.sum())*dt/351.
        self.pan+=(air-self.pan)*dt/154.
        self.energy+=dt*(qb+top.sum()+edge.sum())
        a+=dt*(base+edge+joint.reshape(48,10).sum(1)+.021*(np.roll(a,1)+np.roll(a,-1)-2*a))/ca
        c+=dt*(top-joint+.00036*(np.roll(c,1)+np.roll(c,-1)-2*c))/cc
        da=np.minimum(self.aw,np.maximum(0,a-99.4)*ca/2257+dt*np.maximum(0,a-56)*.000002)
        dc=np.minimum(self.cw,np.maximum(0,c-99)*cc/2257+dt*np.maximum(0,c-42)*.0000017*self.dry)
        self.aw-=da;self.cw-=dc;self.vapA+=da;self.vapC+=dc
        a-=da*2257/ca;c-=dc*2257/cc
        self.bubble=da.sum()/dt
        self.soft+=dt*(1-self.soft)*np.maximum(a-67,0)**1.5*.000035
        leak=np.minimum(self.aw,dt*self.soft*np.maximum(0,a-72)*self.aw*.000004)
        self.aw-=leak;self.juice+=leak
        self.melt+=dt*(1-self.melt)*np.maximum(c-27,0)*.0007
        self.gold+=dt*(1-self.gold)*self.melt*np.maximum(0,c-119)**1.4*.000005*self.dry*self.exposure
    def thermal(self,air,bake,rest,edge,served):
        self.bake+=int(bake);self.rest+=int(rest)
        # 37.5 min midpoint of source range per 300 s. All 50 ms material steps retained.
        self.heat+=15 if bake else 2
        for j in range(self.heat//2):
            self.heatstep(air,.05,edge,served)
        self.heat%=2
    def fields(self):
        return np.column_stack([self.ta,self.aw,self.juice,self.vapA,self.soft,*[x.reshape(48,10) for x in (self.tc,self.cw,self.vapC,self.melt,self.gold)]])


def disk(n,r,g,power=.5):
    a=g.uniform(-pi,pi,n)
    u=r*g.random(n)**power
    return np.column_stack([u*np.cos(a),u*np.sin(a),np.zeros(n)])
def quadrant(q):return q*pi/2
def locate(p):
    return (np.arctan2(p[:,1],p[:,0])%(2*pi)//(pi/2)).astype(int)%4
def motion(p):
    return np.linalg.norm(p,axis=-1)
def held(s,name):return s.b[name].x
def dest(q):return rot(quadrant(q))@xyz(.046,.046,0)
class Lot:
    def __init__(self,base,local,owner,mass):
        self.origin=local.copy()
        self.p=point(base,local)
        self.v=self.p*0;self.dr=self.p*0;self.m=np.broadcast_to(mass,(len(local),)).copy()
        self.owner=np.full(len(local),owner,dtype='<U10');self.free=np.zeros(len(local),bool)
        self.peak=0.;self.work=0.;self.strike=0.;self.dv=0.
    def move(self,idx,tar,dt=.05,cap=46):
        if not np.any(idx):return
        # Distributed grip, critically damped, 10 substeps. Weight included in clamp.
        p=self.p[idx];v=self.v[idx];m=self.m[idx]/1000
        h=dt/10
        for k in range(10):
            a=(tar-p)*2390-v*91;a[:,2]+=G
            a*=np.minimum(1,cap/(motion(a)+1e-10))[:,None]
            self.peak=max(self.peak,np.max(motion(a)*m))
            self.work+=h*np.sum(np.maximum(0,(a*v).sum(1))*m)
            a[:,2]-=G;v+=h*a;p+=h*v
        self.p[idx]=p;self.v[idx]=v
    def fall(self,idx,floor):
        if not np.any(idx):return
        p=self.p[idx];v=self.v[idx]
        v[:,2]-=.05*G
        p+=.05*v;p[:,2]+=.5*G*.05**2
        hit=p[:,2]<=floor
        p[hit,2]=floor[hit]
        self.strike+=np.sum(self.m[idx][hit]*v[hit,2]**2)/2000
        v[hit]=0.
        self.p[idx]=p;self.v[idx]=v
        self.free[np.where(idx)[0][hit]]=False

class Batch:
    def __init__(self,miss=''):
        g=np.random.default_rng(305);self.g=g;self.miss=miss
        self.t=0;self.a='reset';self.u=0;self.i=0
        self.h=Bake(g);self.air=21.;self.dial=0.;self.door=0.;self.heatOn=0.;self.front_C=21.;self.pin_C=21.
        self.b={k:Body(p,m,lim,r) for k,p,m,lim,r in [
            ('dish',D,.68,49,.09),('tray',T,.41,64,.12),('fruit',B,.43,35,.083),('mix',M,.44,34,.083),
            ('peeler',[-.615,-.36,.023],.088,11,.024),('corer',[-.543,-.395,0],.13,25,.025),
            ('blade',[-.44,-.34,0],.17,27,.052),('fork',[-.35,-.345,.002],.06,12,.04),
            ('probe',[-.265,-.395,0],.064,12,.03),('spoon',[-.046,-.399,0],.20,24,.067),
            ('glove',[.628,-.3,.008],.22,28,.043)]}
        for k,(p,r,z) in cups.items(): self.b[k]=Body(p,.13,16,.035)
        self.peel=np.zeros((3,192),float);self.core=np.zeros(3)
        self.cores=P.copy();self.coreV=P*0
        self.slices=np.zeros((3,8));self.deep=np.zeros(9);self.shear=np.zeros(9);self.split=np.zeros(9,bool)
        self.service=None; self.impacts=[];self.crack=0.;self.pitch=np.zeros(48)
        self.flesh=Lot(pose(D),np.repeat(P,16,0),'board',self.h.am)
        self.spin=np.zeros(48);self.turn=np.zeros(48)
        self.ring=np.arange(48)%16*(pi/8)
        self.index=np.arange(48)//16
        # 3 layers, each apple subdivided around a variable five-lobed core.
        self.bed=[];self.angles=[]
        self.q=np.tile(np.repeat(np.arange(4),4),3)
        for j in range(48):
            q=self.q[j];layer=j//16;flip=(layer+q)%2
            x,y,an=[(.037,.014,0),(.037,.043,0),(.035,.074,0),(.083,.033,pi/2)][j%4]
            if flip:x,y,an=y,x,pi/2-an
            self.bed.append(rot(quadrant(q))@xyz(x,y,0)+xyz(*g.uniform(-.0016,.0016,2)))
            self.angles.append(an+quadrant(q)+g.uniform(-.085,.085)+pi*(j%2))
        self.bed=V(self.bed);self.edge=motion(self.bed)/.11
        self.bed[:,2]=.014+self.index*.0155+g.uniform(-.0006,.0006,48)
        self.bowl=self.bed.copy();self.bowl[:,2]+=.004+.006*self.index
        self.bowl[:,:2]*=.96
        self.cpos=disk(480,.106,g)
        # Partition top into equal-area quadrants and associate the closest underlying slice.
        self.cq=np.repeat(np.arange(4),120)
        for q in range(4):
            ids=self.cq==q
            a=(np.arange(120)*2.39996323)%(pi/2)+pi/2*q
            r=.106*((np.arange(120)+g.uniform(.1,.9,120))/120)**.5
            self.cpos[ids,:2]=np.column_stack([r*np.cos(a),r*np.sin(a)])
        # Aggregate elevations and abutting ridges persist through pressing and cooking.
        self.cpos[:,:2]+=g.uniform(-.0021,.0021,(480,2))
        x,y=self.cpos[:,:2].T
        self.cpos[:,2]=g.uniform(-.0024,.0024,480)+.0018*np.sin(129*x+83*y)*np.cos(92*y-22*x)
        self.crag=np.clip(np.random.default_rng(157).lognormal(0,.31,480),.66,1.61)
        self.cpos[:,2]+=.0033*(self.crag-1)
        self.chip=g.uniform(-.0018,.0018,480)
        # Stratify by ingredient across the bowl. Adjacent flour, salt, butter and sugar
        # travel together after shearing. Preserve lot lineage and total mass.
        perm=np.arange(480).reshape(4,120).T.copy()
        for row in perm:g.shuffle(row)
        perm=perm.ravel()
        self.cpos=self.cpos[perm];self.cq=self.cq[perm]
        self.crag=self.crag[perm]
        self.cake=self.cpos.copy()
        self.cake[:,:2]*=.7
        self.cake[:,2]+=.048+.039*(1-motion(self.cpos[:,:2])/.11)
        self.jitter=g.uniform(-.0018,.0018,(480,3))
        self.pile=disk(480,.093,g)
        self.pile[:,2]=.017+.038*g.random(480)+.011*(1-motion(self.pile)/.093)
        self.big=np.arange(480)>=360
        self.fat=np.zeros(480)
        self.aligned=0.;self.pressure=np.zeros(480);self.marks=np.zeros(480)
        self.rub=np.zeros(480);self.squeeze=0.;self.shuffle=0.
        self.butterT=4.;self.doughT=21.
        self.L={'apple':self.flesh}
        for name,n,m in [('sweet',72,25.2),('flour',224,175.),('sugar',128,110.),('salt',8,.5),
                         ('oats',156,5.4),('cream',112,99.)]:
            p,r,z=cups[name];l=disk(n,r*.82,g)
            l[:,2]=g.uniform(.007,z*.74,n)+.003*(1-motion(l)/r)
            self.L[name]=Lot(pose(p),l,name,m/n)
        self.L['butter']=Lot(pose(W),V([[(j//12-4.5)*.010,(j%4-1.5)*.010,.005+(j%12//4)*.010] for j in range(120)]),'board',110/120)
        self.offsets={'flour':0,'sugar':224,'salt':352,'butter':360}
        self.crumbs=list(self.offsets)
        self.oa=disk(156,.104,g);self.oq=locate(self.oa)
        self.oid=np.argmin(motion(self.oa[:,None,:2]-self.cpos[None,:,:2]),1)
        self.creamT=np.full(4,7.)
        self.flow_events=[];self.films=None
        self.frac=np.zeros(4);self.under=np.zeros(4);self.released=np.zeros(4,bool)
        self.served=np.zeros(48,bool);self.high=np.zeros(4)
        self.bedLoad=0.;self.slump=0.;self.probe=0.;self.resistance=0.;self.indent=np.zeros(48)
        self.scar=np.zeros(48);self.probe_now={};self.probe_peak={}
        self.probe_xy=None;self.hole=np.zeros(480)
        self.at_rest=set(self.b);self.support_events=[]
        self.park={k:body.home[2] for k,body in self.b.items()}
        self.park['glove']=0.004;self.park['fork']=0.
        from solute import Juice
        self.syrup=Juice(self)
        self.sweet_parent=self.syrup.parent
        self.latch={}
        self.cont={};self.events={};self.transfer={};self.driven=set()
        self.clock=[];self.energy=0.;self.actual=[];self.maxError=0.;self.violations=[]
        self.grip=None;self.dishOn=False;self.tipstart={};self.jar=None;self.last_spoon=None
        self.b['blade'].home[3]=-pi/2
        for k in ('peeler','fork','spoon'):self.b[k].home[3]=-pi/2
        for b in self.b.values():b.x=b.home.copy()
        self.Ztray=.003
    def touch(self,key,f,w=0):
        self.cont[key]=max(f,self.cont.get(key,0.))
        self.events[key]=self.events.get(key,0.)+abs(w)
        self.energy+=abs(w)
    def drive(self,k,target,floor=0,load=0):
        b=self.b[k];self.driven.add(k)
        old=b.x.copy()
        for _ in range(12):b.step(target,floor,load)
        if load:self.touch(k+' pressure',load,load*motion(old[:3]-b.x[:3]))
        return b.x
    def tool(self,k,target,u,entry=.17,out=.83,load=0,base=0):
        h=self.b[k].home
        if u<entry:target=route(u/entry,h,h+pose(xyz(z=.20)),target+pose(xyz(z=.15)),target)
        elif u>out:target=route((u-out)/(1-out),target,target+pose(xyz(z=.15)),h+pose(xyz(z=.20)),h)
        return self.drive(k,target,base if entry<=u<=out else 0,load)
    def prep(self,a,u,i):
        h=self.h;f=self.flesh
        p=P[i];r=R[i];m=self.index==i
        if a=='peel':
            v=sat((u-.14)/.72);w=v*2*pi*8
            phi=1.28-2.56*v
            target=p+xyz((r+.0002)*cos(phi)*cos(w),(r+.0002)*cos(phi)*sin(w),.038+.037*sin(phi))
            # feedforward for the circular blade path, pressure limited by the spring shoe
            az=w+(.27 if .14<u<.86 else 0.)
            t=pose(p+xyz((r+.001)*cos(phi)*cos(az),(r+.001)*cos(phi)*sin(az),target[2]-p[2]),w%(2*pi),-phi)
            t[3]=w
            if u>.86:t[3]=0.
            b=self.tool('peeler',t,u,.14,.86)
            d=motion(b[:3]-target)
            if d<.020 and .136<u<.88:
                force=min(6.,(.020-d)*340)
                work=force*min(.025,motion(self.b['peeler'].v[:3])*.05)
                s=np.arange(192)/191
                self.peel[i]+=work*np.exp(-((s-v)/.009)**2)
                self.touch('peeler skin',force,work)
        if a=='bore':
            t=sat((u-.23)/.50)
            x=route(t,p+xyz(z=.107),p-xyz(z=.022),p+xyz(z=.125),p+xyz(y=.108,z=.125),p+xyz(y=.108,z=.001))
            b=self.tool('corer',pose(x),u,.23,.73,2 if .27<u<.39 else 0,.018)
            d=motion((b[:3]-p)[:2])
            if d<.006 and b[2]-p[2]<.075 and self.peel[i].min()>.001:
                self.core[i]=max(self.core[i],.075-(b[2]-p[2]))
                self.touch('pith shear',5,5*abs(self.b['corer'].v[2])*.05)
            if self.core[i]>.064 and u<=.736:
                self.cores[i]=b[:3]+xyz(z=.075-self.core[i]) if b[2]<p[2] else b[:3].copy()
                self.coreV[i]=self.b['corer'].v[:3]
            elif self.core[i]>.064:
                self.coreV[i,2]-=.05*G;self.cores[i]+=self.coreV[i]*.05
                if self.cores[i,2]<.018:self.cores[i,2]=.018;self.coreV[i]*=0
        if a=='slice':
            t=sat((u-.12)/.76)*8;j=min(7,int(t));s=t-j
            z=.11-.133*sin(pi*s)**2
            if self.miss=='whole' and i==1:z+=.102
            b=self.tool('blade',pose(p+xyz(z=z),pi/8*(j+ease((s-.84)/.16)+.5)),u,.12,.88,
                        5 if z<.07 else 0,.018)
            if self.core[i]>.064 and motion(b[:2]-p[:2])<.006:
                self.slices[i,j]=max(self.slices[i,j],.074-(b[2]-p[2]))
                if b[2]-p[2]<.074:self.touch('knife flesh',5,abs(self.b['blade'].v[2])*.25)
        if a=='take' and self.slices[i].min()>.065:
            # pickup collar lifts all separated wedges, then splays into the tossing bowl
            target=self.bowl[m]+B
            c=route(u,p,p+xyz(z=.14),B+xyz(z=.14),B)
            t=ease((u-.33)/.6)
            f.move(m,c+t*self.bowl[m])
            self.spin[m]+=sat(5*.05)*(V(self.angles)[m]*t-self.spin[m])
            self.turn[m]+=sat(5*.05)*(t-self.turn[m])
            if u>.94:
                f.owner[m]='fruit';self.touch('fruit bowl',sum(f.m[m])*.00981)
        if a=='butter':
            # Nine interfaces within one 100 x 40 x 30 mm billet. Keep the
            # blade still in x during the cut. Index only above the top face.
            stroke=sat((u-.125)/.75)*9
            j=min(8,int(stroke));f=stroke-j
            x=.01*(j-4+(ease((f-.78)/.22) if j<8 else 0))
            z=.052-.064*sin(pi*min(1.,f/.78))**2
            blade=self.b['blade']
            target=pose(W+xyz(x,-.015,z),pi/2)
            if .125<=u<=.875:
                self.driven.add('blade')
                for _ in range(12):
                    k=blade.x;delta=k[:3]-W
                    # Edge lies 0..1 mm above its origin along the 40 mm cut.
                    aligned=(abs(delta[0]-(j-4)*.010)<.0026 and abs(delta[1]+.015)<.003
                             and abs(k[3]-pi/2)<.03)
                    depth=np.clip(.030-delta[2]-.00058,0,.030) if aligned else 0.
                    force=(1.6+19*depth) if aligned and depth>0 and not self.split[j] else 0.
                    blade.step(target,W[2],force)
                    if force:
                        cut=max(0.,.030-(blade.x[2]-W[2])-.00058-self.deep[j])
                        self.deep[j]+=cut;self.shear[j]+=force*cut
                        self.touch('knife butter',force,force*cut)
                        self.split[j]=self.deep[j]>=.0293 and self.shear[j]>.036
            else:self.tool('blade',target,u,.125,.875)
        if a=='pat' and self.split.all():
            lot=self.L['butter']
            s=sat((u-.10)/.75)
            b=route(s,W,W+xyz(z=.18),M+xyz(z=.18),M+xyz(z=.043))
            lot.move(lot.owner=='board',b+lot.origin)
            if u>=.84:
                lot.owner[:]='mix'
                self.pile[360:]=lot.p-M
    def rubdown(self,a,u):
        if a=='shake':
            d=.019*sin(6*pi*u)*sin(pi*u)
            x=self.drive('mix',pose(M+xyz(d,0,.016*sin(pi*u)**2)))
            speed=motion(self.b['mix'].v[:3])
            self.shuffle+=speed*.05
            self.pile[self.big,2]=np.minimum(.069,self.pile[self.big,2]+speed*.0038)
            self.touch('bowl toss',speed*3,speed**2*.15)
        else:
            w=sat((u-.15)/.7)*2*pi*(8 if a=='rub' else 4)
            arm=xyz(.048*cos(w),.046*sin(w),.026+.007*cos(2*w))
            if self.miss=='paste':arm[2]+=.085
            b=self.tool('glove',pose(M+arm,w*.3),u,.15,.85)
            z=b[2];speed=min(.55,motion(self.b['glove'].v[:2]))
            if z<.06 and abs(b[0]-M[0])<.09 and abs(b[1]-M[1])<.09:
                loc=self.pile[:,:2]-(b[:2]-M[:2])
                press=np.exp(-np.sum(loc**2,1)/.00152)*sat((self.pile[:,2]+.017-z)/.025)
                work=press*speed*.05*9/(press.sum()+.01)
                self.rub+=work
                self.fat+=work*(1-self.fat)*8
                self.pile[:,:2]+=press[:,None]*.014*self.b['glove'].v[:2]
                self.pile[360:,2]-=.003*press[360:]*sat((self.pile[360:,2]-.026)/.025)
                self.pile[:,:2]*=np.minimum(1,.096/(motion(self.pile[:,:2])+1e-9))[:,None]
                self.touch('fingertips crumb',9.,work.sum())
                self.doughT+=work.sum()/670
        mix=held(self,'mix')
        for k,r in self.offsets.items():
            l=self.L[k];m=l.owner=='mix'
            # The compressed bed is local to its bowl. It has no drive in
            # world coordinates. Only contact updates its internal motion.
            p=point(mix,self.pile[r:r+len(m)][m])
            l.v[m]=(p-l.p[m])/.05
            l.p[m]=p
    def fork(self,a,u):
        w=sat((u-.15)/.70)
        n=4 if a!='press' else 3
        j=min(n-1,int(n*w));v=n*w-j
        y=(-.071+.142*j/(n-1))
        x=(-.081+.162*ease(v))*(-1)**j
        z=.048 if a=='level' else .044
        tip=self.tool('fork',pose(xyz(x,y,z),0 if j%2 else pi),u,.15,.85)
        if tip[2]<.069 and motion(tip[:2])<.126:
            d=self.cake[:,:2]-tip[:2];d[:,1]*=1.32
            push=np.exp(-np.sum(d**2,1)/.0019)
            loc=sat((self.cake[:,2]+.014-tip[2])/.014)*push
            speed=min(.5,motion(self.b['fork'].v[:2]))
            self.touch('fork '+a,3*loc.max(),3*loc.max()*speed*.05)
            if a=='level':
                self.aligned+=loc.sum()*speed*.05/40
                # Contact shear drives lateral motion. Pressure gradients
                # in the mound relax by pair contact, never by site targets.
                from flow import compact
                self.cake[:,:2]+=loc[:,None]*self.b['fork'].v[:2]*.004
                self.cake[:,:2]=compact(self.cake[:,:2],.106,.0096,7)
                self.cake[:,2]+=loc*.5*(.055+self.cpos[:,2]-self.cake[:,2])
            elif a=='press':
                self.pressure+=loc*.35*(1-self.pressure)
            else:
                groove=np.exp(-((np.mod(d[:,1]+.0045,.009)-.0045)/.0019)**2)
                self.marks=np.maximum(self.marks,loc*groove)
                self.cake[:,2]-=.00052*loc*groove


    def clearance(self,a,u):
        s=u if a=='load' else 1-u
        if self.door<1.08 and .5<s<.96:
            raise ValueError(('door clearance',self.door))

    def carry(self,a,u,independent):
        lift=xyz(z=.185)
        approach=xyz(-.343,1.223,.175)
        near=xyz(-.343,1.223,-.386)
        high=ov+xyz(z=.03)
        tr=self.b['tray'];d=self.b['dish']
        if a=='tray':
            d.m=.68+sum(self.mass(k)[l.owner=="dish"].sum() for k,l in self.L.items())*.001
            tar=route(u,D,lift,T+lift,T+xyz(z=.003))
            b=self.drive('dish',pose(tar),.003 if tar[1]>.17 else 0)

        else:
            s=u if a=='load' else 1-u
            if not independent:self.clearance(a,u)
            tar=route(s,T,T+lift,approach,near,high,ov)
            d.m=.68+sum(self.mass(k)[l.owner=="dish"].sum() for k,l in self.L.items())*.001
            tr.m=.41+d.m
            z=0 if tar[1]<.52 else ov[2]
            b=self.drive('tray',pose(tar),z)
            if self.dishOn:
                d.x[:3]=point(b,self.trayLocal)
                d.v=tr.v.copy()
                self.touch('sheet lip restraint',d.m*G)
            if motion(b[:3]-ov)<.002:self.touch('rack',tr.m*G)
    def passive(self):
        # Keep integrating each released rigid coordinate until the first
        # sustained support. The dish sits on the tray, never on a world goal.
        tr=self.b['tray'];d=self.b['dish']
        self.at_rest.difference_update(self.driven)
        for k,body in self.b.items():
            if k in self.driven or k in self.at_rest:continue
            if k=='dish' and self.dishOn:continue
            floor=self.park[k]
            if k=='tray':
                floor=ov[2] if tr.x[1]>.52 else 0.
                if self.dishOn:
                    d.m=.68+sum(self.mass(key)[lot.owner=='dish'].sum() for key,lot in self.L.items())*.001
                    tr.m=.41+d.m
            elif k=='dish' and motion(d.x[:2]-tr.x[:2])<.018:
                floor=tr.x[2]+self.Ztray
            old=body.v.copy()
            impulse,loss=body.coast(floor)
            if impulse:
                self.touch(k+' support',impulse/.05,loss)
                self.support_events.append(dict(tick=self.t,body=k,floor_m=floor,
                    incoming=old,outgoing=body.v.copy(),point=body.x.copy(),impulse_Ns=impulse))
                if loss>1.e-6:self.impacts.append([.0,impulse,loss,body.x[0],k])
                if not body.v.any():self.at_rest.add(k)
                if k=='dish':
                    self.dishOn=True
                    self.trayLocal=d.x[:3]-tr.x[:3]
                    self.touch('ceramic on sheet',d.m*G)
        if self.dishOn and 'dish' not in self.driven:
            d.x[:3]=point(tr.x,self.trayLocal)
            d.v[:]=tr.v
            d.f.fill(0.)
            if 'tray' in self.at_rest:self.at_rest.add('dish')
        # A retained portion follows its actual cup when the handle is let go.
        if 'cream' not in self.driven:
            lot=self.L['cream'];mask=lot.owner=='cream'
            if mask.any():
                lot.p[mask]=point(self.b['cream'].x,lot.origin[mask])
                lot.v[mask]=self.b['cream'].v[:3]

    def layers(self):
        h=self.h
        self.slump=(self.squeeze*.0016+h.soft*.00335)*(1+self.index)
        fb=self.bed.copy();fb[:,2]+=.0031-self.slump
        fb[:,2]-=self.indent+self.scar
        cb=self.cake.copy()
        cb[:,2]-=self.hole+.002*self.pressure+.002*h.melt+np.repeat(h.soft,10)*.0085+.001*self.squeeze
        oat=self.oa.copy();oat[:,2]=cb[self.oid,2]+.008*self.crag[self.oid]**.55-.0007*h.melt[self.oid]
        return fb,cb,oat
    def onDish(self,a,u,i):
        if self.service is not None:
            return
        fb,cb,ob=self.layers()
        for k in ('apple',*self.crumbs,'oats'):
            l=self.L[k];n=len(l.m)
            if k=='apple':loc=fb
            elif k=='oats':loc=ob
            else:
                j=self.offsets[k];loc=cb[j:j+n]
            idx=(l.owner=='dish')&(~l.free)
            base=held(self,'dish')
            if np.any(idx):
                l.p[idx]=point(base,loc[idx])
                l.v[idx]=self.b['dish'].v[:3]
        self.syrup.sync(self)
    def flesh_shape(self,x,y,z):
        # Deform the same material coordinates on both sides of each cut.
        # Loss of turgor and local juice extraction let free edges buckle.
        j=np.arange(48)[:,None,None]
        wet=sat(self.h.juice[:,None,None]/1.4)
        soft=self.h.soft[:,None,None]
        strain=soft*(.63+.37*wet)
        phase=j*2.399963
        wave=np.sin(137*x+phase+.5*np.cos(235*y))
        rough=np.sin(382*x+222*y+phase)*np.cos(556*y-phase)
        thin=sat(abs(x)/.036)
        dx=strain*(-x*(.068+.058*np.sin(phase))+.00185*wave+.0011*rough)
        dy=strain*(.0029*wave+.0013*rough+.0021*np.sin(66*x+phase)*thin)
        dz=strain*(.00132*wave+.00069*rough+.00138*np.cos(98*x-phase)*thin)
        # Pectin breakdown and differential contraction along bundles.
        grain=np.sin(2750*y+phase+1.65*np.sin(x*102+phase)+.45*np.sin(x*370))
        crease=np.sin(1100*y+phase+1.4*np.sin(93*x-phase))
        dz+=strain*(.00023*crease+.00012*grain+.00015*np.sin(930*x+320*y+phase))
        dx+=strain*(.0011*thin*crease-.00065*np.sin(146*y+phase))
        dy+=strain*.00057*np.cos(397*x+phase+241*y)
        return x+dx,y+dy,z*(1-strain*(.25+.09*np.cos(phase)+.085*wave))+dz

    def cut_faces(self):
        # The knife intersects the actual tessellated cut faces. This is the
        # fully rolled form of the raw sector parameterization in surface.py.
        phi,rho=np.meshgrid(np.linspace(-1.296,1.296,NPHI),np.linspace(0,1,NRHO),indexing='ij')
        i=self.index[:,None,None];ang=self.ring[:,None,None]
        co=np.cos(self.spin)[:,None,None];si=np.sin(self.spin)[:,None,None]
        for sign in (-1,1):
            t=pi/16*sign;a=ang+t
            spread=1+.026*np.sin(5*a+i+.4*phi)+.013*np.cos(3*a-phi+i)+.052*np.sin(phi)
            r=.0102+rho*((R[i]-.0013)*np.cos(phi)*spread-.0102)
            x=.0391*np.sin(phi)-.005*(1-rho)*np.sin(phi)**5+.00065*np.sin(a*3+i)*rho
            x,y,z=self.flesh_shape(x,r*cos(t)-.023,r*sin(t))
            yield np.stack([x*co-y*si,x*si+y*co,z],-1)

    def ray_flesh(self,xy):
        # Moller-style vertical ray intersection in the cut-face XY plane.
        faces=self.tip_faces
        q=xy-self.flesh.p[:,:2]
        use=np.flatnonzero((self.flesh.owner=='dish')&(motion(q)<.044))
        from kernels import intersections
        top,low=intersections(faces,q,use)
        valid=top>low
        ids=use[valid];top=top[valid];low=low[valid]
        return ids,top,low

    @staticmethod
    def cut_lengths(top,base,z):
        # Partition each occupied interval once, sharing the load between
        # compressed wedges where the contact envelopes overlap.
        edges=np.sort(np.r_[top,base,z])
        mid=.5*(edges[1:]+edges[:-1])
        hit=(mid>z)&(mid>base[:,None])&(mid<top[:,None])
        return hit@(np.diff(edges)/np.maximum(1,hit.sum(0)))

    def test_knife(self,u):
        knife=self.b['probe']
        if self.probe_xy is None:
            # Place the insertion over flesh near the indicated test area.
            target=held(self,'dish')[:2]+[.036,.046]
            ij=np.arange(NPHI*NRHO).reshape(NPHI,NRHO)[:-1,:-1].ravel()
            tri=np.vstack([ij[:,None]+[0,1,NRHO+1],ij[:,None]+[0,NRHO+1,NRHO]])
            faces=np.stack(list(self.cut_faces())).reshape(2,48,-1,3)[:,:,tri]
            self.tip_faces=np.ascontiguousarray(faces)
            self.tip_faces.flags.writeable=False
            # Insert into a thicker region of the bed near the test area.
            # Target choice is geometric, independent of doneness or force.
            def thickness(p):
                ids,top,base=self.ray_flesh(p)
                z=self.flesh.p[ids,2]
                return self.cut_lengths(z+top,z+base,.011).sum()-.11*motion(p-target)
            self.probe_xy=max((target+[x,y] for x in np.linspace(-.026,.026,11)
                              for y in np.linspace(-.026,.026,11)),key=thickness)
        goal=pose(np.r_[self.probe_xy,.112-.105*sin(pi*sat((u-.24)/.52))**2])
        self.probe_now={}
        if u<.19 or u>.81:
            self.tool('probe',goal,u,.19,.81)
            self.indent*=.65
            return
        self.driven.add('probe')
        ids,top,low=self.ray_flesh(knife.x[:2])
        soft=self.h.soft[ids]
        crumb=held(self,'dish')[:3]+self.layers()[1]
        r=motion(crumb[:,:2]-knife.x[:2])
        local=sat((.010-r)/.006)
        self.indent*=.88
        for _ in range(12):
            z=knife.x[2]
            z0=self.flesh.p[ids,2]
            inside=self.cut_lengths(z0+top,z0+low,z)
            # Puncture plus shaft resistance on each crossed, softened slice.
            force=(42.+730.*(1-soft))*inside
            crust=local*sat((crumb[:,2]+.006-z)/.006)
            crustN=np.sum(crust*(.06+.23*self.h.gold)*np.exp(-self.hole/.0014))
            load=min(9.,force.sum()+crustN)
            knife.step(goal,held(self,'dish')[2]+.0062,load)
            down=max(0.,z-knife.x[2])
            self.hole+=crust*down*.25*sat(1-self.hole/.004)
            if crustN:self.touch('probe crust',crustN,crustN*down)
            if force.any():
                active=inside>0
                self.touch('probe apple',force.sum(),force.sum()*down)
                self.indent[ids]+=.08*(np.minimum(.0027,force/(162+1900*(1-soft)))-self.indent[ids])
                self.scar[ids]+=active*down*soft*.051*sat(1-self.scar[ids]/.0013)
                # Count only travel through flesh, excluding gaps and crust.
                depth=inside.sum()
                self.probe_now=dict(tick=self.t,tip_m=knife.x[:3].copy(),ids=ids[active],
                    apple_C=self.h.ta[ids[active]],soft=soft[active],through_m=inside[active],
                    force_N=force[active],deflection_m=(self.indent+self.scar)[ids[active]],crust_N=crustN)
                if depth>self.probe:self.probe_peak=self.probe_now
                self.probe=max(self.probe,depth);self.resistance=max(self.resistance,force.sum())

    def scoop(self,u,i):
        if self.service is None:
            from serving import Service
            self.service=Service(self)
        self.service.advance(self,u,i)
    def observe(self):
        h=self.h
        return dict(tick=self.t,stage=self.a,i=self.i,oven_C=self.air,dial_rad=self.dial,door_rad=self.door,latch=self.latch,syrup=self.syrup.record(self),
            peel_min=self.peel.min(1),pith_m=self.core,cut_m=self.slices.min(1),butter_m=self.deep.min(),
            butter_C=self.butterT,butter_depths_m=self.deep,knife_work_J=self.shear,slabs=1+int(self.split.sum()),
            support=None if self.service is None else self.service.record(self),impacts=self.impacts,crack_J=self.crack,rub_J=self.rub.sum(),lump_work=np.quantile(self.rub,[0,.1,.5,.95]),
            toss_m=self.shuffle,level=self.aligned,press=self.pressure.mean(),mark=self.marks.max(),
            bake=h.bake/20,rest=h.rest/20,pan=h.pan,ceramic=h.wall,apple_C=np.quantile(h.ta,[0,.5,1]),
            apple_water=h.aw.sum(),juice=h.juice.sum(),crumb_water=h.cw.sum(),vapour=h.vapA.sum()+h.vapC.sum(),
            surface_C=np.quantile(h.tc,[0,.5,1]),gold=np.quantile(h.gold,[.1,.5,.9]),soft=h.soft.min(),
            probe_m=self.probe,probe_N=self.resistance,probe_local=self.probe_now,probe_peak=self.probe_peak,
            lip_events=self.flow_events,tool_speed=max(motion(x.v) for x in self.b.values()),
            tray_xv=np.r_[self.b['tray'].x,self.b['tray'].v],dish_xv=np.r_[self.b['dish'].x,self.b['dish'].v],
            lot_vmax={k:motion(l.v).max() for k,l in self.L.items()},fracture=self.frac,under=self.under,lift=self.high,
            servings=[sum(sum(self.mass(k)[l.owner=='plate'+str(i)]) for k,l in self.L.items()) for i in range(4)],
            carried={k:self.mass(k)[l.owner=='spoon'].sum() for k,l in self.L.items()},contact_N=self.cont,
            fixture={k:np.r_[self.b[k].x,self.b[k].v,self.b[k].f] for k in self.driven})
    def mass(self,k):
        l=self.L[k]
        if k=='apple':return l.m-self.h.vapA
        # The mixed crumb has two water sources. Partition the common
        # water loss by their initial water contribution, never by dry mass.
        if k in ('flour','butter'):
            water=l.m*(.12 if k=='flour' else .16)
            return l.m-water*(self.h.vapC.sum()/(175*.12+110*.16))
        return l.m
    def totals(self):
        lots={};h=self.h
        for k,l in self.L.items():
            m=self.mass(k)
            lots[k]={s:float(m[l.owner==s].sum()) for s in np.unique(l.owner)}
        total=sum(sum(x.values()) for x in lots.values())+h.vapA.sum()+h.vapC.sum()
        return dict(lots=lots,sucrose_per_wedge_g=h.sucrose,first_deposit_g=self.syrup.inlet,
            juice_per_wedge_g=h.juice,support_contacts=self.support_events,
            vapour_g={k:float((l.m-self.mass(k)).sum()) for k,l in self.L.items()},
            water_error_g=h.aw.sum()+h.juice.sum()+h.vapA.sum()-575*.852+h.cw.sum()+h.vapC.sum()-38.6,
            raw_g=sum(l.m.sum() for l in self.L.values()),trim_g=dict(peel=[12,11,13],core=[20,19,21]),
            drift_g=total-sum(l.m.sum() for l in self.L.values()),work_J=self.events,
            peaks={k:[b.peak,b.limit,b.work] for k,b in self.b.items()},
            grip_peak_N={k:l.peak for k,l in self.L.items()},end=self.observe(),issues=self.violations)
    def commands(self,a):
        dial=0. if a in ('reset','off','remove','close','probe','rest','scoop','pour','release') else 1.36136
        door=1.45 if a in ('open','load','off','remove') else 0.
        return dial,door
    def crust_exposure(self):
        h=self.h
        # Fraction of upper hemisphere exposed above neighbouring crags.
        # The measured rake, crust packing and uncovered edges influence
        # both local drying and surface heat flux.
        xy=self.cake[:,:2]
        d2=((xy[:,None]-xy[None,:])**2).sum(2)
        w=np.exp(-d2/.020**2)
        z=self.cake[:,2]+.008*self.crag**.55-.002*self.pressure
        horizon=w@z/w.sum(1)
        self.h.exposure=np.clip(1.+.19*np.tanh((z-horizon)/.0035)
                +.11*(motion(xy)/.107)**2-.12*self.marks-.05*self.pressure,.7,1.32)
    def oven_step(self,a,joints):
        cmd=self.commands(a)
        self.dial,self.door=cmd if joints is None else joints
        heat=sat(self.dial/1.36)
        self.heatOn=heat
        self.air+=.05*((21+169*heat-self.air)/13-(self.air-21)*sat(self.door/1.4)*.009)
        # Outer oven fascia and bolt exchange with the room and cavity.
        self.front_C+=.05*(.0047*(self.air-self.front_C)*(1-sat(self.door/1.4))+.018*(21-self.front_C))
        self.pin_C+=.05*(.007*(self.front_C-self.pin_C)+.026*(21-self.pin_C))
    def step(self,a,n,N,i,joints=None,*,independent=False):
        self.t+=1;self.a=a;u=self.u=n/N;self.i=i
        self.cont={};self.driven=set();self.flow_events=[];self.energy=0;self.impacts=[];self.crack=0.
        h=self.h
        if not independent:self.oven_step(a,joints)
        elif a not in ('peel','bore','slice','take','sweet','flatten','butter','rub','cover','rake',
                         'oats','probe','rest','scoop','pour','release','load','remove','close'):
            raise RuntimeError(('requires synchronous oven state',a))
        for b in self.b.values():
            if b.reaction:b.reaction=0.
        if a=='load' and n==1:
            self.crust_exposure()
        if a in ('peel','bore','slice','take','butter','pat'):self.prep(a,u,i)
        elif a in ('sweet','fruit','flour','sugar','salt','cover','oats','pour'):
            from flow import discharge
            discharge(self,a,u,i,N)
        elif a=='toss':
            self.syrup.toss(self,u)
        elif a=='flatten':
            b=self.tool('glove',pose(xyz(.044*sin(4*pi*u),.036*cos(4*pi*u),.032)),u,.16,.84)
            if b[2]<.051 and motion(b[:2])<.095:
                self.squeeze+=(1-self.squeeze)*.14;self.touch('palm fruit',9,.013)
            self.onDish(a,u,i)
        elif a in ('rub','rerub','shake'):self.rubdown(a,u)
        elif a in ('level','press','rake'):
            self.fork(a,u);self.onDish(a,u,i)
        elif a in ('tray','load','remove'):
            self.carry(a,u,independent);self.onDish(a,u,i)
        if a in ('bake','off','remove','close','probe','rest','scoop','pour','release'):
            inside=motion(held(self,'dish')[:3]-ov)<.18
            if independent and inside:raise RuntimeError('cavity thermal feedback required')
            ambient=self.air if inside else 21.
            if self.miss=='cold':ambient=21+(ambient-21)*.42
            h.thermal(ambient,a=='bake',a=='rest',self.edge,self.served)
            if a=='probe':self.test_knife(u)
            else:
                self.probe_now={}
                self.indent*=.94
            if a=='scoop':self.scoop(u,i)
            elif a!='remove' and (a not in ('bake','rest') or n==N or n%20==0 or n<=20 or n>N-20):self.onDish(a,u,i)
        else:
            self.butterT+=.05*(21-self.butterT)/660.
            if a in ('rub','rerub','shake','cover','level','press','rake','oats','tray','open','load','shut'):
                q=(self.doughT-self.butterT)*.05*self.rub.sum()*.30
                self.butterT+=q/220.;self.doughT-=q/410.
                h.tc[:]=self.doughT+(self.butterT-self.doughT)*self.big
        if a in ('sweet','toss','fruit','flatten') or (self.syrup.inlet.any() and
                self.service is None and (a not in ('rest','bake') or self.syrup.dry.any() or self.t%10==0)):
            self.syrup.mix(self)
        if self.service is not None and a in ('pour','release'):
            self.service.rest(self)
            if a=='release':
                # Negative fixture test only. Keep supporting the returned jug
                # above the counter using its ordinary force-limited drive.
                if self.miss=='hold':self.drive('cream',self.b['cream'].home+pose(xyz(z=.012)))
                from flow import cream_free
                for j in range(12):cream_free(self,j)
        if self.films is not None:
            from flow import spread_cream
            spread_cream(self)
        self.passive()
        if a in ('open','shut','close') or (a=='tray' and self.dishOn):self.onDish(a,u,i)
        if not independent:self.finish_step(a,n,N,i)

    def finish_step(self,a,n,N,i):
        if self.service is not None:self.service.measure_rest(self)
        if n==N:self.check(a,i)
    def check(self,a,i):
        h=self.h
        rules={'bore':self.core[i%3]>.064,'slice':self.slices[i%3].min()>.065,
               'butter':self.split.all(),'rerub':self.rub.mean()>.011 and self.shuffle>.06,
               'tray':motion(self.b['dish'].x[:2]-self.b['tray'].x[:2])<.01,'load':motion(self.b['dish'].x[:3]-ov)<.01 and self.air>161,
               'bake':self.syrup.wet.sum()>25.199 and h.bake==6000 and h.soft.min()>.82 and np.median(h.gold)>.32 and h.juice.sum()>5,
               'probe':self.probe>.012 and self.resistance<2.5,'rest':h.rest==12000,
               'scoop':self.service is not None and self.service.portion(i) and self.high[i]>.10,
               'release':self.service is not None and self.service.stable()
               and self.door<.008 and min(self.syrup.record(self)['plated_g'])>0
               and abs(self.L['sweet'].m.sum()-25.2)<1e-8 and all(self.service.portion(k) and np.count_nonzero(self.L['cream'].owner=='plate'+str(k))==28 for k in range(4))}
        if a in rules and not rules[a]:self.violations.append([a,i])
        self.actual.append(self.observe())
def make_task(miss=''):return Batch(miss)
