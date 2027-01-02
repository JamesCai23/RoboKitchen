import ctypes as ct, os, sys, math, subprocess, time
import numpy as np
from .lots import allocation,D
from . import interface,tumble,pour
from .fork import Fork, HALF_Y
from math import sin,cos,pi
# Kitchen_09 coordinates in metres. Columns are axis, centre floor Z, rim R,
# flat R and lip elevation above floor.
W=np.array([-.244,.202,.955])
RAW=np.array([-1.275,.122,.924])
MIX=np.array([-.95,.121,.923])
# The full 315 mm outer rim fits between the glass bowl and Pier0.
PAPER=np.array([-.665,.264,.926])
BOARD=np.array([.647,.128,.935])
JUG=np.array([.918,.096,.922])
REC=np.array([-.019,.202,.931])
NOOD=[np.array([1.24,-1.675,.943]),np.array([1.52,-1.675,.943])]
BOWL=[np.array([.672,-1.67,.943]),np.array([.946,-1.67,.943])]
CRAW=np.array([1.416,-2.018,.943])
DISH=np.array([.824,-1.941,.943])
STATIONS=[W,RAW,MIX,PAPER,*NOOD,*BOWL,CRAW,DISH]
SPECS=[(.165,.131,.074),(.14,.117,.025),(.148,.102,.081),(.153,.136,.016),
       *[(.109,.088,.036)]*2,*[(.120,.081,.058)]*2,(.114,.082,.034),(.108,.076,.043)]
CUPS=[np.array([x,y,.922]) for x,y in ((-1.39,.33),(-1.29,.33),(-1.17,.315),(.851,.265),(.933,.265),(1.016,.265),(1.025,.164),(1.025,.065))]
LIQ=['cornflour','five_spice','vegetable_oil','rice_wine_vinegar','soy_sauce','sweet_chilli_sauce','ketchup','sauce_water']
RADS=[.036,.029,.042,.036,.03,.032,.034,.033]
BEEF,PEP,HOT,WHITE,GREEN,GAR,GING,NEST,CRACK=range(9)
names=['minute_steak','red_pepper','red_chilli','spring_onion','spring_onion','garlic_clove','ginger','cooked_noodles','prawn_crackers']
K=13
U=np.linspace(-1,1,K)
def ease(x):
    x=max(0.,min(1.,x));return x*x*(3-2*x)
def first_carry_offset(t):
    # Pass in front of /World/Architecture/Pier0 (front edge y=0.065).
    # Only the driven grip targets move. The 120 Hz force limits still apply.
    return .295*(ease((t-.16)/.26)-ease((t-.66)/.18))
def cup_offset(i,u):
    if i==2:return .355*(ease((u-.16)/.34)-ease((u-.73)/.27))
    return .299*(ease((u-.04)/.30)-ease((u-.61)/.35))
def dist(a,b):return np.linalg.norm(a[...,:2]-b[:2],axis=-1)
def library():
    from pathlib import Path
    return Path(os.environ.get('BEEF_LIB',D.parent/('contact.dylib' if sys.platform=='darwin' else 'contact.so')))
def bind():
    work=D.parent; lib=library()
    if 'BEEF_LIB' not in os.environ and (not lib.exists() or lib.stat().st_mtime<(D/'contact.cpp').stat().st_mtime):
        subprocess.run(['c++','-std=c++17','-O3','-fPIC','-shared',str(D/'contact.cpp'),'-o',str(lib)],env=dict(os.environ,TMPDIR=str(work)),check=True,timeout=60)
    fn=ct.CDLL(str(lib)).advance
    fn.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int,ct.c_double,ct.c_int,ct.c_void_p];fn.restype=None
    return fn

class Kitchen:
 def __init__(self,case):
    self.stepper=bind()
    self.lots=allocation(); self.case=case; self.rng=np.random.default_rng(903)
    self.clock=self.physical=0.; self.tick=0; self.phase='reset';self.tool=None; self.events=[]
    self.last=0; self.cuts=[]; self.blade=np.array([.555,.134,1.113]); self.bv=np.zeros(3)
    self.knife_work=0.;self.cut_force=0.;self.sever=0.;self.crush=0.
    self.strokes=[]; self.fork=None; self.lifts={}
    self.tilt=self.omega=self.dial=self.power=self.torque=0.
    self.wok=21.;self.jug=21.;self.sauceT=21.;self.room=21.
    self.stock=np.array([self.lots[k]['total_g'] for k in LIQ])
    self.rem=self.stock.copy()
    self.powder=np.zeros(2); self.jugmass=np.zeros(5); self.panmass=np.zeros(5)
    self.oil=self.waste=self.towel=self.mixwork=self.foam=self.exhaust=self.steam=self.crumb=self.boil=self.stirsec=0.
    self.cpos=np.array([*CUPS,JUG]);self.cv=np.zeros((9,3));self.pitch=np.zeros(9);self.pv=np.zeros(9);self.cupF=0.;self.cupJ=0.;self.flow=[];self.gas=[];self.spray=[];self.gone=0.;self.arrived=0.;self.grasp=None
    self.burn=self.watts=self.flux=self.evap=self.acousticSteam=self.fall=self.whisk=self.scrape=self.snap=0.
    self.id=[]; self.rows=[];self.batch=[];self.pose0=[]
    self.peak=0.;self.maxgap=0.;self.maxerr=0.;self.totalE=0.;self.drywork=0.
    def add(kind,m,p,a,r,h,x,y,g,rank,tag,flex=.0052,roll=0):
        row=np.zeros(26+K*7)
        row[:14]=[*p[:2],a,0,0,0,m,r,h,max(np.ptp(x),np.ptp(y))*.5,rank,kind,1.,flex]
        b=row[26:].reshape(K,7);b[:,0]=x;b[:,1]=y;b[:,2]=p[2]+h
        self.id.append(names[kind]+'_'+tag);self.rows.append(row);self.batch.append(g);self.pose0.append([*p,a,roll])
    rnd=self.rng.uniform
    def masses(k):return self.lots[names[k]]['body_masses_g']
    for j,m in enumerate(masses(BEEF)):
        # Vary the arc, thickness and fibre direction independently.
        l=.038*(m/10)**.4*rnd(.94,1.05); r=.00735*rnd(.94,1.045)
        h=m*1e-6/(2*l*r*3.47*1.05)
        p=RAW.copy(); p[:2]+=rnd(-.065,.065,2);p[2]+=.105
        add(BEEF,m,p,rnd(-pi,pi),r,h,U*l,rnd(.0013,.00265)*np.sin(U*rnd(2,4)+j),j%2,300+j,str(j))
    # Debossed, cored bell shell, in two crescents across each section.
    x0=.551
    for j in range(16):
        for side in range(2):
            t=np.linspace(.06,pi-.06,K)+pi*side
            radius=(.032+.006*cos((j-6)*.24))*(1+.091*np.cos(4*t+.22*j))
            p=np.array([x0+.006*(j+.5),.054,BOARD[2]])
            add(PEP,125/32,p,pi/2,.0031,.00297,radius*np.cos(t),radius*np.sin(t),side,110+j*2+side,f'0_{j}_{side}',.0052,1)
    for j in range(16):
        add(HOT,9/16,[x0+.006*(j+.5),.112,.935],0,.006,.003,0*U,0*U,j%2,(400 if j>=8 else 180)+j,f'0_{j}',0,1)
    for n,m in enumerate(masses(WHITE)):
        for j in range(26):
            add(WHITE if j<10 else GREEN,m*(.052 if j<10 else .03),[x0+.006*(j+.5),.137+n*.017,.935],0,.0066-.00010*j,.003,0*U,0*U,(n+j)%2,(430 if j>=10 else 190)+n*26+j,f'{n}_{j}',0,1)
    for j,m in enumerate(masses(GAR)):
        add(GAR,m,[.752,.12+j*.038,.935],0,.009,.008,U*.007,U*.0005,j,158+j,str(j),0,0)
    for j in range(8):
        for n in range(3):
            add(GING,15/24,[x0+.006*(j+.5),.223,.935+n*.004],pi/2,.003,.002,U*.015,.0003*np.sin(U),j%2,150+j+8*n,f'0_{j}_{n}',.0004)
    for j,p in enumerate(NOOD):
        add(NEST,150,p,0,.009,.017,.067*np.cos(pi*U),.067*np.sin(pi*U),j,1+j,str(j),0)
    for j,m in enumerate(masses(CRACK)):
        p=CRAW.copy();p[:2]+=.044*np.array([cos(j*2.4),sin(j*2.4)]);p[2]+=.068
        add(CRACK,m,p,j*2.4,.010,.0055,.017*np.cos(U*pi),.012*np.sin(U*pi),j%2,20+j,str(j),.0004)
    self.A=np.array(self.rows);self.n=len(self.A);self.nodes=self.A[:,26:].reshape(-1,K,7)
    self.kind=self.A[:,11].astype(int);self.batch=np.array(self.batch);self.pose0=np.array(self.pose0)
    self.m0=self.A[:,6].copy();self.h0=self.A[:,8].copy();self.r0=self.A[:,7].copy()
    self.beef=self.kind==BEEF;self.veg=(self.kind>=PEP)&(self.kind<=GING)
    self.reserve=(self.kind==GREEN)|((self.kind==HOT)&(self.pose0[:,0]>=x0+.048))
    self.cook=self.veg&~self.reserve;self.noodle=self.kind==NEST;self.cracker=self.kind==CRACK
    self.free=~self.veg;self.separated=~self.veg
    self.roll=self.pose0[:,4].copy(); self.support=np.array([[*p,*s] for p,s in zip(STATIONS,SPECS)],float)
    self.T=np.full((self.n,3),21.);self.C=self.T.copy();self.C[self.beef]=self.T[self.beef]=8.
    self.loss=np.zeros_like(self.T);self.crust=self.loss.copy();self.brown=self.loss.copy();self.gel=self.loss.copy()
    self.edge_vapour=np.zeros_like(self.nodes[:,:,2])
    self.heat=self.loss.copy();self.film=self.loss.copy();self.soft=self.loss.copy()
    self.coat=np.zeros((self.n,2));self.oily=np.zeros(self.n);self.glaze=np.zeros((self.n,5))
    self.contact_s=np.zeros(self.n);self.wet_s=np.zeros(self.n);self.broken=np.zeros(self.n)
    self.oil_s=np.zeros_like(self.T);self.paper_g=np.zeros(self.n)
    self.fry_records=[];self.paper_max_gap=self.glaze_max_gap=-1.
    self.transfers=[];self.bath=(0.,0.)
    self.paper_contacts={};self.liquid_contacts={}
    self.fork_T=21.;self.slip_J=0.
    self.vapor_rng=np.random.default_rng(9003)
    self.fry_mask=self.beef.copy()
    self.weights=np.array([.27,.46,.27])
    self.live=self.m0.sum()+self.stock.sum()
    self.plan={}; self.tt=0.;self.landing=0.;self.hold=0.;self.tipped=0.
    tumble.init(self)
    self.folding=None;self.fold_trace=[]
    self.pours=[]; self.arrivals=[];self.spilt=np.zeros(15)
    self.solve(90)
    self.A[:,22:25]=0.
 def world(self,sel):
    a=self.A[sel];x,y=self.nodes[sel,:,0],self.nodes[sel,:,1]
    cs=np.cos(a[:,2,None])*a[:,12,None];sn=np.sin(a[:,2,None])*a[:,12,None]
    return a[:,None,:2]+np.stack([x*cs-y*sn,y*cs+x*sn],-1)
 def scoop(self,mask,origin,dest,side=0):
    self.fork=Fork(self,mask,origin,dest,side)
    return self.fork.duration+.35
 def solve(self,steps=6):
    a=self.A
    ids=np.flatnonzero(self.free);order=ids[np.argsort(a[ids,10],kind='stable')].astype('i')
    table=self.support.copy()
    # Nests have a height envelope resolved under the flexible topping.
    for k,p in enumerate(BOWL):
        if np.any(self.noodle & (dist(a,p)<.01) & (self.nodes[:,6,2]<p[2]+.023)):
            table=np.vstack((table,[*p[:2],p[2]+.034,.093,.032,-102]))
    if self.powder.sum()>1.e-8:
        table=np.vstack((table,[*MIX[:2],MIX[2]+tumble.bed(self),*tumble.PAD,-101]))
    geom=np.r_[self.fork.geometry(),np.zeros(2*steps)] if self.fork else None
    self.stepper(self.n,a.ctypes.data,order.ctypes.data,len(ids),table.ctypes.data,len(table),1/120,steps,None if geom is None else geom.ctypes.data)
    self.slip_J=0.
    if self.fork:
        self.fork.observe(self,geom[19:])
        self.slip_J=abs(self.fork.open-self.fork.closed)*2*self.fork.half_y*.14*self.fork.load
        touch=(self.nodes[:,:,6]==-100)&(abs(self.nodes[:,:,2]-self.nodes[:,:,4]-a[:,8,None])<.00005)
        if touch.any():
            q=touch.mean(1)*.031*(self.T.mean(1)-self.fork_T)*.05
            self.fork_T+=q.sum()/84
            self.T-=q[:,None]/(.24*3.56*a[:,6,None])
 def pick(self,mask,dest,dur,spread=.06,kind='tongs',height=1.205,offset=None):
    sel=np.flatnonzero(mask)
    assert len(sel) and self.separated[sel].all(),('uncut',self.phase,np.array(self.id)[sel[~self.separated[sel]]])
    a=self.A[sel];b=self.nodes[sel]
    xy=a[:,:2].copy();z=b[:,:,2].mean(1)
    start=self.pose0[sel]
    board=~self.free[sel]
    # Material hung from distributive external gripping contacts. A retained
    # layer offset prevents lower pieces from tunneling through upper ones.
    bias=np.zeros(len(sel))
    if board.any():
        z[board]=start[board,2]+a[board,8]
        z[board&(a[:,11]==PEP)]+=.04
        self.free[sel]=True
    u=self.rng.uniform(0,2*pi,len(sel));r=spread*np.sqrt(self.rng.uniform(.01,1,len(sel)))
    # A spiral feeding path with phase jitter keeps the release cloud spread.
    for k in range(2):
        ix=np.flatnonzero(self.batch[sel]==k)
        if len(ix)>4 and spread:
            n=np.arange(len(ix))
            r[ix]=spread*np.sqrt((n+.62)/len(ix))
            if kind=='serve':
                meat=ix[a[ix,11]==BEEF]
                r[meat]=spread*np.sqrt((np.arange(len(meat))+.7)/len(meat))
            u[ix]=2.39996*n+(.7 if k else 0)+self.rng.uniform(-.24,.24,len(ix))
    end=np.zeros_like(xy)+np.asarray(dest)[...,0:2]+r[:,None]*np.stack([np.cos(u),np.sin(u)],1)
    if offset is not None:end+=offset
    delta=self.rng.uniform(-2.,2.,len(sel))
    if kind in ('serve','spoon','tongs','paddle'):
        long=(a[:,11]==BEEF)|(a[:,11]==PEP)
        yaw=u+pi/2+self.rng.uniform(-.56,.56,len(u))
        delta[long]=(yaw[long]-a[long,2]+pi)%(2*pi)-pi
    delta[a[:,11]==NEST]=.13
    if kind=='chopsticks':delta[:]=.1
    if kind=='tongs' and np.array_equal(dest,MIX):
        end=MIX[:2]+tumble.lane(sel,-.068)
        delta=(pi/2-a[:,2]+pi)%(2*pi)-pi
    if kind=='tongs' and np.array_equal(dest,W):
        # Command the compliant jaws, not the bodies. Fit the actual raw
        # ribbons, leaving room for oil along both sides of the coating.
        from .jaws import aim
        end[:],delta[:]=aim(sel,a,W,self.rng)
    if kind=='paddle':
        # Keep a lane open between the two portions. Orient the crescents
        # along the long axis of the fork, leaving the centres free.
        side=2*self.batch[sel]-1
        end=W[:2]+np.stack([.075*np.cos(u)*np.sqrt(r/spread),
                            side*HALF_Y+.033*np.sin(u)*np.sqrt(r/spread)],1)
        pep=a[:,11]==PEP
        end[pep,0]=W[0]+.038*np.sin(u[pep])
        sign=np.where(np.arange(pep.sum())%2,1.,-1.)
        end[pep,1]=W[1]+side[pep]*HALF_Y-sign*.018+self.rng.uniform(-.012,.012,pep.sum())
        yaw=(a[pep,10].astype(int)%2)*pi+(sign<0)*pi+self.rng.uniform(-.31,.31,pep.sum())
        delta[pep]=(yaw-a[pep,2]+pi)%(2*pi)-pi
    self.grasp=(sel,xy,z,a[:,2],end,delta,dur,kind,height,self.roll[sel].copy(),a[:,10].copy())
    if kind!='chopsticks':self.A[sel,10]+=1000
    self.hold=0.;self.landing=0.
 def move(self):
    sel,start,z,ang,end,spin,dur,kind,height,roll,rank=self.grasp
    t=self.tt/dur;f=ease((t-.19)/.56);up=ease(t/.22);down=ease((t-.75)/.17)
    if self.phase=='vegetables':
        # Lift off the board, then clear the front of Pier2 before heading west.
        f=ease((t-.30)/.45)
    target=height+(z-np.mean(z))*.73
    if kind=='chopsticks':target=z+.072
    reach=np.where(end[:,1]<-1,1.058,1.08)
    if kind=='chopsticks':reach=z+.026
    elif kind=='nest':reach[:]=1.011
    elif kind=='garnish':reach[:]=1.082
    elif kind=='spoon':reach[:]=1.018
    elif kind=='serve':reach[:]=1.094
    tz=z*(1-up)+target*up*(1-down)+reach*down
    self.roll[sel]=roll*(1-ease((t-.14)/.28))
    cmd=start+(end-start)*f
    if self.phase in ('load1','load'):
        cmd[:,1]-=first_carry_offset(t)
    elif self.phase=='vegetables':
        cmd[:,1]-=.322*(ease((t-.105)/.19)-ease((t-.53)/.21))
    if t<.925:
        self.A[sel,14:16]=cmd;self.A[sel,16]=ang+spin*f;self.A[sel,17]=tz;self.A[sel,18]=1
        self.hold=len(sel)
    else:
        self.A[sel,18]=0;self.A[sel,10]=rank
        self.landing=max(dist(self.A[sel,:2]-end,np.zeros(2)))
        self.hold=0
    q=self.A[sel];p=q[:,:2].mean(0);zv=self.nodes[sel,:,2].mean()
    if kind=='chopsticks':
        p=q[0,:2];zv=self.nodes[sel[0],6,2]
    # Following compliant fixture frame, supported at the underside or side.
    tip=np.r_[p,zv]
    if kind in ('serve','spoon','nest','paddle'):tip[2]=np.min(self.nodes[sel,:,2]-q[:,8,None])-.002
    if kind in ('garnish','grip'):self.tool=None
    else:self.tool=(kind,tip+[0,0,.17*ease((t-.92)/.08)],min(.075,.011+np.ptp(q[:,0])*.38))
 def finish(self):
    if self.fork:
        self.folding=None
        self.lifts[self.phase]=self.fork.report()
        print('FORK',self.phase,self.fork.min_supported,len(self.fork.ids),'slip',self.fork.worst_offset,'overhang',self.fork.worst_overhang,flush=True)
        self.fork=None
    if self.grasp:
        s,*_,r=self.grasp;self.A[s,18]=0.;self.A[s,10]=r;self.grasp=None
    self.tool=None;self.whisk=0.;self.A[:,18]=0;self.jaws=None
 def cut(self):
    # Follow the edge at 240 Hz. The entire shared straight edge spans
    # y=.007 to .246 m, including the ginger stack and both pepper walls.
    j=min(26,int(self.tt/.39));f=self.tt/.39-j
    plane=.551+.006*(j+1)
    if j<26:
        x=plane-.006*(1-ease(f/.16))
        h=ease((f-.21)/.32)-ease((f-.72)/.27)
        target=np.array([x,.127,1.052-.141*h])
        stop=BOARD[2]
        rows=np.flatnonzero(self.veg&(abs(self.pose0[:,0]-(plane-.003))<.001))
        tops=np.where(self.kind[rows]==PEP,stop+.089,
              np.where(self.kind[rows]==GING,self.pose0[rows,2]+2*self.h0[rows],stop+2.1*self.r0[rows]))
        top=max(tops)
    else:
        h=ease((f-.35)/.45)-ease((f-1.1)/.6)
        target=np.array([.752,.139,1.058-.134*h])
        stop=.9394;top=.951
    self.cut_force=0.
    if j!=self.last:self.last=j;self.sever=0.
    for it in range(12):
        a=np.clip((target-self.blade)*4200-114*self.bv,-125,125)
        previous=self.blade.copy()
        self.bv+=a/240;self.blade+=self.bv/240
        travel=max(0.,min(previous[2],top)-max(self.blade[2],stop))
        aligned=abs(self.blade[0]-(plane if j<26 else .752))<.00045
        if travel>0 and aligned:
            load=(4.3 if j<26 else 10.)+max(0,-a[2])*.066
            dw=load*travel
            self.cut_force=max(load,self.cut_force);self.knife_work+=dw;self.sever+=dw
            self.bv[2]+=min(-self.bv[2],load/(.30*240))
            if j==26:
                self.crush=min(1.,self.crush+dw/.104)
                self.A[self.kind==GAR,8]=.008-.0058*self.crush
        if self.blade[2]<=stop:
            self.blade[2]=stop;self.bv[2]=max(0,self.bv[2])
            if j<26 and aligned and j not in self.cuts and self.sever>.024:
                # Mark each bond only at the board, never midway through
                # the lower wall. The distal end is already an open end.
                self.cuts.append(j);self.snap+=self.sever
                self.strokes.append(dict(tick=self.tick+1,substep=it,edge=self.blade.copy(),
                     plane=plane,depth=top-self.blade[2],work_J=self.sever,rows=rows))
                self.separated[rows]=True
            elif j==26 and aligned and self.crush>.95:self.separated[self.kind==GAR]=True
    self.tool=('knife' if j<26 else 'flat',self.blade.copy(),0.)
 def dose(self,i,dest):
    t=self.tt
    p=CUPS[i] if i<8 else JUG
    end=dest+([.115,0,.203] if i==8 else [.078,0,.176])
    if i<2:
        end[1]+=.050*np.sin(8.5*(t-1.56))
    lip=pour.cup_lip(RADS[i] if i<8 else .052,.053 if i<8 else .084)
    f=ease(t/.92)-ease((t-1.88)/.9)
    goal=p+(end-p)*f+[0,0,.107*sin(f*pi)]
    if i in (2,8):
        # Front approach and retreat. Only the commanded position changes.
        # Keep the measured cup, tilt, lip and free flight solver coupled.
        u=min(t/.92,1.-(t-1.88)/.9)
        goal[1]-=cup_offset(i,u)
    angle=1.68*(ease((t-.87)/.42)-ease((t-1.75)/.32))
    for j in range(12):
        force=np.clip((goal-self.cpos[i])*2050-86*self.cv[i],-24,24)
        self.cv[i]+=force/240;self.cpos[i]+=self.cv[i]/240
        rot=np.clip(2450*(angle-self.pitch[i])-90*self.pv[i],-196,196)
        self.pv[i]+=rot/240;self.pitch[i]+=self.pv[i]/240
        self.cupF=np.linalg.norm(force+[0,0,9.81])*.25
        self.cupJ+=(np.dot(force+[0,0,9.81],self.cv[i])*.25+rot*self.pv[i]*.00058)/240
        if self.pitch[i]>1.12:
            def launch(k,m,height,radius):
                pour.emit(self,k,i,lip,self.cpos[i],-self.pitch[i],-self.pv[i],self.cv[i],m,
                    21. if i<8 else self.jug,dest+[0,0,height],radius,(j+.5)/240)
            if i<8:
                m=min(self.rem[i],self.stock[i]/156)
                self.rem[i]-=m
                z=tumble.bed(self) if i<2 else self.bath[1] if i==2 else .001+self.jugmass.sum()*.93e-6/(pi*.049**2)
                launch(i,m,z,.102 if i<2 else .131 if i==2 else .049)
            else:
                for k,mass in enumerate(self.jugmass):
                    m=min(mass,self.stock[k+3]/168);self.jugmass[k]-=m
                    launch(10+k,m,self.bath[1],.131)
    self.cup=(i,self.cpos[i].copy(),self.pitch[i])
 def decant(self):
    for j in range(12):
        goal=1.055 if self.case!='oily' and self.oil>13.8+1e-8 else 0.
        torque=float(np.clip(19*(goal-self.tilt)-1.92*self.omega,-3.8,3.8))
        self.torque=torque;self.omega+=torque/.052/240;self.tilt+=self.omega/240
        if self.tilt>.83 and self.oil>13.8:
            m=min(self.oil-13.8,180*(self.tilt-.83)**.6/240)
            self.oil-=m;self.tipped+=m
            axis=pour.pivot(W)
            pour.emit(self,9,9,W+[.167,0,.0765]-axis,axis,self.tilt,self.omega,
                 np.zeros(3),m,self.wok,REC+[0,0,.001+self.waste*1e-6/(.92*pi*.04**2)],.040,(j+.5)/240)
 def fold(self):
    # The spatula lifts the upper portion of the softened vegetables.
    # Clear the return comb before folding it over the fresh strips.
    a=self.A
    if self.folding is None:
        rows=np.flatnonzero(self.cook & (a[:,10]>=130))
        self.folding=rows,a[rows,:2].copy(),self.nodes[rows,:,2].mean(1)
    ids,xy,z=self.folding
    t=self.tt
    delay=self.fork.duration-3.25
    up=ease(t/.83)-ease((t-2.87-delay)/.54)
    a[ids,14:16]=xy+[0.,.046*up]
    a[ids,16]=a[ids,2]
    a[ids,17]=z+up*.294
    a[ids,18]=float(t<3.33+delay)
    if t>1 and a[ids,10].min()<350:
        # All lifted vertices are above the incoming fork before
        # the stacking order changes, while the strips are on paper.
        assert (self.nodes[ids,:,2]-a[ids,8,None]).min()>self.fork.top+.05
        a[ids,10]=360+(a[ids,10]-130)*.15
    self.fold_trace.append(dict(tick=self.tick+1,rows=ids,xyz=np.c_[a[ids,:2],self.nodes[ids,:,2].mean(1)],
        grip=a[ids,18],force_prev_N=a[ids,19:22],z_min=self.nodes[ids,:,2].min()))
 def stir(self,sel,amp,toss=False):
    ids=np.flatnonzero(sel);a=self.A[ids];t=self.tt
    # Surface shear is applied through contact with a driven utensil, plus
    # opposing distributed fixture traction on the outer arcs.
    ang=4.9*t; direction=np.array([cos(ang),sin(ang)])
    r=a[:,:2]-self.anchor.mean(0)
    pos=self.anchor.mean(0)+.051*direction
    q=np.exp(-(dist(a,pos)/.067)**2)
    d=np.stack([-r[:,1],r[:,0]],1)
    turn=amp*np.sin(3.4*t+ids)*q
    self.A[ids,14:16]=self.anchor+amp*(q[:,None]*direction*.018+d*.27*sin(ang))
    self.A[ids,16]=self.angles+.55*turn
    self.A[ids,17]=self.floor+.001+(q*.057*(1+sin(ang*1.25)) if toss else 0)
    if self.phase.startswith('turn'):
        self.A[ids,14:16]=self.anchor+.002*direction
        self.A[ids,16]=self.angles+.022*np.sin(ang+ids)*sin(pi*t/3)
    if self.phase.startswith('stir') or self.phase=='glaze':
        # Shear and roll along each portion. The tilt range of long
        # ribbons is limited by the neighbouring lane.
        self.A[ids,14:16]=self.anchor+q[:,None]*direction*[.009,.004]
        self.A[ids,16]=self.angles+.26*turn
        if self.phase.startswith('stir'):
            self.A[ids,14:16]=self.anchor+q[:,None]*direction*[.019,.008]*sin(pi*t/3)
            self.A[ids,16]=self.angles+.46*turn*sin(pi*t/3)
        if self.phase=='glaze':
            # Sweep both rows with the paddle and rotate the ribbons out
            # of their frying alignment before the fork goes underneath.
            meat=a[:,11]==BEEF
            self.A[ids[meat],16]+=ease(t/2.3)*(.58*np.sin(7.1*ids[meat])+.27*np.cos(1.43*ids[meat]))
            self.A[ids[meat],14:16]+=ease(t/2.3)*np.stack([-.062*r[meat,0]+.006*np.sin(ids[meat]*2.8),.013*np.cos(ids[meat]*3.51)],1)
            self.A[ids,17]=self.floor+.001+q*.017*(1+sin(ang*1.25))
        # Project the actuator request into the two working areas using
        # all 13 stations. Positions themselves are integrated in C++.
        angle=self.A[ids,16,None]
        X,Y=self.nodes[ids,:,0]*a[:,12,None],self.nodes[ids,:,1]*a[:,12,None]
        ca,sa=np.cos(angle),np.sin(angle)
        offsets=np.stack([ca*X-sa*Y,sa*X+ca*Y],2)
        centers=W[:2]+np.stack([np.zeros(len(ids)),(self.batch[ids]*2-1)*HALF_Y],1)
        room=np.array([.088,.046])-a[:,7,None]*a[:,12,None]
        lo=centers-room-offsets.min(1);hi=centers+room-offsets.max(1)
        self.A[ids,14:16]=np.where(lo<=hi,np.clip(self.A[ids,14:16],lo,hi),(lo+hi)*.5)
    self.A[ids,18]=1.
    tip=pos
    near=np.argmin(dist(a,pos))
    self.tool=('tongs' if sel is self.beef else 'paddle',np.r_[tip,self.nodes[ids[near],6,2]],.024)
 def touch(self,sel,center):
    self.anchor=self.A[sel,:2].copy();self.angles=self.A[sel,2].copy();self.floor=center[2]
 def advance_material(self,n):
    a=self.A; b=self.nodes
    inpan,depth,gap=interface.bath(self,W,SPECS[0][1])
    edges=interface.contacts(self,W) if (inpan & self.cook).any() else ([],[])
    left,right=edges
    if len(left):
        # Conduct across compressed tissue interfaces. Limit the effective
        # contact area by the available mass on both sides of the junction.
        m=self.m0
        w=np.minimum(m[left],m[right])
        net=np.bincount(left,weights=w,minlength=self.n)+np.bincount(right,weights=w,minlength=self.n)
        conduct=.57*w*np.minimum(m[left]/net[left],m[right]/net[right])
    # Local heat deposition at each of the three material regions.
    draft=np.stack([v.mean(1) for v in np.split(depth,[4,9],axis=1)],1)
    direct=draft>0
    air=~direct
    pickup_gap=np.where(depth>0,gap,np.inf).min(1)
    mix=self.beef&(dist(a,MIX)<.14)&(b[:,6,2]<1.013)
    speed=np.linalg.norm(a[:,3:5],axis=1)+abs(a[:,5])*a[:,9]
    self.scrape=a[:,24].sum()
    dt=.05; self.evap=0.
    self.edge_vapour.fill(0.)
    if self.phase=='dust' or mix.any() and self.powder.sum()>0:
        tumble.collect(self,MIX,dt)
    interface.paper(self,PAPER,dt)
    ids=np.flatnonzero(inpan)
    mass=self.m0[:,None]*self.weights
    raw=self.beef[:,None]
    high=self.dial/105
    ismeat=self.beef&inpan
    spots=np.array([1.08,.92,1.04])*np.minimum(1.09,np.sqrt(3.1*draft))
    steel=(b[:,:,6]==-2)&(np.abs(b[:,:,2]-a[:,8,None]-b[:,:,4])<.00008)
    steel_zones=np.stack([v.any(1) for v in np.split(steel,[4,9],axis=1)],1)
    spots=np.maximum(spots,.94*steel_zones*self.cook[:,None])
    air&=~(steel_zones&self.cook[:,None])
    self.direct_g=0.;self.printed_g=0.
    overpan=(self.free & (self.cook|self.beef) & (dist(a,W)<.143) & (b[:,:,2].min(1)<W[2]+.056))
    if self.phase.startswith('fry') or self.phase.startswith('turn'):
        self.oil_s+=dt*n*direct*self.beef[:,None]
    for it in range(n):
        self.physical+=dt
        bulk=self.panmass.sum()
        self.watts=2450*max(0,min(1,high))*.81
        self.totalE+=self.watts*dt
        power=self.watts-2.15*(self.wok-21)
        panCp=376+self.oil*1.94
        Qs=0.; vap=0.
        if bulk>0:
            # Finite heat transfer from pan to solution and boiling point
            # elevation with loss of water. Keep nonvolatile solutes.
            cap=3.76*bulk
            Qs=min(76,cap*6)*(self.wok-self.sauceT)
            power-=Qs
            self.sauceT+=dt*Qs/cap
            bp=100+min(8,170/bulk)
            vap=min(max(0,(self.sauceT-bp)*cap/2258),max(0,bulk-38))
            self.sauceT-=vap*2258/cap
            self.panmass-=vap*self.panmass/bulk;self.exhaust+=vap
            if vap>0 and bulk>60:self.boil+=dt
        sauce=bulk>5
        if ids.size:
            if ismeat.any() and self.oil>0 and not sauce:
                uptake=np.maximum(0,.042*self.m0-self.oily)*ismeat*dt*.052*np.minimum(1.,depth.mean(1)*4)
                uptake*=min(1.,self.oil/(uptake.sum()+1e-10))
                self.oily+=uptake;self.oil-=uptake.sum()
                if it==0:self.witness('oil',uptake,depth,gap)
            if sauce:
                self.wet_s[ismeat]+=dt
                shear=np.minimum(1.,(speed+np.abs(b[:,:,3]).max(1))*14)
                cap=np.maximum(0,self.m0*(.142+.32*shear)-self.glaze.sum(1))
                wetarea=np.minimum(1.,np.sqrt(depth.mean(1)*3))
                wanted=cap*wetarea*(.97+np.minimum(2.8,speed*18))*dt
                moved=wanted*min(1.,max(0,bulk-vap-1.5)/(wanted.sum()+1e-8))
                portion=moved[:,None]*self.panmass/(bulk-vap)
                if moved.sum()>0:
                    self.glaze_max_gap=max(self.glaze_max_gap,float(pickup_gap[moved>0].max()))
                    if it==0:self.witness('sauce',moved,depth,gap)
                    self.direct_g+=moved.sum()
                    self.glaze+=portion;self.panmass-=portion.sum(0)
                    skin_cp=.24*3.56*(self.m0-self.loss.sum(1))[:,None]
                    added_cp=3.76*moved[:,None]
                    self.T+=(self.sauceT-self.T)*added_cp/(skin_cp+added_cp)
                if len(edges[0]) and (ismeat.any() or (self.beef&overpan).any()):
                    self.printed_g+=interface.transfer(self,*edges,dt)
                weights=wetarea*self.m0
                film=self.oil*.039*weights/max(1e-10,weights.sum())
                self.oily+=film;self.oil-=film.sum()
            self.contact_s+=dt*inpan
            if (self.cook&inpan).any() and self.wok>95 and not sauce:self.stirsec+=dt
        # Per-zone shell and core capacities in J/K, conduction and latent
        # exchange in joules. Food in stacked layers has lower film conductance.
        cp=3.56*np.maximum(mass*.36,mass-self.loss)
        T=self.T;C=self.C
        liquid=bulk/(bulk+12)
        field=(self.wok*(1-liquid)+self.sauceT*liquid)
        hotflux=np.where(air,0.,mass*spots*np.where(raw,.093,.108)*(field-T))
        power-=hotflux.sum()
        exchange=(T-C)*mass*np.where(raw,.126/(1+8*self.crust),.21)
        # In-plane conduction and convection above the liquid. Never
        # apply a bath heat coefficient to an airborne or stacked strip.
        lateral=mass*.144*((T@self.weights)[:,None]-T)
        plume=np.where(overpan[:,None],.37*(field-21)+21,21)
        surface=hotflux-exchange+lateral+air*mass*.011*(plume-T)
        if len(left):
            avg=T@self.weights
            flux=conduct*(avg[right]-avg[left])
            q=np.bincount(left,weights=flux,minlength=self.n)-np.bincount(right,weights=flux,minlength=self.n)
            surface+=q[:,None]*self.weights
        T+=dt*surface/(cp*.24)
        C+=dt*exchange/(cp*.76)
        self.wok+=power*dt/panCp
        self.flux=hotflux.sum()
        # Bound water becomes diffusion limited as the surface dries.
        rate=np.maximum(0,T-94)*mass*.00029*np.exp(-self.loss/mass*np.where(raw,15,19))
        evap=np.minimum(np.maximum(0,mass*.52-self.loss),rate*dt)*(1-liquid*direct)
        T-=evap*2258/(cp*.24)
        corevap=np.minimum(np.maximum(0,mass*.52-self.loss-evap),np.maximum(0,C-99)*cp*.76/2258)
        C-=corevap*2258/(cp*.76);evap+=corevap
        self.loss+=evap;self.evap+=evap.sum()+vap
        self.steam+=evap.sum()
        if ismeat.any() and self.oil>0:
            # Keep the mass ledger unchanged. Allocate this interval's
            # vapour to immersed stations within each heated tissue zone.
            for zone,sl in enumerate((slice(0,4),slice(4,9),slice(9,13))):
                wet=depth[ismeat,sl]
                self.edge_vapour[ismeat,sl]+=wet*(evap[ismeat,zone]/np.maximum(wet.sum(1),1e-9))[:,None]
        self.heat+=dt*np.maximum(0,C-52)
        self.gel+=dt*np.clip((T-58)/55,0,1)*.235*(1-self.gel)*np.clip(22*self.coat.sum(1)[:,None]/self.m0[:,None],0,1)
        self.soft+=dt*np.clip((C-67)/35,0,1)*.019*(1-self.soft)
        dry=np.clip((self.loss/mass-.064)*11,0,1)
        self.crust+=dt*self.gel*dry*np.maximum(T-109,0)*.0048*(1-self.crust)
        self.brown+=dt*np.maximum(T-114,0)*dry*.0028*(1-self.brown)
        contact=np.clip(self.glaze.sum(1)/self.m0*6,0,1)[:,None]
        self.crust*=1-dt*contact*(.004+.019*inpan[:,None])
        self.film+=(contact-self.film)*dt*.78
        self.burn+=max(0.,np.max(self.T[self.cook])-160)*dt
    if self.direct_g or self.printed_g:
        self.transfers.append([self.tick+1,self.bath[1],self.direct_g,self.printed_g,
                               self.glaze_max_gap,int(ismeat.sum()),self.glaze[self.beef].sum()])
    self.acousticSteam=self.evap/(n*dt)
    # Impulse-driven coating fracture. Detached material is booked as crumbs.
    damage=np.minimum(.06,a[:,23]*.016)*self.crust.mean(1)*self.beef
    chip=self.coat*damage[:,None];self.coat-=chip;self.broken+=chip.sum(1)
    self.crumb+=chip.sum();self.snap+=chip.sum()
    a[:,6]=self.m0-self.loss.sum(1)+self.coat.sum(1)+self.oily+self.glaze.sum(1)
    a[:,12]=1-.56*self.loss.sum(1)/self.m0
    a[:,8]=self.h0*(1-.48*self.loss.sum(1)/self.m0)+.005*self.coat.sum(1)/self.m0+.002*self.glaze.sum(1)/self.m0
    if self.phase=='dust':
        q=abs(np.sin(self.spin))
        a[:,8]+=q*(a[:,7]-a[:,8])
    a[self.kind==GAR,8]=.008-.0058*self.crush
    self.acousticSteam=max(0,self.acousticSteam)
    # Steam packets and oil bubbles have finite lifetimes and buoyancy.
    self.gas=[(p+np.array([.002*cos(t*13),-.001,.008+t*.006]),t+.05,T-(T-22)*.062) for p,t,T in self.gas if t<.96]
    if self.acousticSteam>.006 and len(ids):
        for _ in range(min(6,int(self.acousticSteam*6)+1)):
            j=self.vapor_rng.choice(ids)
            self.gas.append((np.r_[a[j,:2]+self.vapor_rng.normal(0,.018,2),b[j,:,2].max()+.01],0.,self.T[j].mean()))
    if self.direct_g:interface.bath(self,W,SPECS[0][1])
    self.maxerr=max(self.maxerr,abs(self.error()))
    self.peak=max(self.peak,np.linalg.norm(a[:,19:22],axis=1).max())
 def witness(self,kind,amount,depth,gap):
    for i in np.flatnonzero(amount>1.e-10):
        key=kind+'_'+str(i)
        j=depth[i].argmax()
        if key not in self.liquid_contacts or self.liquid_contacts[key]['g']<amount[i]:
            self.liquid_contacts[key]=dict(tick=self.tick+1,node=j,g=amount[i],
              surface_z=W[2]+self.bath[1],gap_m=gap[i,j],immersion=depth[i,j],
              skin_C=self.T[i].copy(),fluid_C=self.wok if kind=='oil' else self.sauceT)
 def error(self):
    return (self.A[:,6].sum()+self.rem.sum()+self.spilt.sum()+self.powder.sum()+sum(f[3] for f in self.flow)+self.oil+self.towel+self.crumb+self.waste+self.jugmass.sum()+self.panmass.sum()+self.exhaust+self.steam)-self.live
 def summary(self):
    a=self.A;b=self.beef;c=self.cook
    return dict(whisk_J=self.mixwork,cup_work=self.cupJ,cup_F=self.cupF,tick=self.tick,material_s=self.physical,phase=self.phase,kg_reset=self.live*.001,err_g=self.error(),max_err_g=self.maxerr,
       meat_contact_s=self.contact_s[b].mean(),beef_sauce_s=self.wet_s[b].mean(),veg_hot_s=self.stirsec,bubbling_s=self.boil,
       W_C=self.wok,J_in=self.totalE,beef_skin_C=self.T[b].mean(),core_C=self.C[b].mean(),min_core=self.C[b].min(),Tpeak=self.T[b].max(),
       soft=self.soft[c].mean(),scorch_Ks=self.burn,crust=self.crust[b].mean(),brown=self.brown[b].mean(),
       retained_ml=self.oil/.92,towel_g=self.towel,waste_g=self.waste,oil_food_g=self.oily.sum(),powder_g=self.powder.copy(),coat_g=self.coat.sum(0),
       crumb_g=self.crumb,steam_g=self.steam,beef_loss_g=self.loss[b].sum(),sauce_vapour_g=self.exhaust,sauce_pan_g=self.panmass.sum(),glaze_g=self.glaze.sum(),
       glaze_by_lot=self.glaze.sum(0),remaining_g=self.rem.copy(),knife_J=self.knife_work,cuts=len(self.cuts),crush=self.crush,Fmax=self.peak,
       airborne=sum((a[:,25]>.001)&self.free),maxgap=a[self.free,25].max(),maxspeed=np.linalg.norm(a[:,3:5],axis=1).max(),
       bowls=[dict(strips=sum(b&sel),veg=sum(c&sel),greens=sum((self.kind==GREEN)&sel),chilli=sum((self.kind==HOT)&sel&self.reserve),
              noodles_g=self.m0[self.noodle&sel].sum(),mass=a[sel,6].sum(),height=self.nodes[sel,:,2].max(initial=p[2])-p[2]) for p in BOWL for sel in [dist(a,p)<.117]],
       crackers=sum(self.cracker&(dist(a,DISH)<.10)))
 def state(self):
    return dict(fold=self.fold_trace,powder_contacts=self.bites,pours=self.pours,landings=self.arrivals,spilt_g=self.spilt,liquid_contacts=self.liquid_contacts,paper_contacts=self.paper_contacts,fry=self.fry_records,paper_g=self.paper_g,paper_gap_m=self.paper_max_gap,
       bath_gap_m=self.glaze_max_gap,strokes=self.strokes,forks=self.lifts,transfers=self.transfers,
       id=self.id,body=self.A,skin=self.T,core=self.C,loss=self.loss,contact=self.contact_s,wet=self.wet_s,coat=self.coat,oil=self.oily,glaze=self.glaze,
       crust=self.crust,brown=self.brown,gel=self.gel,soft=self.soft,cut=self.separated,roll=self.roll,broken=self.broken,info=self.summary())


def complete_material(s,n):
    pour.advance(s,.05)
    s.advance_material(n)
    s.tick+=1;s.clock=s.tick*.05
