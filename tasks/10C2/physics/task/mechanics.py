"""Lockstep material and fixture solver. mm, g, N, Nm, J, seconds, Celsius."""
from pathlib import Path
from math import sin,cos,sqrt,pi,hypot,ceil,exp
from types import SimpleNamespace
class Obj(SimpleNamespace):
    def __eq__(self,x):return self is x
import json,numpy as np
from time import monotonic
V=lambda *x:np.array(x,float)
Z=V(0,0,1)
G=9810.
DT=1/240
lots=json.loads((Path(__file__).resolve().parents[1]/'amounts.json').read_text())['lots']
F,B,M,E,J,C,D,P,S,A,L,H=names=list(lots)
issue=V(*(v['total_g'] for v in lots.values()))
blank=lambda:np.zeros(12)
mass=lambda v:float(v.sum())
unit=names.index
dist=lambda x,y:float(np.linalg.norm(x-y))
clamp=lambda x,a=0.,b=1.:min(b,max(a,x))
def take(src,g):
    dq=src*clamp(g/max(1e-12,mass(src)))
    src-=dq
    return dq
board=V(766,164,940)
plate=V(1320,-2830,923)
rackHome=V(2120,452,915)
rackEnd=V(668,-2830,915)
trayHome=V(2120,159,915)
oven=V(1440,328,521)
mw=V(1395,428,1469)
park=V(408,-463,915)
def grid(i):return V((i%4-1.5)*77+3*sin(i*2),(i//4-.5)*84+4*cos(4*i),0)
# Aim the *carrier* at each free spot. The solver still determines the landing.
def serve(i):
    x,y=[(-248.5,-53),(-92,-77),(31,-37),(194,-67),(-260,47),(-133,71),(20,49),(170,77)][i]
    return plate+V(x,y,0)
class Body:
    def __init__(self,key,pos,tare,r=0,h=0,rho=1,t=21):
        self.key,self.tare,self.r,self.h,self.rho,self.t=key,tare,r,h,rho,t
        self.p,self.home,self.v=pos.copy(),pos.copy(),V(0,0,0)
        self.lot=blank()
        self.a=self.w=self.load=self.reaction=0.
        self.support='quartz'
        self.held=False
        self.applied=0.
    def level(self):return 3+1000*mass(self.lot)/(pi*self.r**2*self.rho)
    def weight(self):return self.tare+mass(self.lot)+self.load
    def lip(self):return self.p+V(self.r*cos(self.a)+self.h*sin(self.a),0,self.h*cos(self.a)-self.r*sin(self.a))
class Solver:
    def __init__(self,case,review):
        self.case,self.review=case,review
        self.b={}
        def add(*args):
            q=Body(*args)
            self.b[q.key]=q
            return q
        for k,x,y,r,h,rho,t in [
         (F,155,435,76,79,.57,21),(B,310,436,54,39,.58,5),(M,450,430,43,84,1.03,8),
         (P,559,452,21,21,.8,21),(H,630,452,19,18,1.2,21),(S,718,449,35,31,.83,21),
         (A,815,450,21,21,.94,21),(L,886,445,24,22,1.02,21),(D,974,437,41,24,.55,21),
         (E,536,325,37,32,1.03,16),(J,1230,-3080,40,47,1.24,20),(C,1400,-3080,44,45,.96,9)]:
            q=add(k,V(x,y,915),.019*r*r+27,r,h,rho,t)
            q.lot[unit(k)]=issue[unit(k)]
            assert q.level()<h
        self.bowl=add('bowl',V(413,159,915),490,114,103,.6)
        self.jug=add('jug',V(481,-106,915),214,43,96,1.03)
        self.tray=add('tray',trayHome,560,0,5,1,203)
        self.rack=add('rack',rackHome,410,0,23)
        self.dish=add('dish',plate-8*Z,1250,0,8)
        self.block=add('board',board-25*Z,1220,0,25)
        for i,k in enumerate(['knife','fingers','cutter','brush','spreader','palm']):
            q=add(k,park+V((i%3-1)*125,(i//3)*150,0),[68,99,58,41,61,190][i])
            q.support='stand'
        self.tick=0
        self.ovenT=210.
        self.dish_samples=[]
        self.angles=dict(Bake=0.,Roaster=0.,ReheatDoor=0.)
        self.measured=self.angles.copy()
        self.oven_time=self.milk_time=self.cool_time=self.power=0.
        self.wet=self.crumb=self.uniform=self.beat=self.well=self.acid=0.
        self.fold=self.pat=self.radius=self.height=self.gather=self.slip=0.
        self.holes,self.pieces,self.drops,self.events,self.loads,self.cuts,self.clock=[],[],[],[],[],[],[]
        self.ball=self.actor=self.clip=self.full=self.link=None
        self.vapour,self.dust,self.dredge,self.worktop,self.remains=[blank() for _ in range(5)]
        self.noise=np.zeros(5)
        self.source=board.copy()
        self.contact=0.
        self.grains=[]
        self.chips=np.zeros((18,3))
        self.bend_state=None
        self.hand_transfer=self.hand_issue=self.dough_flour=0.
        self.faces=[]
        self.squeeze=0.
        self.traymin=300.
        self.on('reset')
    def on(self,name):
        self.state=name
        self.events.append([self.tick,name])
    def mark(self,name,n,focus,width,view=(.16,-1,.82)):
        if not self.review:return
        samples={
            'normal':dict(reset=10,butter=18,rub=20,crumbs=14,milk=18,wet=20,mix=18,turn1=30,turn2=30,
                          plunge0=30,trim=18,reform=20,plunge4=30,spread_egg=18,preload=20,load=24,
                          baking=120,gold=24,tear=42,bare=20,jam=26,cream_pick=20,cream=26,cream_top=26,
                          stroke=28,released=22),
            'cold':dict(reset=10,preload=20,load=24,gold=24),
            'flat':dict(reset=10,plunge0=30,gold=24),
            'late':dict(reset=10,load=24,gold=24,spread_egg=20)
        }[self.case]
        if name not in samples:return
        # Center shots before contact. Mark refers to a specific control,
        # never to a presumed outcome or prerecorded state.
        self.clip=(self.tick,self.tick+samples[name],name,focus.copy(),width,view)
    def sound(self,i,v,p):
        if v>self.noise.max():self.source=p.copy()
        self.noise[i]+=abs(v)
    def put(self,q,b):
        q.support=b.key
        q.local=q.p-b.p
        b.load+=q.weight()
    def lift(self,q):
        if q.support in self.b:self.b[q.support].load-=q.weight()
        q.support=None
        q.held=True
    def balance(self):
        total=self.vapour+self.dust+self.dredge+self.worktop+self.remains
        for q in self.b.values():total+=q.lot
        for d in self.drops:total+=d.lot
        return float(abs(issue-total).max())
    def event(self,kname,**data):self.events.append([self.tick,kname,data])
    def sense(self):
        from .spreads import report
        return dict(bend=vars(self.bend_state).copy() if self.bend_state else None,
            flour_g=[mass(self.b[k].lot) for k in ('fingers','palm',D)]+[self.hand_transfer],
            blade_deflection_mm=getattr(self.b['spreader'],'flex',0.),contact_load_N=self.dish.applied,
            spreader_g=mass(self.b['spreader'].lot),spreader_C=self.b['spreader'].t,
            spreads=[report(f) for f in self.faces if f.g.any()],tick=self.tick,action=self.state,doors=self.measured,oven_C=self.ovenT,
            tray_C=self.tray.t,milk_C=self.jug.t,crumb=self.crumb,hydration=self.wet,
            folds=self.fold,dough_mm=[self.radius,self.height],tool_N=self.contact,
            tool=self.actor.key if self.actor else None,
            bodies={k:[*q.p,*q.v,q.a,q.support,q.reaction,q.weight()] for k,q in self.b.items()},
            drops=[[d.t,mass(d.lot),*d.p] for d in self.drops],
            pieces=[[p.key,*p.temp,p.rise,p.golden,p.set,p.fracture,p.glaze,*p.film] for p in self.pieces],
            sound=self.noise.copy(),vapour_g=mass(self.vapour),residual_g=self.balance())
    def setup_heat(self):
        self.masses=np.array([mass(p.lot) for p in self.pieces])[:,None]
        self.loss,self.sets,self.expansion,self.brown=[np.zeros(8) for i in range(4)]
        self.full=(np.array([p.temp for p in self.pieces]),self.masses*V(.022,.184,.037,.025),
             np.array([1+.049*sin(i*2.1) for i in range(8)])[:,None],self.loss.copy())
        for i,p in enumerate(self.pieces):p.temp=self.full[0][i]
    def heat(self,scale):
        tray,jug=self.tray,self.jug
        inside=dist(tray.p,oven)<40
        shut=abs(self.measured['Roaster'])<8
        dial=clamp(-self.measured['Bake']/103)
        if self.power and dist(jug.p,mw)<15 and abs(self.measured['ReheatDoor'])<7:
            jug.t+=(self.power-(jug.t-21)*1.6)*.05/(mass(jug.lot)*3.9+90)
            self.milk_time+=.05
            self.sound(4,.14,jug.p)
        else:jug.t+=(21-jug.t)*.05/490
        for k in [B,M,C,E]:
            q=self.b[k]
            q.t+=(21-q.t)*.05/(900 if k==B else 1800)
        if self.full is not None:
            from .kernels import heat as oven_steps
            oven_steps(self,scale,shut,inside,dial)
            if dial>.5:self.sound(4,.012,tray.p)
            return
        for _ in range(scale):
            self.ovenT+=.05*((21+199*dial-self.ovenT)/29 if shut else (58-self.ovenT)/11)
            env=self.ovenT if inside else 21.
            heat=(env-tray.t)*(10 if inside else (18 if self.case=='cold' else 2.6))
            if self.pieces:heat-=self.cook(tray.t,env)
            tray.t+=heat*.05/(tray.tare*.88)
        if dial>.5:self.sound(4,.012,tray.p)
    def cook(self,T,air):
        if self.full is None:
            back=0.
            for p in self.pieces:
                if p.support=='tray':
                    flux=.37*(T-p.temp[3])
                    p.temp[3]+=.05*flux/(.15*mass(p.lot)*2.7)
                    back+=flux
            return back
        t,mw,area,glaze=self.full
        on=np.array([p.support=='tray' for p in self.pieces])
        coverage=np.minimum(1,np.array([p.glaze for p in self.pieces])/1.25)
        boundary=np.where(on,air,21.)[:,None]+np.zeros((8,4))
        boundary[:,3]=np.where(on,T,21.)
        coeff=area*V(.194,0,.245,.34)
        coeff[:,3]*=np.where(on,1,.3)
        heat=coeff*(boundary-t)
        back=float(heat[on,3].sum())
        flux=(t-t[:,1:2])*V(.079,0,.148,.083)*area
        heat-=flux
        heat[:,1]+=flux.sum(axis=1)
        rate=np.maximum(t-79,0)*V(.00045,0,.00058,.00038)
        rate[:,1]=np.maximum(t[:,1]-96,0)*.0042
        evap=np.minimum(mw,rate*.05)
        mw-=evap
        t+=(heat*.05-evap*2260)/(self.masses*V(.12,.53,.20,.15)*2.65)
        loss=evap.sum(axis=1)
        self.loss+=loss
        self.sets+=(1-self.sets)*np.maximum(t[:,1]-58,0)*.000035
        self.expansion+=(1-self.expansion)*np.maximum(t[:,1]-32,0)*.000022*(1-.83*self.sets)
        self.brown+=(1-self.brown)*np.maximum(t[:,0]-123,0)*.0000049*(.2+.8*coverage)
        glaze+=(1-glaze)*np.maximum(t[:,0]-65,0)*.00002*coverage
        if loss.sum()>0:self.sound(3,float(loss.sum())*.6,self.tray.p)
        return back
    def sync_heat(self):
        if self.full is None:return
        for i,p in enumerate(self.pieces):
            delta=self.loss[i]-p.lost
            if delta>0:
                for k in (M,B,E):
                    j=unit(k)
                    dm=min(p.lot[j],delta)
                    p.lot[j]-=dm
                    self.vapour[j]+=dm
                    delta-=dm
                assert delta<1e-7
                if p.support in self.b:self.b[p.support].load-=self.loss[i]-p.lost
                p.lost=self.loss[i]
            p.set=self.sets[i]
            p.rise=self.expansion[i]*p.potential
            p.golden=self.brown[i]
            p.h=p.raw*(1+p.rise*.46)
            p.r=25*(1+.105*p.rise)
            p.t=float(p.temp[1])
    def run_ticks(self,n,update=None,scale=1):
        for j in range(n):
            if self.link:
                if self.review and self.clip and self.clip[0]==self.tick:self.link.prime(self)
                self.link.tick_start=monotonic()
            self.noise[:]=0
            self.contact=0.
            self.dish.applied=0.
            self.dish_samples=[]
            if update:update(j)
            for q in self.b.values():
                if q.support:
                    if q.support in self.b:
                        b=self.b[q.support]
                        q.p=b.p+q.local
                        q.v=b.v.copy()
                    q.reaction=q.weight()*G/1e6+q.applied
            # Transfer the actual substep load history of the completed
            # stroke before observing this tick, including the lift-off.
            self.measured=self.link.advance(self.angles) if self.link else self.angles.copy()
            self.heat(scale)
            self.sync_heat()
            if self.faces:
                from .spreads import exchange
                q=self.b['spreader']
                if mass(q.lot)>0:q.t+=(21-q.t)*.05/95.
                # Each cut piece has its own thermal control volumes. During
                # the final monitored intervals hand it to the visual worker
                # only after BOTH material exchanges for that piece finish.
                # The next control cannot run until all readers have joined.
                batch=None
                if self.link and self.link.parallel_exposure(self):
                    from .geometry import piece_mesh
                    self.mesh_started=monotonic()
                    batch=self.issued_meshes={}
                for face in self.faces:
                    exchange(face,self.tick)
                    if batch is not None and face.upper:
                        item=face.base
                        batch[item.index]=self.builders.submit(piece_mesh,item)
            yield self.tick
            self.tick+=1
    def hold(self,n):yield from self.run_ticks(n)
    def segment(self,k,sec,scale):
        self.on(k)
        scale=scale if self.review else 1
        start=self.tick
        if k=='bake':
            for i in range(int(sec*20/scale)):
                if not i and self.review:self.mark('baking',120,oven+Z*35,424,(.12,-1,.43))
                yield from self.run_ticks(1,scale=scale)
                self.oven_time+=scale*.05
        else:
            yield from self.run_ticks(int(sec*20/scale),scale=scale)
            self.cool_time+=sec
        self.clock.append(dict(process=k,start=start,end=self.tick,recipe_s=sec,control_s=(self.tick-start)/20,material_s=(self.tick-start)*scale/20,dt_s=.05))

    def drive(self,q,goal,n=None,a=0.,stop=None,fn=None,release=False,limit=26.,tag='fixture'):
        if not q.held and not release:self.lift(q)
        self.actor=q
        p0,a0=q.p.copy(),q.a
        step=goal-p0
        length=dist(p0,goal)
        n=n or max(7,ceil(20*max(1.65*length/1130,sqrt(6.5*length/3860))))
        start=self.tick
        rec=[0.,0.,0.,0.,0.]
        def drive_tick(j):
            for sub in range(12):
                u=(j+(sub+1)/12)/n
                f=u*u*(3-2*u)
                df=6*u*(1-u)*20/n
                target=p0+f*step
                m=q.weight()
                acc=3750*(target-q.p)+116*(df*step-q.v)
                force=m*(acc+G*Z)*1.e-6
                if release:force*=0
                size=sqrt(float(force@force))
                if size>limit:force*=limit/size
                prev=q.p.copy()
                q.v+=(force*(1e6/m)-G*Z)*DT
                q.p+=q.v*DT
                inertia=m*(q.r**2+q.h**2+500)*.55e-9
                tau=clamp(inertia*(1950*(a0+f*(a-a0)-q.a)+85*(df*(a-a0)-q.w)),-2.6,2.6)
                q.w+=tau*DT/inertia
                q.a+=q.w*DT
                q.reaction=0.
                if stop is not None and q.p[2]<=stop:
                    q.reaction=max(0,-q.v[2]*m*1.e-6/DT)
                    q.p[2]=stop
                    if q.v[2]<0:
                        if q.v[2]<-24:self.sound(0,-q.v[2]*m*1e-6,q.p)
                        q.v[2]=0
                    if release:q.v[:2]*=max(0,1-.44*G*DT/max(1,hypot(*q.v[:2])))
                self.contact=max(self.contact,q.reaction)
                rec[0]=max(rec[0],min(size,limit) if not release else 0)
                rec[1]=max(rec[1],abs(tau))
                rec[2]+=float(force@(q.p-prev))*.001+tau*q.w*DT
                rec[3]=max(rec[3],q.reaction)
                rec[4]+=q.reaction*DT
                if q.key=='spreader':self.dish.applied=0.
                if fn:fn(q,prev,DT)
                if q.key=='spreader':
                    self.dish_samples.append((self.dish.weight(),self.dish.applied))
            if not release:self.sound(1,min(.025,dist(q.v,V(0,0,0))*.000012),q.p)
        yield from self.run_ticks(n,drive_tick)
        self.loads.append([start,self.tick,tag,q.key,p0,q.p.copy(),limit,2.6,*rec])
        self.actor=None
    def land(self,q,dest,support='quartz',fn=None,a=0.):
        yield from self.drive(q,dest+Z*2.2,10,a=a,stop=dest[2],fn=fn)
        q.held=False
        yield from self.drive(q,dest,5,a=a,stop=dest[2],fn=fn,release=True,tag='gravity')
        assert abs(q.p[2]-dest[2])<.01 and dist(q.p,dest)<4,(q.key,dest,q.p)
        if isinstance(support,Body):self.put(q,support)
        else:q.support=support
        q.reaction=G*q.weight()*1e-6
    def route(self,q,dest,high=1145,fn=None):
        z=max(high,q.p[2],dest[2])
        for p in [q.p+(z-q.p[2])*Z,dest+(z-dest[2])*Z,dest]:
            if dist(p,q.p)>.5:yield from self.drive(q,p,fn=fn)
    def park(self,q,high=1145):
        yield from self.route(q,q.home+Z*46,high)
        yield from self.land(q,q.home,'stand')
    def door(self,key,angle,n):
        self.angles[key]=angle
        old=self.measured[key]
        yield from self.hold(n)
        self.event('drive',key=key,deg=angle,before=old,measured=self.measured[key])
        if key!='Bake' and abs(angle)>50:assert abs(self.measured[key])>54,(key,self.measured)
    def pour(self,q,b,rest=0,shot=None):
        self.on('tip '+q.key)
        liquid=q.key in (A,L,M,'jug')
        angle=1.89 if liquid else 2.13
        origin=b.p+Z*(b.h+q.r+38)
        def base(a):return origin-V(q.r*cos(a)+q.h*sin(a),0,q.h*cos(a)-q.r*sin(a))
        yield from self.route(q,base(0)+Z*42,1170)
        released=0.
        def flow(x,prev,dt):
            nonlocal released
            avail=mass(x.lot)-rest
            slope=.05 if liquid else .57
            head=(x.level()-x.h)*cos(x.a-slope)+x.r*sin(x.a-slope)
            if x.key==L:
                # Compressible grip on the lemon half. Juice leaves at the lowest cut edge.
                load=clamp((x.a-1.03)*26,0,21)
                self.squeeze+=(load/21-self.squeeze)*dt*21
                self.contact=max(self.contact,load)
                head=max(0,load-5)*.12
            if x.a>slope and head>0 and avail>1.e-7:
                dm=min(avail,dt*(20+q.r**2*.25)*sqrt(clamp(head/q.r)))
                if x.key==B:
                    # Whole diced pieces cross the lip. Release only when
                    # downslope flux can transport the next complete chip.
                    released+=dm
                    part=issue[unit(B)]/18
                    if released>=part-1.e-7:
                        released-=part
                        i=round(avail/part)-1
                        v=V(41+320*cos(i*2.63),311*sin(i*2.31),-46)
                        self.drops.append(Obj(p=x.lip(),v=v,lot=take(x.lot,part),t=x.t,k=B,index=i))
                else:
                    lot=take(x.lot,dm)
                    self.drops.append(Obj(p=x.lip(),v=V(44,0,-38),lot=lot,t=x.t,k=x.key))
            for d in self.drops[:]:
                d.v[2]-=G*dt
                d.p+=d.v*dt
                if d.p[2]<=b.p[2]+b.level():
                    assert dist(d.p[:2],b.p[:2])<b.r,(q.key,b.key,d.p,b.p)
                    dm=mass(d.lot)
                    b.t=(b.t*mass(b.lot)+d.t*dm)/(mass(b.lot)+dm)
                    b.lot+=d.lot
                    self.sound(2,dm*.012,b.p)
                    self.drops.remove(d)
                    if d.k==L:self.acid+=dm
                    if d.k==B:self.chips[d.index,:2]=d.p[:2]-b.p[:2]
        yield from self.drive(q,base(0),8)
        for i in range(1,11):
            if shot and i==5:self.mark(shot,10,b.p+Z*(b.h*.82),max(260,b.r*3.7),(.24,-1,.98))
            yield from self.drive(q,base(angle*i/10),2,a=angle*i/10,fn=flow)
        yield from self.drive(q,base(angle),12,a=angle,fn=flow)
        assert mass(q.lot)<=rest+.001 and not self.drops,(q.key,mass(q.lot),len(self.drops))
        if q.key==L:self.event('lemon squeeze',compression=self.squeeze,max_N=21.)
        self.event('poured',source=q.key,destination=b.key,g=b.lot.copy(),C=b.t)
        yield from self.drive(q,base(0)+Z*42,16)
        yield from self.route(q,q.home+Z*47,1170)
        yield from self.land(q,q.home)
