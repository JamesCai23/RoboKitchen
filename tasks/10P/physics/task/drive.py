import numpy as np
from .model import *
from .jet import Jet, N as N_RAYS
from math import sin,cos
import time

# Reduced hinge model only for testing the same commands without Kit.
class Bench:
 def __init__(self):
    self.angle=np.zeros(2)
    self.speed=np.zeros(2)
    self.I=A([.47,.00048])
 def step(self,tau):
    self.speed+=(tau/self.I-self.speed*.7)*DT
    self.angle+=self.speed*DT
    for i,top in enumerate([1.6057,1.204]):
        if self.angle[i]<=0 or self.angle[i]>=top:
            self.speed[i]=0
            self.angle[i]=np.clip(self.angle[i],0,top)

def limit(x,l):
    return min(l,max(-l,x))

class State(Kitchen):
 def __init__(self,groups,case):
    super().__init__(groups)
    self.case=case
    self.tick=0
    self.dr=Bench()
    self.setpoint=[0.,0.]
    self.ambient=21.
    self.temp=np.full((30,4),5.3)
    self.temp[:,0]-=.52
    self.temp[:,2]+=.19
    self.tbox=np.full(2,21.)
    self.startmass=self.mass[:30].copy()
    self.lots=[A([self.idx[x['name']] for x in g]) for g in self.groups]
    self.lot_index=np.repeat(np.arange(len(groups)),list(map(len,groups)))
    self.jet=Jet(self.food)
    self.bypass=0.
    self.jet_tick=[]
    self.impacts=[]
    self.shelfN=np.zeros(2)
    self.liners=A([self.m.geom('liner'+str(j)).id for j in range(2)])
    by_body=np.full(self.m.nbody, len(self.order), dtype=int)
    by_body[self.ii]=np.arange(len(self.order))
    self.actor=by_body[self.m.geom_bodyid]
    self.pan_mass=A([self.m.body_mass[self.ids['pan'+str(j)]] for j in range(2)])
    self.flow=0.
    self.dose=np.zeros(4)
    self.mix=0.
    self.water=0.
    self.ran=0.
    self.evap=0.
    self.wet=np.zeros(30)
    self.residue=np.zeros((2,2))
    self.tares=np.zeros(2)
    self.net=np.zeros(2)
    self.gross=np.zeros(2)
    self.error=np.zeros(2)
    self.events=[]
    self.snap=False
    self.grip={}
    self.clips=np.zeros(2,dtype=bool)
    self.spring=np.zeros(2)
    self.fracture=[np.zeros((len(g)-1,3)) for g in groups]
    self.stage='reset'
    self.blade=None
    self.curve=None
    self.target=np.zeros((36,3))
    self.theta=np.zeros(30)
    self.work=np.zeros(36)
    self.maxF=np.zeros(36)
    self.peak=0.
    self.torque=np.zeros(2)
    self.jointwork=np.zeros(2)
    self.ext=np.zeros((36,3))
    self.ctr=np.zeros(30)
    self.permit=True
    self.observers=[]
    self.tw=0.
    self.support={}
    self.worst=0.
    self.maxv=0.
    self.loads=[]
    self.hits=[]
    self.window=None
    self.compression=np.zeros(2)
    self.washed=False
    self.exposed=np.zeros(30)
    self.method=None
    self.hold=None
    self.padN=np.zeros(2)
    self.load_history=np.zeros((240,2))
    self.sample=0
    self.rest_window=[]
    self.sensors=None
    from .forces import Forces
    self.worker=Forces(self)
 def event(self,kind,**kw):
    self.events.append(dict(tick=self.tick,time_s=self.d.time,kind=kind,**kw))
 def origin(self,l):
    ids=self.lots[l]
    return np.mean(self.pos()[ids]-A([a['offset'] for a in self.groups[l]]),axis=0)
 def hinges(self):
    a=self.dr.angle
    v=self.dr.speed
    for i,(kp,kd,lim) in enumerate([(38.,8.3,8.8),(.080,.011,.048)]):
        self.torque[i]=limit((self.setpoint[i]-a[i])*kp-kd*v[i],lim) if self.permit else 0.
    self.jointwork+=self.torque*v*DT
    self.dr.step(self.torque)
 def grab(self,ids):
    p=self.pos()
    for i in ids:
        self.grip[i]=p[i].copy()
        self.target[i]=p[i]
    self.event('grip',actors=[self.order[i] for i in ids],positions=p[ids].tolist())
 def drop(self,ids):
    for i in ids:self.grip.pop(i,None)
    self.event('release',actors=[self.order[i] for i in ids],positions=self.pos()[ids].tolist())
 def edge(self,p,f,sub):
    l=self.blade
    tool=34+l//2
    ids=self.lots[l]
    origin=p[ids[0]]-self.groups[l][0]['offset']
    rel=p[tool]-origin
    if np.linalg.norm(rel[:2])>.0018:return
    pear=l>=2
    for k,record in enumerate(self.fracture[l]):
        if record[2]:continue
        if pear:
            h=[.077,.080][l-2]
            base=0.
            width=.013+(.060 if k==5 else .009)
        else:
            x=self.groups[l][k]['cuts'][1]
            r=(.0163+.0004*l)*np.sqrt(1-(2*x/[.128,.133][l])**8)
            h=r+.00065
            base=-self.rest[l]
            width=r*1.64
        depth=h-rel[2]
        if depth<=0:continue
        # peel has a larger specific fracture work than flesh. Local load opposes tool travel.
        rate=max(0.,-self.d.qvel[self.ix[tool,2]])
        G=15 if pear else 12
        if depth<.0014 or rel[2]<base+.001:G*=1.92
        force=width*G*min(1,depth/.0006)*min(1.,rate/.018)
        f[tool,2]+=force
        f[ids[k],2]-=.5*force
        f[ids[k+1],2]-=.5*force
        dw=force*max(0.,depth-record[0])
        record[0]=max(depth,record[0])
        record[1]+=dw
        self.snd[sub,2]+=dw
        self.exposed[ids[k:k+2]]=np.maximum(self.exposed[ids[k:k+2]],min(1.,depth/(h-base)))
        if rel[2]<=base+.00040 and record[1]>width*(h-base)*6:
            self.open(l,k)
            record[2]=1
            self.event('rupture',lot=l,interface=k,depth=depth,work=record[1],force=force,edge=p[tool].tolist())
            self.snd[sub,3]+=record[1]
 def rinse(self,p,step,valve):
    flow=109*min(1,max(0,(valve-.075)/.77))
    self.flow=flow if flow>=.01 else 0.
    if not self.flow:return
    amount=flow*DT
    self.water+=amount
    self.snd[step//2,1]+=.5*flow
    points,owner=self.jet.trace(self,p)
    counts=np.bincount(owner+1,minlength=len(self.food)+1)
    miss=amount*counts[0]/N_RAYS
    self.bypass+=miss
    hit=np.flatnonzero(counts[1:])
    share=counts[hit+1]/N_RAYS
    caught=amount*share
    lots=self.lot_index[hit]
    np.add.at(self.dose,lots,caught)
    if len(lots)>1 and lots[0]!=lots[-1]:self.mix+=caught.sum()  # sorted by actor and lot
    dm=np.minimum(.037-self.wet[hit],caught*.014)
    self.wet[hit]+=dm
    self.ran+=amount-dm.sum()  # includes direct bypass
    dt=(13.-self.temp[hit,0])*caught*.022
    self.temp[hit,0]+=dt
    force=flow*.001*1.85*share
    self.ext[hit,2]-=force
    self.jet_tick.append(dict(step=step,flow_ml_s=flow,ids=hit.tolist(),hit_ml=caught.tolist(),
        bypass_ml=miss,load_N=force.tolist(),skin_delta_C=dt.tolist(),film_g=dm.tolist(),
        axis_z_m=points[0,2],axis_id=owner[0]))
 def thermal(self):
    # 50 ms tissue conduction, reversible heat exchange with air, cut boundary and film.
    p=self.pos()[:30]
    t=self.temp
    air=np.where((p[:,0]>2.865)&(p[:,1]<-2.90),4.6 if self.dr.angle[0]<.1 else 9.,21.)
    dt=.05
    vap=np.minimum(self.wet,dt*.00024*np.maximum(0,(t[:,0]-4)/8))
    self.wet-=vap
    self.evap+=vap.sum()
    C=self.startmass*3720
    Q1=(t[:,1]-t[:,0])*.046
    Q2=(t[:,1]-t[:,2])*.061
    Q3=(t[:,1]-t[:,3])*.033
    t[:,0]+=dt*(.012*(air-t[:,0])+Q1)/(.12*C)-vap*2256/(.12*C)
    t[:,1]-=dt*(Q1+Q2+Q3)/(.64*C)
    t[:,2]+=dt*(Q2+.013*self.exposed*(air-t[:,2]))/(.15*C)
    t[:,3]+=dt*(Q3+.005*(np.where(p[:,2]<.92,air,20)-t[:,3]))/(.09*C)
    self.mass[:30]=self.startmass+.001*self.wet
    self.m.body_mass[self.ii[:30]]=self.mass[:30]
    self.tbox+=dt*.004*(np.where(self.pos()[30:32,0]>2.86,4.6,21.)-self.tbox)
 def impact(self,kind,j,step,force,closing,point):
    # Ring only on a new compressive contact. Impulse work cannot exceed the
    # approach energy of the box against the moving pan or fixed liner.
    if force<=0 or closing<=.0005:return
    mass=self.mass[30+j]
    if kind=='pad':mass=1/(1/mass+1/self.pan_mass[j])
    impulse=min(force*DT,mass*closing)
    energy=impulse*(closing-.5*impulse/mass)
    hit=dict(support=kind,box=j,control_tick=self.tick+1,step=step,sample=step*100,N=force,
             closing_m_s=closing,impulse_Ns=impulse,J=energy,xyz=point.tolist())
    self.impacts.append(hit)
    self.snd[step//2,0]+=energy
    self.sndpoint=point.copy()
    self.event('impact',**hit)
 def step(self):
    self.submitted=time.monotonic()
    self.snd=np.zeros((12,5))
    self.jet_tick=[]
    self.impacts=[]
    ids=np.array(list(self.grip),int)
    self.worker.prepare(ids)
    self.sndpoint=self.pos()[ids].mean(0) if ids.size else A([1.17,-2.8,.953])
    if self.setpoint[1] or self.dr.angle[1]>.08:self.sndpoint=HOTIP
    if self.dr.speed[0]>.05 or self.dr.speed[0]<-.05:self.sndpoint=A([2.67,-3.05,.95])
    if getattr(self,'interval',None) is not None:
        self.interval.run(self,ids)
    else:
        def sample(i):
            self.hinges()
            return self.dr.angle[1],self.dr.speed[0]
        self.payload(ids,sample)
    self.thermal()
    self.tick+=1
    if self.stage=='release':
        self.rest_window.append(self.pos())
    if self.sensors:self.sensors.observe(self)
 def payload(self,ids,hinges):
    for step in range(24):
        self.worker.step(step,*hinges(step))
    self.peak=float(self.worker.peak[0])
    self.maxv=float(self.worker.peaks[0])
 def contacts(self):
    return self.worker.contacts()
 def reading(self):
    return self.load_history.mean(0)
 def result(self):
    p=self.pos()
    contacts=self.contacts()
    boxes=[]
    leftover=0.
    for j in range(2):
        box=p[30+j]
        rel=p[:30]-box
        support={a for c in contacts if 'box'+str(j) in c[:2] for a in c[:2] if c[2]>.0001}
        inside=[i for i,n in enumerate(self.names) if n in support and abs(rel[i,0])<.122 and abs(rel[i,1])<.098 and .003<rel[i,2]<TRAY]
        packed=[self.names[i] for i in inside]
        leftover+=sum(self.mass[i]*1000 for i in inside if i in (22,29))
        counts=[sum(self.names[i][0]=='C' and rel[i,0]<-.033 for i in inside),sum(self.names[i][0]=='P' and rel[i,0]>-.029 for i in inside)]
        lid=p[32+j]-box
        boxes.append(dict(ids=packed,count=counts,net_g=self.net[j],tare_g=self.tares[j],reaction_g=self.gross[j],
                    scale_error_g=self.error[j],actual_g=self.mass[inside].sum()*1000,clip=self.clips[j],
                    gap_mm=max(0.,(lid[2]-TRAY)*1000),offset_mm=np.linalg.norm(box-MARK[j])*1000,
                    position=box.tolist(),seal_compression_mm=self.compression[j]*1000))
    return dict(dwell_motion_mm=np.ptp(self.rest_window,axis=0).max()*1000 if self.rest_window else None,cores=p[[22,29]].tolist(),angular=self.d.qvel[self.ri].tolist(),vloc=self.order[np.argmax(np.abs(self.d.qvel[self.ix]).max(1))],tick=self.tick,boxes=boxes,joined=sum(int((x[:,2]==0).sum()) for x in self.fracture),
      removed_cores=sum(np.linalg.norm(p[i,:2]-DRAIN[j][:2])<.026 for j,i in enumerate([22,29])),core_on_food_g=leftover,
      dose_ml=self.dose.tolist(),bypass_ml=self.bypass,mixed_g=self.mix,door_deg=np.degrees(self.dr.angle[0]),tap_deg=np.degrees(self.dr.angle[1]),
      film_g=self.wet.sum(),runoff_g=self.ran,vapour_g=self.evap,supply_g=self.water,
      balance_error_g=abs(self.water+self.startmass.sum()*1000-self.ran-self.evap-self.mass[:30].sum()*1000),
      max_grip_error_mm=self.peak*1000,max_contact_mm=self.worst*1000,deepest=self.worstpair,force_max_N=self.maxF.tolist(),
      work_J=self.work.tolist(),hinge_work_J=self.jointwork.tolist(),max_speed=self.maxv,remaining_grips=list(self.grip),
      max_velocity_at_release=np.max(abs(self.d.qvel)),temperature_C=self.temp.tolist())
