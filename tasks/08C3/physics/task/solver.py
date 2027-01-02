from .domain import *
from scipy.spatial.transform import Rotation
from pathlib import Path
import ctypes as ct
import math,time
(X,Y,Z,R,H,VX,VY,VZ,VR,VH,TX,TY,TZ,TR,TH,FX,FY,FZ,FR,FH,M,LO,HI,RX,RY,KIND,WELD,GRIP,SUPPORT,J,LOAD,SLIP,WORK,TOUCH,TOOLJ,RUB,INITIAL,PAN_T,DECK,DOSE,STIFF,LOWEST,FREE,COUNT)=range(44)
lib=ct.CDLL(str(Path(__file__).with_name('kernel.so')))
ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
lib.advance.argtypes=[ct.c_int,ptr,ct.c_int,ptr,ct.c_int,ptr,ct.c_void_p];lib.advance.restype=None
lib.heat.argtypes=[ct.c_int,ptr,ptr,ptr,ct.c_int];lib.heat.restype=None
lib.deform.argtypes=[ct.c_int,ptr,ct.c_double,ct.c_double,ct.c_double,ptr];lib.deform.restype=None

class Kitchen:
    def __init__(self):
        self.records,self.groups,self.geo,self.home=model()
        self.names=list(self.records);self.ix={n:i for i,n in enumerate(self.names)}
        self.link=np.zeros(4096);self.tool_data={};self.pitch=0.;self.pitch_rate=0.;self.pitch_target=0.
        self.world=None;self.tick=0; self.name='reset';self.events=[];self.transfer=[];self.signal=[];self.hits={}
        self.probes={};self.wear={};self.juice={};self.turns={};self.released=False
        self.u=np.array([21.,21.,21.,0.,0.,0.])
        self.b=np.zeros((len(self.names),44)); self.h=np.zeros((len(self.names),24))
        self.dose={name:np.zeros(len(self.names)) for name in ('olive_oil','salt','black_pepper','dressing','shaved','grated')}
        # Lumped emulsion and cheese films, in the parent's two material faces.
        self.coat_C=np.full((len(self.names),2),21.)
        self.coat_mass=np.zeros((len(self.names),2,2))
        self.wet_cells=set()
        # Retained dressing is a subset of coat_mass. It cannot be stripped
        # off by subsequent shear, and is never added to the mass a second time.
        self.bound=np.zeros((len(self.names),2))
        self.film_metrics={}
        self.oven_drive={'BakeDial':0.,'RightGas':0.,'BakeDoor':0.}
        self.grain={};self.latched=set();self.contact_pairs=set();self.start=time.monotonic()
        self.snames=['block','BreadBoard','Saute','rack','dressing_bowl','mixing_bowl']+['plate%d'%j for j in range(4)]
        self.support_planes=np.array([[.599,-2.367,.719,.429,BLOCK,-1],
          [*BOARD[:2],.233,.1025,BOARD[2],-1],[*PAN[:2],.111,.111,PAN[2],0],
          [0,.32,.26,.178,.445,-1],[*DRESS[:2],.074,.074,BLOCK+.005,.039],
          [*SALAD[:2],.189,.189,BLOCK+.005,.090],
          *[[*p[:2],.131,.131,BLOCK+.005,.018] for p in PLATES]])
        for i,n in enumerate(self.names):
            _,m,p,g=self.records[n];d=self.b[i];v=self.h[i]
            d[:3]=p;d[M]=d[INITIAL]=m;d[WELD]=i;d[FREE]=1;d[TOUCH]=-1;d[LOWEST]=100;d[STIFF]=450
            d[KIND]={'tray':0,'bread':1,'breastA':2,'breastB':2,'romaine':3,'parmesan':4,'tools':8}.get(g,5)
            if n in self.geo:
                pts=np.concatenate([q[0] for q in self.geo[n].values()])
                d[LO],d[HI]=-pts[:,2].min(),pts[:,2].max()
                d[RX:RY+1]=np.maximum(abs(pts.min(0)[:2]),abs(pts.max(0)[:2]))
            elif g=='tray':d[LO:RY+1]=[.0025,.0025,.1575,.116]
            else:d[LO:RY+1]=[0,.014,.021,.012]
            if g in ('bread','breastA','breastB','romaine'):d[WELD]=self.ix[self.groups[g][0]]
            if n=='husk':d[WELD]=self.ix['clove']
            meat=d[KIND]==2
            v[:3]=6 if meat else 21
            if meat or g=='bread':
                v[5:8]=[.052,.052,.626] if meat else [.087,.087,.206]
                v[16]=np.clip((.029 if meat else .041)/(d[LO]+d[HI]),.94,1.24)
            if g=='bread':self.turns[n]=[]
        self.seam_size=len(self.geo['breastA_01']['Inside'][0])//2
        self.jaw_home=np.array([-.046,.046])
        self.meat=self.groups['breastA']+self.groups['breastB'];self.bread=self.groups['bread']
        self.p=self.b[:,:3];self.v=self.b[:,VX:VZ+1]
        self.reserve={'olive_oil':.04095,'mayonnaise':.0705,'white_wine_vinegar':.01512,'salt':.001,'black_pepper':.0002}
        self.pool={k:0. for k in ('mayonnaise','white_wine_vinegar','garlic','anchovy','parmesan','salt','black_pepper')}
        self.waste={};self.flight=[];self.spoon={};self.stir=0.;self.adhesion={};self.shear=0
        self.film=[];self.chips=[];self.pending=[];self.captured={}; self.sensor=None;self.live=None
        self.times={};self.ledger={};self.broken=[];self.tossed=set()
    @property
    def q(self):
        pitch=np.zeros(len(self.names));pitch[self.ix['knife']]=-self.pitch
        return Rotation.from_euler('xyz',np.c_[self.b[:,R],pitch,self.b[:,H]]).as_quat()
    def pose(self,n):return self.p[self.ix[n]].copy()
    def event(self,event,**kw):self.events.append(dict(tick=self.tick,event=event,**kw))
    def step(self):
        if self.sensor:
            import time
            self.sensor.step_start=time.monotonic()
        b=self.b;self.signal=[];self.hits={}
        if getattr(self,'pending_fracture',None):
            self.signal.append(self.pending_fracture)
            self.pending_fracture=None
        q=self.link;self.tool_data={}
        for _ in range(12 if self.pitch or self.pitch_target else 0):
            acc=np.clip(1444*(self.pitch_target-self.pitch)-69*self.pitch_rate,-280,280)
            self.pitch_rate+=acc/240; self.pitch+=self.pitch_rate/240
        q[16]=self.pitch
        lib.advance(len(b),b,len(self.support_planes),self.support_planes,12,q,self.world)
        if q[0]==1:self.inlet()
        if q[0]==2:
            i=int(q[2]);cell=self.names[i];d=b[int(q[1])]
            pad=q[50:56].reshape(2,3).copy()
            pad[:,1]=q[5:7]
            pad=Rotation.from_euler('x',d[R]).apply(pad)+d[:3]
            self.tool_data=dict(cell=cell,operation=self.name,pad_m=pad.tolist(),
                food_gripped=bool(b[i,GRIP]),jaw_inner_m=q[5:7].tolist(),skin_bounds_m=q[3:5].tolist(),
                overlap_m=q[40:42].tolist(),roll_error_rad=q[42],normal_N=(q[23:25]*20).tolist(),
                clamped_s=q[22],force_N=(q[25:28]*20).tolist(),torque_Nm=q[28]*20,
                reaction_N=(-q[25:28]*20).tolist(),work_J=q[21],tong_m=d[:3].tolist(),axis_m=b[i,:3].tolist(),
                roll_rad=[d[R],b[i,R]],pan_s=b[i,PAN_T])
            self.event('jaw',**self.tool_data)
        self.tick+=1
        lib.heat(32,b,self.h,self.u,1)
        if self.wet_cells:self.exchange()
        if self.live:self.live.step()
        for i in np.flatnonzero(b[:,J]>0):
            d=b[i];sid=int(d[SUPPORT])
            support=self.names[sid] if sid>=0 else self.snames[-sid-1] if sid>=-10 else 'rack' if sid==-30 else 'floor'
            pair=(self.names[i],support)
            self.hits[pair]=(d[J],d[:3].tolist())
            if sid>0:self.contact_pairs.add(pair)
        for i in np.flatnonzero(b[:,TOOLJ]>0):
            d=b[i];pair=(self.names[i],self.names[int(d[TOUCH])])
            self.hits[pair]=(d[TOOLJ],d[:3].tolist());self.contact_pairs.add(pair)
        if self.flight:self.fly()
    def finish(self):
        if self.sensor:self.sensor.tick()
    def move(self,targets,seconds,fn=None):
        ids=[self.ix[n] for n in targets];b=self.b
        start=b[ids,:5].copy(); goal=start.copy()
        for j,p in enumerate(targets.values()):goal[j,:len(p)]=p
        count=round(seconds*20);b[ids,GRIP]=1.
        for j in range(1,count+1):
            t=j/count;b[ids,TX:TH+1]=start+(goal-start)*(t*t*(3-2*t))
            self.step()
            if fn:fn()
            self.finish()
    def wait(self,s,fn=None):
        for _ in range(round(s*20)):
            self.step()
            if fn:fn()
            self.finish()
    def release(self,names):
        for n in names:self.b[self.ix[n],GRIP]=0
    def carry(self,targets,hold=False,clear=.16):
        start={n:self.pose(n) for n in targets}
        height=max([1.16]+[p[2]+clear for p in [*start.values(),*targets.values()]])
        self.move({n:[*p[:2],height] for n,p in start.items()},.42)
        dist=max(np.linalg.norm(start[n][:2]-p[:2]) for n,p in targets.items())
        self.move({n:[*p[:2],height,*p[3:]] for n,p in targets.items()},max(.5,dist/1.18))
        self.move(targets,.46);self.wait(.17)
        if not hold:self.release(targets);self.wait(.19)
    def park(self,n):
        self.b[self.ix[n],TOUCH]=-1
        self.carry({n:[*self.home[n],0,0]})
    def temp(self,n,region):
        i=self.ix[n]
        if region=='Deposit_dressing':return float(self.coat_C[i,0])
        if region=='Deposit_cheese':return float(self.coat_C[i,1])
        if region.startswith('Deposit_'):return float(self.h[i,0])
        return float(self.h[i,{'FaceA':0,'FaceB':2}.get(region,1)])
    def wet_bread(self):
        out={}
        for n in self.bread:
            i=self.ix[n]
            m=self.coat_mass[i,0];uptake=self.bound[i]
            dry=self.b[i,INITIAL]
            # Estimate the water fraction of this mayo/vinegar emulsion at
            # 36 percent. Softening follows water in the accessible crust.
            water=dry*self.h[i,5:7]+.36*uptake
            out[n]=dict(attached_g=float(m.sum()*1000),bound_g=(1000*uptake).tolist(),
                free_g=(1000*(m-uptake)).tolist(),skin_water_g=(1000*water).tolist(),
                relative_crispness=np.exp(-water/(dry*.051)).tolist())
        return out
    def exchange(self):
        # Conduct through the wetted footprint. Estimate a 1.5 mm effective
        # film depth. Use the same face capacities as contact.cpp. No heating
        # shortcut runs once the salad is being dressed.
        for i,j in self.wet_cells:
            masses=self.coat_mass[i,j]
            cap=(3200 if j==0 else 2300)*(masses[0]+masses[1])
            if cap<=0:continue
            kind=self.b[i,KIND]
            if kind==1 and j==0:
                # Capillary uptake into open crumb, limited by remaining
                # pore volume and local wetness. Calibrations are estimates.
                cap_kg=self.b[i,INITIAL]*np.maximum(0.,.122-self.h[i,5:7])
                open_pores=np.maximum(0.,1-self.bound[i]/np.maximum(cap_kg,1.e-12))
                rate=.064*open_pores*np.clip(1+.018*(self.coat_C[i,j]-21),.5,2.)
                self.bound[i]+=np.minimum(np.maximum(0.,cap_kg-self.bound[i]),
                    (masses-self.bound[i])*(-np.expm1(-.05*rate)))
            face_cap=self.b[i,INITIAL]*{1:468.,2:462.4,3:1900.}[kind]
            for side,m in enumerate(masses):
                if not m:continue
                area=min(.003,m/1.5)
                q=.05*(110 if j==0 else 55)*area*(self.h[i,2*side]-self.coat_C[i,j])
                self.h[i,2*side]-=q/face_cap
                self.coat_C[i,j]+=q/cap
    def camera(self,name,p,w):
        if self.sensor:self.sensor.still(name,p,w)
    def mark(self,name):
        self.name=name;self.times[name]=self.tick;self.event('operation',name=name)
