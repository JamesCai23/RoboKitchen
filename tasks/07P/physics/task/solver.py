"""Force-controlled bench. Guided translational DOFs and angular collets.
PhysX owns kitchen and tap, the material integrator owns stock, cutters and water.
"""
from .produce import *
from math import exp
import functools
H=1/240
G=np.array([0.,0.,9.81])
A=np.arange(8);B=np.arange(20,36);P=np.arange(36,52)
ORIGIN=np.r_[A,A,[8,9,8,9],np.repeat([8,9],8),np.repeat([8,9],8)]
KINDS=['spear']*8+['wood']*8+['heel']*2+['tail']*2+['baton']*16+['peel']*16
TOOLS=['crossknife','ring','splitter']
N=55
CASES=['positive','grit','woody','uncut','unequal','blocked']
HOME=np.array([[.205,-.206,ZR],[.205,-.111,ZR+.043],[.205,-.014,ZR+.043]])
FEED_Z=1.062
STOP_PARK=.090
STOP_LIMIT_N=36.
PINS=angle(np.arange(8)+.5)
TIP=YS+L[8:]/2
def pin_tips(g,y):
    # In the open sectors of the blade, between adjacent radial knives.
    return np.column_stack([X[g]+.056+.010*np.cos(PINS),np.full(8,y),FEED_Z+.010*np.sin(PINS)])
def row(group):return np.r_[np.arange(4)+group*4,np.arange(8)+20+group*8]
def slots(g):return X[g]+np.arange(12)*.025-.145
def orient(p,q):
    v=p.copy()
    v[:,0]=p[:,0]*np.cos(q)-p[:,2]*np.sin(q)
    v[:,2]=p[:,2]*np.cos(q)+p[:,0]*np.sin(q)
    return v
def volume(p,f):
    a,b,c,d=p[f].transpose(1,0,2)
    return abs(np.einsum('ij,ij->',a,np.cross(b,c)+np.cross(c,d))/6)
@functools.lru_cache(None)
def stock():
    parts=[];m=[];names=[]
    for j,(i,kind) in enumerate(zip(ORIGIN,KINDS)):
        k=(j-20)%8
        p,c,f=flatten(surface(i,kind,k))
        parts.append((p,c,f))
        names.append(f"{kind}_{i:02d}_{k if j>=20 else 0}")
        # Integrate the actual azimuthal and axial material domain.
        lo,hi=-L[i]/2,L[i]/2
        if kind in ('heel','wood'):hi=lo;lo-=ROOT[i]
        if kind=='tail':lo=hi;hi+=TAIL[i-8]
        phi=angle(k) if j>=20 else 0
        span=TAU/8 if j>=20 else TAU
        y,t=grid(np.linspace(lo,hi,90),np.linspace(phi,phi+span,65))
        r=profile(i,y,t)[2]
        area=(r*r if kind!='peel' else (r+.00054)**2-r*r)*.5
        m.append(np.trapezoid(np.trapezoid(area,t[0],axis=1),y[:,0])*(945 if i<8 else 992))
    return parts,np.array(m+[.33,.213,.275]),names+TOOLS
def stats_bounds(parts):
    return np.array([[p.min(0),p.max(0)] for p,c,f in parts])
def limits(x):return np.sqrt((x*x).sum(-1))

class Tap:
    """CPU analogue of the angle-limited physical valve. Bounded torque and damping."""
    def __init__(self):self.angle=0.;self.speed=0.
    def step(self,cmd):
        f=np.clip(1.2*(cmd-self.angle)-.019*self.speed,-.23,.23)
        self.speed+=H*f/.000085
        self.angle=np.clip(self.angle+H*self.speed,0,1.256637)
        if self.angle in (0,1.256637):self.speed=0.
        return self.angle

class Bench:
    def __init__(self,case='positive',tap=None):
        self.case=case; self.tap=tap or Tap()
        self.geom,self.mass,self.names=stock()
        self.box=stats_bounds(self.geom)
        self.p=np.zeros((N,3));self.v=np.zeros_like(self.p)
        self.rot=np.zeros(N);self.omega=np.zeros(N)
        self.p[-3:]=HOME
        self.bottom=np.r_[self.box[:,0,2],0.,-.043,-.043]
        self.floor=np.full(N,ZR)
        self.parents=[np.where(ORIGIN==i)[0] for i in range(10)]
        for i,ids in enumerate(self.parents):
            self.bottom[ids]=self.bottom[ids].min()
            self.p[ids]=[XR[i],.407,ZR-self.bottom[ids[0]]]
        self.angle=0.;self.now=0;self.tick=0;self.events=[];self.samples=[]
        self.tool_target=0.;self.drive=None;self.joint=np.ones(12,dtype=bool)
        self.peeled=np.zeros(2);self.split=np.zeros(2);self.cutwork=np.zeros(16)
        self.stops=np.zeros(2)
        self.pin_y=np.full(2,STOP_PARK)
        self.pin_v=np.zeros(2)
        self.backing=np.zeros(2,bool)
        self.cradle=None
        self.contacts=[]; self.impacts=[]; self.fixture_log=[]
        self.seats=np.array([-.141,-.015])
        self.seat_z=np.full((2,2),ZR)
        self.seat_force=np.zeros((2,2))
        self.chuck=np.zeros(2)
        self.chuck_latch=np.zeros(2,bool)
        self.pickup=np.array([xyz(i,np.full(8,-L[i]/2),PINS,.62) for i in (8,9)])
        self.seat_bottom=np.empty((2,2,2))
        for g in range(2):
            for skin in range(2):
                pts=np.concatenate([self.geom[j][0][:670] for j in range(20+8*g,28+8*g)])
                if skin:
                    pts=np.concatenate([self.geom[j][0][:670] for j in range(36+8*g,44+8*g)])
                for k,y in enumerate(self.seats):
                    self.seat_bottom[g,skin,k]=pts[np.abs(pts[:,1]+YS-y)<.0045,2].min()
        self.seated=np.ones(N,bool)
        self.maxerr=0.;self.maxload=np.zeros(N);self.work=np.zeros(N)
        self.pool=np.zeros(2);self.drain=0.;self.water=0.;self.sink=0.
        self.runoff=np.zeros((64,10,7));self.air=np.zeros((64,10,7));self.spray=np.zeros((0,7))
        self.hit=np.zeros((10,12));self.film=np.zeros(52)
        self.grit=np.full((10,12),.004);self.washed=0.
        self.T=np.repeat((19.2+np.sin(ORIGIN)*.83)[:,None],12,axis=1)
        self.core=self.T.copy()-.7
        self.toolT=np.array([22.,22.,22.])
        self.zoneT=np.full(5,22.)
        self.wetT=np.full(52,15.)
        self.wall=np.zeros(52,dtype=int)
        self.dish=np.zeros(52,bool);self.free=np.zeros(52,bool)
        self.slide=np.zeros(N);self.imp=np.zeros(N)
        self.fx=np.zeros_like(self.p);self.normal=np.zeros(N)
        self.bite=0.;self.cut=None;self.lost=[];self.action='reset'
        self.state=[];self.phase=[];self.pairs={};self.closure=0.
        self.peak=0.;self.contactN=0.;self.checks={};self.dwell=0
        self.force_sum=np.zeros_like(self.p);self.peakrot=0.
        self.peakF=0.;self.loads=[]
        self.lastcut=0.; self.adhesive=0.
        self.ml0=self.mass[:52].sum()*1000
        self.ready=np.zeros(2,bool)
        self.raw=self.measure()
    def event(self,name,**data):
        self.events.append(dict(t=self.now*H,tick=self.tick,event=name,**data))
    def mesh(self,j):
        p,c,f=self.geom[j]
        if j>=36 and self.peeled[(j-36)//8]>0:
            p=peel_curve(ORIGIN[j],(j-36)%8,p,self.peeled[(j-36)//8])
        if self.rot[j]:p=orient(p,self.rot[j])
        return p+self.p[j],c,f
    def rebox(self,ids):
        for j in ids:
            p=self.mesh(j)[0]-self.p[j]
            self.box[j]=[p.min(0),p.max(0)]
            self.bottom[j]=p[:,2].min()
    def posbounds(self):
        return self.p[:52,None,:]+self.box
    def measure(self):
        box=self.posbounds(); resting=(np.abs(box[:,0,2]-ZB)<.00012)&(limits(self.v[:52])<.002)
        counts=[];lens=[];visible=[]
        for g in range(2):
            ok=resting&(box[:,0,0]>X[g]-.167)&(box[:,1,0]<X[g]+.167)&(box[:,0,1]>YB-.113)&(box[:,1,1]<YB+.113)
            s=A[ok[A]&~self.joint[:8]]
            b=B[ok[B]&(self.split[(B-20)//8]>=L[ORIGIN[B]]-1e-6)]
            counts.append([len(s),len(b)])
            visible.append(np.r_[s,b].tolist())
            if len(s) and len(b):
                lengths=box[:,1,1]-box[:,0,1]
                lens.append(np.max(np.abs(lengths[b,None]-lengths[s])))
        scrap=np.r_[np.arange(8,20),P]
        caught=(box[:,0,0]>1.082)&(box[:,1,0]<1.295)&(box[:,0,1]>-.545)&(box[:,1,1]<.074)&(np.abs(box[:,0,2]-ZD)<.00012)
        total=self.water+self.ml0+.48
        balance=total-(self.mass[:52].sum()*1000+self.sink+self.drain+self.pool.sum()+self.film.sum()+self.grit.sum()+self.washed+(self.air[:,:,6].sum()+self.runoff[:,:,6].sum()))
        return dict(spears=8,carrot_count=int(np.sum(self.joint[8:10]&self.joint[10:12])),
            min_rinse_ml=self.hit.sum(1).min(),woody_ends=int(sum(self.joint[:8])),
            peel_g=(self.mass[P].reshape(2,8).sum(1)*self.peeled/L[8:]).sum()*1000,
            joined_cuts=int(7*np.sum(self.split<L[8:]-1e-6)+np.sum(self.joint[8:])),
            baton_count=int(8*np.sum(self.split>=L[8:]-1e-6)),
            grit_g=self.grit.sum(),scrap_capture_pct=100*self.mass[scrap[caught[scrap]]].sum()/self.mass[scrap].sum(),
            max_length_error_mm=max(lens,default=1.)*1000,pool_a_ml=self.pool[0],pool_b_ml=self.pool[1],
            balance_error_g=abs(balance),counts=counts,contents=visible,
            delivered_g=[self.mass[np.array(v,dtype=int)].sum()*1000 for v in visible],
            scraps_g=self.mass[scrap[caught[scrap]]].sum()*1000,
            carried_ml=self.film.sum(),tap_ml=self.water,drain_ml=self.drain,sink_ml=self.sink,flight_ml=(self.air[:,:,6].sum()+self.runoff[:,:,6].sum()),
            speed_m_s=limits(self.v).max(),grit_removed_g=self.washed)
    def fluid(self):
        # Ten oscillating outlets on the kitchen tap. Integrate projected droplets through impact.
        a=self.angle
        q=91*max(0,min(1,(a-.028)/1.219))
        stream=0.;splash=0.
        if q or self.air[:,:,6].any():
            d=self.air[self.now%64]
            if q:
                t=self.now*H
                d[:,:3]=np.column_stack((XR,np.full(10,.403),np.full(10,1.193)))
                d[:,3]=.029*np.sin(t*71+np.arange(10)*2.7)
                # Fan sweep covers each end including the carrot shoulder.
                d[:,4]=(1-4*np.abs((t*1.61+np.arange(10)*.02)%1-.5))*1.35-.16
                d[:,5]=-1.58;d[:,6]=H*q/10
                self.water+=q*H
            ix,j=np.where(self.air[:,:,6]>0)
            d=self.air[ix,j]
            d[:,5]-=9.81*H
            d[:,:3]+=H*d[:,3:6]
            y=d[:,1]-.407
            x,z,r=profile_water(j,y)
            reach=(d[:,0]-XR[j]-x)**2+(d[:,2]-ZR+self.bottom[np.r_[A,[16,17]][j]]-z)**2
            hit=(reach<=r*r)&(y>=-L[j]/2-ROOT[j])&(y<=L[j]/2+np.r_[np.zeros(8),TAIL][j])
            for n in np.flatnonzero(hit):
                i=j[n];dose=d[n,6];splash+=dose
                h=min(11,max(0,int((y[n]/L[i]+.5)*12)))
                self.hit[i,h]+=dose
                clean=self.grit[i,h]*(1-exp(-dose*3.7))
                self.grit[i,h]-=clean;self.washed+=clean
                ids=self.parents[i]
                # Axial bins spread over the local wetted perimeter.
                if i<8:ids=ids[:1] if y[n]>=-L[i]/2 else ids[1:]
                elif y[n]<-L[i]/2:ids=ids[:1]
                elif y[n]>L[i]/2:ids=ids[1:2]
                else:ids=ids[2:]
                w=self.mass[ids];w=w/w.sum()
                self.film[ids]+=w*dose
                self.T[ids,h]+=(14.7-self.T[ids,h])*(1-np.exp(-dose*1.38))
                d[n,6]=0.
            low=d[:,2]<.731
            self.sink+=d[low,6].sum();d[low,6]=0.
            self.air[ix,j]=d
            self.spray=d[d[:,6]>0]
        # Capillary retention is broken by lift/impact. Drain to sink and basket slots.
        t=self.now*H
        if self.film.any():
            cap=self.mass[:52]*9+np.where(np.arange(52)<8,.194,.004)
            excess=np.maximum(0,self.film-cap)*(1-exp(-H*9))
            self.film-=excess
            if excess.sum()>1.e-8 and self.p[0,1]>.26:
                d=self.runoff[self.now%64]
                d[:,0]=XR+.007*np.sin(44*t+np.arange(10))
                d[:,1]=.403+.085*np.sin(12*t+np.arange(10)*.4)
                d[:,2]=ZR-.002
                d[:,3:5]=0.;d[:,5]=-.42
                d[:,6]=np.bincount(ORIGIN,excess)
            else:self.sink+=excess.sum()
        if self.runoff[:,:,6].any():
            d=self.runoff.reshape(-1,7)
            d[:,5]-=H*9.81
            d[:,2]+=H*d[:,5]
            out=d[:,2]<.733
            self.sink+=d[out,6].sum();d[out,6]=0.
        sinkout=min(self.sink,H*88*np.sqrt(self.sink/38))
        self.sink-=sinkout;self.drain+=sinkout
        out=self.pool*(1-exp(-H*5.5))
        if self.case=='blocked' and t>0:out[1]=0.
        self.pool-=out;self.drain+=out.sum()
        return q,splash,sinkout
    def heat(self):
        # Finite volume skin/core exchange and axial conduction. Handle film and air separately.
        T=self.T
        d=(T-self.core)*.004
        self.core+=d*.25
        T-=d
        T+=(22-T)*.00048
        dd=np.diff(T,axis=1)*.000052
        T[:,:-1]+=dd;T[:,1:]-=dd
        self.wetT+=(T.mean(1)-self.wetT)*.074
        self.toolT+=(22-self.toolT)*.001
        for zone,z in enumerate([ZR,ZB,ZB,ZD]):
            mask=(self.normal[:52]>0)&(self.floor[:52]==z)
            if z==ZB:mask&=(self.p[:52,0]<.694) if zone==1 else (self.p[:52,0]>.694)
            diff=(self.zoneT[zone]-T[mask])*.0007
            T[mask]+=diff
            self.zoneT[zone]-=np.sum(diff)*.00019
        self.zoneT[4]+=(14.7-self.zoneT[4])*min(.012,self.sink*.0001)
    def resistance(self,target):
        # Edge load based on actual engagement, opposing cutter motion. Work integrates forward slip.
        if self.cut is None:return 0.,None
        mode,g,ids=self.cut
        x,y,z=self.p[target]
        if mode=='cross':
            sep=self.p[ids]+self.box[ids,1]
            plane=self.p[ids,1]+np.where(ids<8,-L[ORIGIN[ids]]/2,np.where(ids<18,-1.,1.)*L[ORIGIN[ids]]/2)
            engaged=(np.abs(self.p[ids,0]-x)<.051)&(np.abs(plane-y)<.00155)&(sep[:,2]>=z)&(z>=ZR-.0001)&self.joint[ids if ids[0]<8 else ids-8]
            if not engaged.any():return 0.,None
            return (7.8 if ids[0]<8 else 17.)*engaged.sum(),engaged
        i=8+g;j=20+8*g
        if abs(x-self.p[j,0])>.002 or abs(z-self.p[j,2])>.002:return 0.,None
        if abs(y-self.p[j,1])>L[i]/2+.0005:return 0.,None
        return (5.4 if mode=='peel' else 22.4)*(1+.085*np.cos(76*y+i)),True
    def advance_pins(self):
        # Unloaded telescopic slide, damped acceleration servo with mechanical limits.
        # A latch on the guide takes axial reaction during feed.
        for g in range(2):
            goal=TIP[g] if self.backing[g] else STOP_PARK
            if self.pin_y[g]==goal and self.pin_v[g]==0:continue
            err=goal-self.pin_y[g]
            target=np.sign(err)*min(.45,np.sqrt(12*abs(err)))
            acc=max(-10.,min(10.,(target-self.pin_v[g])/H))
            self.pin_v[g]+=H*acc
            dy=H*self.pin_v[g]
            if abs(dy)>=abs(err) and dy*err>=0:
                dy=err; self.pin_v[g]=0.
            self.pin_y[g]+=dy
    def followers(self):
        # The two moving shoes are the lower jaws of the vertical collet.
        # A cam opens clearance under the measured cutter, including the peel curl.
        self.seat_force.fill(0.)
        target=np.full((2,2),ZR)
        if self.cradle is not None:
            g,idx=self.cradle
            j=20+8*g
            up=self.p[j,2]
            skin=(idx==53)&(self.seats>YS-L[g+8]/2+self.peeled[g])
            contact=up+self.seat_bottom[g,skin.astype(int),np.arange(2)]
            clearance=np.hypot(self.seats-self.p[idx,1],self.p[idx,0]-self.p[j,0])
            cam=np.clip((.055-clearance)/.020,0.,1.)
            handoff=self.chuck[g]>=1 and not self.backing[g]
            if not handoff:target[g]=np.maximum(ZR,contact-.079*cam)
            loaded=(cam==0)&(contact>ZR)&(not handoff)
            self.seat_force[g,loaded]=max(0.,self.fx[j:j+8,2].sum())/max(1,loaded.sum())
        self.seat_z+=np.clip(target-self.seat_z,-.004,.004)
    def chuck_pts(self,g):
        ids=B[8*g:8*g+8]
        q=self.chuck[g]
        if q==0:
            return np.column_stack([slots(g)[4:],np.full(8,-.191),np.full(8,ZR-.007)])
        pts=orient(self.pickup[g],self.rot[ids])+self.p[ids]
        # Retract axially before lowering the empty pickup bar below the table.
        pts[:,1]-=.023*min(1.,2*(1-q))
        pts[:,2]=ZR-.007+(pts[:,2]-ZR+.007)*min(1.,2*q)
        return pts
    def edge_pair(self,mode,g,items,engage,force,load):
        # Resolve the force on the stock BEFORE integrating velocity. While bonded
        # a whole section shares compression, and only its bottom bears on the board.
        if mode=='cross':
            groups=[]
            for j in items[engage]:
                if j<8:groups.append(np.array([j,j+8]))
                else:
                    family=self.parents[g+8]
                    groups.append(family[(family>=20)|self.joint[np.minimum(family-8,11)]])
            ids=np.concatenate(groups)
            loads=np.concatenate([-load/len(groups)*self.mass[s]/self.mass[s].sum() for s in groups])
            force[ids,2]+=loads
            return ids,loads,None
        ids=items[:8]
        m=self.mass[ids]
        loads=load*m/m.sum()
        force[ids,1]+=loads
        # Unilateral contact. Predict closing speed at each end pad after adding
        # blade force and collet drive. Ignore the sub-micron latch tolerance.
        gap=self.pin_y[g]-(self.p[ids,1]+L[8+g]/2)
        if not self.backing[g] or abs(self.pin_y[g]-TIP[g])>1.e-7:
            raise RuntimeError(('feed without a locked backstop',self.pin_y[g],gap))
        gap=np.where(np.abs(gap)<1.e-8,0.,gap)
        free=self.v[ids,1]+H*force[ids,1]/m
        stop=-np.minimum(STOP_LIMIT_N/8,m*np.maximum(0.,free-gap/H)/H)
        force[ids,1]+=stop
        return ids,loads,stop
    def fracture(self,idx,engage,load,old):
        mode,g,ids=self.cut
        step=max(0.,(old[2]-self.p[idx,2]) if mode=='cross' else
                 self.p[idx,1]-old[1]-H*self.v[ids[:8],1].mean())
        W=load*step
        self.bite+=W
        if mode=='cross':
            ji=ids if ids[0]<8 else ids-8
            self.cutwork[ji[engage]]+=W/engage.sum()
            for j in ids[engage]:
                u=j if j<8 else j-8
                self.T[j,0 if j<18 else -1]+=.0005*(self.toolT[0]-self.T[j,0 if j<18 else -1])
                if self.p[idx,2]<=ZR+.00026 and self.cutwork[u]>(.045 if j<8 else .31):
                    self.joint[u]=False
                    # Detached pieces settle on their own lowest vertex.
                    if j<8:
                        self.bottom[[j,j+8]]=self.box[[j,j+8],0,2]
                    else:
                        self.bottom[j]=self.box[j,0,2]
                        rest=self.parents[g+8]
                        rest=rest[(rest>=20)|self.joint[np.minimum(rest-8,11)]]
                        self.bottom[rest]=self.box[rest,0,2].min()
                    self.event('sever',part=self.names[j+8 if j<8 else j],work_J=self.cutwork[u],N=load,edge=self.p[idx].copy())
                    self.lastcut+=.021
        else:
            u=12+g+(2 if mode=='size' else 0)
            self.cutwork[u]+=W
            field=self.peeled if mode=='peel' else self.split
            j=20+8*g;length=L[8+g]
            front=np.clip(self.p[idx,1]-self.p[j,1]+length*.5,0,length)
            # toughness in joules per metre of feed
            field[g]=max(field[g],min(front,self.cutwork[u]/(4.6 if mode=='peel' else 19.)))
            h=min(11,int(front*12/length))
            self.T[j:j+8,h]+=.00085*(self.toolT[idx-52]-self.T[j:j+8,h])
            if field[g]>=length-1e-6 and field[g]-step<length and not self.ready[g] and not any(e['event']==mode and e.get('group')==g for e in self.events):
                self.event(mode,group=g,work_J=self.cutwork[u],N=load,edge=self.p[idx].copy())
                self.lastcut+=.018
        self.toolT[idx-52]+=W*.14/(self.mass[idx]*480)-.0004*(self.toolT[idx-52]-self.T[ids].mean())
        return W
    def integrate(self,ids,goal,qgoal):
        self.advance_pins()
        if self.chuck_latch.any() or self.chuck.any():
            self.chuck=np.clip(self.chuck+np.where(self.chuck_latch,H*2.,-H*2.),0.,1.)
        self.angle=self.tap.step(self.tool_target)
        q,splash,drained=self.fluid()
        p=self.p;v=self.v;mass=self.mass;f=self.fx;f.fill(0.)
        self.normal.fill(0.)
        self.lastcut=0.
        # Each collet is a translational actuator with a normal pair (mu=.55).
        # Kinematic constraints remove pitch and yaw. Roll is integrated under capped torque.
        if len(ids):
            acc=(goal-p[ids])*7100-v[ids]*145+G
            clamp=mass[ids]*52
            clamp[ids>=52]=70.
            f[ids]=mass[ids,None]*acc
            f[ids]*=np.minimum(1,clamp/np.maximum(1e-12,limits(f[ids])))[:,None]
            I=mass[ids]*.000112
            tau=np.clip(((qgoal-self.rot[ids])*2440-self.omega[ids]*83)*I,-.009,.009)
            self.omega[ids]+=H*tau/I
            self.rot[ids]+=H*self.omega[ids]
            self.peakrot=max(self.peakrot,np.abs(tau).max())
        force=f.copy()
        load=0.;W=0.;pair=None
        if self.cut is not None:
            mode,g,items=self.cut
            idx={'cross':52,'peel':53,'size':54}[mode]
            old=p[idx].copy()
            load,engage=self.resistance(idx)
            axis=2 if mode=='cross' else 1
            if load:
                sign=1 if axis==2 else -1
                # Coulomb edge law. The workpiece is backed by the board or an axial stop.
                capacity=max(0.,-sign*(force[idx,axis]-mass[idx]*G[axis]+v[idx,axis]*mass[idx]/H))
                load=min(load,capacity)
                force[idx,axis]+=sign*load
                if load:pair=self.edge_pair(mode,g,items,engage,force,load)
                self.peakF=max(self.peakF,load)
        if splash:
            force[np.r_[A,16,17],2]-=splash*.001*2.6/(10*H)
        v+=H*(force/mass[:,None]-G)
        prev=p.copy()
        p+=H*v
        # Unilateral normal impulse and wet sliding friction with no adhesion.
        gap=p[:,2]+self.bottom-self.floor
        touch=(gap<=0)&(v[:,2]<=0)
        # Projecting persistent gravity or actuator preload generates a support
        # impulse each solve. Only a newly closing gap can excite the board.
        impact=touch&~self.seated&(v[:,2]<-.053)
        self.seated=touch|((gap<1.e-7)&(v[:,2]<=1.e-6))
        if impact.any():
            for j in np.flatnonzero(impact):
                self.impacts.append(dict(tick=self.tick+1,substep=self.now%12,actor=int(j),
                    vz_m_s=v[j,2],impulse_Ns=-v[j,2]*mass[j],floor_m=self.floor[j]))
        J=-v[touch,2]*mass[touch]
        self.normal[touch]=J/H
        self.imp[touch]+=J
        self.slide[touch]+=limits(v[touch,:2])*H
        v[touch,:2]*=np.maximum(0,1-.35*J/np.maximum(1.e-12,mass[touch]*limits(v[touch,:2])))[:,None]
        v[touch,2]=0.
        p[touch,2]-=gap[touch]
        if load:W=self.fracture(idx,engage,load,old)
        if self.cut is not None:
            rec=dict(tick=self.tick+1,substep=self.now%12,mode=mode,tool=idx,axis=axis,
                     edge_m=p[idx].copy(),drive_N=f[idx,axis],edge_N=sign*load if load else 0.,
                     tool_support_N=self.normal[idx],impact=bool(impact[idx]),work_J=W)
            if pair is not None:
                stock_ids,bearing,stop=pair
                rec.update(ids=stock_ids,stock_N=bearing,board_N=self.normal[stock_ids].copy(),
                           collet_N=f[stock_ids].copy(),velocity=v[stock_ids,axis].copy())
                if stop is not None:
                    rec.update(stop_on_stock_N=stop,stock_on_stop_N=-stop,
                               pads_m=pin_tips(g,self.pin_y[g]),stop_limit_N=STOP_LIMIT_N,
                               stop_work_J=float(stop@(p[stock_ids,1]-prev[stock_ids,1])))
            self.contacts.append(rec)
        struck=np.where(impact)[0]
        sound=(self.normal[impact]*H).sum()
        if len(struck):
            for j in struck[struck<52]:
                if self.floor[j]==ZB and abs(p[j,1]-YB)<.12:
                    group=int(p[j,0]>.695)
                    loss=self.film[j]*.82
                    self.pool[group]+=loss;self.film[j]-=loss
        self.work+=(f*(p-prev)).sum(-1)
        if self.cradle is not None or (self.seat_z>ZR).any():self.followers()
        self.force_sum+=f/12
        self.maxload=np.maximum(self.maxload,limits(f))
        self.contactN=max(self.contactN,load)
        self.now+=1
        motion=(mass*limits(v)**2).sum()
        center=(p[:,0]*(limits(v)*mass)).sum()/max(.00001,(limits(v)*mass).sum())
        source=p[idx,0] if load else (np.average(p[struck,0],weights=self.normal[struck]) if len(struck) else center)
        self.sound.append((q,splash,drained,W,sound+self.lastcut,motion,source))
    def step(self,ids=(),goal=None,qgoal=None):
        ids=np.asarray(ids,dtype=int)
        if qgoal is None:qgoal=self.rot[ids].copy()
        self.sound=[];self.contactN=0.;self.imp.fill(0.);self.slide.fill(0.);self.force_sum.fill(0)
        for _ in range(12):self.integrate(ids,goal,qgoal)
        self.heat()
        m=self.measure()
        self.maxerr=max(self.maxerr,m['balance_error_g'])
        if self.action=='release' and m['speed_m_s']<.002 and not len(ids):self.dwell+=1
        self.tick+=1
        self.trace(m)
        return m
    def trace(self,m):
        self.fixture_log.append([*self.pin_y,*self.pin_v,*self.seat_z.ravel(),*self.seat_force.ravel()])
        self.state.append(np.column_stack([self.p,self.v,self.rot,self.omega,self.force_sum,self.normal,self.imp,self.slide,self.work]))
        self.phase.append(self.action)
        self.samples.append([self.angle,*self.peeled,*self.split,*self.pool,self.water,self.sink,self.drain,m['grit_g'],self.contactN,m['balance_error_g'],*self.cutwork])
    def result(self):
        return dict(case=self.case,reset=self.raw,checkpoints=self.checks,peak_balance_g=self.maxerr,substeps=self.now,
            stable_s=self.dwell/20,max_tracking_residual_m=self.peak,force_peak_N=self.maxload,
            reaction_peak_N=self.peakF,torque_peak_Nm=self.peakrot,drive_J=self.work,cut_J=self.cutwork,film_ml=self.film,
            wetting_ml=self.hit,stock_g=np.bincount(ORIGIN,self.mass[:52]*1000),piece_g=self.mass[:52]*1000,ids=self.names,
            events=self.events,impacts=self.impacts,tick=self.tick,origin=ORIGIN,core_C=self.core,skin_C=self.T)

def profile_water(i,y):
    u=y/L[i]+.5
    x=np.where(i<8,.00165*np.sin(5*u+i*1.74)+.0012*(u-.5),.00115*np.sin(5*u+i*1.45))
    z=np.where(i<8,.00063*np.cos(5*u+i*.9),.00069*np.sin(6*u+i))
    r=R[i]*taper(i,u)*np.where(i<8,(1.03-.19*u+.045*np.sin(9*u+2*i)+.021*np.sin(28*u+i))*(np.sqrt(np.clip((1-u)*6.7,0,1))*.98+.02),
        (1.01-.228*u+.025*np.sin(9*u+i)+.009*np.sin(51*u+i))*np.maximum(.03,1-.90*np.maximum(0,(u-1)*L[i]/TAIL[np.maximum(0,i-8)])**1.4)
        *np.sqrt(np.clip(1-.95*(np.minimum(u,0)*L[i]/ROOT[i])**2,0,1)))
    return x,z,r
