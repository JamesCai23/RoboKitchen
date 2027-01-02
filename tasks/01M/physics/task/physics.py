"""Continuous coupled physics. No operation state or case arguments enter the solver."""
from .model import *
from .drops import Parcels
from collections import deque
from math import sqrt,hypot
import json
AREA=.821*.5445
G=9.81
AREA_ML=AREA*1e6
# Inlet well down to the upper grid. Drains below this section are out of domain.
WELL_DEPTH=RECESS+.02578
WELL_ML=pi*THROAT**2*WELL_DEPTH*1e6
TICK=.05
FLOW=61.
def clamp(x,a=0.,b=1.):
    return max(a,min(b,x))
def limit(v,cap):
    return v*min(1,cap/sqrt(float(v@v)+1.e-30))
def compress(load,region):
    return min(.0025,load/(520 if region=='cap' else 1710))
def valve(q):
    return FLOW*clamp((q-.045)/.78)
# Integrate the actual square holes clipped to the inner bead. Material coordinates, SI.
du=.000125
_t=np.arange(-SCREEN+du/2,SCREEN,du)
_t=_t[abs(_t-np.rint(_t/PITCH)*PITCH)>WIRE]
_x,_y=np.meshgrid(_t,_t)
SCREEN_AREA=du**2*np.count_nonzero(_x**2+_y**2<SCREEN**2)
# Sparse quadrature of the same holes for the moving cover.
_u=(np.arange(-11,11)+.5)*PITCH
_x,_y=np.meshgrid(_u,_u)
HOLES=np.stack([_x,_y],-1)[_x**2+_y**2<SCREEN**2]
EDGE_HOLES=HOLES[np.linalg.norm(HOLES,axis=1)>=.0295]
def opening(offset,vertical,cosine,xy=None,basis=None):
    if offset>.065 or vertical>.0076 or cosine<=0:return 1.
    if xy is None:xy=[offset,0]
    # Reject only holes guaranteed entirely within the lobed pad's core.
    core=max(0,.03030-offset)
    if core>.0295:
        query=EDGE_HOLES
    else:query=HOLES
    p=query-xy
    if basis is not None:p=p@basis
    a=np.arctan2(p[:,1],p[:,0])
    cover=1-np.count_nonzero((p*p).sum(1)>=contour(a)**2)/len(HOLES)
    return 1-.991*cover*clamp(cosine)*clamp(1-max(0,vertical-.0006)/.007)

def path(h,lift,free,offset=0.,tilt=0.):
    # The matching seat and flange set a real upstream sill. Clearance opens
    # a second path below the flange. Sub-contact tolerances do not leak.
    throat=pi*THROAT**2
    sill=max(0.,ROLL-RECESS+max(0.,lift-LIP_R*tilt))
    head=max(0.,h-sill)
    fall=max(0.,h+RECESS+.02578-lift)
    active=SCREEN_AREA*clamp(free)
    rim=2*pi*LIP_R
    screen_capacity=.62*active*sqrt(2*G*fall)
    over=min(1.69*rim*head**1.5,screen_capacity)
    # Concentric lift gives annular clearance. For a displaced basket use
    # exposed throat area from circle intersection, never lateral error as head.
    uncovered=0.
    r=THROAT;R=LIP_R+ROLL/2
    if offset>=r+R:uncovered=throat
    elif offset>R-r:
        ca=(offset**2+r*r-R*R)/(2*offset*r)
        cb=(offset**2+R*R-r*r)/(2*offset*R)
        uncovered=throat-r*r*np.arccos(clamp(ca,-1,1))-R*R*np.arccos(clamp(cb,-1,1))+offset*r*sqrt(max(0,1-ca*ca))
    bypass=min(throat,uncovered+2*pi*r*max(0,lift-.00001))
    H=max(0,h)
    under=.62*bypass*sqrt(2*G*(H+RECESS))
    supply=1.69*2*pi*.058*H**1.5
    q=min(supply,over*(1-uncovered/throat)+under,.62*throat*sqrt(2*G*(H+RECESS+.02578)))
    # Reduced order fill of inlet above the screen. Invert the orifice law
    # for the inner head, with free-draining transit when the grid is out.
    inner=fall if not active else min(fall,(over/(.62*active))**2/(2*G))
    seated=clamp(1-bypass/throat)
    fill=seated*clamp(inner/WELL_DEPTH)
    return dict(inner_head_m=inner,fill=fill,sill_m=sill,head_m=head,screen_m2=active,bypass_m2=bypass,
                rim_capacity_ml_s=over*1e6,under_capacity_ml_s=under*1e6,flow_ml_s=q*1e6)
def discharge(h,gap,free):
    return path(h,gap,free)['flow_ml_s']
def pad_contact(region,load):
    return dict(load_N=load,compression_m=compress(load,region),pressure_Pa=load/(90e-6 if region=='cap' else 42e-6))
class Sink:
    def __init__(self,dt=None,model_xml=None):
        self.m,self.d=start((ROOT/'sink.xml').read_text() if model_xml is None else model_xml)
        if dt:self.m.opt.timestep=dt
        self.dt=self.m.opt.timestep; self.steps=round(TICK/self.dt)
        assert abs(self.steps*self.dt-TICK)<1e-12
        self.tick=0
        self.bodies={self.m.body(i).name:i for i in range(self.m.nbody)}
        self.bn=[self.m.body(i).name for i in range(self.m.nbody)]
        self.gnames=[self.m.geom(i).name for i in range(self.m.ngeom)]
        self.ids=np.array([self.bodies[n] for n in names])
        with np.load(ROOT/'quadrature.npz') as f:
            self.food={n:{k:f[n+'_'+k] for k in ('com','inertia','mass','points','vol','cap','stem')}for n in names}
        self.mass=self.m.body_mass[self.ids]
        nn=max(len(a['points'])for a in self.food.values())
        self.samples=np.zeros((8,nn,3)); self.weights=np.zeros((8,nn))
        for i,n in enumerate(names):
            a=self.food[n]; k=len(a['points'])
            self.samples[i,:k]=a['points']-a['com'];self.weights[i,:k]=a['vol']
        self.sample_radius = np.linalg.norm(self.samples, axis=2).max(axis=1) + 1e-10
        self.total_volume=self.weights.sum(1)
        self.compartment=[(sl,self.weights[:,sl].sum(1)) for sl in (slice(0,360),slice(360,None))]
        self.mean_inertia=self.m.body_inertia.mean(1)
        self.frac=np.zeros(8); self.immersed=np.zeros((8,2))
        self.h=.032;self.well=WELL_ML
        self.displaced=0.
        self.film=np.tile([.20,.08],(8,1))
        self.temps=np.tile([17.,16.4,16.9,17.5,16.8,17.55,16.7],(8,1))
        self.temp=dict(Basin=18.,Basket=16.6,Colander=22.,Tap=21.,Cup=22.,Water=16.7,Plug=16.7,Jet=15.,Faucet=17.,Rails=22.,world=22.)
        self.capacity=dict(Basin=7100,Basket=45.,Colander=138.,Cup=324.,Tap=55.,Plug=44.,Faucet=900.,Rails=300.)
        self.patch=np.zeros((8,6));self.damage=np.zeros(8);self.squeeze=np.zeros(8);self.flex=np.zeros(8)
        self.support=np.zeros(8);self.load=np.zeros(8);self.heat_J={}
        self.rates=np.zeros(8)
        self.inflow=valve(self.d.qpos[0])
        self.impact=self.inflow
        self.parcels=Parcels(self.h,self.impact)
        self.wave=self.impact/FLOW
        self.lost=0.
        self.flight=deque([self.inflow]*round(.21/self.dt))
        self.jetlen=len(self.flight)
        self.hardware_wet=dict(Basket=1.,Colander=0.)
        self.empty_logs()
        self.buoyancy()
        self.water=AREA_ML*self.h+self.well-self.displaced
        self.starting=self.water+self.film.sum()+sum(self.flight)*self.dt
        self.across_sill=self.pool=self.evaporated=self.runoff=self.supply=self.drained=self.overflow=self.counter=0.
        self.drip=0.
        self.gap,self.free,self.plocal=self.outlet()
        self.q=self.flow()
        self.initial_q=self.q
        self.contacts()
    def empty_logs(self):
        self.events={};self.steps_log=[];self.flux=[];self.drive=[];self.work=0.;self.max_pen=0.;self.work_abs=0.;self.contact_step=0
    def outlet(self):
        b=self.bodies['Basket'];p=self.bodies['Plug']
        x=self.d.xpos[b]-SEAT;R=self.d.xmat[b].reshape(3,3)
        gap=max(hypot(*x[:2]),abs(x[2])+.052*sqrt(max(0,1-R[2,2]**2)),.052*(1-R[2,2]))
        rel=R.T@(self.d.xpos[p]-self.d.xpos[b])
        orientation=R.T@self.d.xmat[p].reshape(3,3)
        self.seat_state=(x[2],hypot(*x[:2]),sqrt(max(0,1-R[2,2]**2)))
        return gap,opening(hypot(*rel[:2]),rel[2]-MAT_Z,orientation[2,2],rel[:2],orientation[:2,:2]),rel
    def flow(self):
        z,off,slope=self.seat_state
        self.hydraulic=path(self.h,z,self.free,off,slope)
        return self.hydraulic['flow_ml_s']
    def buoyancy(self):
        d=self.d;ids=self.ids
        R=d.xmat[ids].reshape(-1,3,3)
        com=d.xipos[ids]
        # The farthest material sample bounds the entire quadrature in any
        # orientation. A dry batch contributes exactly zero volume and moment.
        if np.all(com[:, 2] - self.sample_radius > D[2] + self.h + .001):
            V = np.zeros(len(ids))
            mom = np.zeros_like(com)
            self.displaced = 0.
            self.frac.fill(0.)
            self.immersed.fill(0.)
        else:
            z=com[:,2,None]+(self.samples@R[:,2,:,None])[:,:,0]
            f=np.clip((D[2]+self.h+.001-z)*500,0,1)
            f[(np.abs(com[:,0]-.72)>.41)|(com[:,1]<.005)|(com[:,1]>.55)]=0.
            w=f*self.weights
            V=w.sum(1);self.displaced=V.sum()*1e6
            self.frac=V/self.total_volume
            for j,(s,total) in enumerate(self.compartment):
                self.immersed[:,j]=w[:,s].sum(1)/total
            # Archimedes force through centre of displaced volume and viscous drag.
            mom=(R@(w[:,None,:]@self.samples).transpose(0,2,1))[:,:,0]
        volforce=V*998*G
        vel=d.cvel[ids]
        ext=d.xfrc_applied
        ext[ids,:3]=-vel[:,3:]*(.001+.38*self.frac[:,None])
        ext[ids,2]+=volforce-self.film.sum(1)*.001*G
        ext[ids,3:]=-vel[:,:3]*(2.e-7+8e-5*self.frac[:,None])
        ext[ids,3]+=mom[:,1]*998*G
        ext[ids,4]-=mom[:,0]*998*G
        # Screen and rolled edges displace steel volume. Wet mat is saturated.
        for n,v in [('Basket',11.4),('Plug',10.8)]:
            k=self.bodies[n]; z=d.xipos[k,2]
            sub=clamp((D[2]+self.h-z+.008)/.016) if abs(d.xipos[k,0]-.72)<.41 else 0
            # Once inner water subsides, only wetted exterior metal and grid
            # filaments displace wash water.
            if n=='Basket':sub*=.35+.65*self.well/WELL_ML
            self.displaced+=v*sub
            ext[k,2]+=v*.001*G*sub
            ext[k,:3]-=sub*.1*d.cvel[k,3:]
    def apply(self,cmd,u):
        d=self.d
        if not cmd:return
        b=cmd['body'];k=self.bodies[b]
        if b=='Tap':
            q,v=d.qpos[0],d.qvel[0]
            tau=clamp(1.55*(cmd['angle']-q)-.034*v,-.14,.14)
            d.qfrc_applied[0]=tau
            dw=tau*v*self.dt
            self.drive.append([tau,v,dw])
        else:
            # Bounded external wrench. Targets are COM references, not simulated transforms.
            x=cmd['x0']*(1-u)+cmd['x1']*u
            r=cmd['r0']*Rotation.from_rotvec(cmd['delta']*u)
            err=(r*Rotation.from_matrix(d.xmat[k].reshape(3,3),assume_valid=True).inv()).as_rotvec()
            v=d.cvel[k];m=self.m.body_mass[k]
            w=cmd['omega']; acc=(x-d.xipos[k])*3600+(cmd['v']-v[3:])*110
            acc[2]+=G
            f=limit(m*acc,3.8 if b=='Basket' else .68)
            torque=limit(self.mean_inertia[k]*(err*2700+90*(w-v[:3])),.083 if b=='Basket' else .006)
            d.xfrc_applied[k,:3]+=f;d.xfrc_applied[k,3:]+=torque
            dw=(f@v[3:]+torque@v[:3])*self.dt
            self.drive.append([*f,*torque,dw])
            if b in names:
                i=names.index(b)
                self.load[i]=sqrt(f@f)
        self.work+=dw;self.work_abs+=abs(dw)
    def contacts(self):
        d=self.d;c=d.contact
        if not d.ncon:return
        # Sum substep normal and tangential impulses by physical pair in elliptic cone.
        addr=c.efc_address
        ok=addr>=0
        if not ok.any():return
        ef=d.efc_force
        normal=ef[addr]*ok
        tang=np.hypot(ef[addr+1],ef[addr+2])*ok
        a,b=self.m.geom_bodyid[c.geom].T
        key=np.minimum(a,b)*self.m.nbody+np.maximum(a,b)
        self.max_pen=max(self.max_pen,-float(c.dist.min()))
        for key0 in np.unique(key):
            idx=np.flatnonzero(key==key0)
            j=idx[normal[idx].argmax()]
            A,B=self.bn[a[j]],self.bn[b[j]]
            total=normal[idx].sum()
            rec=self.events.setdefault('|'.join(sorted((A,B))),dict(normal_Ns=0.,sliding_Ns=0.,peak_N=0.,first=self.contact_step))
            rec['normal_Ns']+=total*self.m.opt.timestep
            rec['sliding_Ns']+=tang[idx].sum()*self.m.opt.timestep
            rec['last']=self.contact_step
            if total>=rec['peak_N']:
                # Store contact point and inward normal in the tissue rest frame at peak load.
                for body,sign in ((A,-1),(B,1)):
                    if body not in names:continue
                    k=self.bodies[body];R=d.xmat[k].reshape(3,3)
                    rec[body]=dict(local=(R.T@(c.pos[j]-d.xpos[k])).tolist(),inward=(R.T@(sign*c.frame[j,:3])).tolist(),depth_m=max(0.,-c.dist[j]))
                rec.update(peak_N=total,point=c.pos[j].tolist(),geoms=[self.gnames[g] for g in c.geom[j]],normal=c.frame[j,:3].tolist(),peak_at=self.contact_step)
            if 'Colander' in (A,B) and (A in names or B in names):
                self.support[names.index(B if A=='Colander' else A)]+=total*self.m.opt.timestep
    def fluid(self):
        dt=self.dt
        self.inflow=valve(self.d.qpos[0])
        self.impact=self.flight.popleft();self.flight.append(self.inflow)
        self.supply+=self.inflow*dt
        self.gap,self.free,self.plocal=self.outlet()
        self.q=min(self.water/dt+self.impact,self.flow())
        # Distinguish flow entering the throat from downstream effluent.
        # Volume crossing the crest does not disappear when the socket drains.
        self.across_sill+=self.q*dt
        capacity=max(self.hydraulic['fill']*WELL_ML,min(WELL_ML,self.q*.065))
        uptake=min(self.q*dt,(capacity-self.well)*min(1,dt/.08))
        self.well+=uptake
        self.drained+=self.q*dt-uptake
        self.flux.append([self.inflow,self.impact,self.q,self.q-uptake/dt])
        self.water+=(self.impact-self.q)*dt+uptake
        extra=max(0.,self.water+self.displaced-self.well-AREA_ML*.181)
        self.overflow+=extra;self.water-=extra
        self.h=max(0,(self.water+self.displaced-self.well)/AREA_ML)
    def wet_heat(self):
        dt=TICK
        wet=self.immersed
        gain=np.maximum(np.array([.41,.15])-self.film,0)*wet*dt*3
        gain*=min(1,self.water/(gain.sum()+1e-12))
        shed=np.maximum(self.film-[.027,.014],0)*(1-wet)*dt*1.23
        evap=np.minimum(self.film-shed,(1-wet)*dt*.00017)
        self.film+=gain-shed-evap
        self.evaporated+=evap.sum()
        p=self.d.xipos[self.ids]
        dr=shed.sum(1)
        self.rates=dr/dt
        col=(np.linalg.norm(p[:,:2]-C[:2],axis=1)<.112)&(p[:,2]>C[2])
        bath=(abs(p[:,0]-.72)<.41)&(abs(p[:,1]-.277)<.27)
        self.hardware_wet['Colander']=min(1,self.hardware_wet['Colander']*.998+dr[col].sum()*5)
        self.hardware_wet['Basket']=max(self.hardware_wet['Basket']*.997,clamp((D[2]+self.h-self.d.body('Basket').xipos[2])/.01))
        self.pool+=dr[col].sum()
        self.drip=min(self.pool/dt,12*self.pool)
        self.pool-=self.drip*dt
        self.runoff+=self.drip*dt
        self.counter+=dr[~col&~bath].sum()
        self.water+=self.drip*dt+dr[~col&bath].sum()-gain.sum()
        t=self.temps; env=self.temp
        cap=self.mass[:,None]*3700*np.array([.071,.655,.085,.112,.042,.035])[None,:]
        delta=np.zeros_like(t[:,:6])
        for i,j,K in [(0,1,.46),(1,2,.19),(2,4,.075),(1,4,.066),(4,3,.104),(3,5,.081)]:
            heat=K*(t[:,i]-t[:,j])*dt
            delta[:,i]-=heat;delta[:,j]+=heat
        sat=wet[:,[0,0,0,1,1,1]]
        exposed=np.array([.0026,0,.0009,.00062,0,.00024])
        bath_heat=(env['Water']-t[:,:6])*sat*exposed*194*dt
        air_heat=(22.-t[:,:6])*(1-sat)*exposed*8.5*dt
        delta+=bath_heat+air_heat
        delta[:,[0,3]]-=evap*2260.
        # Water retained on skin exchanges heat with tissue and incoming water.
        filmcap=self.film.sum(1)*4.18
        flux=.12*(t[:,0]-t[:,6])*dt
        t[:,6]+=(flux+gain.sum(1)*4.18*(env['Water']-t[:,6]))/filmcap
        delta[:,0]-=flux
        qbath=-bath_heat.sum()+self.impact*4.18*(15-env['Water'])*dt
        for name,K in [('Basin',53*clamp(self.h/.002)),('Basket',2.5*clamp((D[2]+self.h-self.d.body('Basket').xipos[2])/.01)),('Plug',.7*clamp((D[2]+self.h-self.d.body('Plug').xipos[2])/.01))]:
            q=K*(env['Water']-env[name])*dt
            env[name]+=q/self.capacity[name];qbath-=q
        env['Water']+=qbath/max(42,self.water*4.18)
        for k,c in self.capacity.items():
            env[k]+=(22.-env[k])*.22*dt/c
        env['Faucet']+=(15.-env['Faucet'])*self.inflow*.43*dt/900
        env['Tap']+=(env['Faucet']-env['Tap'])*.05*dt
        for pair,e in self.events.items():
            a,b=pair.split('|')
            K=min(.09,3*e['normal_Ns'])
            if a in names or b in names:
                if a in names:a,b=b,a
                if a in names:continue
                i=names.index(b)
                j=5 if any('stem' in g for g in e['geoms']) else 0
                q=K*(env[a]-t[i,j])*dt
                delta[i,j]+=q
                if a in self.capacity:env[a]-=q/self.capacity[a]
            elif a in self.capacity and b in self.capacity:
                q=K*(env[a]-env[b])*dt
                env[a]-=q/self.capacity[a];env[b]+=q/self.capacity[b]
        t[:,:6]+=delta/cap
        self.heat_J=dict(net_tissue=delta.sum(1),water_to_tissue=bath_heat.sum(1),air_to_tissue=air_heat.sum(1),
            latent=evap.sum(1)*2260,skin_to_film=flux,bath_net=qbath,
            tools_contact=(delta.sum(1)-bath_heat.sum(1)-air_heat.sum(1)+evap.sum(1)*2260+flux))

        # Soft-contact depth is already implicit in the normal solve. Indent
        # along that normal only as far as measured compliance allows.
        self.flex=self.load*.00019
        for i,n in enumerate(names):
            e=max((e for e in self.events.values() if n in e),key=lambda e:e['peak_N'],default=None)
            self.squeeze[i]*=.22
            if not e:continue
            region='stem' if n+'_stem' in e['geoms'] else 'cap'
            stroke=min(compress(e['peak_N'],region),e[n]['depth_m'])
            if stroke>=self.squeeze[i]:
                self.squeeze[i]=stroke
                self.patch[i]=e[n]['local']+e[n]['inward']
            self.damage[i]=min(1,self.damage[i]+max(0.,stroke-.00145)*dt*160)
    def advance(self):
        mj.mj_step(self.m,self.d)
        self.contacts()
    def refresh(self):
        mj.mj_forward(self.m,self.d)
    def step(self,cmd=None):
        self.empty_logs();self.support.fill(0);self.load.fill(0)
        self.refined=[]
        for j in range(self.steps):
            self.contact_step=j
            self.d.xfrc_applied.fill(0);self.d.qfrc_applied.fill(0)
            self.buoyancy();self.apply(cmd,(j+.5)/self.steps)
            if cmd:
                b=cmd['body']
                k=self.bodies[b]
                point=self.d.xpos[k] if b=='Tap' else self.d.xipos[k]
                self.steps_log.append([float(self.d.time),*point,*self.drive[-1]])
            plug=self.d.xipos[self.bodies['Plug']]
            near=abs(plug[0]-U[0])<.10 and plug[2]<U[2]+.10
            refine=near and (self.d.cvel[self.bodies['Plug']]@self.d.cvel[self.bodies['Plug']]>0.01)
            if refine:
                self.refined.append(j)
                self.m.opt.timestep=self.dt/4
                for j2 in range(4):
                    self.contact_step=j+j2/4
                    self.advance()
                self.m.opt.timestep=self.dt
            else:
                self.advance()
            self.fluid()
        self.refresh()
        excitation=self.impact/FLOW+self.q/2600+np.linalg.norm(self.d.cvel[self.ids,3:],axis=1)@self.frac
        # Refresh endpoint geometry after mj_forward. The hydraulic flux used the preceding substep.
        self.gap,self.free,self.plocal=self.outlet()
        self.wave=clamp(self.wave*.935+excitation*.065)
        if ('Plug|world' in self.events or 'Basin|Plug' in self.events or
            self.d.body('Plug').xpos[2]<D[2]-.08):
            self.lost=float(self.m.body_mass[self.bodies['Plug']])*1000
        self.wet_heat();self.tick+=1
        self.h=max(0,(self.water+self.displaced-self.well)/AREA_ML)
        self.q=self.flow()
        self.parcels.advance(TICK,self.h,self.flux,self.drip)
        return self.read()
    def read(self):
        d=self.d
        p=d.xipos[self.ids];v=d.cvel[self.ids]
        in_sink=(abs(p[:,0]-.72)<.4105)&(p[:,1]>.0045)&(p[:,1]<.549)&(p[:,2]<.91)
        col=(np.linalg.norm(p[:,:2]-C[:2],axis=1)<.098)&(p[:,2]>C[2]+.009)&(p[:,2]<C[2]+.066)&(self.support>.0004)
        loc=d.body('Plug').xpos-U
        axis=d.body('Plug').xmat.reshape(3,3)[:,2]
        lip=loc[2]+.0317*sqrt(max(0,1-axis[2]**2))+.00288*abs(axis[2])
        waste=hypot(*loc[:2])<.069 and .009<loc[2] and lip<.067 and 'Cup|Plug' in self.events
        debris=hypot(*self.plocal[:2])<.041 and -.03<self.plocal[2]<.002
        mat_g=float(self.m.body_mass[self.bodies['Plug']])*1000
        lift=d.body('Basket').xpos[2]-SEAT[2]
        residual=self.starting+self.supply-(self.water+self.pool+self.film.sum()+self.drained+self.overflow+self.evaporated+self.counter+sum(self.flight)*self.dt)
        return dict(inflow_ml_s=self.inflow,drain_ml_s=self.q,initial_drain_ml_s=self.initial_q,
                    sink_mushrooms=int(in_sink.sum()),colander_count=int(col.sum()),colander_ids=[n for n,b in zip(names,col) if b],
                    debris_g=mat_g if debris else 0.,waste_g=mat_g if waste else 0.,
                    lost_scraps_g=self.lost,
                    basket_lift_mm=lift*1000,basket_gap_mm=self.gap*1000,screen_fraction=self.free,
                    sink_depth_mm=self.h*1000,overflow_ml=self.overflow,colander_pool_ml=self.pool,
                    wave_activity=self.wave,displaced_ml=self.displaced,well_capacity_ml=WELL_ML,well_filled_ml=self.well,steel_wet=self.hardware_wet,bath_ml=self.water,hydraulic=self.hydraulic,crossed_ml=self.across_sill,drained_ml=self.drained,input_ml=self.supply,runoff_ml=self.runoff,
                    evap_ml=self.evaporated,counter_ml=self.counter,residual_ml=residual,impact_ml_s=self.impact,
                    film_ml=self.film.sum(),max_speed_m_s=np.linalg.norm(d.cvel[:,3:],axis=1).max(),
                    max_spin_rad_s=np.linalg.norm(d.cvel[:,:3],axis=1).max(),max_penetration_m=self.max_pen)
