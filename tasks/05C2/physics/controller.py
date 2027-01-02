"""Contact dynamics, material state and geometry for the potato salad station."""
import os, sys, time, wave, json
from pathlib import Path
import numpy as np
from payload.task import evidence
from payload.task.recipe import *
from payload.task.forms import rot, tuber, revolve, scatter

SALT, PAD = JUG+1, JUG+2
# floor, inner radius at bottom and rim, height. All force and mesh code share this profile.
DISHES = [(MIX,.089,.131,.111),(SERVE,.080,.126,.078),(SIDE,.051,.092,.047)]
PROFILE = [(0.,-.0016),(.011,-.001),(.023,.0012),(.033,.005),(.040,.010),
           (.040,.0113),(.039,.0117),(.032,.0065),(.022,.0026),(.011,.00055),(0.,0.)]
HEAD = revolve(PROFILE,96,[1,.89,1])
def handle():
    # Raised shank on the back of the spoon, joined to its lip.
    t=np.linspace(0.,1.,50)[:,None]
    a=np.arange(20)[None,:]*np.pi/10
    width=.005+.004*t**5
    q=np.stack(np.broadcast_arrays(width*np.cos(a),.0335+.119*t-.002*np.sin(a),
        .010+.139*t+.002*np.sin(a)),axis=-1).reshape(-1,3)
    return q,revolve([(1.,z) for z in range(50)],20)[1]
HANDLE=handle()
# Sample both sheets and sides of the rim, avoiding a sparse test at the lip.
def probes():
    rings=[]
    for a,b in zip(PROFILE,PROFILE[1:]):
        rings.extend(np.linspace(a,b,int(np.ceil(np.linalg.norm(np.subtract(a,b))/.0028)),endpoint=False))
    return np.vstack([revolve(rings,72,[1,.89,1])[0],HANDLE[0][::4]])
PROBES=probes()
GRAIN_MASS=GRAM['salt']/48
def matrices(angles):
    c,d,e=np.cos(angles.T)
    a,b,f=np.sin(angles.T)
    return np.stack([d*e,a*b*e-c*f,c*b*e+a*f,d*f,a*b*f+c*e,c*b*f-a*e,-b,a*d,c*d],1).reshape(-1,3,3)

class Salad63(Salad):
    def __init__(self,*args):
        super().__init__(*args)
        # Clear space under the raised basket for the salt scoop.
        self.orig[:BASKET+1,2]+=.080
        self.orig[SPOON]=[-.451,-1.691,.917]
        self.orig=np.vstack([self.orig, POT+[-.271,-.014,-.035], MIX+[-.16,.103,.289]])
        self.p=self.orig.copy()
        self.aim=self.orig.copy()
        self.names+=['salt_boat','vacuum_pad']
        self.mass=np.r_[self.mass,.045,.069]
        self.hold=np.r_[self.hold,True,True]
        self.limits=np.r_[self.limits,6.,9.]
        self.force=np.zeros_like(self.p)
        self.load=np.zeros_like(self.p)
        self.v=np.zeros_like(self.p)
        self.maxforce=np.zeros(len(self.p))
        self.totalwork=self.maxforce.copy()
        self.payload_g=np.zeros(len(self.p))
        self.incoming=np.zeros_like(self.p)
        self.pad_target=None
        self.seal=None
        self.pad_force=np.zeros(3)
        self.pad_point=np.zeros(3)
        self.lip=np.zeros(3)
        self.pad_peak=0.
        self.vacuum=False
        self.pad_work=0.
        self.tare_work=0.
        self.salt_angle=self.salt_speed=self.salt_goal=0.
        pos=np.stack(np.meshgrid(np.linspace(-.011,.009,6),np.linspace(-.006,.006,4),[.002,.0058]),-1).reshape(-1,3)
        self.grain=pos+np.random.default_rng(305).uniform(-.00043,.00043,pos.shape)
        self.grain_v=np.zeros_like(self.grain)
        self.in_boat=np.ones(len(pos),bool)
        self.flying=np.zeros(len(pos),bool)
        self.dissolved=0.
        self.brine_impact=np.zeros(3)
        self.salt_eject=np.zeros(3)
        self.salt_uptake=np.zeros(N)
        self.salt_film=np.zeros(N)
        self.flesh_surface=self.core.copy()
        self.coating_T=np.full(N,19.)
        self.sp_peak=np.zeros(N)
        self.sp_gap=np.full(N,np.inf)
        self.sp_J=np.zeros((N,3))
        self.contact_total=np.zeros(N)
        self.slip_m=np.zeros(N)
        self.tick_slip=np.zeros(N)
        self.tick_rub=np.zeros(N)
        self.pair_slide=np.zeros((N,N))
        self.spread=np.zeros(N)
        self.bearing=np.zeros(3)
        self.fold_peak=np.zeros(N)
        self.max_slip_speed=np.zeros(N)
        self.fold_min_margin=np.full(N,np.inf)
        self.shear=np.zeros(N)
        self.max_overlap=0.
        self.walls=np.zeros((3,N,3))
        # Tangential displacement history for the wet contacts in the
        # serving dishes. Indexed by material pair or fixed support.
        self.pair_shear=np.zeros((N,N,3))
        self.wall_shear=np.zeros_like(self.walls)
        self.base_shear=np.zeros((N,2))
        self.support_load=np.zeros(3)
        self.spoon_torque=0.
        self.release_samples=[]
        self.events=[]
        self.mesh=np.array([tuber(self.axes[i],self.sign[i],i//2)[0][0]-self.offset[i] for i in range(N)])
        self.dir_mesh=self.mesh.reshape(N,30,80,3)[:,::3,::5].reshape(N,-1,3)
        # Include the cut face in the pad's contact search. Same anatomy and
        # material coordinates as Scene.appearance, including coating and yield.
        self.pad_mesh=np.array([np.vstack([g for g,_,_ in tuber(self.axes[i],self.sign[i],i//2)])
                                -self.offset[i] for i in range(N)])
        self.prepare_film()
        self.full=False
        self.momentum_in=np.zeros_like(self.p)
        self.effective=self.mass.copy()
        self.update_mass()
        from .task.kernel import Kernel
        self.kernel=Kernel(self,POT,BOARD,DISHES,PROBES)

    def update_mass(self):
        self.payload_g[:N]=self.wet+self.uptake+self.salt_uptake+self.salt_film+self.landed.sum(1)
        self.payload_g[CUP:JUG]=self.left
        self.payload_g[JUG]=self.jug.sum()
        self.payload_g[SALT]=self.in_boat.sum()*GRAIN_MASS
        self.effective[:]=self.mass+self.payload_g*.001

    def salt_step(self,f):
        if not (self.in_boat.any() or self.flying.any() or abs(self.salt_angle)>1.e-6):return
        self.salt_speed+=DT*np.clip(370*(self.salt_goal-self.salt_angle)-35*self.salt_speed,-36,36)
        self.salt_angle+=self.salt_speed*DT
        turn=rot([0,self.salt_angle,0])
        a=self.in_boat
        speed=self.grain_v[:,0]
        acc=G*(math.sin(self.salt_angle)-.48*math.cos(self.salt_angle))
        speed[a]=np.maximum(0,speed[a]+acc*DT)
        self.grain[a,0]+=speed[a]*DT
        exit_ids=a & (self.grain[:,0]>=.016)
        if exit_ids.any():
            rel=self.grain[exit_ids]@turn.T
            jet=self.grain_v[exit_ids]@turn.T+np.cross([0,self.salt_speed,0],rel)
            self.grain_v[exit_ids]=self.v[SALT]+jet
            self.grain[exit_ids]=self.p[SALT]+rel
            self.in_boat[exit_ids]=False
            self.flying[exit_ids]=True
            impulse=jet.sum(0)*GRAIN_MASS*.001
            f[SALT]-=impulse/DT
            self.salt_eject+=impulse
        a=self.flying
        self.grain_v[a,2]-=G*DT
        self.grain[a]+=self.grain_v[a]*DT
        bottom=a & (self.grain[:,2]<=self.level)
        if bottom.any():
            if (norm(self.grain[bottom,:2]-POT[:2])>.133).any():
                raise RuntimeError('salt missed pan')
            self.brine_impact+=self.grain_v[bottom].sum(0)*GRAIN_MASS*.001
            self.sfx[4]+=norm(self.grain_v[bottom]).sum()*GRAIN_MASS
            self.dissolved+=bottom.sum()*GRAIN_MASS
            self.flying[bottom]=False

    def thermal(self):
        previous=self.uptake.copy()
        prior_wet=self.wet.copy()
        brine=self.dissolved/max(self.bath,1.)
        super().thermal()
        # Advect nonvolatile solute with uptake, film and drain, never into vapour.
        ds=(self.uptake-previous)*brine
        film_in=np.maximum(0,self.wet-prior_wet)*brine
        back=self.salt_film*np.clip((prior_wet-self.wet)/np.maximum(.00001,prior_wet),0.,1.)*(self.p[BASKET,2]>POT[2]+.035)*(self.wet>.075)
        self.salt_uptake+=ds
        self.salt_film+=film_in-back
        self.dissolved-=float((ds+film_in-back).sum())
        opened=np.repeat(self.cut,2)
        self.flesh_surface[~opened]=self.core[~opened]
        self.flesh_surface[opened]+=.05*((self.core[opened]-self.flesh_surface[opened])*.092+(19-self.flesh_surface[opened])*.019)
        # Surface film exchanges heat with cut starch and air. No core proxy on the exposed cut.
        C=self.landed.sum(1)*3.2
        exchange=(.5*(self.skin+self.flesh_surface)-self.coating_T)*np.minimum(.0035,C*.12)
        self.coating_T+=(exchange+.0006*(19.-self.coating_T))/np.maximum(.02,C)
        self.skin-=exchange/(self.mass[:N]*1000*3.6*.34)
        self.update_mass()

    def flow(self):
        # Pressure from a bottom gate and gravity flight from measured cup position.
        prior=self.landed.sum(1)
        self.flux=0.
        if self.gate is not None:
            k,rate,keep=self.gate
            origin=self.p[CUP+k]
            weights=np.zeros(7)
            if k==7:
                weights[4:6]=self.jug*min(1,max(0,min(rate*.05,self.jug.sum()-keep))/max(1e-9,self.jug.sum()))
                self.jug-=weights[4:6]
            else:
                weights[k]=min(rate*.05,max(0,self.left[k]-keep))
                self.left[k]-=weights[k]
            self.flux=weights.sum()/.05
            if self.flux:
                for _ in range(5):
                    vel=self.v[CUP+k].copy()+self.rng.normal(0,[.064,.064,0])-[0,0,.32]
                    self.incoming[CUP+k]-=(vel-self.v[CUP+k])*weights.sum()*.0002
                    self.air.append([origin.copy()+self.rng.normal(0,[.005,.005,0]),vel,weights/5,k])
        if self.mixing:
            stir=self.p[STIR]-self.p[JUG]
            H=self.jug.sum()*.000001/(math.pi*.031**2)
            if norm(stir[:2])<.03 and .002<stir[2]<H+.008 and min(self.jug)>.1:
                stress=.69*norm(self.v[STIR]-self.v[JUG])
                self.emulsion+=(1-self.emulsion)*stress*.72
                self.sfx[2]+=stress*.005
        self.emulsion*=.99974
        flying=[]
        for x,vel,w,k in self.air:
            arrived=False
            for _ in range(6):
                vel[2]-=G/120
                x+=vel/120
                if k in (4,5) and norm(x-self.p[JUG])<.051 and x[2]<self.p[JUG,2]+.034:
                    self.incoming[JUG]+=(vel-self.v[JUG])*w.sum()*.001
                    self.jug+=w[4:6]
                    arrived=True
                if not arrived:
                    gap=norm(self.p[:N]-x)-self.rad-.002
                    i=np.argmin(gap)
                    if gap[i]<0:
                        self.incoming[i]+=(vel-self.v[i])*w.sum()*.001
                        self.landed[i]+=w
                        arrived=True
                    elif x[2]<.92:
                        self.pool+=w
                        arrived=True
                if arrived:
                    self.sfx[4]+=w.sum()*abs(vel[2])
                    break
            if not arrived:flying.append([x,vel,w,k])
        self.air=flying
        if self.mode=='fold':
            # Local transfer by slip and neighbour exchange. A high-temperature
            # broken starch network sheds dressing. Free liquid can be picked back up.
            active=self.inside(MIX,.137)
            # Only loaded contacts exchange dressing. Integrate both sources
            # of tangential displacement over the whole control interval.
            rubbing=self.pair_slide+self.pair_slide.T
            self.spread+=rubbing.sum(1)+self.tick_slip
            touch=np.minimum(1.,self.contacts/.14)*active[:,None]*active[None,:]
            mixing=touch*np.minimum(.092,.012+23*rubbing+
                        11*(self.tick_slip[:,None]+self.tick_slip[None,:]))
            mixing/=max(1.,mixing.sum(0).max()*1.3)
            self.landed+=mixing@self.landed-mixing.sum(0)[:,None]*self.landed
            bind=np.clip(1-(self.skin-32)/50,.055,1)*(1-self.crush)
            capacity=(self.rad/.018)**2*(2.65+1.68*self.emulsion)*bind
            dressing=self.landed[:,3:6].sum(1)
            loss=self.landed[:,3:6]*np.maximum(0,1-capacity/np.maximum(dressing,.00001))[:,None]*.18*active[:,None]
            self.landed[:,3:6]-=loss
            self.pool[3:6]+=loss.sum(0)
            floor=active*(self.lastsupport[:,2]>0)
            sweep=np.minimum(.25,40*rubbing.sum(1)+25*self.tick_slip)
            take=(np.maximum(0,capacity-dressing)*floor*(.025+sweep)).clip(0,.25)
            pick=take[:,None]*self.pool[None,3:6]/max(take.sum(),self.pool[3:6].sum(),.001)
            self.landed[:,3:6]+=pick
            self.pool[3:6]-=pick.sum(0)
            # Sticky chopped solids also picked up from the bottom.
            a=floor*np.minimum(.15,sweep*.55)
            a/=max(1.,a.sum())
            for k in [0,1,2,6]:
                gain=a*self.pool[k]
                self.landed[:,k]+=gain
                self.pool[k]-=gain.sum()

        mass=self.landed.sum(1)
        self.coating_T=19+(self.coating_T-19)*np.minimum(1,prior/np.maximum(mass,1e-8))
        self.update_mass()

    def prepare_film(self):
        # Surface quadrature on each of the two actual sheets. Coating
        # displacement uses the same points for imaging and bellows contact.
        self.area=np.zeros(self.pad_mesh.shape[:2])
        self.normal=np.zeros_like(self.pad_mesh)
        self.relief=np.zeros_like(self.area)
        self.sheets=[]
        edge=len(self.mesh[0])
        for i,g in enumerate(self.pad_mesh):
            layers=tuber(self.axes[i],self.sign[i],i//2)
            self.sheets.append([a[1] for a in layers])
            f=np.vstack((layers[0][1],layers[1][1]+edge))
            a,b,c,d=g[f].transpose(1,0,2)
            da=.5*norm(np.cross(c-a,d-b))
            np.add.at(self.area[i],f,da[:,None]*.25)
            x=(g+self.offset[i])/self.axes[i]
            n=x/self.axes[i]
            n/=np.maximum(1.e-6,norm(n))[:,None]
            n[edge:]=[-self.sign[i],0.,0.]
            # Shared skin/cut edge, continuous across the rolled margin.
            rim=n[:80]+n[edge:edge+80]
            n[:80]=n[edge:edge+80]=rim/norm(rim)[:,None]
            self.normal[i]=n
            rng=np.random.default_rng(6300+i)
            w=rng.normal(size=(9,3))
            w/=norm(w)[:,None]
            field=np.sin((g@w.T)*[218,300,394,530,650,837,1130,1370,1680]+rng.uniform(0,6.28,9))
            porous=np.clip(1-norm(x[:,1:]),0.,.22)
            porous[:edge]=0
            porous[edge:edge+80]=0
            self.relief[i]=field@[.40,.32,.27,.23,.17,.14,.12,.12,.09]+1.55*porous

    def film(self,i):
        # Densities in g/ml, from the issued volumes. The emulsion spreads
        # with rubbing, leaving thicker streaks in the porous cut starch.
        volume=self.landed[i,3:6]@np.array([1/.95,1/.915,1/1.005])*1e-6
        if volume<=0:return np.zeros_like(self.area[i])
        spread=1-math.exp(-self.spread[i]/.045)
        h=np.maximum(.01,.57+.25*spread+self.relief[i])**1.45
        return h*(volume/(self.area[i]@h))

    def surface(self,i,film=None):
        if film is None:film=self.film(i)
        g=self.pad_mesh[i]+self.normal[i]*film[:,None]
        xyz=g@rot(self.angle[i]).T
        crush=self.crush[i]
        xyz*=np.array([1+crush*.19,1+crush*.19,1-.57*crush])
        xyz[:,2]+=self.relief[i]*crush*.003
        return xyz

    def pad_step(self,f):
        self.pad_force.fill(0.)
        if self.pad_target is None:return
        i=self.pad_target
        if self.seal is None:
            if not self.vacuum:return
            x=self.surface(i)
            # The first surface inside the footprint seats at its actual
            # lateral offset. Do not impose a shear jump to the pad centre.
            rel=self.p[PAD]-self.p[i]
            if rel[2]-x[:,2].max()>.00035:return
            patch=x[norm(x[:,:2]-rel[:2])<=.0058]
            if not len(patch):return
            top=patch[patch[:,2].argmax()]
            if rel[2]-top[2]>.00035:return
            self.lip[:2]=top[:2]-rel[:2]
            self.seal=top@rot(self.angle[i])
            self.events.append(dict(tick=self.tick,event='seal',i=i,gap_m=rel-top,lip_m=self.lip.copy()))
        # Soft bellows with vacuum pressure capped at 20 kPa over a 6 mm radius.
        offset=rot(self.angle[i])@self.seal
        self.pad_point=self.p[i]+offset
        dv=self.v[PAD]-self.v[i]-np.cross(self.spin[i],offset)
        delta=self.p[PAD]+self.lip-self.pad_point
        # Implicit bellows response to the free relative velocity, including
        # the spoon impulse. The pad and a light cut share the reaction.
        mi,mp=self.effective[i],self.effective[PAD]
        free=dv+DT*(f[PAD]/mp-f[i]/mi)
        damping=5.1+DT*1030
        push=(delta*1030+free*damping)/(1+DT*damping*(1/mp+1/mi))
        if not self.vacuum or norm(push)>2.25 or norm(delta)>.0045:
            self.events.append(dict(tick=self.tick,event='vent' if not self.vacuum else 'peel',i=i,force=push))
            self.seal=None
            self.vacuum=False
            return
        self.spin[i]*=math.exp(-80*DT)
        self.pad_force=push
        self.pad_peak=max(self.pad_peak,float(norm(push)))
        self.pad_work+=float(push@self.v[i])*DT
        f[i]+=push
        f[PAD]-=push
        self.sfx[2]+=float(dv@dv)*5.1*DT

    def step(self):
        p,v=self.p,self.v
        q,u=p[:N],v[:N]
        self.update_mass()
        M=self.effective[:,None]
        m=M[:N]
        f=np.zeros_like(p)
        f[:,2]=-G*self.effective
        f+=self.incoming/DT
        self.incoming.fill(0.)
        # Grips and tool carriers. Wrench-limited, critically damped translation.
        omega=np.where(np.arange(len(p))<N,74.,74.)
        desired=(self.aim-p)*omega[:,None]**2-1.55*omega[:,None]*v
        desired[:,2]+=G
        # The mixing stroke is compliant, including on the return stroke.
        ext=clip(desired*M,self.limits)*self.hold[:,None]
        if self.mode=='fold':
            # Follow the arc with a yielding wrist. Resolve the sensed
            # opposing load, guide the rim tangentially and lift out of
            # pockets. This bounds the drive, never the contact response.
            if self.negative:
                drive=clip(ext[SPOON]-[0,0,G*M[SPOON,0]],2.25)
            else:
                vel=clip((self.aim[SPOON]-p[SPOON])*14.,.155)
                load=norm(self.bearing)
                if load>.12:
                    outward=self.bearing/load
                    relax=min(1.,(load-.12)/.50)
                    vel-=outward*min(0.,outward@vel)*relax
                    vel[2]+=.045*relax
                drive=clip((vel-v[SPOON])*6.8,.96)
            ext[SPOON]=drive+[0,0,G*M[SPOON,0]]
        f+=ext
        self.load=ext
        self.maxforce=np.maximum(self.maxforce,norm(ext))
        self.totalwork+=(ext*v).sum(axis=1)*DT
        # Intact tubers use a cohesive axial bond and a shared compliant seam.
        connected=~self.cut
        intact=np.repeat(connected,2)
        rel=q[1::2]-q[::2]-2*self.offset[1::2]
        bond=(rel*13300+(u[1::2]-u[::2])*53)*m[::2]*connected[:,None]
        f[:N:2]+=bond
        f[1:N:2]-=bond
        # Knife edge against the actual supported cross-section. Integrate resistance
        # over *new* penetration. Opening occurs only after the lower skin ruptures.
        blade=p[KNIFE]
        mid=(q[::2]+q[1::2])*.5
        h=self.axes[::2,2]
        dz=mid[:,2]+h-blade[2]
        hit=connected&(np.abs(mid[:,0]-blade[0])<.004)&(np.abs(mid[:,1]-blade[1])<.113)&(mid[:,2]<BOARD[2]+.042)&(dz>0)
        knifeN=np.zeros(16)
        if hit.any():
            penetration=np.clip(dz,0,2*h)
            skin=(penetration<.0014)|(penetration>2*h-.0014)
            resistance=(.34+2.95*(1-self.soft[::2])+.67*skin)*(1+.17*np.minimum(1,-v[KNIFE,2]*4))
            knifeN=hit*np.maximum(.16,resistance)
            work=np.maximum(0,penetration-self.pen)*knifeN
            self.fracture+=work
            self.pen=np.maximum(self.pen,hit*penetration)
            f[KNIFE,2]+=knifeN.sum()
            f[:N,2]-=np.repeat(knifeN*.5,2)
            broken=hit&(self.pen>1.91*h)&(self.fracture>.009)&(blade[2]<BOARD[2]+.0014)
            self.cut|=broken
            if broken.any():
                self.spin[:,1]+=np.repeat(broken,2)*self.sign*2.9
            self.sfx[0]+=work.sum()
            self.peakKnife=max(self.peakKnife,knifeN.sum())
        self.lastKnife=knifeN
        if blade[2]<BOARD[2]:
            f[KNIFE,2]+=min(38,max(0,8500*(BOARD[2]-blade[2])-44*v[KNIFE,2]))
        self.salt_step(f)
        self.kernel.step(self,f,matrices(self.angle),rot([0.,self.tilt,0.]))
        self.pad_step(f)
        inertia=.00062
        self.tilt_drive=np.clip(inertia*(440*(self.tilt_goal-self.tilt)-39*self.tiltvel),-.32,.32)
        self.tiltvel+=DT*(self.tilt_drive+self.spoon_torque)/inertia
        self.tilt+=self.tiltvel*DT
        self.spin[intact]=0.
        self.spin*=np.exp(-DT*self.kernel.damping)[:,None]
        self.spin[:]=clip(self.spin,12.)
        self.angle+=self.spin*DT
        self.force=f
        if self.native is None:
            self.v+=f/M*DT
            self.p+=self.v*DT
        else:
            self.native.integrate(self,f)

    def advance(self):
        self.sp_gap.fill(np.inf)
        self.sp_peak.fill(0)
        self.sp_J.fill(0)
        self.tick_slip.fill(0)
        self.tick_rub.fill(0)
        self.pair_slide.fill(0)
        self.pad_peak=0.
        self.sfx.fill(0)
        self.contacts.fill(0)
        # Interpolate the 20 Hz tool commands for the 240 Hz force servo.
        tool=np.array([SPOON,SALT,PAD])
        goal=self.aim[tool].copy()
        prev=getattr(self,'previous',self.orig[tool])
        for j in range(12):
            self.aim[tool]=prev+(goal-prev)*((j+1)/12)
            self.step()
            self.contacts=np.maximum(self.contact,self.contacts)
        self.previous=goal
        self.slip_m+=self.tick_slip
        self.fold+=self.tick_rub
        self.shear=self.tick_rub/.05
        self.thermal()
        self.flow()
        self.sfx[5]=np.sum(norm(self.v[N:])*norm(self.load[N:]))
        self.tick+=1
        if not np.isfinite(self.p).all() or np.max(abs(self.p))>4:
            raise RuntimeError(('escaped body',self.phase,self.tick,self.p.tolist()))
        if self.phase=='released':
            self.release_samples.append((norm(self.v[:N]).max(),norm(self.p[:N]-self.release0[:N]).max(),self.support_load.copy()))



    def contained(self):
        return np.array([(norm(self.p[:N,:2]-c[:2])<r)&(self.p[:N,2]>c[2])&
                         (self.p[:N,2]<c[2]+h+.065) for c,_,r,h in DISHES])




def kitchen(stage,s):
    from payload.task.scene import Scene, actor, vec, BASE, geometry, setvis, Gf, U, METAL, FOOD

    class Kitchen(Scene):
        def make_equipment(self,s):
            super().make_equipment(s)
            self.dressing=[self.dynamic(actor(i)+'/emulsion','wet') for i in range(N)]
            self.garnishes={}
            self.spoon=[(mesh,source[0]) for (mesh,old),source in zip(self.spoon,(HEAD,HANDLE))]
            for (mesh,g),source in zip(self.spoon,(HEAD,HANDLE)):
                geometry(mesh,g,source[1])
            # Sloped service bowl with an enlarged bearing ring and a rolled lip.
            center,r,R,h=DISHES[1]
            rings=[(.0001,-.006),(.053,-.009),(.059,-.009),(.068,-.005),(r,-.004),
                   (r+.006,.001),(R+.004,h-.003),(R+.004,h),(R+.003,h+.001),
                   (R+.001,h+.001),(R,h),(r+.002,.003),(r,0),(.0001,0)]
            xyz,faces=revolve(rings,144)
            geometry(U.Mesh.Get(self.stage,BASE+'/saladier'),xyz+center,faces)
            self.boat=[]
            # Open front at +16 mm. Food slides across the steel before free fall.
            for k,(size,center) in enumerate([((.034,.020,.001),(-.001,0,-.0005)),
                           ((.034,.001,.010),(-.001,-.010,.004)),((.034,.001,.010),(-.001,.010,.004)),
                           ((.001,.020,.010),(-.018,0,.004)),((.047,.008,.002),(-.041,0,.001))]):
                xyz=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])*size*.5+center
                faces=np.array([[3,2,1,0],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]])
                self.boat.append((self.mesh(actor(SALT)+'/tray%d'%k,(xyz,faces),'satin'),xyz))
            self.grains=self.dynamic(BASE+'/salt','starch')
            self.bellows=self.mesh(actor(PAD)+'/cup',revolve([(.0058,0),(.0064,.001),(.004,.005),
                  (.005,.008),(.003,.012),(.0029,.055),(.0001,.056)],48),'wet',[.09,.175,.166])
            self.line=self.mesh(actor(PAD)+'/tube',revolve([(.0026,.049),(.0026,.130)],32),'satin')

        def view(self,key):
            if key=='overview':
                aim=np.array([-.38,-1.618,.98])
                eye=aim+[1.52,.08,1.59]
                self.camera.GetFocalLengthAttr().Set(40.)
            elif key=='basket':
                aim=shift(POT,.174)
                eye=aim+[.29,.041,.58]
                self.camera.GetFocalLengthAttr().Set(45.)
            elif key=='dose':
                aim=shift(MIX,.113)
                eye=aim+[.32,-.08,.484]
                self.camera.GetFocalLengthAttr().Set(43.)
            elif key=='cross':
                aim=shift((SIDE+SERVE)*.5,.14)
                eye=aim+[.175,-.53,.43]
                self.camera.GetFocalLengthAttr().Set(37.)
            elif key in ('seat','seat_side'):
                aim=shift(MIX if key=='seat' else SERVE,.127)
                eye=aim+[.145,-.438,.281]
                self.camera.GetFocalLengthAttr().Set(46.)
            elif key in ('service','helping','released'):
                aim=shift((SERVE+SIDE)*.5,.074 if key=='released' else .105)
                eye=aim+[.189,-.475,.396]
                self.camera.GetFocalLengthAttr().Set(38.)
            elif key=='spoonful':
                aim=shift(SERVE,.148)
                eye=aim+[.143,-.423,.252]
                self.camera.GetFocalLengthAttr().Set(47.)
            elif key in ('bind','finish_fold'):
                aim=shift(MIX,.059)
                eye=aim+[.127,-.212,.424]
                self.camera.GetFocalLengthAttr().Set(46.)
            elif key in ('first','salt'):
                aim=POT+[-.108,0,.107]
                eye=aim+[.152,.579,.285]
                self.camera.GetFocalLengthAttr().Set(42.)
            else:
                self.camera.GetFocalLengthAttr().Set(46.)
                return super().view(key)
            self.camop.Set(Gf.Matrix4d().SetLookAt(vec(eye),vec(aim),vec([0.,0.,1.])).GetInverse())

        def appearance(self,s):
            from .task.coating import Sheets
            if not hasattr(self,'sheets'):self.sheets=Sheets(self,s)
            self.sheets.update(self,s,matrices(s.angle))

        def update(self,s):
            super().update(s)
            if s.tilt!=getattr(self,'last_tilt',None):
                turn=rot([0,s.tilt,0]).T
                for mesh,g in self.spoon:geometry(mesh,g@turn)
                self.last_tilt=s.tilt
            if s.salt_angle!=getattr(self,'last_boat',None):
                turn=rot([0,s.salt_angle,0]).T
                for mesh,g in self.boat:geometry(mesh,g@turn)
                self.last_boat=s.salt_angle
            remaining=s.in_boat|s.flying
            present=bool(remaining.any())
            if present!=getattr(self,'salt_visible',None):
                setvis(self.grains,present)
                self.salt_visible=present
            if present:
                xyz=s.grain.copy()
                xyz[s.in_boat]=s.p[SALT]+xyz[s.in_boat]@rot([0,s.salt_angle,0]).T
                xyz=xyz[remaining]
                # Several facets per travelling parcel of granulated salt.
                r=np.random.default_rng(507)
                pts=(xyz[:,None]+r.uniform(-.00142,.00142,(len(xyz),10,3))).reshape(-1,3)
                geometry(self.grains,*scatter(pts,[.00095,.00094,.00083],[.97,.966,.905],111))
            self.temperature(self.drips,np.mean(s.skin))
            self.temperature(self.stream,19.)
            self.temperature(self.pool,19.)

    world=Kitchen(stage,s)
    world.camera.CreateProjectionAttr('perspective')
    world.view('overview')
    return world

def salt_state(s):
    return dict(donor_g=s.in_boat.sum()*GRAIN_MASS,air_g=s.flying.sum()*GRAIN_MASS,
                bath_solute_g=s.dissolved,absorbed_g=s.salt_uptake,film_g=s.salt_film,
                boat_kg=s.effective[SALT],mount_N=s.load[SALT],tilt=s.salt_angle,
                grain_coords_m=s.grain if (s.flying|s.in_boat).any() else None,
                grain_in_donor=s.in_boat if s.in_boat.any() else None,air_ids=np.flatnonzero(s.flying),
                bath_N=(s.bath+s.dissolved+np.sum(s.immersion*s.effective[:N])*1000/1.08)*.001*G,
                impact_Ns=s.brine_impact,eject_Ns=s.salt_eject)

def observation(s):
    d=evidence.telemetry(s)
    ids=np.flatnonzero(np.isfinite(s.sp_gap))
    d.update(salt=salt_state(s),effective_kg=s.effective,wall_reaction_N=-s.walls.sum(1),
             bowl_support_N=s.support_load,spoon_contact_ids=ids,spoon_gap_m=s.sp_gap[ids],
             spoon_peak_N=s.sp_peak[ids],food_impulse_Ns=s.sp_J[ids],spoon_impulse_Ns=-s.sp_J.sum(0),
             spoon_motor_Nm=getattr(s,'tilt_drive',0.),spoon_reaction_Nm=s.spoon_torque,
             pad_target=s.pad_target,pad_attachment=s.seal,pad_point=s.pad_point,pad_N=s.pad_force,
             pad_peak_N=s.pad_peak,pad_lip_m=s.lip if s.seal is not None else None,
             pick=getattr(s,'pick',None),in_vessel=s.contained(),
             pad_reaction_N=-s.pad_force,pad_work_J=s.pad_work,face_C=s.flesh_surface,coat_C=s.coating_T,
             contact_slip_m=s.tick_slip[ids],friction_J=s.tick_rub[ids],
             filtered_normal_N=s.bearing,spread_m=s.spread)
    return d
