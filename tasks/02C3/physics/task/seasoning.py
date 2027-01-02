"""Contact-driven mash dressing, pepper fracture and a tasting spoon."""
from .model import *
from .support import smooth

KEYS=SALS+HERBS+['salt','black_pepper']
MILL_RATE=.026   # g/rad, estimated for fine grind
SAMPLE_G=.50
CENTRES=np.array([offset(i,.035)[:2] for i in range(4)])

class Season:
    def init_season(self):
        self.free={k:np.zeros(4) for k in KEYS}
        self.bound={k:np.zeros(4) for k in KEYS}
        self.beat_J=np.zeros(4)
        self.mill_a=self.mill_w=0.
        self.mill_log=[]
        self.pepper_fish=np.zeros(36)
        self.specks=[]
        self.falling=[]
        self.tasting=None
        self.sample={}
        self.spice_C=np.full(4,21.)
        self.spoon_C=20.
        self.water_obs={}

    def seasoning_obs(self):
        return dict(free_g=self.free,beaten_g=self.bound,beat_J=self.beat_J,
            spindle_rad=self.mill_a,spindle_rad_s=self.mill_w,grinds=self.mill_log,
            pepper_fish_g=self.pepper_fish,temperature_C=self.spice_C,
            tasting=self.tasting,sample=self.sample,jug=self.water_obs)

    def season_at(self,k,g,xy,T=21.):
        if g<=0:return
        d2=((CENTRES-xy)**2).sum(axis=1)
        w=np.exp(-d2/(2*.024**2))
        amount=g*w/w.sum()
        prev=sum(self.free.values())
        self.spice_C+=(T-self.spice_C)*amount/np.maximum(1.e-12,prev+amount)
        self.free[k]+=amount

    def beat_mash(self,label):
        before=self.beat_J.copy()
        def beat(dt,N,W,u):
            tip=self.d.p-POT
            d2=((CENTRES-tip[:2])**2).sum(axis=1)
            w=np.maximum(0.,1.-d2/.059**2)**2
            work=W*dt*w/max(1.e-12,w.sum())
            self.beat_J+=work
            self.bed.load(tip,W*dt,True)
            # Local folding of surface doses into the starch and transport
            # across wetted neighbours only while the tines are cutting.
            local=1.-np.exp(-work/.052)
            new=np.zeros(4)
            bridge=np.minimum(work[:,None],work[None,:])/.045
            for k in KEYS:
                dm=self.free[k]*local
                self.free[k]-=dm
                self.bound[k]+=dm
                new+=dm
                mix=self.bound[k]
                mix+=(bridge*(mix[None,:]-mix[:,None])).sum(axis=1)
            for i,p in enumerate(self.parts):
                p.skin+=(self.spice_C[i]-p.skin)*3.*new[i]/(87+3.*new[i])
            self.tool_contact=dict(tines_m=self.d.p,force_N=N,work_J=work,beat_J=self.beat_J,
                mixed_g=new,free_g=sum(self.free.values()),bound_g=sum(self.bound.values()))
            self.support_reaction={'pot':N}
        self.stroke('beat_in_'+label,'fork',POT+Z*.032,.054,2.15,beat,cycles=3)
        self.support_reaction={}
        self.tool_contact={}
        if min(self.beat_J-before)<=0:raise RuntimeError('unloaded beat')

    def grind(self,fish,charge):
        key='black_pepper'
        self.mark('pepper_fish' if fish else 'pepper_mash')
        self.tool='mill'
        center=COLD if fish else POT
        # Individual grains travel from the outlet to a particular fillet
        # or dressing region. Tool torque, grain resistance and angular
        # displacement, never time in position, determine milled mass.
        high=.119 if fish else .144
        span=.069 if fish else .046
        def path(u):
            f=smooth((u-.07)/.75)
            return center+A(span*(2*f-1),.021*m.sin(4*m.pi*f),high)
        self.approach(path(0))
        n=self.move(key,'mill',charge)
        self.cup_g=n
        mass0=self.pepper_fish.sum() if fish else self.qty(key,'food')
        work=travel=0.
        random=np.random.default_rng(613+int(fish))
        def turn(u,dt):
            nonlocal work,travel
            rate=3.8*m.tanh(9*m.sin(4*m.pi*u)) if self.cup_g>1.e-10 else 0.
            inertia=.00012
            limit=.045
            # Implicit Coulomb brake. Zero motion gives zero new powder.
            torque=float(np.clip(.013*(rate-self.mill_w),-limit,limit))
            free=self.mill_w+dt*torque/inertia
            drag=.012 if self.cup_g>1.e-10 else .001
            self.mill_w=m.copysign(max(0.,abs(free)-dt*drag/inertia),free)
            da=self.mill_w*dt
            self.mill_a+=da
            travel+=abs(da)
            g=self.move(key,'air',MILL_RATE*abs(da),'mill')
            self.cup_g=self.qty(key,'mill')
            energy=drag*abs(da)
            work+=energy
            self.scrape=energy/dt
            if g>0:
                v=A(*random.uniform(-.030,.030,2),-.06)+.1*self.d.v
                self.falling.append([g,self.d.p.copy(),v])
            rest=[]
            landed=0.
            for mass,p,v in self.falling:
                v[2]-=dt*9.81
                p+=dt*v
                x,y,z=p-center
                if fish:
                    i=min(range(3),key=lambda j:abs(p[0]-self.fish[j].p[0]))
                    k=int(np.argmin(abs(y-seams(i,True))))
                    floor=self.fish[i].p[2]+self.fish[i].h
                else:floor=POT[2]+self.bed.height(x,y)
                if p[2]>floor:
                    rest.append([mass,p,v])
                    continue
                if fish:
                    # Small edge grains roll down onto the support side of the lobe.
                    if abs(p[0]-self.fish[i].p[0])>.030:raise RuntimeError('mill missed fillet')
                    g=self.move(key,'fish',mass,'air')
                    self.pepper_fish[i*12+k]+=g
                    self.specks.append([i,k,float(p[0]-self.fish[i].p[0]),float(y-seams(i,True)[k])])
                else:
                    if max(abs(x),abs(y))>.069:raise RuntimeError('mill missed mash')
                    g=self.move(key,'food',mass,'air')
                    self.season_at(key,g,A(x,y))
                landed+=g
                self.impact+=g*.001*abs(v[2])
            self.falling=rest
            self.tool_contact=dict(outlet=self.d.p.copy(),spindle_Nm=torque,limit_Nm=limit,angle_rad=self.mill_a,
                speed_rad_s=self.mill_w,friction_Nm=drag,travel_rad=travel,work_J=work,hopper_g=self.cup_g,
                flight_g=self.qty(key,'air'),caught_g=landed,receiver='fish' if fish else 'mash')
            return -Z*.00981*self.cup_g
        self.run(2.35,path,turn)
        received=(self.pepper_fish.sum() if fish else self.qty(key,'food'))-mass0
        if self.falling or abs(n-received)>1.e-8:raise RuntimeError('mill transfer incomplete')
        self.mill_log.append(dict(self.tool_contact,transfer_g=received))
        self.tool_contact={}
        self.transit(self.d.p+.055*Z,.3)
        self.tool='park'

    def taste(self):
        self.mark('taste_sample')
        self.tool='teaspoon'
        start=POT+A(-.034,-.047,.052)
        self.approach(start)
        p=self.parts[0]
        sample=self.tasting=dict(g=0.,C=21.,lots={})
        def scoop(u,dt):
            x,y,z=self.d.p-POT
            surface=self.bed.height(x,y)
            depth=min(.005,max(0.,surface-z)) if -.055<x<-.01 and -.061<y<-.012 else 0.
            speed=max(0.,self.d.v[1])
            request=min(max(0.,SAMPLE_G-sample['g']),.016*depth*speed*dt*760000)
            if request:
                # Take a representative bite of the contacted quadrant.
                ratio=request/(p.b.g+sum(v[0] for v in self.bound.values()))
                take=self.move('potato','teaspoon',ratio*p.b.g,'root')
                p.b.g-=take
                p.b.normal=p.b.g*.00981
                amounts={'potato':take}
                for k in KEYS:
                    g=self.move(k,'teaspoon',ratio*self.bound[k][0],'food')
                    self.bound[k][0]-=g
                    amounts[k]=g
                for k,g in amounts.items():
                    sample['lots'][k]=sample['lots'].get(k,0.)+g
                dg=sum(amounts.values())
                sample['g']+=dg
                sample['C']+=(p.skin-sample['C'])*dg/sample['g']
                self.bed.remove(A(x,y),dg)
            n=depth*245
            drag=min(.39*n,depth*1450*speed)
            self.drive_N=n
            self.support_reaction={'pot':n}
            self.scrape=drag*speed
            self.tool_contact=dict(bowl_m=self.d.p,surface_m=surface+POT[2],depth_m=depth,load_N=n,
                    sample_g=sample['g'],sample_C=sample['C'],drag_N=drag)
            return Z*(n-.00981*sample['g'])-A(0,drag,0)
        self.run(1.05,lambda u:start+A(0,.030*smooth((u-.24)/.53),-.025*smooth(u/.24)+.087*smooth((u-.77)/.23)),scoop)
        if sample['g']<.4999 or self.d.p[2]<POT[2]+.086:raise RuntimeError('taste not lifted')
        self.support_reaction={}
        origin=self.d.p.copy()
        def carry(u,dt):
            # The cool steel bowl is a finite heat sink for this small bite.
            Q=.52*(sample['C']-self.spoon_C)*dt
            sample['C']-=Q/(sample['g']*3.4)
            self.spoon_C+=(Q+dt*.08*(21-self.spoon_C))/5.5
            self.tool_contact=dict(bowl_m=self.d.p,sample_g=sample['g'],sample_C=sample['C'])
            return -Z*.00981*sample['g']
        self.run(.92,lambda u:origin+A(0,-.215,.102)*smooth(u),carry)
        for _ in range(180):
            if sample['C']<=45.:break
            self.run(.05,lambda u:origin+A(0,-.215,.102),carry)
        if sample['C']>45.:raise RuntimeError('spoon heat transfer')
        # External taste boundary. Salinity is measured on the actual
        # removed sample. No human mouth is simulated.
        self.salinity=sample['lots']['salt']/sample['g']
        self.sample=dict(sample,point_m=self.d.p.copy(),salinity=self.salinity,adjust=self.salinity<.0012)
        for k in sample['lots']:self.move(k,'taste',source='teaspoon')
        self.tasting=None
        self.tool_contact={}
        self.tool='park'
