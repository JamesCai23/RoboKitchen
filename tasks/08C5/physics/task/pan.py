import numpy as np
from stations import FOOD,DOSE,PAN,CARRIERS,RHO,PLATE
from vessel import lip,BOWL,DOSE_CUP
from sauce import Pool
import blot
import finish
from tissue import cell_index,AMBIENT

class PanProcess:
    def __init__(self,k):
        self.k=k;self.rng=np.random.default_rng(805)
        from copy import deepcopy
        self.cold=deepcopy(k.tissues)
        self.cold_reset=[t.summary()for t in self.cold]
        self.cold_seconds=0.
        self.source=DOSE.copy();self.waste={key:0. for key in DOSE}
        self.pan={key:0. for key in ('oil','rendered','juice','butter','lemon','parsley')}
        self.cup={key:0. for key in DOSE};self.ladle={key:0. for key in self.pan}
        self.paper={key:0. for key in self.pan};self.served={key:0. for key in self.pan}
        self.residue={key:0. for key in self.pan}
        self.T=AMBIENT;self.butterT=5.;self.melt=0.;self.brown=0.;self.butter_water=0.;self.butter_steam=0.
        self.heat=0.;self.power=0.;self.scale=1.;self.clock=0.;self.heat_time=0.
        self.liquid_xy=np.zeros(2);self.flow=None;self.air=[];self.paperload=0.
        self.evap_rate=self.impact=self.absorb_rate=self.flowrate=0.
        self.groups={};self.smear=[{} for i in FOOD]
        self.drawn_instances={}
        self.foamseed=self.rng.uniform(-1,1,(160,3))
        self.drops_issued={key:0 for key in DOSE}
        self.juice_steam=0.
        self.glaze=finish.Porcelain()
        self.direct_plate=0.
        self.impacts=[]
        self.runoff=[dict.fromkeys(self.pan,0.) for _ in FOOD]
        self.setpoint=184.
        self.on_plate=[0.,0.]
        self.turning=False
        self.sauce_on=[dict.fromkeys(self.pan,0.) for n in FOOD]
        self.ladleT=AMBIENT
        self.pour_C=[]
        self.pool=Pool();self.sheet=blot.Blot()
        self.reaction={}
        self.outlet={}
        self.lemon_steam=0.
        self.mass_impact={}

        self.searing=False
        self.cold_C=6.
        self.coating=0.
        if hasattr(k,'stage'):
            self.build_visuals()

    def build_visuals(self):
        from pxr import UsdGeom as G
        from geometry import ellipsoid,profile
        k=self.k
        self.instance_counts={}
        self.drawn_shapes={}
        for key in (*DOSE,'sauce','foam','mince','acid','spoonHerb'):
            path='/World/Drops_'+key;g=G.PointInstancer.Define(k.stage,path)
            if key in ('mince','spoonHerb'):
                from geometry import mesh
                proto=mesh(k.stage,path+'/Particle',[
                    [-.81,-.52,-.37],[.35,-.96,.15],[1.,.14,-.29],[.43,.63,.31],
                    [.04,.45,.07],[-.68,.87,-.16],[-1.,.26,.24],[0.,0.,.42]],
                    [[i,(i+1)%7,7] for i in range(7)],None)
            else:
                proto=G.Sphere.Define(k.stage,path+'/Particle');proto.CreateRadiusAttr(1.)
            from geometry import bind
            bind(proto,k.m[dict(foam='butter',mince='parsley',acid='lemon',spoonHerb='parsley').get(key,key)])
            g.CreatePrototypesRel().SetTargets([proto.GetPath()]);self.groups[key]=g
            self.instances(key,[],[])
        self.film=profile(k.stage,'/World/Saute/Film',[(.0001,1.),(.73,1.),(.92,1.),(.965,.4375),(1.,0.),(.97,0.),(.0001,0.)],k.m['oil'])
        from geometry import vec
        self.film.AddTranslateOp().Set(vec((0,0,.007)))
        self.film.AddScaleOp().Set(vec((.0001,.0001,.0001)))
        rng=np.random.default_rng(805531)
        self.specks=rng.choice(len(BOWL.bot),420,replace=False,p=BOWL.area/BOWL.area.sum())
        self.herbsize=rng.uniform(.00078,.0021,(len(self.specks),3))*[1.,.62,.22]
        from pool_surface import build_pool
        build_pool(self)
        self.lump=ellipsoid(k.stage,'/World/Saute/ButterSolid',(0,0,.012),(.0001,.0001,.0001),k.m['butter'])

    def instances(self,key,pos,radii):
        from pxr import Vt
        from geometry import arr
        previous=self.instance_counts.get(key)
        if previous==0 and len(pos)==0:return
        g=self.groups[key]
        for field,src,get in (('pos',pos,g.GetPositionsAttr),('scale',radii,g.GetScalesAttr)):
            points=np.asarray(src,dtype=np.float32).reshape(-1,3)
            old=self.drawn_instances.get((key,field))
            if old is None or not np.array_equal(old,points):
                data=arr(points)
                get().Set(data)
                self.drawn_instances[key,field]=np.asarray(data)
        if previous!=len(pos):
            g.GetProtoIndicesAttr().Set(Vt.IntArray([0]*len(pos)))
            self.instance_counts[key]=len(pos)

    def load(self,key,m):
        tool=CARRIERS[key]
        if np.linalg.norm(m.pos[tool]-self.k.home[tool])>.006 or m.R[tool][2,2]<.98:
            raise RuntimeError('Vessel outside stock holder '+key)
        self.cup[key]+=self.source[key]; self.source[key]=0.

    def ready_to_turn(self):
        # Give the thick lobes time to warm on the first face. Surface colour
        # alone can arrive while the centre is still at refrigerator temperature.
        return all(np.sum(t.brown*t.area)>.48*t.area.sum() and
                   t.T[:,:,2].min()>=36. and t.T[:,:,1].min()>=77. and t.load>.05 and
                   np.sum(t.contact*t.surface_area)>.15*t.surface_area.sum()
                   for t in self.k.tissues)

    def through(self,rots):
        # All midplanes must be hot now. Also check that both adjacent
        # muscle layers have cooked, even if the upper face has since cooled.
        return all(t.T[:,:,2].min()>=74. and t.peak[:,:,1:4].min()>=74.
                   and t.load>.05 and rots[n][:,2]@rots['Saute'][:,2]<-.65
                   and np.sum(t.turn_contact*t.surface_area)>.15*t.surface_area.sum()
                   and (t.pressure*t.surface_area).sum()>.05
                   for n,t in zip(FOOD,self.k.tissues))

    def regulate(self):
        if not (self.searing or self.turning):return
        self.cold_C=min(t.T[:,:,2].min() for t in self.k.tissues)
        self.coating=min((t.brown*t.area).sum()/t.area.sum() for t in self.k.tissues)
        if self.searing:
            # Reduce heat as the crust develops, while continuing to conduct
            # from the skin towards the interior before the one turn.
            self.setpoint=float(np.clip(184.-158.*max(self.coating-.15,0.),126.,184.))
        else:
            # Keep medium heat until the coldest region approaches the
            # endpoint. Taper with the measured interior deficit.
            self.setpoint=float(np.clip(125.+.75*(74.-self.cold_C),124.,143.))

    def discharge(self,key,tool,dt,pos,rots,vel):
        spoon=key=='sauce'
        holder=BOWL if spoon else DOSE_CUP
        rot=rots[tool]
        amount=sum(self.ladle.values()) if spoon else self.cup[key]
        if amount<1e-10:return
        sieve=tool=='Sieve'
        local=np.zeros(3) if sieve else lip(rot,spoon)
        origin=pos[tool]+rot@local
        tilt=np.arccos(np.clip(rot[2,2],-1.,1.))
        retain=0. if sieve else holder.allowance(rot)*RHO[key]
        potential=max(0.,amount-retain)
        # Liquid overflows the lowest point. Cohesive butter releases
        # in one piece after inversion. Flour can leave through the mesh.
        if key=='butter':potential=amount if tilt>1.72 else 0.
        if key in ('salt','pepper','parsley') and tilt<1.57:potential=0.
        m=potential if spoon or key=='butter' else min(potential,DOSE[key]*1.46*dt)
        self.outlet=dict(tool=tool,lot=key,tilt_deg=np.degrees(tilt),lip_m=origin,
                         retained_capacity_kg=retain,initial_kg=amount,departed_kg=m,after_kg=amount-m)
        if m<=0:return
        direction=vel[tool][:3]+np.cross(vel[tool][3:],rot@local)
        # Low-head gravity stream. Horizontal momentum includes the
        # moving carrier at the point of release.
        if not sieve:direction=direction+np.array([.026,0,-.09])
        if spoon:
            mix={k:v*m/amount for k,v in self.ladle.items()}
            for k,v in mix.items():self.ladle[k]-=v
            # A submerged overflow goes straight back into the same emulsion.
            q=rots['Saute'].T@(origin-pos['Saute'])-[*self.liquid_xy,.007]
            r,d=self.pool.size(sum(self.pan.values()))
            if np.linalg.norm(q[:2])<r and q[2]<=blot.surface(np.linalg.norm(q[:2]),r,d):
                self.return_sauce(m,mix,q[:2])
                self.outlet['back_to_pool_kg']=m
                return
        else:self.cup[key]-=m
        count=1 if key=='butter' else (9 if key in ('oil','lemon','sauce') else 5)
        self.reaction[tool]=self.reaction.get(tool,np.zeros(3))-m*(direction-vel[tool][:3])/dt
        for j in range(count):
            spread=.010 if sieve else .001
            jitter=self.rng.normal(0,spread,3)
            if not sieve:jitter[[0,2]]=0.
            v=direction+np.r_[self.rng.normal(0,.065 if key in ('salt','pepper','parsley') else .008,2),0.]
            fragment={k:a/count for k,a in mix.items()} if spoon else None
            self.air.append([key,m/count,origin+jitter,v,fragment,j*dt/count])
            if not spoon:self.drops_issued[key]+=1
        self.flowrate+=m/dt

    def return_sauce(self,m,mix,xy):
        self.butterT+=(self.ladleT-self.butterT)*m/(m+sum(self.pan.values()))
        for key,v in mix.items():
            self.pan[key]+=v
            if key in self.pool.mix:
                self.pool.tracers.append([key,v,xy.copy(),self.pool.mix[key],self.ladleT])

    def step(self,dt,pos,rots,vel,op,support):
        self.evap_rate=self.flowrate=self.absorb_rate=self.impact=0.
        self.reaction={};self.outlet={};self.mass_impact={}
        self.impacts=[]
        panpos=pos['Saute'];pr=rots['Saute'];normal=pr[:,2]
        self.liquid_xy+=(np.clip(-pr[2,:2]*.7,-.066,.066)-self.liquid_xy)*min(1,dt*5)
        if self.flow and self.flow[0]!='sauce':self.discharge(*self.flow,dt,pos,rots,vel)
        # Overflow is always active, even in the dip, lift and transit.
        if sum(self.ladle.values())>1.e-10:self.discharge('sauce','Spoon',dt,pos,rots,vel)
        keep=[];sweeps={}
        for key,m,p,v,mix,delay in self.air:
            h=dt-delay
            prev=p.copy();p+=v*h;p[2]-=.5*9.81*h*h;v[2]-=h*9.81
            accepted=False
            if mix and np.linalg.norm((pr.T@(prev-panpos))[:2])<.107:
                xy=(pr.T@(p-panpos))[:2]-self.liquid_xy
                r,d=self.pool.size(sum(self.pan.values()))
                if (p-panpos)@normal<=.007+blot.surface(np.linalg.norm(xy),r,d):
                    self.return_sauce(m,mix,xy)
                    receiver='Saute';accepted=True
            elif key in ('salt','pepper','flour','sauce'):
                for n,t in zip(FOOD,self.k.tissues):
                    # Sweep the droplet across the real upper face. The 50 ms
                    # ballistic step can otherwise cross the whole piece.
                    a=rots[n].T@(prev-pos[n])
                    b=rots[n].T@(p-pos[n])
                    up=1 if rots[n][2,2]>0 else -1
                    dz=(a[2]-b[2])*up
                    if dz<=0:continue
                    if mix:
                        hit=finish.skin_hit(t,a,b,sweeps)
                        if hit is None:continue
                        ij,weight,alpha=hit
                        deposited=m*weight
                        cap=t.capacity[:,:,0][ij]+t.coat[key][ij]*2950.
                        t.T[:,:,0][ij]+=(self.ladleT-t.T[:,:,0][ij])*(deposited*2950./(cap+deposited*2950.))
                        t.coat[key][ij]+=deposited
                        t.herb[ij]+=mix['parsley']*weight
                        for k,amount in mix.items():
                            self.served[k]+=amount
                            self.sauce_on[FOOD.index(n)][k]+=amount
                        self.impacts.append(dict(body=n,mass_kg=m,xyz_m=prev+alpha*(p-prev),
                                                 cells=ij,weights=weight,T_C=self.ladleT))
                        receiver=n;accepted=True;break
                    xy=a[:2]
                    for _ in range(2):
                        i,j=cell_index(xy[0]/t.width,xy[1]/t.length,t.side)
                        surface=(t.flesh if up>0 else t.skin-t.sauce_thickness)[i,j]-t.sag[i,j]
                        u=(a[2]-surface)*up/dz
                        xy=a[:2]+np.clip(u,0,1)*(b[:2]-a[:2])
                    if np.linalg.norm(t.plan[i,j]-xy)<.009 and -.04<=u<=1.04:
                        receiver=n
                        t.coat[key][i,j]+=m
                        accepted=True;break
                if mix and not accepted:
                    # Bare ceramic gets the drop only if it crosses that
                    # surface. A free droplet at the plate rim is still in air.
                    xy=p[:2]-PLATE[:2]
                    rad=np.linalg.norm(xy)
                    z=PLATE[2]+np.interp(rad,[.102,.132,.151],[0.,.008,.017])
                    if rad<=.14 and prev[2]>=z>=p[2]:
                        self.glaze.add(xy[None,:],[m],[self.ladleT])
                        for k,amount in mix.items():self.residue[k]+=amount
                        self.direct_plate+=m
                        self.impacts.append(dict(body='YellowPlate',mass_kg=m,xyz_m=np.r_[xy+PLATE[:2],z],T_C=self.ladleT))
                        receiver='YellowPlate';accepted=True
            else:
                rel=pr.T@(p-panpos)
                old=pr.T@(prev-panpos)
                height=.007+(self.pool.size(sum(self.pan.values()))[1] if self.melt>.95 else 0.)
                if key=='butter':height+=.013
                if old[2]>=height>=rel[2]:
                    xy=(old+(rel-old)*(old[2]-height)/max(1e-9,old[2]-rel[2]))[:2]
                    if np.linalg.norm(xy)<.115:
                        if key in ('lemon','parsley'):
                            self.pool.enter(key,m,xy-self.liquid_xy)
                        self.pan[key]+=m
                        if key=='butter':self.butter_water+=m*.16
                        receiver='Saute'
                        accepted=True
            if accepted:
                self.impact+=m*np.linalg.norm(v)
                self.mass_impact[key]=self.mass_impact.get(key,0.)+m
                if receiver!='YellowPlate':
                    self.reaction[receiver]=self.reaction.get(receiver,np.zeros(3))+m*(v-vel[receiver][:3])/dt
            elif p[2]<(PLATE[2]-.001 if mix else .924):
                if mix:
                    for k,a in mix.items():self.residue[k]+=a
                else:self.waste[key]+=m
            else:keep.append([key,m,p,v,mix,0.])
        self.air=keep
        if self.melt>.95 and self.brown>.1 and self.scale==1.:
            self.pool.step(self,dt,pos,rots,vel)
        if sum(self.ladle.values())>1.e-6:
            self.ladleT+=(AMBIENT-self.ladleT)*(1-np.exp(-dt*.011))
        if op=='wipe':
            self.sheet.step(self,dt,pos,rots,vel)
        elif self.paperload:
            self.sheet.T+=(21.-self.sheet.T)*(1-np.exp(-dt*.027))
        # Estimate liquid height on the unoccupied floor from measured pan
        # inventories, without treating the whole floor as direct tissue contact.
        volume=(self.pan['oil']+self.pan['rendered'])/910.+self.pan['juice']/1000.
        film=min(.003,volume/(np.pi*.112**2))
        over=[]
        for i,(n,t) in enumerate(zip(FOOD,self.k.tissues)):
            load=max(0.,float(np.dot(support[i,1],normal)))
            over.append(t.seat(dt,panpos,pr,pos[n],rots[n],load,film))
            # Paired CPU contrast. Same initial tissues, cuts, tool path and
            # contact loads. Hold the external pan boundary at room temperature.
            cold=self.cold[i]
            cold.damage=t.damage.copy();cold.puncture=t.puncture.copy()
            cold.separated=getattr(t,'separated',False)
            for key in ('salt','pepper','flour'):
                if key in t.coat:cold.coat[key]=t.coat[key].copy()
            cold.seat(dt,panpos,pr,pos[n],rots[n],load,film)
            cold.heat(dt,AMBIENT)
            if i==0:self.cold_seconds+=dt
            if np.linalg.norm(pos[n][:2]-PLATE[:2])<.16:
                t.plate(dt,pos[n],rots[n],support[i,2,2])
            runoff=finish.coat(t,dt,rots[n])
            if runoff is not None:
                self.glaze.add(*runoff)
                ratio=runoff[1].sum()/sum(self.sauce_on[i].values())
                for key in self.served:
                    dm=self.sauce_on[i][key]*ratio
                    self.sauce_on[i][key]-=dm
                    self.served[key]-=dm
                    self.residue[key]+=dm
                    self.runoff[i][key]+=dm
        self.glaze.step(dt)
        step=dt*self.scale
        self.regulate()
        cycles=max(1,int(np.ceil(step/.08)))
        for _ in range(cycles):
            h=step/cycles;self.clock+=h
            eng=0.
            for t,over_pan in zip(self.k.tissues,over):
                fat,j,ev,q=t.heat(h,self.T)
                receiver=self.pan if over_pan else self.residue
                receiver['rendered']+=fat;receiver['juice']+=j;self.evap_rate+=ev/step
                eng+=q
            # Exuded water boils off the hot floor before the wipe. Retained
            # lipid, unboiled juice and paper uptake remain separate balances.
            steam=min(self.pan['juice'],h*max(0.,self.T-99.5)*3.1/2.25e6)
            self.pan['juice']-=steam
            self.juice_steam+=steam
            self.evap_rate+=steam/step
            eng+=steam*2.25e6/h
            liquid=sum(self.pan.values())
            b=self.pan['butter']
            q=0.
            if b>1e-8:
                cap=max(4.,liquid*3000)
                factor=(min(1.,liquid/.042)**.67 if self.pool.tracers else 1.)
                q=(self.T-self.butterT)*(2.8+2.1*self.melt)*factor
                energy=q*h
                if self.butterT>=29 and self.melt<1 and energy>0:
                    latent=min(energy,b*44000*(1-self.melt));self.melt+=latent/(b*44000);energy-=latent
                if self.butterT>=98 and energy>0 and self.butter_water>0:
                    evap=min(self.butter_water,energy/2.25e6)
                    self.butter_water-=evap;self.butter_steam+=evap;self.pan['butter']-=evap
                    energy-=evap*2.25e6;self.evap_rate+=evap/step
                if self.pan['lemon']>0 and energy>0:
                    # Water in lemon cools the hot pan, including local flash
                    # at fresh impacts. Keep the residual lemon mass explicit.
                    flash=self.mass_impact.get('lemon',0.)*.018*min(1.,max(0.,(self.T-99.)/30))
                    boil=max(0.,self.butterT-99.5)*.000004*h*factor
                    evap=min(self.pan['lemon']*.93,flash+boil)
                    for a in self.pool.tracers:
                        if a[0]=='lemon':a[1]*=1-evap/self.pan['lemon']
                    self.pan['lemon']-=evap;self.lemon_steam+=evap
                    self.evap_rate+=evap/step;energy-=evap*2.25e6
                self.butterT+=energy/cap
                self.brown+=h*(1-self.brown)*max(0,self.butterT-117)*.0013
            # Reduce input as the coldest part catches up. The burner can
            # only add power. It never directly sets a pan or tissue temperature.
            self.power=self.heat*2720*np.clip((self.setpoint+5.-self.T)/8,0,1)*max(0,1-np.linalg.norm(panpos[:2]-PAN[:2])/.13)
            self.T+=h*(self.power-6.4*(self.T-AMBIENT)-eng-q)/(.924*613)
            if self.heat:self.heat_time+=h

    def prepare_pool(self,workers):
        surface=getattr(self.pool,'surface',None)
        # The exact wet pan vertices are independent of both thigh charts
        # and of the plate. Join before authoring the same frame's USD.
        if self.melt>.95 and surface is not None:
            return workers.submit(surface.vertices,self.disk,self.liquid_xy)

    def draw(self,pos,rots,prepared=None):
        from geometry import vec
        groups={k:([],[]) for k in self.groups}
        for key,m,p,v,mix,_ in self.air:
            r=max(.00045,(m/(4000.))**(1/3))
            groups[key][0].append(p)
            groups[key][1].append([r*.73,r*.73,r*1.9] if key in ('sauce','oil','lemon') else [r,r,1.2*r])
        liquid=sum(self.pan.values())-self.pan['butter']*(1-self.melt)
        r=min(.101,np.sqrt(max(1e-12,liquid)/(.9*np.pi)))
        def shape(g,xy,z,size):
            location=vec([*xy,z]);scale=vec(np.maximum(.00001,size))
            old=self.drawn_shapes.get(g)
            if old is None or old[0]!=location or old[1]!=scale:
                ops=g.GetOrderedXformOps()
                if old is None or old[0]!=location:ops[0].Set(location)
                if old is None or old[1]!=scale:ops[1].Set(scale)
                self.drawn_shapes[g]=(location,scale)
        self.sheet.draw(self.k)
        self.glaze.draw(self.k)
        depth=.001
        if not self.pan['butter']:r,depth=blot.film(self.pan)
        if self.melt>.95:
            r,depth=self.pool.size(liquid)
            pool=getattr(self.pool,'surface',None)
            if pool is not None:
                pool.draw(self,prepared)
                r=pool.radius
            # Render the same rounded puddle and inclusions used by the rim solver.
            for key,name in (('parsley','mince'),('lemon','acid')):
                parcels=[(xy,(m/900.)**(1/3)*(.95 if key=='parsley' else 1-d))
                         for k,m,xy,d,_ in self.pool.tracers if k==key and m>=1.e-7
                         and (key!='lemon' or d<=.92)]
                if not parcels:continue
                xy,sizes=map(np.asarray,zip(*parcels))
                z=pool.height(xy) if pool is not None else blot.surface(np.linalg.norm(xy,axis=1),r,depth)
                if pool is not None:
                    local=(pool.basis.T@(np.column_stack((xy,z))-pool.rel)[...,None])[...,0]
                    keep=~((np.linalg.norm(local[:,:2],axis=1)<.038)&(local[:,2]>0.))
                    xy,z,sizes=xy[keep],z[keep],sizes[keep]
                xyz=np.column_stack((xy+self.liquid_xy,.007+z))
                groups[name]=(pos['Saute']+(rots['Saute']@xyz[...,None])[...,0],sizes[:,None]*[1.,.59,.24])
        shape(self.film,self.liquid_xy,.007,[r,r,depth] if liquid>1.e-7 else [0]*3)
        dim=max(0,self.pan['butter']*(1-self.melt)/900)**(1/3)
        shape(self.lump,self.liquid_xy+[.015,.012],.007+dim*.36,[dim*.64,dim*.56,dim*.42])
        from geometry import bind
        material='sauce' if self.brown>.1 else 'oil'
        if getattr(self,'film_material',None)!=material:
            bind(self.film,self.k.m[material])
            self.film_material=material
        if self.pan['butter']>0:
            foam=self.melt*np.clip(self.butter_water/.0015,0,1)
            for u,v,w in self.foamseed[:int(150*foam)]:
                if u*u+v*v>1:continue
                p=np.array([*(self.liquid_xy+r*np.array([u,v])),.0088])
                groups['foam'][0].append(pos['Saute']+rots['Saute']@p)
                rad=.0006+.0016*(w+1)/2*(1-self.brown)
                groups['foam'][1].append([rad,rad,rad*.7])
        held=sum(self.ladle.values())
        if held>1.e-7 and self.ladle['parsley']>0:
            rot=rots['Spoon'];ids=self.specks
            level=BOWL.level(rot,held/RHO['sauce'])
            z=(level-BOWL.xy[ids]@rot[2,:2])/max(.001,rot[2,2])
            inside=(z-BOWL.bot[ids]>.00065)&(z<.014)
            flakes=np.c_[BOWL.xy[ids][inside],z[inside]]
            groups['spoonHerb']=(flakes@rot.T+pos['Spoon'],self.herbsize[inside])
        for k,(p,radii) in groups.items():self.instances(k,p,radii)
        for key,g in self.k.stock_geometry.items():
            DOSE_CUP.draw(g,rots[CARRIERS[key]],(self.source[key]+self.cup[key])/RHO[key])
        BOWL.draw(self.k.bowl_fill,rots['Spoon'],sum(self.ladle.values())/RHO['sauce'])

    def balance(self):
        # End-of-service ledger. Chicken exudate and its vapour are portions
        # of the parent mass, never additional ingredients.
        balance={}
        for key,m in DOSE.items():
            remaining=self.source[key]+self.cup[key]+self.waste[key]
            if key in self.pan:
                remaining+=sum(d[key] for d in (self.pan,self.paper,self.served,self.residue,self.ladle))
            else:remaining+=sum(t.coat[key].sum() for t in self.k.tissues)
            if key=='butter':remaining+=self.butter_steam
            if key=='lemon':remaining+=self.lemon_steam
            balance[key]=m-remaining
        for key,prop in [('rendered','rendered'),('juice','drip')]:
            total=sum(getattr(t,prop) for t in self.k.tissues)
            accounted=sum(d[key] for d in (self.pan,self.paper,self.served,self.residue,self.ladle))
            balance[key]=total-accounted-(self.juice_steam if key=='juice' else 0)
        balance['sauce']=sum(self.served.values())-sum(t.coat['sauce'].sum() for t in self.k.tissues)
        balance['runoff']=sum(sum(v.values()) for v in self.runoff)+self.direct_plate-self.glaze.m.sum()
        return balance

    def summary(self):
        return dict(direct_ceramic_kg=self.direct_plate,sauce_contacts=self.impacts,skin_runoff_kg=self.runoff,ceramic_glaze_kg=self.glaze.m.sum(),paper_contact=self.sheet.obs,absorption_kg_s=self.absorb_rate,outlet=self.outlet,impact_kg=self.mass_impact,spoon_contact=self.pool.wet,
                    lemon_steam_kg=self.lemon_steam,ladle_C=self.ladleT,pan_C=self.T,setpoint_C=self.setpoint,juice_steam_kg=self.juice_steam,
                    regulator=dict(cold_C=self.cold_C,brown_area=self.coating,searing=self.searing,turning=self.turning),
                    spoon_C=self.pour_C,per_portion_kg=self.sauce_on,liquid_C=self.butterT,melt=self.melt,brown=self.brown,
                    butter_water_kg=self.butter_water,steam_kg=self.butter_steam,heater_W=self.power,
                    paper_kg=self.paper.copy(),pan_kg=self.pan.copy(),sauced_chicken_kg=self.served.copy(),
                    plate_spill_kg=self.residue.copy(),source_kg=self.source.copy(),cup_kg=self.cup.copy(),
                    ladle_kg=self.ladle.copy(),lost_kg=self.waste.copy(),clock_s=self.clock,
                    evaporation_kg_s=self.evap_rate,flow_kg_s=self.flowrate)
