"""Control-volume liquids and finite-capacity food surfaces coupled to PhysX poses."""
import math
from collections import defaultdict, deque
import numpy as np
from scipy.spatial.transform import Rotation
from stations import ROOT, PANS, ISSUE, DENS, SOLIDS, LOT, AROMATICS
import dip
import plating
from stations import profile
from contact import lid_reading

DT=.05
ROOM=21.
G0=9.81
KEYS=list(dict.fromkeys([*DENS,*[LOT.get(k,k) for k in SOLIDS]]))
KI={k:i for i,k in enumerate(KEYS)}
IDX_W=[KI['noodle_water'],KI['vegan_stock']]
DENSITY=np.array([DENS.get(k,1.) for k in KEYS])
CPS=np.array([2. if 'oil' in k else 3.7 if k in ('vegan_stock','noodle_water','soy_sauce') else 2.1 for k in KEYS]) # J/g/K
DISC=np.linspace(0,2*np.pi,65)[:-1]
DISC_XY=np.stack((np.cos(DISC),np.sin(DISC)),1)
_PHI=np.arange(192)*2.*math.pi/192
_RIM=np.stack((np.cos(_PHI),np.sin(_PHI)),1)*(1.+.017*np.cos(15.*_PHI))[:,None]
# Equal-area disk quadrature for liquid retained behind the low lip of a tilted vessel.
A=np.arange(384)*2.399963; RAD=np.sqrt((np.arange(384)+.5)/384)
SAMPLE=np.stack((RAD*np.cos(A),RAD*np.sin(A)),1)


def vecs(x):
    from pxr import Vt
    return Vt.Vec3fArray.FromBuffer(np.ascontiguousarray(x,dtype='f').ravel())

class Process:
    def __init__(self,k):
        from seat_jobs import workers
        from threading import RLock
        self.scene_gate=RLock()  # controller binds the native scene's gate before warmup
        self.jobs=workers()
        self.pending={}
        self.finish_contacts=None
        self.k=k; self.f={n:np.zeros(len(KEYS)) for n in [*PANS,'sieve','spill','vapour']}
        for n,(lot,ml) in ISSUE.items():self.f[n][KI[lot]]=ml*DENS[lot]
        self.temp={n:ROOM for n in self.f};self.wall={n:ROOM for n in PANS}
        self.power={'extract':0.,'fry':0.,'noodles':0.,'clean':0.}
        self.food={};self.initial=np.sum(list(self.f.values()),axis=0)
        for n,(kind,j) in k.parts.items():
            lots=np.zeros(len(KEYS));lots[KI[LOT.get(kind,kind)]]=k.kg[n]*1000
            self.initial+=lots
            self.food[n]=dict(lots=lots,dry=k.kg[n]*1000,T=ROOM,face=np.full(6,ROOM),brown=np.zeros(6),
                              water=0.,soft=0.,crush=0.,coat=0.,where='bench',hot_s=0.,immersed=False,
                              surface_water=np.full(6,k.kg[n]*1000*.012))
        self.seated={};self.seen={};self.bowl_meshes=set();self.moves=[];self.air=[];self.flow=[];self.heat_evap=0.;self.pourers=set();self.scoop=False
        self.energy=defaultdict(float);self.flows=defaultdict(float)
        self.dip=None;self.dry_lip=False;self.wetted=False
        self.displaced={};self.impacts=[];self.jet=[];self.stream_T=None
        self.cover=None;self.lid_C=ROOM
        self.basis={n:plating.bend_basis(c) for n,c in k.centres.items()}
        self._normal_jobs={};self.exposing=False
        self._shape={};self._last_visual={};self._crust={}
        self._rough={n:np.ascontiguousarray(plating._grain+.75*(.88-c[:,0]).reshape(6,-1),dtype='d')
                     for n,(_,_,c) in k.surfaces.items() if k.parts[n][0]=='firm_tofu'}
        self._liquid={};self._saturation=None
        self._previous_geometry={n:v for n,(_,v,_) in k.surfaces.items()}
        self._previous_color={n:c for n,(_,_,c) in k.surfaces.items()}
        self._previous_heights={};self._attrs={}
        self._stream_rings=0;self._jet_visible=False;self._drops=None
        self._liquid_attrs={};self._wet_shape={}
        self.grain_contacts=set()
        self.support_pairs={};self.on_top={};self.motion_history=deque(maxlen=5)
        self.covered_ticks=0
        self.aromatics=[n for n,(kind,j) in k.parts.items() if kind in AROMATICS]
        self.exposed={n:0 for n in self.aromatics}
        if k.s is not None:self.init_drops(k)

        self.simmer=0.;self.wilt_s=0.;self.noodle_s=0.;self.fries=defaultdict(lambda:np.zeros(6))
        self.fluid_clock=0.;self.material_ticks=0
        self.groups={kind:[self.food[n] for n,(typ,_) in k.parts.items() if typ==kind]
                     for kind in ('ramen','pak_choi','onion_white',*AROMATICS)}
        self.bounds={n:((v.min(0)+v.max(0))*.5,(v.max(0)-v.min(0))*.5)
                     for n,(_,v,_) in k.surfaces.items()}

    def init_drops(self,k):
        from pxr import UsdGeom as G
        self.dot=G.Points.Define(k.s,ROOT+'/Drops');self.dot.CreateDisplayColorAttr([(0.54,.31,.10)])
        self.dot.CreateWidthsAttr([.003])
        self.jet_mesh=G.Mesh.Define(k.s,ROOT+'/Jet')
        self.jet_mesh.CreateDoubleSidedAttr(True)
        self.jet_mesh.CreateSubdivisionSchemeAttr('none')
        self.jet_mesh.CreateDisplayColorAttr([(.78,.32,.065)])
        k.bind(self.jet_mesh.GetPrim(),'liquid')
        self.jet_mesh.MakeInvisible()
    def stop_angle(self,n,ml,sign):
        # Static free-surface quadrature, in the same frame as liquids().
        # Control the tilt, leaving the actual runoff to the flow solver.
        if ml<=0:return 2.18
        r,h=PANS[n][3:5];lo,hi=0.,math.pi/2
        for _ in range(24):
            a=(lo+hi)*.5
            depth=np.clip(h-.003-r*(1-sign*SAMPLE[:,0])*math.tan(a),0,h-.003)
            if self.capacity(n)*depth.mean()/(h-.003)>ml:lo=a
            else:hi=a
        return lo

    def ml(self,n):return float(np.sum(self.f[n]/DENSITY))
    def capacity(self,n):
        if profile(n):return dip.volume(n,PANS[n][4])
        r,h=PANS[n][3:5]; return np.pi*r*r*(h-.003)*(0.61 if PANS[n][-1] in ('porcelain','ladle') else .90)*1e6
    def level(self,n,volume=None):
        if volume is None:volume=self.ml(n)
        if profile(n):return dip.height(n,volume+self.displaced.get(n,0.))
        r,h=PANS[n][3:5]; frac=min(1.,volume/self.capacity(n))
        return .003+(h-.003)*frac**(.72 if PANS[n][-1] in ('porcelain','ladle') else .96)

    def deposit(self,d,m,t):
        cap=self.f[d]@CPS;add=m@CPS
        if add>0:self.temp[d]=(cap*self.temp[d]+add*t)/(cap+add)
        self.f[d]+=m

    def take(self,n,grams):
        a=self.f[n];m=a*min(1.,max(0.,grams)/max(1e-15,a.sum()));a-=m
        return m

    def route(self,x,y,z,exclude):
        hits=[]
        for n in [*PANS,'sieve']:
            if n==exclude:continue
            p=self.pos[n];r,h=(.115,.028) if n=='sieve' else PANS[n][3:5]
            top=p[2]+h
            if top<=z+.004 and np.linalg.norm(p[:2]-[x,y])<r*.99:hits.append((top,n))
        return max(hits,default=(.895,'spill'))

    def exchange(self,source,dest,m,t):
        self.deposit(dest,m,t);self.flows[(source,dest)]+=float(m.sum())

    def liquids(self):
        self.flow=[];self.impacts=[];self.jet=[];self.dip=None
        for n in self.pourers:
            m=self.f[n].sum()
            if m<.001:continue
            r,h=PANS[n][3:5];rot=self.rot[n];up=rot.inv().apply([0,0,1])
            tilt=np.linalg.norm(up[:2])
            if tilt<.005:continue
            low=-up[:2]/tilt
            retained=0.
            if up[2]>.001:
                heights=np.clip(h-(r*tilt+(SAMPLE*r)@up[:2])/up[2]-.003,0,h-.003)
                retained=self.capacity(n)*heights.mean()/(h-.003)
            if n=='ladle':retained=dip.retention(float(up[2]))
            surplus=max(0.,self.ml(n)-retained)
            if surplus<=1e-6:continue
            ml=min(surplus,DT*(25+640*tilt)*(r/.10)**1.2)
            v=self.take(n,ml*m/max(self.ml(n),1e-9));lip=self.pos[n]+rot.apply([*(r*low),h])
            # At the pouring lip the stream inherits the rim velocity.
            speed=np.array([0.,0.,-.12])
            if n=='ladle':
                speed+=self.vel[n][:3]+np.cross(self.vel[n][3:],lip-self.pos[n])
                self.jet.append((lip.copy(),ml,self.temp[n]))
            self.air.append([n,v,self.temp[n],lip.copy(),speed])
        moving=[]
        for src,m,t,p,v in self.air:
            old=p.copy();before=v.copy()
            v[2]-=G0*DT;p+=v*DT
            if src=='ladle':p[2]+=.5*G0*DT**2
            ht,d=self.route(p[0],p[1],old[2],src)
            if src=='ladle' and d in ('left','right'):
                # Follow the slug to the *surface*, below the receiving rim.
                ht=self.pos[d][2]+self.level(d)
            if src=='ladle' and old[2]<self.pos['left'][2]+PANS['left'][4]:
                for side in ('left','right'):
                    if np.linalg.norm(p[:2]-self.pos[side][:2])<PANS[side][3]-.003:
                        d=side;ht=self.pos[d][2]+self.level(d)
            if src=='ladle':
                if p[2]<=ht:
                    dt=(before[2]+math.sqrt(before[2]**2+2*G0*max(0.,old[2]-ht)))/G0
                    p[:]=old+dt*before;p[2]=ht;v[2]=before[2]-G0*dt
                if not self.jet:self.jet.append((old,float(m.sum()),t))
                self.jet.append((p.copy(),float(m.sum()),t))
            if p[2]<=ht:
                self.exchange(src,d,m,t);self.flow.append((d,float(m.sum()),p.tolist(),float(abs(v[2]))))
                self.impacts.append(dict(source=src,receiver=d,xyz_m=p.tolist(),g=float(m.sum()),C=t,
                         momentum_Ns=(v*.001*m.sum()).tolist(),reaction_N=(-v*.001*m.sum()/DT).tolist(),
                         thermal_J_above_room=float((m@CPS)*(t-ROOM))))
            else:moving.append([src,m,t,p,v])
        self.air=moving
        if self.f['sieve'].sum()>.0001:
            p=self.pos['sieve'];h,d=self.route(*p,'sieve')
            m=self.take('sieve',DT*225*np.sqrt(max(.03,self.ml('sieve')/25)))
            self.exchange('sieve',d,m,self.temp['sieve']);self.flow.append((d,float(m.sum()),p.tolist(),math.sqrt(2*G0*max(.002,p[2]-h))))
        if self.scoop:dip.flood(self,DT)
        self.fluid_clock+=DT

    def thermal(self):
        self.heat_evap=0.
        for n in PANS:
            wall=self.wall[n];fluid=self.temp[n];mass=self.f[n].sum()
            # Hotplate coupling vanishes as soon as the pot leaves its burner.
            delta=self.pos[n]-self.k.home[n]
            on=np.linalg.norm(delta[:2])<.035 and abs(delta[2])<.016
            watts=self.power.get(n,0.)*int(on)
            area=np.pi*PANS[n][3]**2; heatcap=PANS[n][5]*550
            cap=self.f[n]@CPS
            liquid_h=700*area*min(1.,mass/30.)
            if n=='fry':liquid_h=80*area*min(1.,mass/5.)
            q=(wall-fluid)*liquid_h
            q=np.clip(q,-cap*abs(wall-fluid)/DT,cap*abs(wall-fluid)/DT)
            self.wall[n]+=DT*(watts-q-(wall-ROOM)*2.2)/heatcap
            self.energy[n]+=watts*DT
            if cap<.0001:continue
            heat=DT*(q-(fluid-ROOM)*.65*min(1.,mass/30))
            self.temp[n]+=heat/cap
            excess=max(0.,self.temp[n]-99.2)*cap
            water=self.f[n][IDX_W].sum()
            if excess>0 and water>.0001:
                evap=min(water,excess/2257)
                m=np.zeros(len(KEYS));m[IDX_W]=self.f[n][IDX_W]*evap/water
                self.f[n]-=m;self.deposit('vapour',m,99.2)
                self.temp[n]-=evap*2257/cap;self.heat_evap+=evap
        # Heat exchange with the enclosed headspace, returned to the same
        # broth energy balance. Estimated 1.35 W/K coupling, 0.34 W/K air loss.
        cap=self.f['extract']@CPS
        steam=1.35*(self.temp['extract']-self.lid_C) if self.cover['seated'] and cap>1 else 0.
        self.temp['extract']-=steam*DT/max(1.,cap)
        self.lid_C+=DT*(steam-.34*(self.lid_C-ROOM))/(550*self.k.kg['lid'])

    def covered_step(self):
        if not (self.cover['seated'] and self.temp['extract']>=93 and
                self.f['extract'][KI['vegan_stock']]>0):return
        self.covered_ticks+=1
        self.simmer=self.covered_ticks*DT
        for n in self.aromatics:
            f=self.food[n]
            if f['where']=='extract' and f['immersed']:self.exposed[n]+=1

    def extraction_complete(self):
        return (self.simmer>=300 and self.cover['seated'] and
                all(self.exposed[n]*DT>=300 for n in self.aromatics) and
                all(f['soft']>.75 for f in self.groups['ginger']))

    def food_step(self,n,f,contacts):
        kind=self.k.parts[n][0];p=self.pos[n];h=self.k.sizes[n][2]
        # Choose the highest containing floor. In particular a sieve above the receiver
        # retains its own solids and prevents accidental receiver classification.
        d='bench';top=-1
        for vessel,x,y,z,r,height in self.containers:
            if z-.009<=p[2]<=z+height+h+.007 and (x-p[0])**2+(y-p[1])**2<r*r and z>top:d=vessel;top=z
        f['where']=d;f['submerged_ml']=0.
        ctr,half=self.bounds[n]
        frame=self.rotation_matrix(n)[2]
        bottom=p[2]+frame@ctr-np.abs(frame)@half
        pending=self.pending.pop(n,None)
        shape=pending[1].result() if pending is not None else None
        if d in ('left','right') and kind in ('ramen','pak_choi') and pending and pending[0]==d:
            if abs(shape-self.level_cache[d])<=.000002:
                shape=self.bowl_shape(n,d)[2].low
            bottom=top+shape
            self.prepared_bottom.add(n)
        elif d in ('left','right'):
            # Evaluate contact before heat exchange, using the wet shape
            # at this pose. Uptake can then change its displaced volume.
            self.seated[n]=shape if pending and pending[0]==d else self.bowl_shape(n,d)
            bottom=top+self.seated[n][2].low
        immersed=d in PANS and self.ml_cache[d]>.1 and bottom<top+self.level_cache[d]
        f['immersed']=bool(immersed)
        c=f['T'];mass=max(.12,f['lots'].sum());cap=mass*3.4
        bath=self.temp[d] if immersed else ROOM
        wet_coeff={'ramen':.23,'pak_choi':.36,'onion_white':.21}.get(kind,.085)
        coeff=min(8.,wet_coeff*mass**.66) if immersed else .0038*mass**.66
        heat=coeff*(bath-c)*DT;f['T']+=heat/cap
        if immersed:self.temp[d]-=heat/max(1.,self.f[d]@CPS)
        if kind=='garlic_clove':
            impulse=contacts.get(tuple(sorted((n,'knife'))),0.)
            f['crush']=min(.55,f['crush']+max(0.,impulse-.001)*.31)
        if kind=='firm_tofu':
            pressed=d=='fry' and p[2]-h<top+.012
            idx=int(np.argmax(self.normals @ (-frame)))
            if d=='dredge' and np.linalg.norm(self.vel[n][:3])>.016:
                flour=self.f[d][KI['cornflour']];amt=min(flour,.35*DT,max(0.,.29-f['coat']))
                self.f[d][KI['cornflour']]-=amt; f['lots'][KI['cornflour']]+=amt;f['coat']+=amt
            local=f['face'];drive=np.full(6,ROOM);conduct=np.full(6,.004)
            if pressed:
                # Surface film taken up by the hot starch coating. Limit to
                # 3% of dry tofu mass, drawing down the same pan oil ledger.
                i=KI['sunflower_oil']
                if f['coat']>0 and self.temp['fry']>95:
                    uptake=min(self.f['fry'][i],max(0.,.03*f['dry']-f['lots'][i]),
                               DT*.0017*min(1.,f['coat']/.22))
                    self.f['fry'][i]-=uptake;f['lots'][i]+=uptake
                drive[idx]=self.wall['fry'];conduct[idx]=.10
                draw=conduct[idx]*(drive[idx]-local[idx])*DT
                self.wall['fry']-=draw/(PANS['fry'][5]*550)
                self.fries[n][idx]+=DT*int(local[idx]>110)
            coupled=.024*(local-c)*DT
            f['T']+=coupled.sum()/cap
            local+=(conduct*(drive-local)*DT-coupled)/(.15*cap)
            dry=np.maximum(local-102,0)
            # Mobile moisture is a subset of the tofu mass, depleted separately
            # at each contact face. An unlimited wet face never clears 110 C.
            evap=min(f['surface_water'][idx],f['lots'][KI[kind]]*.00003, max(0.,dry[idx])*.00036*DT) if pressed else 0.
            f['surface_water'][idx]-=evap
            f['lots'][KI[kind]]-=evap;self.f['vapour'][KI[kind]]+=evap
            local[idx]-=evap*2257/(.15*cap);self.heat_evap+=evap
            f['brown']+=DT*(1-f['brown'])*np.maximum(local-110,0)*.00016*(.55+min(1.,f['coat']/.22))
        if kind in ('dried_shiitake','ginger','garlic_clove','pak_choi','onion_white','ramen') and immersed:
            rate={'dried_shiitake':.014,'ginger':.012,'garlic_clove':.016,'ramen':.016,'pak_choi':.044,'onion_white':.04}[kind]
            f['soft']+=DT*(1-f['soft'])*rate*np.clip((c-42)/48,0,1.25)
            if c>70:f['hot_s']+=DT
            if kind in ('dried_shiitake','ramen'):
                uptake=min(max(0.,f['dry']*(2.0 if kind=='dried_shiitake' else 1.42)-f['water'])*rate*DT*max(.04,(bath-20)/80),self.f[d][IDX_W].sum())
                avail=self.f[d][IDX_W];m=avail*(uptake/max(1e-9,avail.sum()));self.f[d][IDX_W]-=m;f['lots'][IDX_W]+=m;f['water']+=m.sum()
            if kind in ('dried_shiitake','ginger','garlic_clove'):
                i=KI[kind];dm=min(f['lots'][i],f['lots'][i]*.00018*DT*max(0,(c-45)/45));f['lots'][i]-=dm;self.f[d][i]+=dm

    normals=np.array([[-1,0,0],[1,0,0],[0,-1,0],[0,1,0],[0,0,-1],[0,0,1]])
    candidates=['sieve','extract','clean','dredge','fry','noodles','left','right','discard','drain']
    def step(self,pos,rot,vel,contacts):
        self.pos,self.rot,self.vel=pos,rot,vel
        self.cover=lid_reading(pos,rot,vel,contacts,self.cover)
        self.liquids()
        self.integrate(contacts)
        self.supported_toppings(contacts)

    def supported_toppings(self,contacts):
        # A garnish can rest above the rim on a stack of food. Require an
        # uninterrupted measured contact chain to a piece inside this bowl.
        self.on_top={}
        if not any(f['where'] in ('left','right') for f in self.food.values()):return
        # A light leaf can vibrate at a substep even while its stack stays
        # seated. Resolve motion over 200 ms using observed positions.
        self.motion_history.append({n:self.pos[n].copy() for n in self.food})
        for pair,(delta,_,when) in list(self.support_pairs.items()):
            a,b=pair
            if (np.linalg.norm(self.pos[a]-self.pos[b]-delta)>.0008 or
                (self.material_ticks>when+2 and max(np.linalg.norm(self.vel[k][:3]) for k in pair)>.001)):
                del self.support_pairs[pair]
        for (a,b),impulse in contacts.items():
            if a in self.food and b in self.food and impulse>1e-6:
                self.support_pairs[a,b]=(self.pos[a]-self.pos[b],impulse,self.material_ticks)
        for n in sorted(self.food,key=lambda key:self.pos[key][2]):
            if self.food[n]['where']!='bench' or len(self.motion_history)<5:continue
            spread=float(np.linalg.norm(np.ptp([sample[n] for sample in self.motion_history],axis=0)))
            if spread>.0008:continue
            for (a,b),(_,impulse,when) in self.support_pairs.items():
                if n not in (a,b):continue
                below=b if n==a else a
                bowl=self.food[below]['where']
                if bowl not in ('left','right') or self.pos[n][2]<=self.pos[below][2]:continue
                delta=self.pos[n]-self.pos[bowl]
                if delta[2]<PANS[bowl][4] or np.linalg.norm(delta[:2])>=PANS[bowl][3]:continue
                self.food[n]['where']=bowl
                self.on_top[n]=dict(below=below,bowl=bowl,contact_Ns=impulse,last_material_tick=when,excursion_200ms_m=spread)
                break

    def integrate(self,contacts):
        self.seated.clear()
        # Geometry depends on fetched poses and previous hydration only.
        # Start it while the main thread computes the liquid heat balance.
        self.prepared_bottom=set()
        self.pending={n:(f['where'],self.jobs.submit(self.bowl_shape,n,f['where'],True))
                      for n,f in self.food.items() if f['where'] in ('left','right')
                      and self.k.parts[n][0] in ('ramen','pak_choi')}
        self.containers=[(v,*self.pos[v],*((.115,.032) if v=='sieve' else PANS[v][3:5])) for v in self.candidates]
        self.thermal()
        self.ml_cache={n:self.ml(n) for n in PANS};self.level_cache={n:self.level(n,v) for n,v in self.ml_cache.items()}
        for (a,b),impulse in contacts.items():
            for n,other in ((a,b),(b,a)):
                if n.startswith('crushed_peanuts') and impulse>1e-7 and (other in self.food or other.startswith('skirt_')):
                    self.grain_contacts.add(n)
        # Join the pre-exchange mesh in food_step. Re-project a
        # changed hydrated body as soon as its own transfer completes.
        after={}
        for n,f in self.food.items():
            self.food_step(n,f,contacts)
            if n in self.prepared_bottom:
                after[n]=self.jobs.submit(self.bowl_shape,n,f['where'])
            elif (n in self.seated and self.k.parts[n][0] in ('ramen','pak_choi')
                and self._shape[n][0][-2:]!=(f['soft'],f['water'])):
                after[n]=self.jobs.submit(self.bowl_shape,n,f['where'])
        assert not self.pending
        self.solve_bowls(after)
        self.covered_step()
        self.material_ticks+=1
        for kind,vessel,threshold,field in (('ramen','noodles',93,'noodle_s'),('pak_choi','clean',74,'wilt_s')):
            if self.temp[vessel]>=threshold and all(f['where']==vessel and f['immersed'] for f in self.groups[kind]):
                setattr(self,field,getattr(self,field)+DT)

    def rotation_matrix(self,n):
        return self.rot.matrix[n] if hasattr(self.rot,'matrix') else self.rot[n].as_matrix()

    def bowl_shape(self,n,side,contact_only=False):
        kind=self.k.parts[n][0]
        v=self.k.surfaces[n][1]
        f=self.food[n]
        R=self.rotation_matrix(n)
        rel=self.pos[n]-self.pos[side]
        token=(side,R.tobytes(),rel.tobytes(),f['soft'],f['water'])
        if n in self._shape and self._shape[n][0]==token:
            shape=self._shape[n][1]
            return shape[2].low if contact_only else shape
        if kind=='ramen':
            # Relax the loose perimeter as the nest bears on the floor.
            c,h=self.bounds[n]
            gap=rel[2]+R[2]@c-np.abs(R[2])@h-profile(side)[2]
            spread=np.clip(1-gap/.014,0.,1.)
            key=(f['soft'],f['water'],spread)
            if n not in self._wet_shape or self._wet_shape[n][0]!=key:
                self._wet_shape[n]=(key,plating.hydrated(v,self.k.centres[n],f['soft'],f['water']/f['dry'],spread,self.basis[n]))
            v=self._wet_shape[n][1]
        elif kind=='pak_choi':
            if n not in self._wet_shape or self._wet_shape[n][0]!=f['soft']:
                self._wet_shape[n]=(f['soft'],plating.wilted(v,f['soft']))
            v=self._wet_shape[n][1]
        if contact_only:
            # The vertical seat map has positive derivative. Its exact minimum
            # before the float32 inverse projection is max(low,floor+10um).
            # Lateral compliance does not change z. The full post-step
            # projection is always required, even for unchanged hydration.
            import grains
            m=np.ascontiguousarray(R,dtype='d')
            delta=np.ascontiguousarray(rel,dtype='d')
            v=np.ascontiguousarray(v,dtype='f')
            low=max(grains.library().lowest(v.ctypes.data,m.ctypes.data,delta.ctypes.data,len(v)),
                    profile(side)[2]+.00001)
            return low
        result=plating.seat(v,R,rel,profile(side))
        self._shape[n]=(token,result)
        return result

    def solve_bowls(self,after=None):
        # Solve submerged displacement at the new free surface. A bowl is
        # fixed to the counter. Solid weights and the downward reaction of
        # the buoyant load both return to that same support.
        if after is None:
            after={n:self.jobs.submit(self.bowl_shape,n,f['where']) for n,f in self.food.items()
               if f['where'] in ('left','right') and self.k.parts[n][0] in ('ramen','pak_choi')
               and (n not in self.seated or self._shape[n][0][-2:]!=(f['soft'],f['water']))}
        ready={};started=[]
        for side in ('left','right'):
            items=[]
            for n,f in self.food.items():
                if f['where']!=side:continue
                if n not in self.seated or n in after:
                    self.seated[n]=after[n].result() if n in after else self.bowl_shape(n,side)
                bounds=self.seated[n][2]
                items.append((n,bounds.low,max(.0001,bounds.high-bounds.low),f['lots'].sum()/1.09))
            volume=self.ml(side)
            if volume<.1:
                self.displaced[side]=0.
                continue
            from grains import drape
            chips=any(n in self.grain_contacts for n,_,_,_ in items)
            future=None
            if chips:
                from threading import Event
                gate=Event();started.append(gate)
                future=self.jobs.submit(drape,self,side,[n for n,_,_,_ in items],self.level(side,volume),gate)
                future.add_done_callback(lambda job,s=gate:s.set())
            ready[side]=(items,future,volume)
        if self.exposing:
            from forms import smooth_normals
            for n in self.k.centres:
                if n in self.seated:
                    v=self.seated[n][0]
                    self._normal_jobs[n]=(v,self.jobs.submit(smooth_normals,v,self.k.deforming_faces[n]))
        if self.finish_contacts is not None:
            # The lid, knife and every peanut point have already been read.
            # Resolve all other impulses, in order, during the two independent
            # native support queries. Join before support chains, next loads,
            # observation, stereo or contact logging may consume them.
            for gate in started:gate.wait()
            self.finish_contacts()
            self.finish_contacts=None
        for side,(items,future,volume) in ready.items():
            fragments=future.result() if future is not None else {}
            if fragments:
                items=[r for r in items if r[0] not in fragments]+[r for rows in fragments.values() for r in rows]
            from grains import wet_volume
            value,z,terms=wet_volume(side,items,volume,self.displaced.get(side,0.))
            self.displaced[side]=value
            for n,base,span,vol in items:
                self.food[n]['submerged_ml']=0.
                self.food[n]['immersed']=False
            for (n,base,span,vol),piece in zip(items,terms):
                self.food[n]['submerged_ml']+=piece
                self.food[n]['immersed']|=bool(z>base)

    def optical(self,n):
        # Effective two-way extinction per metre and diffuse backscatter.
        # The emulsion scatters light. Dark soy absorbs more short wavelengths.
        f=self.f[n]/max(.00001,self.f[n].sum())
        cloud=np.clip((f[KI['white_miso']]+f[KI['sesame_paste']])/.04,0.,2.)
        soy=np.clip(f[KI['soy_sauce']]/.033,0.,2.)
        k=np.array([11.,23.,42.])+cloud*16.+soy*np.array([2.,14.,43.])
        body=np.array([.71,.305,.075])+cloud*np.array([.13,.071,.016])-soy*np.array([.055,.086,.042])
        return k,body.clip(.014,1.)

    def broth_surface(self,n,level):
        # The fluted perimeter follows the real wet radius. Inner rings sample
        # shorter optical paths over the sloped porcelain. End in a meniscus.
        a,b,z0,z1=profile(n)
        radius=dip.radius(n,level)
        # All azimuths on a ring have identical optical depth. Evaluate
        # each depth once and broadcast to the same 192 fluted vertices.
        radii=np.empty(25);radii[:23]=np.linspace(0.,radius-.0024,23)
        radii[-2:]=radius-.0009,radius+.31*.00082
        z=np.full(25,level);z[-2:]+=np.array([.00019,.00082])
        pts=np.empty((1+24*192,3),'f');pts[0]=0,0,level
        rings=pts[1:].reshape(24,192,3)
        rings[:,:,:2]=_RIM*radii[1:,None,None]
        rings[:,:,2]=z[1:,None]
        depth=(z-z0-np.maximum(0.,radii-a)*(z1-z0)/(b-a)).clip(0.)
        k,body=self.optical(n)
        # Beer-Lambert return from porcelain, with residual single scattering
        # even at the water line. Food tint below uses its individual path.
        T=np.exp(-k*(depth[:,None]+.004))
        colors=(1.-T)*body+T*np.array([.97,.795,.495])
        tint=np.empty_like(pts);tint[0]=colors[0]
        tint[1:].reshape(24,192,3)[:]=colors[1:,None,:]
        return pts,tint,24,192

    def liquid_field(self,n,key,attr,value):
        from pxr import Vt
        # Compare exactly what gets authored (Vt.Vec3fArray), not float64 intermediates.
        value=np.ascontiguousarray(value,dtype='f')
        previous=self._liquid_attrs.get((n,key))
        if previous is not None and np.array_equal(previous,value):return
        array=vecs(value)
        self._publish_edits.append(lambda get=attr,v=array:get().Set(v))
        self._liquid_attrs[n,key]=value

    def freeze_visuals(self,viewer):
        """Detach the exact current optical inputs. The worker owns live food.
        Only the main thread owns display attributes and the optical cache.
        Arrays from seated and pose fetches are immutable after publication.
        """
        from copy import copy
        if viewer is None:
            viewer=copy(self)
            viewer._shape={};viewer._wet_shape={};viewer._normal_jobs={}
        viewer.jobs=self.jobs
        viewer.food={n:dict(f,brown=f['brown'].copy()) for n,f in self.food.items()}
        viewer.groups={'ramen':[viewer.food[n] for n in viewer.food if n.startswith('ramen_')]}
        viewer.pos=dict(self.pos)
        viewer.rot=copy(self.rot)
        if hasattr(self.rot,'matrix'):
            viewer.rot.matrix=dict(self.rot.matrix);viewer.rot.quat=dict(self.rot.quat)
        viewer.seated=dict(self.seated)
        viewer.f={n:m.copy() for n,m in self.f.items()}
        viewer.displaced=dict(self.displaced)
        viewer.air=[(s,m.copy(),t,a.copy(),b) for s,m,t,a,b in self.air]
        viewer.jet=[(a.copy(),g,t) for a,g,t in self.jet]
        viewer._normal_jobs=self._normal_jobs
        self._normal_jobs={}
        return viewer

    def visuals(self,ready=None):
        from pxr import Vt
        from forms import smooth_normals
        # All registered observations are detached before this CPU work.
        # Buffer the complete optical edit list. No USD write may overlap
        # an active PhysX simulate/fetch, even for another prim.
        self._publish_edits=[]
        push=self._publish_edits.append
        saturation=np.mean([min(1.,f['water']/(1.35*f['dry'])) for f in self.groups['ramen']])
        # UsdShade fields are Float. Only dirty a shader when the value
        # representable in that field actually changed.
        material=(float(np.float32(.49-.353*saturation)),float(np.float32(.36*saturation)))
        if self._saturation is None or material[0]!=self._saturation[0]:push(lambda:self.k.strand_roughness.Set(material[0]))
        if self._saturation is None or material[1]!=self._saturation[1]:push(lambda:self.k.film.Set(material[1]))
        self._saturation=material
        for n,g in self.k.liquid_ops.items():
            vol=self.ml(n)
            state=(self.f[n].tobytes(),(self.rot.quat[n] if hasattr(self.rot,'quat') else self.rot[n].as_quat()).tobytes(),self.level(n)) if vol>=.002 else (0,)
            if self._liquid.get(n)==state:continue
            was_visible=self._liquid.get(n,(0,))!=(0,)
            self._liquid[n]=state
            if n in self.k.wet_shells:
                shell,vertices,glaze=self.k.wet_shells[n]
                tint=glaze.copy()
                inner=vertices[-34*96:]
                z=np.minimum(0.,inner[:,2:3]-self.level(n))
                k,body=self.optical(n)
                tr=np.exp(z*k) if vol>.002 else np.ones_like(z)
                tint[-len(inner):]=glaze[-len(inner):]*tr+(1.-tr)*body
                self.liquid_field(n,'glaze',shell.GetDisplayColorAttr,tint)
            if vol<.002:
                if was_visible:push(g.MakeInvisible)
                continue
            if not was_visible:push(g.MakeVisible)
            r,h=PANS[n][3:5];level=state[2]
            rad=r*(.46+.53*(level/h)**.9 if PANS[n][-1] in ('porcelain','ladle') else .89+.1*level/h)
            if profile(n):rad=dip.radius(n,level)

            if n in ('left','right'):
                pts,tint,nr,na=self.broth_surface(n,level)
                if n not in self.bowl_meshes:
                    ids=[]
                    for j in range(na):ids.extend((0,j+1,1+(j+1)%na))
                    for k in range(nr-1):
                        for j in range(na):
                            a,b=k*na+j+1,k*na+(j+1)%na+1
                            ids.extend((a,a+na,b+na,b))
                    push(lambda m=g,v=[3]*na+[4]*(na*(nr-1)):m.GetFaceVertexCountsAttr().Set(v))
                    push(lambda m=g,v=ids:m.GetFaceVertexIndicesAttr().Set(v))
                    push(lambda m=g:m.CreateDisplayColorPrimvar('vertex'))
                    self.bowl_meshes.add(n)
                    push(lambda m=g:m.CreateDisplayOpacityAttr().Set([.76]))
                self.liquid_field(n,'tint',g.GetDisplayColorAttr,tint)
            else:
                u=self.rot[n].inv().apply([0,0,1])
                if n=='ladle':pts=dip.sheet(u,vol,DISC)
                else:
                    xy=rad*DISC_XY
                    zz=np.clip(level-xy@u[:2]/max(.08,u[2]),.003,h)
                    pts=np.empty((65,3),'f')
                    pts[0]=0,0,level;pts[1:,:2]=xy;pts[1:,2]=zz
            self.liquid_field(n,'surface',g.GetPointsAttr,pts)
            if n in ('left','right'):continue
            colors={'soy_sauce':[.064,.027,.009],'white_miso':[.70,.46,.21],'sesame_paste':[.54,.38,.19],'vegan_stock':[.51,.245,.058],'noodle_water':[.38,.48,.45],'cornflour':[.91,.87,.79],'sunflower_oil':[.37,.32,.16],'sesame_oil':[.46,.23,.052]}
            weights=self.f[n]/max(.0001,self.f[n].sum())
            c=sum(weights[i]*np.array(colors.get(key,[.31,.17,.072])) for key,i in KI.items())
            if profile(n):c=c*np.array([1.50,1.15,.68])
            self.liquid_field(n,'tint',g.GetDisplayColorAttr,np.asarray([c],dtype='f'))
            # Thin films and stock transmit the underlying food.
            opacity=.42 if self.f[n][IDX_W].sum()>self.f[n].sum()*.6 else .84
            if n in ('clean','ladle'):opacity=.16
            if self._liquid_attrs.get((n,'opacity'))!=opacity:
                push(lambda m=g,v=opacity:m.CreateDisplayOpacityAttr().Set([v]))
                self._liquid_attrs[n,'opacity']=opacity
        old=self.seen
        self.seen={}
        optics={side:(self.level(side),*self.optical(side)) for side in ('left','right')}
        from grains import Layers,noodle_color
        chart={side:Layers(optics[side],len(self.k.surfaces)) for side in optics}
        from pxr import Sdf
        uploads=[]
        if not self._attrs:
            self._attrs={n:(g.GetPointsAttr(),g.GetNormalsAttr(),g.GetDisplayColorAttr())
                         for n,(g,_,_) in self.k.surfaces.items()}
        for n,(g,p,c) in self.k.surfaces.items():
            f=self.food[n];kind=self.k.parts[n][0];v=p;rgb=c
            side=f['where']
            crust_key=(f['coat'],f['brown'].tobytes()) if kind=='firm_tofu' else None
            style=(side,f['water'],f['soft'],f['crush'],crust_key)
            if side in optics:
                if n not in self.seated:self.seated[n]=self.bowl_shape(n,side)
                level,k,body=optics[side]
                style+=(level,k.tobytes(),body.tobytes())
                # Rigid local geometry may stay unchanged as a piece moves
                # through the stock. Always test the current height field.
                if (self._last_visual.get(n)==style and self._previous_geometry[n] is self.seated[n][0]
                        and self._previous_heights.get(n) is self.seated[n][1] and n in old):
                    self.seen[n]=old[n];continue
            elif self._last_visual.get(n)==style:continue
            self._last_visual[n]=style
            if kind=='firm_tofu':
                if n not in self._crust or crust_key!=self._crust[n][0]:
                    self._crust[n]=(crust_key,plating.crust_color(p,c,f,self._rough[n]))
                rgb=self._crust[n][1]
            if side in ('left','right'):
                if n not in self.seated:self.seated[n]=self.bowl_shape(n,side)
                v,heights,clearance=self.seated[n]
                self._previous_heights[n]=heights
            elif kind in ('dried_shiitake','ramen','garlic_clove','pak_choi'):
                v=p if kind=='ramen' else p.copy();w=f['water']/f['dry'];soft=f['soft']
                if kind=='garlic_clove':v*=np.array([1+.42*f['crush'],1+.28*f['crush'],1-f['crush']])
                elif kind=='dried_shiitake':v*=[1+.10*w,1+.09*w,1+.13*w]
                elif kind=='ramen':
                    v=plating.hydrated(p,self.k.centres[n],soft,w,basis=self.basis[n])
                else:v=plating.wilted(p,soft)
            if kind in ('dried_shiitake','garlic_clove','pak_choi'):
                rgb=c*(1-.18*f['soft'])
            normals=None
            previous=self._previous_geometry[n]
            if previous is not v:
                v=np.ascontiguousarray(v,dtype='f')
                prepared=self._normal_jobs.pop(n,None)
                if prepared is not None and prepared[0] is v and not np.array_equal(previous,v):
                    normals=prepared[1]
                elif not np.array_equal(previous,v):
                    normals=np.zeros_like(v) if side in optics and kind!='ramen' else self.jobs.submit(smooth_normals,v,self.k.deforming_faces[n])
                self._previous_geometry[n]=v
            color=None;details=clearance if side in optics else None
            if kind=='ramen':
                color=self.jobs.submit(noodle_color,c,f['soft'],heights if side in optics else None,optics.get(side))
            elif side in optics:
                color=chart[side].add(rgb,heights,v,self.k.deforming_faces[n],normals)
            uploads.append((n,g,side,v,normals,color,rgb,details))
        # Join CPU colour and normal jobs first. Only the final immutable
        # USD arrays and their application may overlap the next control.
        jobs=[self.jobs.submit(part.run) for part in chart.values() if part.owned]
        for job in jobs:job.result()
        prepared=[]
        for n,g,side,v,normals,color,rgb,details in uploads:
            normal=normals.result() if hasattr(normals,"result") else normals
            if color is not None:
                rgb,(fraction,lo,hi)=color if isinstance(color,tuple) else color.result()
                if details is not None:self.seen[n]=dict(vessel=side,above_fraction=float(fraction),low_m=float(lo),high_m=float(hi),**details)
            else:rgb=rgb.clip(.002,1).astype('f',copy=False)
            if np.array_equal(rgb,self._previous_color[n]):rgb=None
            else:self._previous_color[n]=rgb
            prepared.append((self._attrs[n],v,normal,rgb))
        if ready is not None:ready.set_result(None)
        arrays=[]
        for attrs,v,normal,rgb in prepared:
            if normal is not None:
                arrays.append((attrs[0],vecs(v)));arrays.append((attrs[1],vecs(normal)))
            if rgb is not None:arrays.append((attrs[2],vecs(rgb)))
        # Vt conversion is CPU-only and complete. Only this brief commit
        # and downstream stream/drop edits need the shared stage lock.
        from time import monotonic
        began=monotonic()
        with self.scene_gate:
            self.edit_wait_s=monotonic()-began
            for apply in self._publish_edits:apply()
            self._publish_edits.clear()
            with Sdf.ChangeBlock():
                for attr,value in arrays:attr.Set(value)
        for _,job in self._normal_jobs.values():job.result()
        self._normal_jobs.clear()
        began=monotonic()
        with self.scene_gate:
            self.edit_wait_s+=monotonic()-began
            if len(self.jet)>=2:
                rings=sorted(self.jet,key=lambda s:-s[0][2])
                self.stream_T=sum(t*m for _,m,t in rings)/sum(m for _,m,t in rings)
                pts,faces=dip.stream(rings,DT)
                self.jet_mesh.CreatePointsAttr().Set(vecs(pts))
                if self._stream_rings!=len(rings):
                    self.jet_mesh.CreateFaceVertexCountsAttr().Set([4]*(len(faces)//4))
                    self.jet_mesh.CreateFaceVertexIndicesAttr().Set(faces)
                    self._stream_rings=len(rings)
                if not self._jet_visible:self.jet_mesh.MakeVisible()
                self._jet_visible=True
            else:
                if self._jet_visible:self.jet_mesh.MakeInvisible()
                self._jet_visible=False;self.stream_T=None
            pts=np.asarray([p for src,_,_,p,_ in self.air if src!='ladle'],dtype='f').reshape(-1,3)
            self.liquid_field('drops','positions',self.dot.GetPointsAttr,pts)
            widths=tuple(max(.002,min(.014,.006*m.sum()**(1/3))) for src,m,*_ in self.air if src!='ladle')
            if widths and self._drops!=widths:
                self.dot.GetWidthsAttr().Set(list(widths));self._drops=widths
            for apply in self._publish_edits:apply()
            self._publish_edits.clear()

    def ledger(self):
        loc=defaultdict(lambda:np.zeros(len(KEYS)))
        for n,m in self.f.items():loc[n]+=m
        for n,f in self.food.items():loc[f['where']]+=f['lots']
        for _,m,*_ in self.air:loc['in_flight']+=m
        return dict(issued_g=dict(zip(KEYS,self.initial)),locations_g={n:dict(zip(KEYS,v)) for n,v in loc.items()},
                    residual_g=dict(zip(KEYS,self.initial-np.sum(list(loc.values()),axis=0))),
                    delivered_g={a+' to '+b:v for (a,b),v in self.flows.items()})
