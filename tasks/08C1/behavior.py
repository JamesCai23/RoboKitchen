"""Single-stage ALOHA station with native utensil mechanics and no scripted policy."""
import ast, importlib, importlib.util, sys, os, math, types
from pathlib import Path
import numpy as np
from pxr import UsdPhysics as P

TASK='08C1'

def plain(x):
    if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(tuple,list,np.ndarray,set)):return [plain(y) for y in x]
    if isinstance(x,np.generic):x=x.item()
    if isinstance(x,float) and not math.isfinite(x):raise ValueError('nonfinite '+TASK+' observation')
    return x

class Station:
    spatial_paths=()
    def __init__(self,h):
        self.host=h
        assert h.task==TASK
        self.folder=Path(h.payload).resolve()/'task'
        self.refs=self.folder.parents[3]/'references'
        self.pkg='_robot644_'+TASK
        ns=types.ModuleType(self.pkg)
        ns.__package__=self.pkg
        ns.__path__=[str(self.folder)]
        sys.modules[self.pkg]=ns
        self.tick=0
        self.pcm=self.packet=None
        self.display=-1
    def module(self,name):return importlib.import_module(self.pkg+'.'+name)
    def subset(self,name,classes,imports):
        path=self.folder/(name+'.py')
        body=ast.parse(path.read_text())
        body.body=[n for n in body.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in classes]
        if len(body.body)!=len(classes):raise RuntimeError('missing native definition '+name)
        obj=types.ModuleType(self.pkg+'.'+name)
        obj.__package__=self.pkg
        obj.__dict__.update(imports)
        exec(compile(body,str(path),'exec'),obj.__dict__)
        return obj
    def attach(self):self.host.sim.attach_stage(self.host.sid)
    def ears(self):
        p,u=self.host.base_pose()
        return p+np.array([[.16,.043,1.64],[.16,-.127,1.64]])@u.T
    def measure(self):
        if self.host.tick!=self.tick or self.packet is None:raise RuntimeError('no synchronized measurement')
        return dict(physical=self.packet)
    def audio(self):
        if self.pcm is None:raise RuntimeError('missing native PCM')
        return self.pcm
    def close(self):pass
    def sync_display(self):pass
    def brief(self,m):return m['values']
    def contacts(self):
        return {'/'.join(k):20.*float(v[0]) for k,v in self.host.hits.items() if v[0]>0 and
                any(p.startswith('robot_') for p in k) and not all(p.startswith('robot_') for p in k) and 'robot_base' not in k}
import json
from pxr import PhysxSchema
class Read:
    tickno=0
    dish=()
    index=0
    def window(self,*args):pass
    def tick(self,s):
        full=True
        LOTS=self.lib.LOTS;BEAMS=self.lib.BEAMS;support=self.lib.support;sources=self.sources
        t=s.t
        assert self.tickno==t and (not full or abs(s.heat.time-.05*t)<1e-6)
        self.tickno+=1
        h=s.heat; r=s.mass['rice'];d=s.mass['dish'];b=s.mass['bath']
        dish=tuple(sorted(s.on['dish']))
        beam=BEAMS.index('dish')
        row=dict(tick=t,m=h.time,remaining={k:sum(s.mass[j][k] for j in sources[k]) for k in LOTS},
            error=s.ledger()['max_error_g'],rinse=h.rinsed,coat=h.coating,soft=h.soft,gel=h.gel,
            simmer=h.simmer,standing=h.standing,uncovered=h.uncovered,bloom=h.bloom,poached=h.poached,
            boiled=h.boiled,lid=s.lid,flake=h.flake,albumen=h.albumen,
            cut=s.cut,cutJ=s.cut_J,peel=s.peel,skin=s.skin,strip=s.strip_J,
            waste=s.on['waste'],detached=sorted(s.separated),
            bath=b['egg'],grain=s.mass['grain']['long_grain_rice'],board=s.mass['board']['smoked_haddock'],
            fishbath=s.mass['poach']['smoked_haddock'],jug=sum(s.mass['jug'].values()),
            rice=dict(r),dish=dict(d),service=h.service,plunge=h.plunge,
            T=[h.bed,h.core,h.milk,h.mid,h.water,h.white,h.yolk],
            hand=s.frc,grip=list(s.held),lift=s.s.mover is not None,flight=len(s.on['flight']),
            support=s.s.support[beam],speed=float(np.linalg.norm(s.s.v[beam])),
            free_body=max((float(np.linalg.norm(s.vel[n]+s.s.v[beam])) for n in dish),default=float(np.linalg.norm(s.s.v[beam]))))
        # Dish membership and relative contact geometry are piece-indexed. Keep the table
        # at every change, plus a fresh contact and position scan throughout release.
        if dish!=self.dish or dish:
            self.index+=1
            self.dish=dish
            table={n:[*s.pos[n],s.grams[n],s.bin[n] if n.startswith('R') else None] for n in dish}
            row.update(bodies=table,gaps={n:[q['gap_to_loose_grains_m'],q['load_N']] for n,q in support.check_support(s,'dish').items()})
        row['table']=self.index
        return plain(row)

def _portions(row):
    """Find four disjoint mixed portions on the physical round serving dish.

    Prefer the existing equal-angle division. Fall back to contiguous sectors
    if the serving is uneven. Ingredients need to coexist within a portion,
    not within every rice column. Partition the entire supported food set.
    """
    from math import atan2,hypot,isfinite,pi
    bodies=row['bodies'];gaps=row['gaps']
    contacts={n for n in bodies if n.startswith(('W','F'))}
    if set(gaps)!=contacts:raise ValueError('incomplete tissue contacts')
    if row['support']<=0:return []
    points=[]
    for n,(x,y,z,g,lots) in bodies.items():
        if n.startswith(('E','S')):continue  # shell and skin fail separate preparation facts
        if not all(map(isfinite,(x,y,z,g))) or g<=0:raise ValueError('invalid member')
        if hypot(x,y)>.139 or z<0:return []  # Cook.stations dish, local coordinates
        if n in contacts:
            gap,load=gaps[n]
            if not all(map(isfinite,(gap,load))):raise ValueError('invalid tissue contact')
            if gap>.0001 or load<=0:return []
            mask=1 if n.startswith('W') else 2
        elif n.startswith('R'):
            # Finite-volume rice columns carry their own local mixture.
            if not isinstance(lots,dict):raise ValueError('missing column ledger')
            mask=4 | (8 if lots.get('parsley',0)>0 else 0) | (16 if lots.get('fresh_coriander',0)>0 else 0)
        else:return []
        points.append((atan2(y,x),n,mask))
    points.sort()
    def labels(groups):
        return sorted('dish/'+','.join(sorted(g)) for g in groups)
    step=pi/2
    by_type=[[angle for angle,n,m in points if m&bit] for bit in (1,2,4,8,16)]
    if any(len(group)<4 for group in by_type):return []
    # Start at zero for existing well-separated quadrants. The exact
    # fallback below handles arbitrary rotations and non-uniform portions.
    quadrants=[[] for _ in range(4)];masks=[0]*4
    for angle,n,mask in points:
        q=int((angle+2*pi)//step)%4
        quadrants[q].append(n);masks[q]|=mask
    if min(masks)==31:return labels(quadrants)
    # Every arc must contain egg and fish. Greedily taking the shortest
    # adequate arc leaves the maximum space for the remaining portions.
    # Trying each possible boundary covers all four-way circular splits.
    size=len(points)
    extended=points+points
    next_end=list(range(2*size+1))
    last=[2*size]*5
    for i in range(2*size-1,-1,-1):
        mask=extended[i][2]
        for j in range(5):
            if mask&(1<<j):last[j]=i
        next_end[i]=min(2*size,max(last)+1)
    for start in range(size):
        end=start+size
        a=next_end[start];b=next_end[a];c=next_end[b]
        if next_end[c]<=end:
            return labels([[n for _,n,_ in extended[l:r]] for l,r in
                          ((start,a),(a,b),(b,c),(c,end))])
    return []


def projector(meta):
    from math import hypot
    compressed=False
    mass=meta['grams']
    initial=meta["calibration"]
    first={k:v['total_g'] for k,v in initial.items()}
    left=first.copy()
    prior_lid=False
    openings=0
    hottest=None
    cooling=0.
    washed=coated=0.
    previous_time=0.
    heating=window=0
    seasoned=loaded=False
    prior_soft=None
    for i in range(10**10):
        row=yield
        # Rice is a measured bulk inventory at reset. Discrete columns
        # are created in the native solver only when the bed is portioned.
        issued={n for n in mass if n.startswith(('R','W','F'))}
        grains={k:v for k,v in mass.items() if k.startswith('R')}
        if grains and (min(grains.values())<=0 or abs(sum(grains.values())-initial['long_grain_rice']['total_g'])>1.e-6):
            raise ValueError('inconsistent grain body ledger')
        elapsed=row['m']-previous_time
        steps=round(20*elapsed)
        if (row['tick']!=i or abs(steps/20-elapsed)>1.e-6 or row['error']>1e-4
                or (not i and steps) or (i and not 1<=steps<=(200 if compressed else 1))):
            raise ValueError('invalid control or mass closure')
        previous_time=row['m']
        lots={}
        for k,v in initial.items():
            x=row['remaining'][k]
            if not i and abs(x-first[k])>1e-6:raise ValueError('incorrect reset: '+k)
            # The hot fillet returns to the original board after immersion.
            # Count each issued body once. The cold bath is used in place.
            left[k]=min(left[k],max(0.,x))
            if k=='cold_bath_water' and row['bath']>0 and row['plunge']>0:left[k]=0.
            amount=v['issued']
            remaining=amount*(left[k]/first[k])
            lots[k.replace('_',' ')]=dict(unit=v['unit'],issued=amount,used=amount-remaining,remaining=remaining)
        if prior_lid and not row['lid'] and row['standing']-row['uncovered']<600-1e-6:openings+=1
        prior_lid=row['lid']
        if row['bath']>0:
            if hottest is None:hottest=row['T'][5]
            cooling=max(cooling,hottest-row['T'][5])
        r=row['rice']
        # Cook.Heat: a positive softening increment requires active heat
        # transfer to onion before rice is added. None of the three spices
        # may already have entered. Discard both uncertain edge intervals
        # from the lower bound. Never infer a heated run inside a jump.
        oily=r.get('vegetable_oil',0)>0 and r.get('onion',0)>0
        spiced=any(r.get(k,0)>0 for k in ('ground_coriander','turmeric','curry_powder'))
        soft=row['soft']
        if not 0<=soft<=1:raise ValueError('invalid onion softening fraction')
        if i and not seasoned:
            if steps>1 or loaded or oily:window+=steps
            if steps==1 and loaded and oily and not spiced and soft>prior_soft:
                heating+=1
        seasoned=seasoned or spiced
        prior_soft=soft
        loaded=oily
        plate=row['dish']
        def grams(key):
            return r.get(key,0.)+plate.get(key,0.)
        if row['rinse']>0:washed=max(washed,row['grain'])
        if row['coat']>0 and r.get('vegetable_oil',0.)>0:
            coated=max(coated,r.get('long_grain_rice',0.))
        cuts=sum(min(q)>.0558 and min(j)>.08 and p>0 for q,j,p in zip(row['cut'],row['cutJ'],row['peel']))
        removed=sum(mass[n] for n in row['waste'] if n.startswith('S') and
                    row['strip'][int(n[1])]>0 and row['skin'][int(n[1])]==1)
        flakes=sum(mass[n] for n in row['detached'])
        rice=grams('long_grain_rice')
        v=dict(uncracked_eggs=row['peel'].count(0),poached_fish_g=row['fishbath']*row['flake'],
               cooked_rice_g=rice*row['gel'],soft_onion_g=grams('onion')*row['soft'],
               onion_pre_spice_heat_s=heating/20,onion_pre_spice_window_s=window/20,
               spice_fry_s=row['bloom'],rinsed_rice_g=washed,coated_rice_g=coated,
               covered_rice_s=row['simmer'],covered_stand_s=row['standing']-row['uncovered'],
               early_lid_opens=openings,poach_s=row['poached'],removed_skin_g=removed,
               fish_flakes_g=flakes,egg_simmer_s=row['boiled'],egg_cooling_K=cooling,
               egg_quarters=4*cuts,hot_rice_g=plate.get('long_grain_rice',0.) if row['service']>=50 else 0.,
               fresh_herb_g=plate.get('parsley',0.)+plate.get('fresh_coriander',0.))
        members=row.get('bodies',{})
        if row['table'] and not members and not row['flight'] and not row['grip'] and (not r.get('long_grain_rice',0.) or (grains and r.get('long_grain_rice',0.)<=max(grains.values())+1.e-6)):
            raise ValueError('missing final contact table')
        # The mass ledger includes skin/shell. Only flesh and whites/yolks
        # are in the edible observations. Scan the membership on every change.
        if i==0 or 'bodies' in row:
            current=members
            gaps=row.get('gaps',{})
            fish=sum(p[3] for n,p in current.items() if n.startswith('F'))
            egg=sum(p[3] for n,p in current.items() if n.startswith('W'))
            count=sum(all(f'W{j}{k}' in current for k in range(4)) for j in range(4))
        ids=[]
        force=hypot(*row['hand'])
        support=row['support']
        if (current and 'bodies' in row and not row['flight'] and not row['grip'] and not row['lift']
            and grains and count==4 and len(gaps)==37):
            # Residue is allowed within the resolution of one native grain
            # column. Account for every missing ID against measured pan mass.
            unserved=issued-set(members)
            if not unserved.issubset(grains):
                raise ValueError('incomplete tissue inventory')
            pot_g=r.get('long_grain_rice',0.)
            if (abs(sum(grains[n] for n in unserved)-pot_g)>1.e-6
                or any(abs(members[k][3]-g)>1.e-6 for k,g in grains.items() if k in members)
                or abs(rice-sum(grains.values()))>1.e-6
                or any(k.startswith('R') and k not in grains for k in members)):
                raise ValueError('pan and platter grain ledger mismatch')
            if pot_g<=max(grains.values())+1.e-6:ids=_portions(row)
            support=min(support,min(x[1] for x in gaps.values()))
            if any(x[0]>.0001 for x in gaps.values()):ids=[]
        v.update(servings=len(ids),eggs_used=count,fish_in_rice_g=fish,egg_in_rice_g=egg)
        yield dict(tick=i,lots=lots,served_ids=ids,values=v,min_support_N=support,
                   source=f'native:{i+1}',material_steps=steps,
                   assist_N=force,max_speed_m_s=max(row['free_body'],row['speed']))

class Adapter(Station):
    steps_per_tick=12
    def install(self):
        h=self.host
        os.environ['EN26_TRIAL_ROOT']=str(h.root)
        self.lib=lib=self.module('cook')
        self.s=s=lib.Cook('robot',True,Path(h.root))
        self.proj=projector(dict(grams=s.grams,calibration=lib.LOTS))
        self.meter=Read()
        self.meter.lib=lib
        self.meter.sources={k:[j for j,m in s.mass.items() if m[k]>0] for k in lib.LOTS}
        self.sound=self.subset('sensors',{'Sound'},dict(np=np,A=np.array)).Sound()
        self.scene=self.module('stage').Scene(h.stage,s)
        self.mobile=('boil','rice','poach')
        self.off_seat=set()
        self.home=s.s.rest.copy()
        self.supported=np.zeros(len(s.s.x))
        self.zone=np.zeros(3)
        from pxr import UsdGeom as G,Gf
        def wall(path,point,size,angle):
            c=G.Cube.Define(h.stage,path)
            c.CreateVisibilityAttr('invisible')
            c.CreateSizeAttr(1.)
            c.AddTranslateOp().Set(Gf.Vec3d(*map(float,point)))
            c.AddRotateZOp().Set(math.degrees(angle))
            c.AddScaleOp().Set(Gf.Vec3f(*map(float,size)))
            P.CollisionAPI.Apply(c.GetPrim())
            PhysxSchema.PhysxCollisionAPI.Apply(c.GetPrim()).CreateContactOffsetAttr(.0003)
        for name in self.mobile:
            path='/World/KG_'+name
            r,H=lib.stations[name][3:5]
            # The native vessel frame permits translation. Contacts transfer
            # load via the rim, opposed side grips and each native handle stem.
            body=h.stage.GetPrimAtPath(path)
            PhysxSchema.PhysxRigidBodyAPI.Apply(body).CreateLockedRotAxisAttr(7)
            PhysxSchema.PhysxContactReportAPI.Apply(body).CreateThresholdAttr(0.)
            for j in range(32):
                a=math.pi*j/16
                wall(path+'/Rim%d'%j,[(r+.0015)*math.cos(a),(r+.0015)*math.sin(a),H*.5],
                     [.003,2*r*math.tan(math.pi/32),H],a)
            for j,sign in enumerate((-1,1)):
                for i,y in enumerate((-.025,.025)):
                    arm=G.Cylinder.Define(h.stage,path+'/Stem%d%d'%(j,i))
                    arm.AddTranslateOp().Set(Gf.Vec3d(sign*(r+.0175),y,H-.0175))
                    arm.AddRotateYOp().Set(sign*math.degrees(math.atan2(.035,.013)))
                    arm.CreateRadiusAttr(.004);arm.CreateHeightAttr(math.hypot(.035,.013))
                    arm.CreateVisibilityAttr('invisible')
                    P.CollisionAPI.Apply(arm.GetPrim())
                    PhysxSchema.PhysxCollisionAPI.Apply(arm.GetPrim()).CreateContactOffsetAttr(.0003)
                grip=G.Cylinder.Define(h.stage,path+'/Grip%d'%j)
                grip.CreateAxisAttr('Y')
                grip.AddTranslateOp().Set(Gf.Vec3d(sign*(r+.035),0,H-.011))
                grip.CreateRadiusAttr(.006);grip.CreateHeightAttr(.058)
                grip.CreateVisibilityAttr('invisible')
                P.CollisionAPI.Apply(grip.GetPrim())
                PhysxSchema.PhysxCollisionAPI.Apply(grip.GetPrim()).CreateContactOffsetAttr(.0003)
        for k in lib.BEAMS:
            p=h.stage.GetPrimAtPath('/World/KG_'+k)
            PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateSleepThresholdAttr(0.)
            col=PhysxSchema.PhysxCollisionAPI.Apply(h.stage.GetPrimAtPath('/World/KG_'+k+'/hub'))
            col.CreateContactOffsetAttr(.00015)
            col.CreateRestOffsetAttr(0.)
    def start(self):
        import omni.physics.tensors as tensors
        BEAMS=self.lib.BEAMS
        self.sv=tensors.create_simulation_view('numpy',self.host.sid)
        self.it=0.
        self.b=self.sv.create_rigid_body_view('/World/KG_*')
        self.b.get_transforms()
        self.b.get_velocities()
        self.b.get_masses()
        paths=list(self.b.prim_paths)

        self.ids=np.arange(len(paths),dtype=np.int32)
        self.order=np.asarray([paths.index('/World/KG_'+n)for n in BEAMS])
        self.direct=paths==['/World/KG_'+n for n in BEAMS]
        self.IF=np.zeros((len(paths),3),'f')
        self.zeros=self.IF.copy()
        self.xyz=self.IF.copy()
        assert len(paths)==6

        self.s.s.live=self
        self.valves()
        self.snapshot()
    def integrate(self,f,x,v):
        order=self.order
        # The elastic guide can support a vessel from below, never pull it
        # down while it is being lifted. Detach only above a real lifted gap.
        # Retain the original Kelvin-Voigt law at rest and on re-landing.
        scales=self.s.s
        for name in self.mobile:
            j=self.lib.BEAMS.index(name)
            if j not in self.off_seat and x[j,2]>scales.rest[j,2]+.0006:
                self.off_seat.add(j)
            if j in self.off_seat:
                d=np.linalg.norm(self.home[:2,:2]-x[j,:2],axis=1)
                nearest=int(np.argmin(d))
                on_hob=d[nearest]<.098
                h=.967 if on_hob else .923
                # Only authored work surfaces support landing.
                if (on_hob or (.49<abs(x[j,0])<1.60 and .05<x[j,1]<.44)) and x[j,2]<=h+.0002 and v[j,2]<=0:
                    scales.rest[j]=[x[j,0],x[j,1],h]
                    f[j]=(scales.rest[j]-x[j])*scales.stiffness[j]-v[j]*scales.damping[j]
                    f[j,2]+=scales.weight[j]
                    scales.support[j]=f[j,2]
                    f[j,2]-=self.carry_load[j]
                    self.off_seat.remove(j)
                else:
                    f[j]=[0,0,-self.carry_load[j]]
                    scales.support[j]=0.
        self.IF[order]=f
        self.xyz[order]=x
        self.b.apply_forces_and_torques_at_position(self.IF,self.zeros,self.xyz,self.ids,True)
        self.host.sim.simulate(self.lib.DT,self.it)
        self.host.sim.fetch_results()
        self.it+=self.lib.DT
        x[:]=self.b.get_transforms()[order,:3]
        v[:]=self.b.get_velocities()[order,:3]
    def valves(self):
        from scipy.spatial.transform import Rotation
        self.angles=[]
        for n in ('LeftGas','RightGas'):
            axis=str(P.RevoluteJoint.Get(self.host.stage,'/World/'+n+'/actuator').GetAxisAttr().Get())
            angle=math.degrees(Rotation.from_matrix(self.host.read(n)[1]).as_rotvec()['XYZ'.index(axis)])
            self.angles.append(angle)
    def advance(self):
        s=self.s
        if s.motion or s.held or s.s.mover is not None:raise ValueError('fixture')
        self.carry_load=s.load()
        s.s.advance(self.carry_load)
        self.valves()
        # The egg pan must be transferred onto the left burner after
        # removing the rice pot. The kitchen has no third independent hob.
        for j,(name,rate,knob) in enumerate((('rice',1670.,0),('poach',1280.,1),('boil',1450.,0))):
            index=self.lib.BEAMS.index(name)
            dx=s.s.x[index]-self.home[knob]
            self.zone[j]=math.hypot(*dx[:2])<.065 and abs(dx[2])<.009 and index not in self.off_seat
            angle=self.angles[knob]
            s.heat.power[j]=rate*min(1.,angle/95.) if self.zone[j] and angle>.001 else 0.
        s.heat.step(s)
        s.t+=1
        self.pcm,_=self.sound.hear(s,dict(eye=self.ears().mean(0),basis=[-self.host.base_pose()[1][:,1]]))
    def finish_tick(self):
        self.tick=self.host.tick
        assert self.tick==self.s.t and abs(self.it-self.tick/20)<1e-7
        self.snapshot()
    def snapshot(self):
        next(self.proj)
        out=self.proj.send(self.meter.tick(self.s))
        out.update(contacts=self.contacts(),angle_deg=self.angles[0],power_W=sum(self.s.heat.power),pan_C=self.s.heat.pan,input_J=sum(self.s.heat.energy),scales=self.s.s.x.copy())
        out['assist_N']=max(out['assist_N'],sum(out['contacts'].values()))
        k=self.lib.BEAMS.index('boil')
        out.update(boil_m=self.s.s.x[k],boil_shift_m=np.linalg.norm(self.s.s.x[k]-self.home[k]),boil_W=self.s.heat.power[2],boil_J=self.s.heat.energy[2],
                   boil_water_g=self.s.mass['boil']['egg_water'],water_C=self.s.heat.water,
                   seats=self.zone,off_seat=sorted(self.off_seat))
        self.packet=plain(out)
    def target_pose(self):return self.s.s.x[self.lib.BEAMS.index('boil')].copy()
    def sync_display(self):
        if self.tick!=self.display:self.scene.write(self.s);self.display=self.tick
    def surface(self):return {'/World':294.15,**{'/World/Kedgeree/'+n:273.15+float(np.mean(f[3])) for n,f in self.scene.fields.items() if np.size(f[3])}}
    def close(self):self.sv.invalidate()
