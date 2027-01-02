"""10C3 curry105. Private physical station. The mobile robot alone issues actuator targets."""
from __future__ import annotations
import math
import importlib
import sys
import shutil
from pathlib import Path
from types import ModuleType
import numpy as np
from pxr import UsdPhysics as P, UsdGeom, Usd, PhysicsSchemaTools as PS, Vt


class Touch:
    """Independent native contact channel. Neither task state nor force labels gate collection."""
    def __init__(self,sim):
        self.cache={}
        self.events=[]
        self.error=None
        self.sub=sim.subscribe_contact_report_events(self.collect)
        if self.sub is None:raise RuntimeError('no PhysX contact stream')

    def path(self,key):
        if key not in self.cache:self.cache[key]=str(PS.intToSdfPath(key)) if key else ''
        return self.cache[key]

    def collect(self,headers,points):
        try:
            for h in headers:
                if not h.num_contact_data:continue
                a,b=self.path(h.actor0),self.path(h.actor1)
                if not (a.startswith('/World/robot_') or b.startswith('/World/robot_') or '/World/CurryKnife' in (a,b)):continue
                u,v=self.path(h.collider0),self.path(h.collider1)
                for i in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                    p=points[i]
                    x=p.position
                    q=p.impulse
                    self.events.append((u,v,[x[0],x[1],x[2]],None,[q[0],q[1],q[2]],float(p.separation)))
        except Exception as e:self.error=e

    def take(self):
        if self.error:raise self.error
        events,self.events=self.events,[]
        return events

def interactions(rows,paths):
    # Preserve signed contact vectors for auditing. Count either collider
    # order once. Only contacts with the mobile robot contribute to assist_N.
    paths=tuple(paths)
    events=[]
    total=0.
    for row in rows:
        for contact in row['contacts']:
            a,b,pos,normal,impulse,gap=contact[-6:]
            if not (a.startswith('/World/robot_') or b.startswith('/World/robot_')):
                continue
            task=b if a.startswith('/World/robot_') else a
            if not any(task==p or task.startswith(p+'/') for p in paths):
                continue
            J=math.hypot(*impulse)
            if not math.isfinite(gap+J):
                raise ValueError('invalid robot contact')
            if J>0.:
                total+=J
                events.append(dict(step=row['step'],pair=[a,b],point_m=list(pos),impulse_Ns=list(impulse),gap_m=float(gap)))
    return events,total/.05


def snapshot(data):
    # Freeze this observation before the native solver mutates its arrays.
    if isinstance(data,dict):
        return {str(k):snapshot(v) for k,v in data.items()}
    if isinstance(data,(tuple,list)):return [snapshot(v) for v in data]
    if isinstance(data,np.ndarray):return snapshot(data.tolist())
    if isinstance(data,np.generic):data=data.item()
    if isinstance(data,float) and not math.isfinite(data):raise ValueError('nonfinite sensor reading')
    return data

def native(host):
    payload=Path(host.payload)

    task=payload/'task'

    if False:
        for py in task.glob('*.py'):
            loaded=sys.modules.get(py.stem)
            if loaded and Path(getattr(loaded,'__file__','') or '').resolve()!=py.resolve():
                raise RuntimeError('ambiguous local module '+py.stem)
        sys.path.insert(0,str(task))
        def load(m):return importlib.import_module(m)
    else:
        ns='_en26_10C3_644'
        if ns not in sys.modules:
            pkg=ModuleType(ns)
            pkg.__path__=[str(task)]
            pkg.__file__=str(task/'__init__.py')
            sys.modules[ns]=pkg
        elif sys.modules[ns].__path__!=[str(task)]:raise RuntimeError('mixed task versions')
        def load(m):return importlib.import_module(ns+'.'+m)
    return load


class Adapter:
    substeps=1
    steps_per_tick=12

    def __init__(self,host):
        self.host=host
        if host.task!='10C3':raise RuntimeError('wrong station')
        self.load=native(host)
        self.code=self.load('batch')
        for p in host.stage.Traverse():
            if p.HasAPI(P.RigidBodyAPI):
                rb=P.RigidBodyAPI(p)
                if rb.GetKinematicEnabledAttr().Get() and rb.GetStartsAsleepAttr().Get():
                    rb.CreateStartsAsleepAttr(False)
        self.tick=self.n=0
        self.pending=False
        self.display=-1
        self.state=self.meter=self.touch=self.pcm=self.packet=None
        self.rows=[]
        self.hand=[]
        self.ears=[]

    def start(self):
        if self.state is not None:raise RuntimeError('repeated attach')
        self.touch=Touch(self.host.sim)
        self.attach()
        self.commit()

    def commit(self):
        self.contacts,self.assist=interactions(self.hand,self.paths)
        pkt=self.project()
        pkt.update(tick=self.tick,robot_contacts=self.contacts,assist_N=self.assist)
        if self.ears:pkt['ears_m']=self.ears
        self.packet=snapshot(pkt)

    def before(self,dt):
        if (self.host.tick!=self.tick or self.pending or self.state is None
                or len(self.rows)>=self.steps_per_tick or not math.isclose(dt,1/(20*self.steps_per_tick))):
            raise RuntimeError('bad control clock')
        self.pending=True
        self.passive(len(self.rows),dt)

    def after(self,dt):
        if not self.pending or not math.isclose(dt,1/(20*self.steps_per_tick)):
            raise RuntimeError('unpaired fetch')
        self.n+=1
        self.hand.append(dict(step=self.n,contacts=self.touch.take()))
        self.rows.append(self.observe(len(self.rows),dt))
        base,U=self.host.base_pose()
        self.ears.append(base+np.array([[.16,.043,1.64],[.16,-.127,1.64]])@U.T)
        self.pending=False

    def finish_tick(self):
        if self.pending or self.host.tick!=self.tick+1 or self.n!=self.host.tick*self.steps_per_tick:
            raise RuntimeError('incomplete tick')
        self.tick=self.host.tick
        self.commit()
        pcm=self.listen()
        self.pcm=np.frombuffer(pcm,dtype='<i2').reshape(2400,2).copy()
        self.rows.clear()
        self.ears.clear()
        self.hand.clear()

    def ready(self):
        if self.packet is None or self.pending or self.rows or self.host.tick!=self.tick:
            raise RuntimeError('uncommitted sensor data')

    def measure(self):
        self.ready()
        return {'physical':self.packet}

    def sync_display(self):
        self.ready()
        if self.display!=self.tick:
            self.publish()
            self.display=self.tick

    def audio(self):
        self.ready()
        if self.pcm is None:raise RuntimeError('no complete audio interval')
        return self.pcm

    def close(self):
        if self.touch is not None:self.touch.sub=None
        if self.state is not None:self.release()
        self.touch=self.state=self.meter=None

    def install(self):
        self.paths=['/World/Cell%d'%i for i in range(5)]+['/World/BurnerCtrl0']
        from pxr import PhysxSchema as X
        from scipy.spatial import cKDTree
        stage=self.host.stage
        self.initial=self.code.Batch()
        b=self.initial
        g=b.tools['knife']
        self.origin=g.p.copy()
        if abs(b.yaw+math.pi/2)>1e-9:raise ValueError('knife direction')
        self.surface_builder=self.load('surface').Surface
        authored=self.surface_builder(b)
        authored.hand()
        self.knifemesh={}
        for label,(p,_,_,_,ids) in authored.finish().items():
            if not np.any(ids==22):continue
            mesh=UsdGeom.Mesh.Get(stage,'/World/Batch/'+label)
            orig=np.asarray(mesh.GetPointsAttr().Get()).copy()
            points=p[ids==22]
            error,index=cKDTree(points).query(orig)
            chosen=np.flatnonzero(error<2.e-6)
            if len(chosen)!=len(points):raise RuntimeError(('knife mesh mismatch',label,len(chosen),len(points),min(error)))
            self.knifemesh[label]=(mesh,orig,chosen)
        if set(self.knifemesh)!={'steel','brass','walnut'}:raise ValueError(tuple(self.knifemesh))
        self.citrus={}
        fruit=self.surface_builder(b)
        fruit.citrus()
        for key,(p,_,_,_,_) in fruit.finish().items():
            mesh=UsdGeom.Mesh.Get(stage,'/World/Batch/'+key)
            orig=np.array(mesh.GetPointsAttr().Get())
            if orig.shape!=p.shape or np.max(abs(orig-p))>2.e-6:raise ValueError((key,orig.shape,p.shape))
            self.citrus[key]=mesh
        self.shown_depth=0.
        self.path='/World/CurryKnife'
        self.paths.append(self.path)
        holder=UsdGeom.Xform.Define(stage,self.path)
        holder.AddTranslateOp().Set(tuple(self.origin))
        holder.CreateVisibilityAttr('invisible')
        prim=holder.GetPrim()
        P.RigidBodyAPI.Apply(prim)
        P.MassAPI.Apply(prim).CreateMassAttr(g.mass)
        api=X.PhysxRigidBodyAPI.Apply(prim)
        api.CreateLockedRotAxisAttr(7)
        api.CreateSleepThresholdAttr(0.)
        X.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
        def shape(geo,center):
            geo.AddTranslateOp().Set(tuple(center))
            geo.CreateVisibilityAttr('invisible')
            P.CollisionAPI.Apply(geo.GetPrim())
            X.PhysxCollisionAPI.Apply(geo.GetPrim()).CreateContactOffsetAttr(.0003)
        def box(path,center,span):
            geo=UsdGeom.Cube.Define(stage,path)
            geo.CreateSizeAttr(1.)
            shape(geo,center)
            geo.AddScaleOp().Set(span)
        box(self.path+'/Blade',(0.,0.,.0195),(.0027,.174,.039))
        # Convex grips around the three sections of the original walnut rail.
        walnut=self.knifemesh['walnut']
        rings=walnut[1][walnut[2]].reshape(6,16,3)-self.origin
        for j,(a,c) in enumerate([(0,2),(2,4),(4,5)]):
            pts=np.ascontiguousarray(rings[a:c+1].reshape(-1,3),dtype='f')
            node=UsdGeom.Mesh.Define(stage,self.path+'/Grip'+str(j))
            node.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts))
            idx=np.arange((c-a)*16)
            i=16*(idx//16)+(idx+1)%16
            faces=np.stack([idx,i,i+16,idx+16],1).astype('i')
            node.CreateFaceVertexCountsAttr([4]*len(faces))
            node.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
            shape(node,(0.,0.,0.))
            P.MeshCollisionAPI.Apply(node.GetPrim()).CreateApproximationAttr('convexHull')
        rest=UsdGeom.Cylinder.Define(stage,'/World/CurryKnifeRest')
        rest.CreateAxisAttr('Z')
        rest.CreateHeightAttr(.009)
        rest.CreateRadiusAttr(.015)
        shape(rest,self.origin-[0.,0.,.0045])
        box('/World/CurryBoard',self.code.board-[0.,0.,.011],(.368,.264,.022))
        for n,pt in enumerate(self.code.axles):
            root=UsdGeom.Capsule.Define(stage,'/World/CurryRoot'+str(n))
            root.CreateAxisAttr('X')
            root.CreateRadiusAttr(.0263+.0006*n)
            root.CreateHeightAttr(float(2*(self.code.L[n]-.0263-.0006*n)))
            shape(root,pt)
        # Collision envelopes of the fixed, still-loaded sources flanking
        # the knife rack. No liquid/solid transfer is inferred from contact.
        for k,o in self.code.src.items():
            geo=UsdGeom.Cylinder.Define(stage,'/World/CurrySource'+str(k))
            geo.CreateAxisAttr('Z')
            height={2:.084,3:.055,4:.031}[k]
            geo.CreateHeightAttr(height+.007)
            geo.CreateRadiusAttr({2:.134,3:.122,4:.064}[k])
            shape(geo,o+[0.,0.,(height-.007)/2])
        self.mic=self.load('instruments').Ears()
        self.history=(0,0,0,0,0.,0.,False,None)

    def attach(self):
        import omni.physics.tensors as tensors
        self.view=tensors.create_simulation_view('numpy',self.host.sid)
        self.all=self.view.create_rigid_body_view('/World/Cell*')
        self.idx=np.array([list(self.all.prim_paths).index(p) for p in self.paths[:5]],np.uint32)
        self.zero={'BurnerCtrl0':self.host.read('BurnerCtrl0')[1].copy()}
        self.state=self.initial
        self.knife=self.view.create_rigid_body_view(self.path)
        assert self.knife.count==1
        self.zvel=self.all.get_velocities()[self.idx,2].copy()
        self.loads=self.state.loads.copy()

    def dial(self,name):
        r=self.host.read(name)[1]@self.zero[name].T
        return math.atan2(r[1,0],r[0,0])


    def blade_resistance(self,s,dt):
        # Batch.mechanics, knife/lime branch, driven by the real 240 Hz
        # blade position and vertical velocity. Wrist motors are absent here.
        import carb
        g=s.tools['knife']
        d=g.p-self.code.lime
        f=rest=0.
        # The complete 60 mm fruit must fit along the 174 mm edge.
        if abs(d[1])<=.057 and abs(d[0])<.002:
            if abs(d[2])<.030 and g.v[2]<0:
                f=min(6.,-g.v[2]*19.)
                s.contact=max(s.contact,f)
                s.fract+=f*(-g.v[2])*dt
                s.bisect=max(s.bisect,min(1.,(.030-d[2])/.060))
            if d[2]<=-.030 and s.bisect>.78:s.bisect=1.
        elif s.bisect==0:
            # Uncut flesh resists an off-axis approach. A compliant stop
            # cannot issue a cut or change the native lime inventory.
            r2=d[0]**2+max(0.,abs(d[1])-.087)**2
            if r2<.030**2 and d[2]>-.030:
                pen=math.sqrt(.030**2-r2)-d[2]
                if pen>0:rest=max(0.,min(45.,2200.*pen-17.*g.v[2]))
        if f+rest:
            self.host.sim.apply_force_at_pos(self.host.sid,PS.sdfPathToInt(self.path),
                carb.Float3(0.,0.,float(f+rest)),carb.Float3(*map(float,g.p)),'Force')
        return dict(edge_m=g.p.copy(),edge_v_m_s=g.v.copy(),force_N=f,off_axis_N=rest,depth=s.bisect)

    def passive(self,i,dt):
        # Integrate the selected material grid using the previous measured
        # valve. Each physical load is then applied for all twelve substeps.
        import carb
        s=self.state
        if not i:s.integrate(1)
        self.edge=self.blade_resistance(s,dt)
        for j,force in enumerate(s.loads):
            if force>0.:
                pt=carb.Float3(*map(float,self.code.stations[j]))
                self.host.sim.apply_force_at_pos(self.host.sid,PS.sdfPathToInt(self.paths[j]),
                    carb.Float3(0.,0.,-float(force)),pt,'Force')

    def observe(self,i,dt):
        s=self.state
        g=s.tools['knife']
        g.p[:]=self.knife.get_transforms()[0,:3]
        g.v[:]=self.knife.get_velocities()[0,:3]
        g.support_N=0.
        for a,b,_,_,j,_ in self.hand[-1]['contacts']:
            if a.startswith(self.path+'/') or b.startswith(self.path+'/'):
                if not a.startswith('/World/robot_') and not b.startswith('/World/robot_'):
                    g.support_N+=abs(j[2])/dt
        angle=self.dial('BurnerCtrl0')
        if i==11:
            s.z=self.all.get_transforms()[self.idx,2].astype(float)
            if np.max(np.abs(s.z-self.code.stations[:,2]))>.003:raise RuntimeError('unstable scale')
            s.gas=min(1.,abs(angle)/math.radians(110))
            v=self.all.get_velocities()[self.idx,2]
            self.loads=s.loads+self.code.tare*(self.code.G+(v-self.zvel)*20.)
            self.zvel=v.copy()
        return dict(valve_rad=angle,edge=self.edge,knife_m=g.p.copy(),knife_v=g.v.copy(),knife_support_N=g.support_N)

    def project(self):
        s=self.state
        i=s.tick
        if i!=self.tick or abs(i*.05-s.clock)>1.e-6 or max(abs(s.inventory()))>1.e-6:raise RuntimeError('mass or clock')
        mass,lot,radii=s.mass,s.kind,s.radius
        m=dict(names=self.code.names,issue=self.code.issue)
        x=dict(liq=s.liq,T=s.T,loc=s.loc,done=s.done,power=s.power,melt=s.melt,heat=s.heat,shear=s.shear,
            boil=s.boil,probe_force=s.probe_force,gas=s.gas,damage=s.damage,peel=s.peel,depth=s.depth,
            juiced=s.juiced,issued=s.issued,waste=s.waste,bisect=s.bisect,loads=self.loads,p=s.p[s.loc>0],
            airborne=int(np.sum(s.loc==-3)),held=s.solid(-2),torque=sum(abs(q.torque) for q in s.tools.values()),
            drive=sum(np.linalg.norm(q.force) for q in s.tools.values()),velocity=np.max(np.linalg.norm(s.v,axis=1)))
        onion,aroma,simmer,postwilt,boiling,work,spinach_added,tender=self.history
        scales=[('g',1),('ml',1.01),('g',1),('g',1),('g',1),('ml',1),('count',134),
                ('tbsp',13.8),('count',3.5),('g',1),('tbsp',16),('tbsp',16),('count',78),('g',1),('g',1)]
        l=x['liq'][0]
        temp=x['T'][0]
        loc=np.array(x['loc'])
        done=np.asarray(x['done'])
        if not i and ((loc!=-1).any() or done.any() or any(l)):
            raise ValueError('curry reset')
        # Time from actual contact with heated melted oil to first
        # garlic arrival, including the onion warming in the fat.
        if min(l[6],l[7],x['power'])>0 and x['melt']>.999 and x['heat'][0]>temp:
            if not l[8]:onion+=1
        if min(l[8],l[9],x['power'])>0 and not l[10] and temp>55:aroma+=1
        if l[10]>0 and l[11]>0 and not l[1]:work+=x['shear']*.05
        if min(l[1],l[5])>0 and temp>=99.85 and x['boil']>.04:
            boiling=max(boiling,sum(l))
        # A spoon check can be repeated. Keep the latest measured root
        # conversions before any spinach enters; later heat cannot qualify.
        spinach_added=spinach_added or bool((loc[56:136]==0).any())
        if not spinach_added:
            tender=done[:56].copy()
            # test_peak is a lifetime maximum. Count later simmering
            # after the spoon is unloaded using the current force.
            if boiling and 0<x['gas']<.9 and temp>=95 and x['boil']>0 and x['probe_force']==0:
                simmer+=1
        if tender is None:raise ValueError('missing pre-spinach root measurements')
        if temp>70 and (loc[56:136]==0).all() and min(done[56:136])>.94:postwilt+=1
        peeled=min(map(min,x['peel']))>=.999 and min(map(min,x['depth']))>=.999
        ids,on_rice,nuts=_layers(x,mass,lot,loc,radii) if (loc>0).any() else ([],float(mass[loc>0].sum()),float(mass[(loc>0)&(lot==4)].sum()))
        # Conversion-weighted mass and whole tender chunks are distinct.
        values=dict(cooked_sweet_potato_g=float(mass[:56]@done[:56]),spinach_breakdown=x['damage'],
            fully_wilted_hot_s=postwilt/20,
            onion_fry_s=onion/20,aromatics_s=aroma/20,peeled_chunks_g=float(mass[:56].sum())*peeled,
            paste_mix_J=work,boiling_liquid_g=boiling,uncovered_simmer_s=simmer/20,
            tender_potato_g=float(mass[:56][1.1+13.4*(1-tender)<=3.3].sum()),
            wilted_spinach_g=float(mass[56:136][done[56:136]>.94].sum()),lime_juice_g=x['juiced'],
            min_curry_on_rice_g=on_rice,peanuts_on_food_g=nuts,servings=len(ids))
        ledger={}
        for k,(name,g,(unit,scale)) in enumerate(zip(m['names'],m['issue'],scales)):
            used=g-x['issued'][k]
            if k in (0,2,3,4):
                used=float(mass[(lot==k)&(loc!=-1)].sum())+x['waste'][k]
            elif k==12:used=g*int(x['bisect']>=1 and x['juiced']>0)
            if not -1e-6<=used<=g+1e-6:raise ValueError('curry stock '+name)
            used=min(g,max(0.,used))
            ledger[name.replace('_',' ')]=dict(unit=unit,issued=g/scale,used=used/scale,remaining=(g-used)/scale)
        support=min(x['loads'][1:])
        if x['airborne'] or x['held']>1e-7 or (loc<0).any() or x['torque']:ids=[]
        row=dict(tick=i,values=values,lots=ledger,served_ids=ids,assist_N=x['drive'],
                   min_support_N=support,max_speed_m_s=x['velocity'])

        self.history=(onion,aroma,simmer,postwilt,boiling,work,spinach_added,tender)
        self.assist+=row['assist_N']
        g=s.tools['knife']
        row['max_speed_m_s']=max(row['max_speed_m_s'],np.linalg.norm(g.v))
        row.update(knife_m=g.p,knife_shift_m=np.linalg.norm(g.p-self.origin),knife_support_N=g.support_N,
            blade_peak_N=s.contact,fracture_J=s.fract,knife_speed_m_s=np.linalg.norm(g.v),knife_lift_m=g.p[2]-self.origin[2],bisect=s.bisect,
            substeps=self.rows,finger_m=[self.host.read('robot_fl_link'+j)[0] for j in ('7','8')],energy_J=s.energy,pan_C=s.heat[0],gas=s.gas,
            cell_z=s.z,loads_N=self.loads,bulk_C=s.T,used_power_W=s.power,inventory_error=s.inventory())
        return row

    def surface(self):
        self.ready()
        return {'/World/Batch/enamel':273.15+self.state.heat[0],'/World/Batch/porcelain':273.15+self.state.heat[1:].mean()}
    def publish(self):
        delta=self.state.tools['knife'].p-self.origin
        for mesh,verts,idx in self.knifemesh.values():
            points=verts.copy()
            points[idx]+=delta
            mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
            mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.array([points.min(0),points.max(0)])))
        if self.state.bisect!=self.shown_depth:
            fruit=self.surface_builder(self.state)
            fruit.citrus()
            for key,(points,_,_,_,_) in fruit.finish().items():
                mesh=self.citrus[key]
                mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
                mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.array([points.min(0),points.max(0)])))
            self.shown_depth=self.state.bisect
    def listen(self):
        import copy
        source=self.state
        if source.fract:
            source=copy.copy(source)
            source.active='knife' # localize the measured fracture work at the blade
        return self.mic.block(source,np.mean(self.ears[-1],axis=0))
    def release(self):self.view=self.all=None


def _layers(x,mass,lot,loc,radii):
    # Use only projected overlaps with underlying food, with the upper
    # centre above the lower one. Count each qualifying particle once.
    # This is a lower bound on toppings. No sauce volume credit here.
    indices=np.flatnonzero(loc>0)
    if len(indices)!=len(x['p']):raise ValueError('missing bowl positions')
    pos=np.asarray(x['p'])
    served=[]
    root=[]
    nuts=0.
    for j in range(1,5):
        ids=indices[loc[indices]==j]
        q=pos[loc[indices]==j]
        kind=lot[ids]
        def above(upper,lower):
            a,b=q[upper],q[lower]
            rad=radii[ids]
            dxy=np.linalg.norm(a[:,None,:2]-b[None,:,:2],axis=2)
            return ids[upper][((a[:,None,2]>b[None,:,2])&(dxy<rad[upper,None]+rad[lower])).any(1)]
        curry=(kind==0)|(kind==2)
        on=above(curry,kind==3)
        topping=above(kind==4,curry)
        root.append(float(mass[on].sum()))
        nuts+=float(mass[topping].sum())
        if (len(on) and len(topping) and (kind==0).any() and (kind==2).any()
            and x['liq'][j][1]>0 and x['loads'][j]>0):
            served.append(str(j)+'/'+','.join(map(str,ids)))
    return served,min(root),nuts
