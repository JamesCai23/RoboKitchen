"""Single-stage ALOHA station with native utensil mechanics and no scripted policy."""
import ast, importlib, importlib.util, sys, os, math, types
from pathlib import Path
import numpy as np
from pxr import UsdPhysics as P

TASK='09C2'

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
import time,json,shutil,subprocess
from pxr import PhysxSchema
DT=.05
def fracture_area(skin,b):
    skin.paint(b)
    faces=[v for key,v,zone in skin.fields if key.endswith('Crumb')]
    assert len(faces)==2
    # Count paired facets of the actual opposing faces whose vertices
    # have all separated. Ignore end caps and intersecting folds.
    a,c=[v.reshape(17,-1,3) for v in faces]
    def quad(x):
        y=np.roll(x,-1,axis=1)
        return x[:-1],y[:-1],y[1:],x[1:]
    d=a[:,:,1]-c[:,:,1]
    ok=np.minimum.reduce(quad(d))>0
    total=0.
    for f in (a,c):
        x,y,z,w=quad(f)
        for j,k in ((y,z),(z,w)):
            area=.5*np.linalg.norm(np.cross(j-x,k-x),axis=2)
            total+=area[ok].sum()
    return float(total*1e6),int(ok.sum()),float(d.min())

class Adapter(Station):
    steps_per_tick=6
    def install(self):
        h=self.host
        s=self.stage=h.stage
        tmp=Path(h.root)/'native'
        shutil.copytree(self.folder,tmp,ignore=shutil.ignore_patterns('*.so','__pycache__'))
        sys.modules[self.pkg].__path__=[str(tmp)]
        refs=next(p/'references' for p in self.folder.parents if p.name==TASK)
        self.cal=json.loads((self.folder.parent/'amounts.json').read_text())['lots']
        def change(name,a,b):
            p=tmp/(name+'.py')
            data=p.read_text()
            if data.count(a)!=1:raise ValueError('stale '+name)
            p.write_text(data.replace(a,b))
        change('scene',"Path.cwd().parent/'references/runtime/scenes/kitchen_09'",repr(str(refs/'runtime/scenes/kitchen_09')).join(('Path(',')')))
        change('kernel',"Path.cwd()/'skin.so'","Path(__file__).with_name('skin.so')")
        for k in ('Barrier(8)','ThreadPoolExecutor(8,','submit(ready.wait) for _ in range(8)'):
            change('kernel',k,k.replace('8','1'))
        subprocess.run(['c++','-std=c++17','-O3','-fPIC','-shared',str(tmp/'skin.cpp'),'-o',str(tmp/'skin.so')],check=True)
        self.sc=self.module('scene')
        self.masses=self.sc.build(s)
        self.sc.bowl_contact(s)
        self.b=self.module('material').Batch()
        self.food=self.module('appearance').Food(s)
        self.sound=self.module('evidence').Sound()
        self.drives={}
        for name,stiff,damp,cap in [('Door',100.,11.,31.),('Bake',0.,.027,1.4)]:
            drive=P.DriveAPI.Apply(s.GetPrimAtPath('/World/'+name+'/Mount'),'angular')
            drive.CreateTypeAttr('force');drive.CreateStiffnessAttr(stiff);drive.CreateDampingAttr(damp)
            drive.CreateMaxForceAttr(cap);drive.CreateTargetPositionAttr(0.);self.drives[name]=drive
        scene=PhysxSchema.PhysxSceneAPI.Apply(s.GetPrimAtPath('/World/physics'))
        scene.CreateEnableGPUDynamicsAttr(False);scene.CreateBroadphaseTypeAttr("MBP");scene.CreateSolverTypeAttr("TGS")
        # PhysX creates contact reporters while attaching, before views exist.
        bodies=[p for p in s.Traverse() if p.HasAPI(P.RigidBodyAPI)
                and P.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get()]
        self.paths=[str(p.GetPath()) for p in bodies if p.GetName() in {*self.masses,'Bake','Door'}]
        for p in bodies:
            PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.)

        self.sim=h.sim
        self.cream=self.egg_work=self.sift=self.chips=0.
        self.rack_start={};self.cool={};self.fractures={}
    def start(self):
        import omni.physics.tensors as tensors
        paths=self.paths
        self.sid=self.host.sid
        self.sv=tensors.create_simulation_view('numpy',self.sid)
        # PhysX allocates its global tensor lazily. Prime every complete view
        # and every array before indexing any selected body.
        self.all=self.sv.create_rigid_body_view(paths)
        self.contact=self.sv.create_rigid_contact_view(paths)
        if self.contact is None or self.contact._backend is None:
            raise RuntimeError(f"PhysX did not register contact reporters for {paths}")
        pose=self.all.get_transforms().copy();vel=self.all.get_velocities().copy();m=self.all.get_masses().copy()
        net=self.contact.get_net_contact_forces(.0001).copy()
        sensors=list(self.contact.sensor_paths)
        if set(sensors)!=set(paths) or net.shape!=(len(paths),3) or len(pose)!=len(paths):
            raise RuntimeError(f"Incomplete native views: {sensors}, {net.shape}, {pose.shape}")
        self.names=[p.rsplit('/',1)[-1] for p in self.all.prim_paths];self.ix={n:i for i,n in enumerate(self.names)}
        missing=set([*self.masses,'Door','Bake'])-self.ix.keys()
        if missing:raise RuntimeError(f"native actors missing {sorted(missing)}")
        self.ids=np.arange(len(pose),dtype=np.uint32);self.mass=m.reshape(-1)
        self.target={};self.tilt={}
        self.feedback={};self.actuator={};self.validation=False;self.paper_clips=set();self.contact_names=['Spoon','Wood','Blade','Tray0','Tray1']
        self.contact_ids=[sensors.index('/World/'+n) for n in self.contact_names]
        self.net=net[self.contact_ids]
        self.impacts={};self.last_contact=np.linalg.norm(self.net,axis=1)
        print('PRIMED',pose.shape,vel.shape,m.shape,net.shape,dict(zip(self.contact_names,self.contact_ids)),flush=True)
        self.tick=0;self.peak={};self.work={};self.loads={};self.sim_t=0.
        self.read(pose,vel)

        self.snapshot()
    def read(self,pose,vel):
        self.xyz={n:pose[i,:3].astype(float) for n,i in self.ix.items()};self.velocity={n:vel[i].astype(float) for n,i in self.ix.items()}
        self.angle={n:2*math.atan2(float(pose[i,4 if n=='Bake' else 3]),float(pose[i,6])) for n,i in self.ix.items()}

    def step(self):
        self.begin=time.monotonic()
        h=DT/6;pose=self.all.get_transforms().copy();vel=self.all.get_velocities().copy()
        peak=np.zeros(len(pose));work=np.zeros(len(pose));raw_target=dict(self.target)
        command_angle=dict(self.tilt)
        for name in self.target:command_angle.setdefault(name,0.)
        onset=np.zeros(len(self.contact_names))
        # Dry native bodies. Solve the payload reaction with the actuator limit
        # before applying the resultant. Unpowered tools receive the load too.
        carried={k:v*.001 for k,v in self.b.loads().items() if k in self.ix}
        gravity=np.array([0.,0.,9.81])
        self.feedback={k:-m*gravity for k,m in carried.items()}
        self.actuator={};self.loads={}
        self.b.probe_trace=[];self.b.snap_j=0.
        for substep in range(6):
            force=np.zeros((len(pose),3),np.float32);torque=np.zeros_like(force)
            for tool in carried:force[self.ix[tool]]=self.feedback[tool]
            if raw_target or self.tilt or self.paper_clips:raise RuntimeError("unexpected controller")
            self.all.apply_forces_and_torques_at_position(force,torque,None,self.ids,True)
            self.sim.simulate(h,self.sim_t);self.sim.fetch_results();self.sim_t+=h
            applied=force.copy()
            for name,drive in self.actuator.items():applied[self.ix[name]]=drive
            work+=h*np.sum(applied*vel[:,:3]+torque*vel[:,3:],axis=1)
            peak=np.maximum(peak,np.linalg.norm(applied,axis=1))
            pose=self.all.get_transforms().copy();vel=self.all.get_velocities().copy()
            self.net=self.contact.get_net_contact_forces(h)[self.contact_ids]
            forces=np.linalg.norm(self.net,axis=1)
            onset+=np.maximum(forces-self.last_contact,0)*h
            self.last_contact=forces
        previous=self.xyz
        self.read(pose,vel);self.tick+=1
        self.impacts=dict(zip(self.contact_names,onset))
        # A swept support starts exactly at the previous measurement, including
        # on acceleration and braking ticks. Keep full velocities in the log.
        sweep=dict(self.velocity)
        for name in ('Paper0','Paper1','Blade','Spoon'):
            sweep[name]=(self.xyz[name]-previous[name])/DT
        self.b.advance(self.xyz,self.angle,sweep)

    def advance(self):
        self.step()
        self.camera=types.SimpleNamespace(eye=self.ears().mean(0),right=-self.host.base_pose()[1][:,1])
        self.pcm,_=self.sound.packet(self)
    def finish_tick(self):
        if self.tick!=self.host.tick or abs(self.tick/20-self.b.material_clock)>1.e-6:raise RuntimeError('material clock')
        self.snapshot()
    def snapshot(self):
        b=self.b
        m=b.snapshot()
        if not np.allclose(m['raw_g']+m['bowl_g']+m['total_g']+m['flight_g'],self.sc.GRAM,atol=1.e-7,rtol=0.):
            raise ValueError('mass closure')
        lots={}
        for k,g,left in zip(self.sc.LOT,self.sc.GRAM,m['raw_g']):
            item=self.cal[k]
            if item['charged_g']!=g or not -1.e-7<=left<=g+1.e-7:raise ValueError(k)
            q=item['quantity'];r=max(0.,left)*q/g
            lots[k.replace('_',' ')]=dict(issued=q,unit=item['unit'],used=q-r,remaining=r)
        if b.shear_w>0 and not sum(b.bound[3:]):self.cream=max(self.cream,sum(b.bound[:3]))
        if b.bound[4]>0 and not b.bound[5]+b.loose[5]:self.egg_work+=b.shear_w*DT
        if b.bound[5]>0 and abs(b.loads()['Sieve'])<1.e-7:
            self.sift=max(self.sift,b.bound[5])
            self.chips=max(self.chips,b.bound[8])
        table=m['cookies']
        aligned=[math.dist(self.xyz['Paper'+k][:2],self.xyz['Tray'+k][:2])<.014 and
                 0<self.xyz['Paper'+k][2]-self.xyz['Tray'+k][2]<.01 for k in '01']
        papers=[sum(c['support']==n and c['support_N'][n]>0 for c in table) for n in ('paper_0','paper_1')]
        times=[c['oven_s'] for c in table]
        edge=[c['zone_g'][0] if c['set'][0]>.5 and c['browning'][0]>max(0,c['browning'][2]) else 0. for c in table]
        area=[]
        for c in table:
            i=c['id']
            if c['support']=='wire_rack' and c['support_N']['wire_rack']>0:
                T=c['zone_C'][2]
                t0,T0=self.rack_start.setdefault(i,(c['rack_s'],T))
                if c['rack_s']>t0:self.cool[i]=max(self.cool.get(i,0.),T0-T)
            if c['fracture']>0:
                if c['blade_deflection_m'] or m['probe_N']:continue
                if i-1>=len(self.food.skins):raise ValueError('missing crumb mesh')
                mm2,n,margin=fracture_area(self.food.skins[i-1],b)
                if n and margin>0:area.append(mm2)
        served=[c for c in table if c['support'] in ('plate','wire_rack') and c['support_N'][c['support']]>0]
        # At reset there are no cookies. This is an empty population, not an unmeasured bake.
        values=dict(distinct_cookie_ids=len({c['id'] for c in table}),finished_cookies=sum(c['set'][2]>.5 and c['browning'][0]>0 for c in served),
             mixed_dough_g=sum(b.bound),formed_cookies=len(table),baked_cookies=sum(c['set'][2]>.5 and c['browning'][0]>0 for c in table),
             lined_sheets=sum(aligned),butter_sugar_cream_g=self.cream,egg_mix_J=self.egg_work,sifted_flour_g=self.sift,chips_in_dough_g=self.chips,
             first_sheet=papers[0],second_sheet=papers[1],unique_dough_ids=len({c['id'] for c in table}),
             min_bake_s=min(times) if times else sum(times),max_bake_s=max(times) if times else sum(times),
             min_browned_edge_g=min(edge) if edge else sum(edge),racked_ids=len(self.cool),
             rack_cooling_K=min(self.cool.values()) if self.cool else sum(self.cool.values()),
             broken_crumb_mm2=sum(area),sample_plate_g=sum(c['net_g'] for c in served if c['support']=='plate'))
        contacts=self.contacts()
        assist=max([abs(m['probe_N']),sum(contacts.values())]+[c['support_N'][k] for c in table for k in ('palette_knife','teaspoon')])
        support=[c['support_N'][c['support']] for c in served] or list(np.linalg.norm(self.net[-2:],axis=1))
        velocity=[math.hypot(*c['velocity']) for c in served] or [np.linalg.norm(self.velocity['Tray'+j][:3]) for j in '01']
        self.packet=plain(dict(tick=self.tick,source='native:'+str(self.tick),values=values,lots=lots,
            served_ids=[c['support']+'/'+str(c['id']) for c in served],assist_N=assist,min_support_N=min(support),
            max_speed_m_s=max(velocity),angle_deg=math.degrees(self.angle['Bake']),oven_C=b.oven,contacts=contacts,tray_m=self.xyz['Tray0']))
    def target_pose(self):return self.host.read('Bake')[0]
    def sync_display(self):
        if self.display==self.tick:return
        self.food.draw(self.b,self.xyz,self.angle)
        self.display=self.tick
    def surface(self):
        out={'/World':295.15,'/World/Cooker':273.15+self.b.oven,'/World/Tray0':273.15+self.b.pan[0],'/World/Tray1':273.15+self.b.pan[1]}
        for skin in self.food.skins[:self.b.n]:
            for key,_,zone in skin.fields:out[key]=273.15+float(np.mean(self.b.temp[skin.i,np.asarray(zone,dtype=int)]))
        return out
    def close(self):
        self.food.surfaces.pool.shutdown(wait=True)
        self.sv.invalidate()
