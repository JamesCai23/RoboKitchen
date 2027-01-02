"""A single station, loaded via the selected solver package in an isolated namespace."""
from pathlib import Path
import importlib, importlib.util, json, math, os, sys
import numpy as np
from pxr import UsdPhysics as P, PhysxSchema as X, PhysicsSchemaTools as T

def plain(obj):
    if isinstance(obj,dict):return {str(k):plain(v) for k,v in obj.items()}
    if isinstance(obj,set):return sorted(plain(v) for v in obj)
    if isinstance(obj,(tuple,list,np.ndarray)):return [plain(v) for v in obj]
    if isinstance(obj,np.generic):obj=obj.item()
    if isinstance(obj,float) and not math.isfinite(obj):raise ValueError('nonfinite sensor value')
    return obj

class Base:
    spatial_paths=()
    substeps=1
    def __init__(self,h):
        self.host=h
        if (h.task,h.station["revision"])!=(TASK,REVISION):
            raise ValueError("Incorrect physical model")
        self.source=h.payload
        self.root=h.root.parent
        directory=self.source/'task'
        self.module='_behavior_'+h.task
        if self.module not in sys.modules:
            if (directory/'__init__.py').is_file():
                spec=importlib.util.spec_from_file_location(self.module,directory/'__init__.py',submodule_search_locations=[str(directory)])
                package=importlib.util.module_from_spec(spec)
                sys.modules[self.module]=package
                spec.loader.exec_module(package)
            else:
                import types
                package=types.ModuleType(self.module)
                package.__path__=[str(directory)]
                sys.modules[self.module]=package
        if Path(sys.modules[self.module].__path__[0])!=directory:raise RuntimeError('mixed task modules')
        self.tick=0
        self.display=-1
        self.rows=[]
        self.pending=False
        self.packet=self.pcm=self.meter=None
    def native(self,name):
        return importlib.import_module(self.module+'.'+name)
    def dynamic(self,paths):
        self.tracked=set()
        for path in paths:
            body=P.RigidBodyAPI.Get(self.host.stage,path)
            if not body or not body.GetRigidBodyEnabledAttr().Get() or body.GetKinematicEnabledAttr().Get():
                raise RuntimeError('missing movable body '+path)
            self.tracked.add(path.rsplit('/',1)[1])
    def probe_pose(self):
        tr=self.host.eng.get_rigidbody_transformation(self.probe)
        if not tr['ret_val']:raise RuntimeError(self.probe)
        return [float(tr['position'][i]) for i in range(3)]+[float(tr['rotation'][i]) for i in range(4)]
    def ears(self):
        pos,rot=self.host.base_pose()
        return pos+np.array([[.16,.043,1.64],[.16,-.127,1.64]])@rot.T
    def loads(self):
        out={}
        for pair,(impulse,point) in self.host.hits.items():
            if impulse<=0 or not any(k.startswith('robot_') for k in pair):continue
            for k in pair:
                if k in self.tracked:out[k]=out.get(k,0.)+20*float(impulse)
        return out
    def snapshot(self,values,**extras):
        loads=self.loads()
        self.packet=plain(dict(tick=self.tick,values=values,robot_force_N=sum(loads.values()),robot_loads_N=loads,
                               ears_m=self.ears(),substeps=len(self.rows),**extras))
    def ready(self):
        if self.packet is None or self.pending or self.rows or self.tick!=self.host.tick:raise RuntimeError('incomplete interval')
    def measure(self):
        self.ready()
        return {'physical':self.packet}
    def audio(self):
        self.ready()
        if self.pcm is None:raise RuntimeError('no sound interval')
        return self.pcm
    def durations(self):yield from (1/(20*self.steps_per_tick),)*self.steps_per_tick
    def before(self,dt):
        if self.pending or self.tick!=self.host.tick:raise RuntimeError('unexpected physics call')
        self.pre(dt)
        self.pending=True
    def after(self,dt):
        if not self.pending:raise RuntimeError('missing solve')
        self.rows.append(self.post(dt))
        self.pending=False
    def finish_tick(self):
        if self.pending or self.host.tick!=self.tick+1 or len(self.rows)!=self.steps_per_tick:raise RuntimeError('wrong tick')
        self.tick=self.host.tick
        self.commit()
        self.rows.clear()
    def sync_display(self):
        self.ready()
        if self.display!=self.tick:
            self.paint()
            self.display=self.tick
    def close(self):
        if self.meter is not None:
            for key in ('subscription','joint_subscription','sub'):
                if hasattr(self.meter,key):setattr(self.meter,key,None)
        self.meter=None

TASK='02C5'
REVISION='lemon104'
class Adapter(Base):
    """Live suspension, food reactions and material transport on native 120 Hz actors."""
    steps_per_tick=6
    probe='/World/C_Sugar'
    def _hand656(self,side):
        names=['robot_'+side+'_link'+j for j in ('7','8')]
        (u,R),(v,S)=[self.host.read(n) for n in names]
        a=u+.000985*R[:,1]
        b=v-.000985*S[:,1]
        return names,np.array([a,b]),R,float((b-a)@R[:,2])
    def _push656(self,names,points,reaction):
        import carb
        h=self.host
        for n,p in zip(names,points):
            h.sim.apply_force_at_pos(h.sid,T.sdfPathToInt('/World/'+n),
                    carb.Float3(*map(float,reaction*.5)),carb.Float3(*map(float,p)),'Force')
    def _open656(self,parent,k):
        # Frustum sidewalls with a base. The native vessel volume and
        # mouth are left open. Never close the mouth with a convex hull.
        from pxr import UsdGeom as G,Gf
        stage=self.host.stage
        lo,hi,h=self.m.vessels[k]
        thick=.0032 if k in ('Jar','Bowl','Jug') else .0023
        for j in range(24):
            phi=2*math.pi*j/24
            p=G.Mesh.Define(stage,parent+'/Rim656_'+str(j))
            points=[[rad*math.cos(a),rad*math.sin(a),z]for z,r in ((-.004,lo),(h,hi))
                      for rad in (r,r+thick) for a in (phi,phi+math.pi/12)]
            p.CreatePointsAttr(points)
            p.CreateFaceVertexCountsAttr([4]*6)
            p.CreateFaceVertexIndicesAttr([0,1,3,2,4,6,7,5,0,4,5,1,2,3,7,6,0,2,6,4,1,5,7,3])
            p.CreateSubdivisionSchemeAttr('none')
            p.MakeInvisible()
            P.CollisionAPI.Apply(p.GetPrim())
            P.MeshCollisionAPI.Apply(p.GetPrim()).CreateApproximationAttr('convexHull')
            X.PhysxCollisionAPI.Apply(p.GetPrim()).CreateContactOffsetAttr(.0002)
        p=G.Cylinder.Define(stage,parent+'/Floor656')
        p.CreateRadiusAttr(lo)
        p.CreateHeightAttr(.005)
        p.AddTranslateOp().Set(Gf.Vec3d(0.,0.,-.0025))
        p.MakeInvisible()
        P.CollisionAPI.Apply(p.GetPrim())
        X.PhysxCollisionAPI.Apply(p.GetPrim()).CreateContactOffsetAttr(.0002)

    def _hold656(self,q):
        c=self.c;m=self.m
        self.pair=None
        for side in ('fr','fl'):
            if self.link and self.link[0]!=side:continue
            names,pts,R,gap=self._hand656(side)
            mid=pts.mean(0)
            if not self.link:
                for i,r in enumerate(m.radius):
                    if self.state.damage[i]>.01:continue
                    ids=[m.idn[k] for k,d in m.halves(i)]
                    origin=q[ids,:3].mean(0)
                    v=pts-origin
                    if gap<.010 or gap>r*2+.004 or v[0]@v[1]>=0:continue
                    if max(np.linalg.norm(v,axis=1))>r+.003:continue
                    self.link=side,i,origin-mid
                    break
            if not self.link:continue
            _,i,offset=self.link
            ids=[m.idn[k] for k,d in m.halves(i)]
            if gap>2*m.radius[i]+.004 or np.linalg.norm(q[ids,:3].mean(0)-mid-offset)>.045:
                self.link=None
                c.held.clear()
                c.go[ids]=m.start[ids]
                return
            self.pair=names,pts,ids
            c.held.update(k for k,d in m.halves(i))
            c.go[ids,:3]=mid+offset
            return


    def install(self):
        from pxr import UsdGeom as G
        self.m=m=self.native('entry')
        self.link=self.pair=None
        self.toolN=0.
        self.paths={name:'/World/C_'+name for name in m.keys}
        for name, path in self.paths.items():
            if path in self.host.station.get("initial_positions_m", {}):
                prim = self.host.stage.GetPrimAtPath(path)
                m.start[m.idn[name], :3] = prim.GetAttribute('xformOp:translate').Get()
        self.state=f=m.Material()
        self.c=c=m.Controller.__new__(m.Controller)
        c.f=f;c.go=m.start.copy();c.held=set();c.loose={}
        c.energy=np.zeros(len(m.keys));c.effort=np.zeros_like(m.start)
        self.mic=m.Sound()
        self.whisk=self.sieved=self.time=0.
        self.viscosity=None;self.dry=None;self.dry_count=0
        self.initial={k:f.g(k) for k in f.pools};self.water=f.water
        for name,path in self.paths.items():
            stage=self.host.stage
            p=stage.GetPrimAtPath(path)
            P.RigidBodyAPI(p).CreateKinematicEnabledAttr(False)
            b=X.PhysxRigidBodyAPI.Apply(p)
            b.CreateAngularDampingAttr(0.);b.CreateLinearDampingAttr(0.);b.CreateSleepThresholdAttr(0.)
            X.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(.000001)
            # Use the native material laws for carrier-to-carrier and blade-food reactions.
            filtered=P.FilteredPairsAPI.Apply(p).CreateFilteredPairsRel()
            for other in self.paths.values():
                if other!=path:filtered.AddTarget(other)
            if name in m.vessels and name!='Sieve':
                self._open656(path,name)
                continue
            for g in p.GetChildren():
                if g.IsA(G.Mesh) and not any(n in g.GetName().lower() for n in ('liquid','sacs','pith','lining','surface')):
                    P.CollisionAPI.Apply(g);P.MeshCollisionAPI.Apply(g).CreateApproximationAttr('convexHull')
                    X.PhysxCollisionAPI.Apply(g).CreateContactOffsetAttr(.0002)
        self.dynamic(self.paths.values())
    def start(self):
        import omni.physics.tensors as tensors
        h=self.host;m=self.m
        d=self.body=m.Dynamics.__new__(m.Dynamics)
        d.root=tensors.create_simulation_view('numpy',stage_id=h.sid)
        v=d.globalView=d.root.create_rigid_body_view('/World/C_*')
        v.get_transforms()
        paths=list(v.prim_paths)
        d.ids=np.array([paths.index(self.paths[name]) for name in m.keys],np.uint32)
        d.forces=np.zeros((len(paths),3),np.float32);d.torque=np.zeros_like(d.forces)
        if not np.allclose(v.get_masses().reshape(-1)[d.ids],m.M,atol=1.e-6,rtol=0):raise ValueError('mass')
        p,V=d.read()
        if not np.allclose(p,m.start,atol=1.e-6,rtol=0):raise ValueError('reset')
        self.state.red={k:np.zeros(3) for k in m.keys}
        self.c.forces(p,V,dict(zip(m.keys,p)),0.)
        self.observe()
    def pre(self,dt):
        d=self.body;m=self.m;f=self.state;c=self.c
        if c.loose:raise RuntimeError('unsupported loose material')
        if not self.rows:
            f.contacts=[];f.discharge=[];f.flow={};f.stress=0.;f.slice.samples=[];f.clearances=[]
            f.impact={};f.sliceLoads=[];f.pressLoads=[];f.landings=[]
        q,V=d.read();p=dict(zip(m.keys,q))
        if not f.plated:
            rel=p['Bread'][:3]-p['Plate'][:3]
            if np.linalg.norm(rel[:2])<.024 and abs(rel[2])<.002:f.plated=True
        self._hold656(q)
        before=f.bathJ;count=len(f.contacts);elapsed=f.strokes
        f.interact(p,dict(zip(m.keys,V)),dt,1)
        f.clearances.append(f.jarGap)
        drag=[a for a in f.contacts[count:] if a[:2]==('Whisk','Bowl')]
        if f.bathJ>before and f.strokes>elapsed and drag and f.pools['Bowl'][6:10].sum()>0:
            if self.viscosity is None:self.viscosity=f.paste
            self.time+=dt
            self.whisk+=sum(np.dot(e[2],e[2])*e[4]/(.26+.31*5.655) for e in drag)
        F,t=c.forces(q,V,p,dt);d.forces[d.ids]=F;d.torque[d.ids,1]=t
        self.toolN=0.
        if self.pair:
            names,pts,ids=self.pair
            force=c.effort[ids,:3].sum(0)
            self._push656(names,pts,-force)
            self.toolN=np.linalg.norm(force)
        if not d.globalView.apply_forces_and_torques_at_position(d.forces,d.torque,None,d.ids,True):raise RuntimeError('load')
    def post(self,dt):return self.state.t
    def commit(self):
        m=self.m;f=self.state;c=self.c
        self.sieved+=sum(e[2] for e in f.landings if tuple(e[:2])==('Sieve','Jug'))
        q,V=self.body.read()
        if f.support>0 and f.plated and not f.g('Bread') and abs(V[m.idn['Bread'],2])<.0005 and not self.loads():
            self.dry_count+=1
            if self.dry_count>=10:self.dry=c.plate
        else:self.dry_count=0
        self.pcm,self.audio_power=self.mic.pcm(f,dict(zip(m.keys,q)),dict(zip(m.keys,V)))
        self.observe()
    def observe(self):
        f=self.state;m=self.m;c=self.c
        q,V=self.body.read()
        def lot(unit,n,u):
            if not -1e-7<=u<=n+1e-7:raise ValueError('ingredient')
            u=np.clip(u,0.,n)
            return dict(unit=unit,issued=n,used=u,remaining=n-u)
        lots={'lemon':lot('count',len(f.sections),np.sum(f.extracted[:2]>0)),
              'egg':lot('count',len(f.shells),np.sum(f.extracted[2:]>0)),
              'bath water':lot('ml',self.water/.962,self.water/.962*int(f.bathJ>0)),
              'toast':lot('slice',m.keys.count('Bread'),int(f.slice.mass.sum()>0))}
        for label,source in (('caster sugar','Sugar'),('butter','Butter')):
            total=self.initial[source];lots[label]=lot('g',total,total-f.g(source))
        jar=int(f.g('Jar')>0)
        toast=min(f.g('Bread'),f.slice.mass.sum())
        if toast>0 and self.dry is None:raise ValueError('missing dry toast weighing')
        vals=dict(filled_jars=jar,curd_g=sum(f.g(k) for k in ('Bowl','Jug','Jar','Bread','Sieve')),
            water_bath_heat_J=f.bathJ,melted_butter_g=f.pools['Bowl'][5]-f.solid,
            beaten_egg_g=f.beat*f.pools['Bowl'][6:10].sum(),whisk_work_J=self.whisk,heated_whisk_s=self.time,
            viscosity_gain_mPa_sec=1000*(f.paste-self.viscosity) if self.viscosity is not None else 0.,
            sieved_curd_g=self.sieved,removed_zest_g=f.pools['Sieve'][:2].sum(),
            jar_net_g=c.reading,toast_curd_g=toast,toast_samples=int(f.slice.mass.sum()>0),
            toast_sample_net_g=c.plate-self.dry if self.dry is not None else toast)
        ids=[m.idn[x] for x in ('Jar','Bread','Plate')]
        self.snapshot(vals,lots=lots,served_ids=['Jar'] if jar else [],grip=self.link and self.link[1],zest_g=f.zest,abrasion_J=f.work,shell_damage=f.damage,assist_N=sum(self.loads().values())+self.toolN,
            min_support_N=max(0.,min(c.effort[ids[0],2],c.effort[ids[2],2],f.support)),
            max_speed_m_s=np.linalg.norm(V[ids,:3],axis=1).max(),xyz_pitch=q,vel=V,
            material_s=f.heat_s,ports=f.pools,thermal=f.heat_observation(),bath_water_g=f.water,
            plate_g=c.plate,dry_g=self.dry,passive_stand_force_N=c.effort[:,:3],plate_reaction_N=f.support)
    def paint(self):pass
    def surface(self):
        f=self.state
        x={self.paths[k]:C+273.15 for k,C in f.T.items() if k in self.paths}
        x[self.paths['Bread']]=273.15+f.slice.temp;x[self.paths['Spoon']]=273.15+f.spoonT
        return x
