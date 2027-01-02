"""Single-stage ALOHA station with native utensil mechanics and no scripted policy."""
import ast, importlib, importlib.util, sys, os, math, types
from pathlib import Path
import numpy as np
from pxr import UsdPhysics as P

TASK='07P'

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

class Adapter(Station):
    steps_per_tick=12
    def install(self):
        from scipy.signal import lfilter
        self.valve='/World/WaterValve'
        self.code=self.module('solver')
        self.d=self.code.Bench('robot',tap=self)
        self.drive=P.DriveAPI.Apply(self.host.stage.GetPrimAtPath(self.valve+'/joint'),'angular')
        self.drive.CreateTargetPositionAttr(0.)
        self.drive.CreateTargetVelocityAttr(0.)
        self.drive.CreateMaxForceAttr(.23)
        self.drive.CreateStiffnessAttr(1.2)
        self.drive.CreateDampingAttr(.019)
        (Path.cwd()/'kit_runtime').mkdir(exist_ok=True)
        self.k=self.module('scene').Kitchen(self.host.stage,self.d,self.host.out)
        self.sound=self.subset("sensors",{"Stereo"},dict(np=np,TAU=2*math.pi,lfilter=lfilter)).Stereo()
    def _init652(self):
        from pxr import PhysicsSchemaTools
        self.pads652=tuple(('robot_'+s+'_link7','robot_'+s+'_link8')for s in ('fl','fr'))
        self.ids652={n:PhysicsSchemaTools.sdfPathToInt('/World/'+n) for hand in self.pads652 for n in hand}
        self.prev652={}
        self.grips652={}
        self.hist652=[]
        self.native652=self.d.integrate
        self.d.integrate=self.apply652
        # The solver provides guided, mass-bearing translational collets.
        # Only unbroken roots share one transverse section.
        self.group652=np.array([ids[0]for ids in self.d.parents])

    def apply652(self,ids,goal,qgoal):
        import carb
        d=self.d;c=self.code
        if len(ids) or goal is not None:raise ValueError('unexpected demonstration drive')
        active=set()
        requests=[];targets=[]
        for side,names in enumerate(self.pads652):
            (a,A),(b,B)=[self.host.read(n)for n in names]
            p=a+.000985*A[:,1];q=b-.000985*B[:,1]
            mid=(p+q)*.5
            last=self.prev652.get(side,mid)
            self.prev652[side]=mid
            gap=math.dist(p,q)
            ok=False
            if .001<gap<.046 and abs(p[0]-q[0])>.68*gap:
                v=d.p[self.group652]
                delta=mid-v
                near=(np.abs(delta[:,1])<c.L*.48)&(np.abs(delta[:,0])<c.R)&(np.abs(delta[:,2])<c.R)
                for raw in np.flatnonzero(near):
                    i=int(raw);jj=d.parents[i]
                    if active.intersection(jj) or np.max(np.ptp(d.p[jj],axis=0))>.0005:continue
                    centre=v[i]
                    x,z,rad=c.profile(i,np.array([p[1],q[1]])-centre[1],np.arctan2([p[2]-centre[2],q[2]-centre[2]],[p[0]-centre[0],q[0]-centre[0]]))
                    rel=np.array([p,q])-centre
                    dx=rel[:,0]-x
                    if dx[0]*dx[1]>=0:continue
                    depth=rad-np.hypot(dx,rel[:,2]-z)
                    if min(depth)<=0.:continue
                    mass=d.mass[jj].sum()
                    old=self.grips652.get(side)
                    anchor=mid-centre if old is None or old[0]!=i else old[1]
                    stretch=mid-centre-anchor
                    if np.linalg.norm(stretch)>.014:continue
                    dv=(mid-last)/c.H-d.v[jj[0]]
                    N=min(11.,1200.*float(min(depth)))
                    force=mass*(3700.*stretch+96.*dv)
                    force*=min(1.,2*.55*N/max(1.e-12,np.linalg.norm(force)),mass*52/max(1.e-12,np.linalg.norm(force)))
                    axis=(q-p)/gap
                    reaction=np.array([-force*.5-N*axis,-force*.5+N*axis])
                    for name,pt,F in zip(names,(p,q),reaction):
                        self.host.sim.apply_force_at_pos(self.host.sid,self.ids652[name],carb.Float3(*map(float,F)),carb.Float3(*map(float,pt)),'Force')
                    # Invert only the force input to the native guided constraint. No position,
                    # velocity or joint state is set here. Original force clamp stays active.
                    targets.extend(d.p[jj]+(force/mass+145.*d.v[jj]-c.G)/7100.)
                    requests.extend(jj)
                    active.update(jj)
                    self.hist652.append(dict(substep=d.now%12,origin=i,ids=jj.copy(),pads_m=[p,q],reaction_N=reaction,force_N=force,compression_m=depth,normal_N=N))
                    self.grips652[side]=(i,anchor);ok=True
                    break
            if not ok:self.grips652.pop(side,None)
        if not requests:return self.native652(ids,goal,qgoal)
        j=np.array(requests,dtype=int)
        return self.native652(j,np.asarray(targets),d.rot[j].copy())
    def start(self):
        self._init652()
        h=self.host
        self.elapsed=.00001
        h.sim.simulate(self.elapsed,0.);h.sim.fetch_results()
        for _ in range(144):self.integrate()
        self.reset_elapsed=self.elapsed
        self.snapshot()
    def integrate(self):
        self.host.sim.simulate(1/240,self.elapsed)
        self.host.sim.fetch_results()
        self.elapsed+=1/240
    def target_pose(self):
        tr=self.host.eng.get_rigidbody_transformation(self.valve)
        if not tr['ret_val']:raise RuntimeError('missing valve')
        return np.array([float(v) for v in tr['position']])
    def step(self,cmd):
        if cmd!=0:raise ValueError("fixture torque request")
        self.integrate()
        pose=self.host.eng.get_rigidbody_transformation(self.valve)
        if not pose['ret_val']:raise RuntimeError(self.valve)
        q=pose['rotation']
        return abs((2*math.atan2(q[2],q[3])+math.pi)%(2*math.pi)-math.pi)
    def advance(self):
        self.hist652=[]
        self.d.step()
        if len(self.d.sound)!=12:raise RuntimeError('native audio block mismatch')
        self.pcm=self.sound.emit(self.d.sound)
    def finish_tick(self):
        self.tick=self.host.tick
        assert self.tick==self.d.tick and abs(self.elapsed-self.reset_elapsed-self.tick/20)<1e-7
        self.snapshot()
    def snapshot(self):
        b=self.d;c=self.code
        v=b.measure()
        v.update(min_support_N=float(b.normal[:52].min()),min_peeled_fraction=float((b.peeled/c.L[8:]).min()),
                 min_cut_work_J=float(b.cutwork.min()),spear_gauges=len({e['anchor'] for e in b.events if e['event']=='gauge'}))
        items={}
        for i in np.r_[0:8,20:36]:
            zone=next(('basket_'+k for k,inside in zip('ab',v['contents']) if i in inside),'-')
            items[b.names[i]]=dict(kind='spear' if i<8 else 'long_baton',
                        origin='bunch' if i<8 else 'carrot'+str(c.ORIGIN[i]-7),zone=zone,support_N=b.normal[i])
        self.packet=plain(dict(grip_load=self.hist652,native_force_N=b.force_sum,tick=b.tick,values=v,items=items,assist_N=float(np.linalg.norm(b.force_sum,axis=1).max())+sum(self.contacts().values())+sum(2*z['normal_N']/12. for z in self.hist652),
                  support_N=v['min_support_N'],valve_rad=b.angle,wetting_ml=b.hit,positions_m=b.p,temperatures_C=b.T))
    def sync_display(self):
        if self.display!=self.tick:
            self.k.update(self.d)
            self.display=self.tick
    def surface(self):
        d=self.d
        fields={'/World':294.65}
        for i,item in enumerate(self.k.living):
            if hasattr(item,'path'):fields[str(item.path)]=273.15+float(np.mean(d.T[i]))
        return fields
