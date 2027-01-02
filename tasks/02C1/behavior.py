"""A single station, loaded via the selected solver package in an isolated namespace."""
from pathlib import Path
import importlib, importlib.util, json, math, os, sys
import numpy as np
from pxr import Gf, UsdGeom as G, UsdPhysics as P, PhysxSchema as X, PhysicsSchemaTools as T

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

TASK='02C1'
REVISION='rice114'
class Adapter(Base):
    """Mechanical knob and lid feedback to the selected physical pan and rice model."""
    steps_per_tick=12
    probe='/World/valve1'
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
    def _edge656(self):
        from scipy.spatial.transform import Rotation
        b=self.state;m=self.m
        self.force=np.zeros(3)
        for side in ('fr','fl'):
            if self.held and self.held[0]!=side:continue
            names,pts,R,gap=self._hand656(side)
            mid=pts.mean(0)
            if self.held is None:
                v=(pts-b.knife)@m.blade_matrix(b.ka,b.flat)
                u=(-v[:,1]-.5*b.kl)/.11
                if min(u)<0. or max(u)>1. or v[0,0]*v[1,0]>=0:continue
                if max(np.hypot(v[:,0],v[:,2]-.033-.006*u)-(.009+.003*u))>0.:continue
                self.held=side,b.knife-mid,R.copy(),b.ka
            _,off,base,yaw=self.held
            theta=float(Rotation.from_matrix(R@base.T).as_rotvec()[2])
            goal=mid+m.rot(theta)@off
            if gap>.023 or gap<.001 or np.linalg.norm(goal-b.knife)>.04:
                self.held=None
                break
            b.ka=yaw+theta
            tip=None
            for i,(name,p,h,a,length,strength) in enumerate(b.cuts):
                if b.ready[i] or name.startswith('garlic') or abs(a-b.ka)>.012:continue
                if np.linalg.norm(b.knife[:2]-p[:2])<.0035 and b.knife[2]<p[2]+h:
                    tip=p
                    break
            last=b.knife[2]
            load=0. if tip is None else strength*m.clamp((tip[2]+h-last)/.003)
            F=b.tool('knife',goal,.269,44,m.BOARD+.00007,load)
            self.force=F
            self._push656(names,pts,-F)
            if load and F[2]<0:
                work=load*max(0.,last-b.knife[2])
                b.bonds.stroke(i,last,load)
                b.fracture[i]+=work
                b.sound('crack',tip[0],work)
                if b.knife[2]<m.BOARD+.0025 and b.fracture[i]>h*strength*.47 and b.bonds.sever(i):
                    b.ready[i]=True
                    b.contacts.append([b.tick,name,i,float(load),b.fracture[i],b.knife.copy()])
            return


    def install(self):
        from scipy.signal import lfilter
        from pxr import Usd
        h=self.host;s=h.stage
        sys.path.insert(0,str(self.source/'task'))
        import cook
        if Path(cook.__file__).parent!=self.source/'task':raise RuntimeError('module')
        self.m=cook
        self.state=cook.Batch('interactive')
        self.held=None
        self.force=np.zeros(3)
        for name in ['valve1','HeatCover']:
            p=s.GetPrimAtPath('/World/'+name)
            P.RigidBodyAPI(p).CreateKinematicEnabledAttr(False)
            X.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(.000001)
            X.PhysxRigidBodyAPI.Apply(p).CreateSleepThresholdAttr(0.)
        P.Joint.Get(s,'/World/valve1/pivot').CreateJointEnabledAttr(True)
        self.dynamic([self.probe,'/World/HeatCover'])
        # Both visible lid meshes were authored in world space at reset.
        self.cover_rest_inverse=G.XformCache().GetLocalToWorldTransform(
            s.GetPrimAtPath('/World/HeatCover')).GetInverse()
        self.cover_ops={path:G.Xformable(s.GetPrimAtPath(path)).AddTransformOp(opSuffix='lidPose')
                        for path in ('/World/Jambalaya/cover','/World/Jambalaya/knob')}
        raw=(self.source/'task/sensors.py').read_text()
        ns=dict(vars(cook),lfilter=lfilter)
        exec(raw[raw.index('class Audio:'):raw.index('class Capture:')],ns)
        self.mic=ns['Audio']()
        self.durations_raw=np.zeros(4)
    def start(self):
        import omni.physics.tensors as ts
        self.view=ts.create_simulation_view('numpy',stage_id=self.host.sid)
        self.actors=self.view.create_rigid_body_view([self.probe,'/World/HeatCover'])
        paths=list(self.actors.prim_paths)
        self.iv=paths.index(self.probe);self.il=paths.index('/World/HeatCover')
        self.read()
        self.observe()
    def read(self):
        tr=self.actors.get_transforms();vel=self.actors.get_velocities()
        b=self.state;self.omega=vel[self.iv,5];b.lid[:]=tr[self.il,:3];b.lv[:]=vel[self.il,:3]
        self.cover_pose=tr[self.il].copy()
        q=tr[self.iv,3:7]
        b.angle=float(np.clip(np.degrees(np.arctan2(2*(q[3]*q[2]+q[0]*q[1]),1-2*(q[1]**2+q[2]**2))),0.,100.))
    def advance(self,b,F):
        if np.any(F):raise RuntimeError('lid commanded')
        self.host.sim.simulate(1/240,self.host.t);self.host.sim.fetch_results()
        self.host.t+=1/240;self.read();self.rows.append(b.angle)
    def durations(self):
        b=self.state;b.sounds={};b.loads={}
        if b.lidtarget is not None:raise RuntimeError('external controller')
        self.q656=[]
        for _ in range(12):
            self._edge656()
            self.q656.append(np.linalg.norm(self.force))
            b.lidstep(self)
        return ()
    def commit(self):
        b=self.state;m=self.m
        b.tick=self.tick;b.heat(.05)
        for i,k in enumerate((m.CH,m.ON,m.SA,m.RI)):
            active=(b.k==k)&(b.q>=0)
            hot=(b.loc[active]==m.HOT).all() and b.power>0
            if hot and (i!=3 or b.covered):self.durations_raw[i]+=.05
        b.sound('gas',m.PAN[0],b.power/1800)
        b.sound('boil',m.PAN[0],b.bubbles*(.28 if b.covered else 1.))
        self.pcm=self.mic.block(b,self.ears().mean(0))
        self.observe()
    def observe(self):
        b=self.state;m=self.m
        ch=b.k==m.CH;rice=b.k==m.RI
        ready=rice&(b.water[:,1]>=.87)&(b.phase[:,1]>=.9)
        cooked=ch&(b.phase[:,1]>=.96)
        ids=['bowl'+str(j) for j in range(4) if np.any((b.loc==j+4)&ch) and np.any((b.loc==j+4)&rice)]
        parents={p.parent for p in b.parts if p.lot==m.CH}
        complete=sum(all(b.ready[i]for i,q in enumerate(b.cuts)if q[0]==key) for key in parents)
        vals=dict(raw_breasts=len(parents),cooked_rice_g=b.m[rice&(b.phase[:,1]>=.9)].sum(),cooked_chicken_g=b.m[cooked].sum(),
            cut_breasts=complete,chicken_fry_s=self.durations_raw[0],onion_fry_s=self.durations_raw[1],
            chorizo_fry_s=self.durations_raw[2],covered_rice_s=self.durations_raw[3],browned_chicken_g=b.m[ch&(b.brown.max(1)>.08)].sum(),
            chicken_reserved_g=b.m[ch&(b.loc==m.REST)].sum(),chicken_returned_g=sum(b.m[j] for j in b.returned if ch[j]),
            tender_rice_g=b.m[ready].sum(),hard_rice_g=b.m[rice&~ready].sum(),served_chicken_g=b.m[ch&(b.loc>=m.SERVE)].sum(),
            servings=len(ids),raw_chicken_pieces=int(np.sum(ch&~cooked)))
        lots={}
        for i,(key,(n,u,grams)) in enumerate(m.AMOUNTS.items()):
            mask=b.k==i
            if abs(sum(grams)-b.m0[mask].sum())>1e-6:raise RuntimeError('lot '+key)
            used=n*b.m0[mask&(b.loc!=m.HOME)].sum()/sum(grams)
            lots[key.replace('_',' ')]=dict(unit=u,issued=n,used=used,remaining=n-used)
        self.snapshot(vals,lots=lots,served_ids=ids,assist_N=sum(self.loads().values())+max(getattr(self,"q656",[0.])),knife_m=b.knife,angle_rad=b.ka,grip=self.held is not None,fracture_J=b.fracture,cohesive_J=b.bonds.work,severed=b.ready,min_support_N=max(0.,b.normal[b.q>=0].min()),
            max_speed_m_s=np.linalg.norm(b.v[b.q>=0],axis=1).max(),knob_deg=b.angle,angles_deg=self.rows,
            heat_J=b.heatJ,pan_C=b.H,heat_W=b.power,thermal_s=b.material,food_g=b.m,lid_xyz=b.lid,lid_N=b.lidN,stock_locations=b.loc)
    def surface(self):
        b=self.state
        cover=b.coverT+273.15
        pan=b.H.mean()+273.15
        return {'/World/HeatCover':cover,'/World/HeatPan':pan,
                '/World/Jambalaya/skillet':pan,'/World/Jambalaya/lip':pan,
                **{path:cover for path in self.cover_ops}}
    def paint(self):
        x,y,z,qx,qy,qz,qw=self.cover_pose.tolist()
        pose=Gf.Matrix4d(1).SetRotate(Gf.Quatd(qw,qx,qy,qz).GetNormalized())
        pose.SetTranslateOnly(Gf.Vec3d(x,y,z))
        delta=self.cover_rest_inverse*pose
        for op in self.cover_ops.values():op.Set(delta)
