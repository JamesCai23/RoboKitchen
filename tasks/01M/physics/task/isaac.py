"""Host-driven Isaac scene adapter. Nothing in here starts Kit or writes poses."""
from typing import Protocol
from dataclasses import dataclass
from types import SimpleNamespace
from .physics import *
from pxr import Usd,UsdGeom,Vt,Sdf

BASE='/World/Recovery/'
DYNAMIC=tuple(names)+('Basket','Plug','Tap')

@dataclass
class Contact:
    # World point and normal from A toward B. Integrated positive impulse in Ns.
    body_a:str
    body_b:str
    collider_a:str
    collider_b:str
    xyz:tuple
    normal:tuple
    normal_Ns:float
    tangent_Ns:float
    penetration_m:float

class Host(Protocol):
    def state(self):
        """Return (time_s,hinge_rad,hinge_rad_s, dict[path]=(xyz,wxyz,omega,COM_velocity))."""
    def step(self,dt_s,wrenches,valve_torque_Nm):
        """Apply world wrenches at COM for dt_s and advance once. Return list[Contact]."""
    def sensor(self,tick,meshes,temperatures,camera,pcm):
        """Consume current local points/normals, region temperatures, calibration and live PCM."""

def validate(stage):
    assert stage.GetPrimAtPath('/World/room') and UsdGeom.GetStageMetersPerUnit(stage)==1.
    mapping=json.loads((ROOT/'regions.json').read_text())
    for i,(path,_) in mapping.items():
        assert stage.GetPrimAtPath(path).GetAttribute('recovery:region').Get()==int(i)
    return mapping

def display(stage,meshes,temperatures):
    """Optional session-layer updates to visual prim points only, before RTX capture."""
    mapping=validate(stage)
    with Usd.EditContext(stage,stage.GetSessionLayer()):
        for i,v in meshes.items():
            path,_=mapping[str(i)]
            mesh=UsdGeom.Mesh.Get(stage,path)
            mesh.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(v[:,:3].copy()))
            mesh.CreateNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(v[:,3:].copy()))
            mesh.GetPrim().CreateAttribute('recovery:temperatureC',Sdf.ValueTypeNames.Float).Set(float(temperatures[i]))
            if path.endswith(('/Return','/Spray')):mesh.MakeVisible()

class LiveSink(Sink):
    """Adapter for a running scene with a contact callback. CPU state is readback only."""
    def __init__(self,host):
        super().__init__()
        self.host=host
        ref=self.d
        values={k:getattr(ref,k).copy() for k in ('xpos','xquat','xipos','xmat','cvel','qpos','qvel','qfrc_applied','xfrc_applied')}
        self.d=SimpleNamespace(**values)
        self.d.body=lambda n:SimpleNamespace(**{k:values[k][self.bodies[n]] for k in ('xpos','xquat','xipos','xmat','cvel')})
        self.refresh()
        for n in DYNAMIC:
            assert np.linalg.norm(self.d.body(n).xpos-ref.body(n).xpos)<.0001
            assert abs(self.d.body(n).xquat@ref.body(n).xquat)>.99999
        assert abs(self.d.qpos[0]-.74)<1e-4 and abs(self.d.time)<1.e-6
        self.buoyancy()
        self.gap,self.free,self.plocal=self.outlet()
        self.initial_q=self.q=self.flow()
    def refresh(self):
        d=self.d
        d.time,d.qpos[0],d.qvel[0],state=self.host.state()
        for n in DYNAMIC:
            p,q,w,v=state[BASE+n]
            k=self.bodies[n]
            R=Rotation.from_quat(np.roll(q,-1)).as_matrix()
            d.xpos[k]=p;d.xquat[k]=q;d.xmat[k]=R.ravel()
            d.xipos[k]=p+R@self.m.body_ipos[k]
            d.cvel[k,:3]=w;d.cvel[k,3:]=v
    def advance(self):
        dt=self.m.opt.timestep
        wrenches={BASE+n:self.d.xfrc_applied[self.bodies[n]].copy() for n in DYNAMIC}
        previous=self.d.time
        hits=self.host.step(dt,wrenches,float(self.d.qfrc_applied[0]))
        self.refresh()
        assert abs(self.d.time-previous-dt)<1e-6
        groups={}
        for c in hits:
            a,b=c.body_a,c.body_b
            if a not in self.bodies or b not in self.bodies:raise ValueError((a,b))
            groups.setdefault('|'.join(sorted((a,b))),[]).append(c)
        for pair,cs in groups.items():
            c=max(cs,key=lambda h:h.normal_Ns)
            impulse=sum(x.normal_Ns for x in cs)
            self.max_pen=max(self.max_pen,max(x.penetration_m for x in cs))
            rec=self.events.setdefault(pair,dict(normal_Ns=0.,sliding_Ns=0.,peak_N=0.,first=self.contact_step))
            rec['last']=self.contact_step
            rec['normal_Ns']+=impulse;rec['sliding_Ns']+=sum(abs(x.tangent_Ns)for x in cs)
            for body,sign in ((c.body_a,-1),(c.body_b,1)):
                if body not in names:continue
                if 'Colander' in (c.body_a,c.body_b):self.support[names.index(body)]+=impulse
                if impulse/dt>=rec['peak_N']:
                    b=self.d.body(body);R=b.xmat.reshape(3,3)
                    rec[body]=dict(local=(R.T@(c.xyz-b.xpos)).tolist(),inward=(R.T@(sign*np.array(c.normal))).tolist(),depth_m=c.penetration_m)
            if impulse/dt>=rec['peak_N']:
                rec.update(peak_N=impulse/dt,point=c.xyz,geoms=[c.collider_a,c.collider_b],normal=c.normal,peak_at=self.contact_step)
    def publish(self,cam,obs,pcm):
        params,config,jet,calibration=obs
        meshes=cam.deformed(*obs)
        for i,v in meshes.items():
            # Station Water is initially centred at bath level; render points
            # are displaced in local space without touching any rigid actor.
            if cam.entries[i][0]=='Water':v[:,2]+=config[7]-.032
        self.host.sensor(self.tick,meshes,params[:,15].copy(),calibration,pcm)
