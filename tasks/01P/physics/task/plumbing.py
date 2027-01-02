"""Bounded actuator at a measured point on kitchen_01's actual tap."""
import math,time
import numpy as np
from scipy.spatial.transform import Rotation
from .geometry import SHIFT,WATER
TAP='/World/tap'
SPOUT='/World/faucet'
def prepare(stage):
    from pxr import PhysxSchema,UsdPhysics
    # Non-participating cabinets and pantry items stay in their native reset
    # poses. Retain all their geometry and static contacts on the worktop.
    for prim in stage.GetPrimAtPath('/World').GetChildren():
        if str(prim.GetPath()) not in (TAP,SPOUT) and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
    from pxr import Usd
    for prim in Usd.PrimRange(stage.GetPrimAtPath('/World')):
        if prim.IsA(UsdPhysics.Joint) and str(prim.GetPath()) not in (TAP+'/joint',SPOUT+'/joint'):
            UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)
    for path in [TAP,SPOUT]:
        p=stage.GetPrimAtPath(path)
        assert p.HasAPI(UsdPhysics.RigidBodyAPI)
        PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.)
    # Keep the supplied hinge stops and inertial geometry. Servo torque is
    # provided by the measured-position force below, never both actuators.
    joint=stage.GetPrimAtPath(TAP+'/joint')
    for key in ['damping','stiffness','maxForce']:
        joint.GetAttribute('drive:angular:physics:'+key).Set(0.)
    scene=stage.GetPrimAtPath('/World/physics')
    scene.GetAttribute('physxScene:timeStepsPerSecond').Set(40)
    scene.GetAttribute('physxScene:enableGPUDynamics').Set(False)
    scene.GetAttribute('physxScene:broadphaseType').Set('MBP')
def pose(eng,path):
    data=eng.get_rigidbody_transformation(path)
    if not data.get('ret_val'):raise RuntimeError(('no PhysX actor',path))
    q=np.array(list(data['rotation']),float)
    p=np.array(list(data['position']),float)
    if not (np.isfinite(p).all() and np.isfinite(q).all()) or abs(q@q-1)>.003:raise RuntimeError(('invalid rigid telemetry',path))
    return p,q
def angle(q):return math.remainder(2*math.atan2(q[0],q[3]),math.tau)
class Plumbing:
    def __init__(self,stage,sid,sim,eng):
        from pxr import PhysicsSchemaTools,Sdf
        import carb
        self.F3=carb.Float3
        self.sid=sid;self.sim=sim;self.eng=eng
        self.body=PhysicsSchemaTools.sdfPathToInt(Sdf.Path(TAP))
        self.origin=np.array(stage.GetPrimAtPath(SPOUT).GetAttribute('xformOp:translate').Get())
        self.local=SHIFT+WATER*.001-self.origin
        self.raw=[];self.count=0;self.rate=0.
    def status(self):
        return {name:tuple(v.tolist() for v in pose(self.eng,name)) for name in [TAP,SPOUT]}
    def contacts(self,headers,data):
        for rec in headers:
            for j in range(rec.contact_data_offset,rec.contact_data_offset+rec.num_contact_data):
                p=data[j]
                self.raw.append([self.count,int(rec.actor0),int(rec.actor1),list(p.position),list(p.normal),list(p.impulse),float(p.separation)])
    def pre(self,requested_ml_s):
        p,q=pose(self.eng,TAP)
        r=Rotation.from_quat(q).apply([0.,0.,.072])
        current=angle(q)
        goal=min(.84,requested_ml_s/148.)
        torque=float(np.clip(.067*(goal-current)-.006*self.rate,-.55,.55))
        force=torque*np.cross([1.,0.,0.],r)/(r@r)
        self.sim.apply_force_at_pos(self.sid,self.body,self.F3(*force),self.F3(*(p+r)),'Force')
        self.record=[self.count,p+r,force,torque,current]
    def post(self):
        p,q=pose(self.eng,TAP)
        a=angle(q);delta=a-self.record[4]
        if abs(delta)>.45:raise RuntimeError(('valve jump',a))
        self.rate=delta*40.
        ml_s=148.*np.clip((a-.02)*1.025,0.,.84)
        self.count+=1
        return self.record+[a,self.record[3]*delta,ml_s]
    def interval(self,cmd,h):
        if self.count!=h.tick*2:raise RuntimeError('kitchen out of sync')
        records=[];self.raw=[];sp=np.zeros(5);now=time.perf_counter
        for i in range(2):
            x=now();self.pre(cmd.get('jet',0.));y=now()
            self.sim.simulate(1/40,self.count/40);z=now()
            self.sim.fetch_results();v=now()
            records.append(self.post());sp[:4]+=[y-x,z-y,v-z,now()-v]
        p,q=pose(self.eng,SPOUT)
        h.outlet=(p+Rotation.from_quat(q).apply(self.local)-SHIFT)*1000
        if np.linalg.norm(h.outlet-WATER)>4:raise RuntimeError(('spout left wash path',h.outlet))
        x=now();self.eng.update_transformations(False,True,True);sp[4]=now()-x
        if h.tick%20==0:print("PHYSX_MS",sp*1000)
        rate=sum(row[-1] for row in records)/len(records)
        if cmd.get('jet',0)>40 and rate<.01:raise RuntimeError(('no physical flow',records[-1]))
        return dict(cmd,jet=rate),dict(valve=records,outlet_mm=h.outlet,contacts=self.raw,room=self.status())
