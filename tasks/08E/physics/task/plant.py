"""Force actuation, native contact observations, and station measurements."""
import math
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import PhysicsSchemaTools as PT, UsdGeom, Sdf
import carb
from station import *
from contacts import Contacts

def limited(v,m):
    return v*min(1.,m/max(1.e-12,np.linalg.norm(v)))

class Plant:
    def __init__(self,stage,sid,sim,eng,meter):
        self.stage,self.sid,self.sim,self.eng,self.meter=stage,sid,sim,eng,meter
        self.ids=[PT.sdfPathToInt(PATH[k]) for k in NAMES]
        self.p,self.r=self.poses()
        self.rot=self.r.as_matrix()
        self.v=np.zeros_like(self.p);self.w=self.v.copy()
        self.temps=np.array([21.1,21.4,21.7,21.7,22.1,22.0,21.6,21.6])
        self.supply=[19.,18.6]
        self.time=0.;self.ledger=np.zeros(2)
        self.lastflow=None
        self.streams=[UsdGeom.Imageable(stage.GetPrimAtPath('/World/'+n)) for n in ('SculleryFlow','RinseFlow')]
        from transport import Transport
        from surfaces import SurfaceView
        self.material=Transport();self.view=SurfaceView(stage)
        self.view.sync(self)
    def poses(self):
        rows=[]
        for k in NAMES:
            d=self.eng.get_rigidbody_transformation(PATH[k])
            if not d.get('ret_val'):raise RuntimeError('Missing native actor '+PATH[k])
            rows.append(tuple(d['position'])+tuple(d['rotation']))
        a=np.array(rows);return a[:,:3],Rotation.from_quat(a[:,3:])
    def flow(self):
        angles=self.r.as_rotvec()[6:,2]
        return 101*np.clip((-np.degrees(angles)-1.)/84.,0,1)
    def temperature(self,name):
        if isinstance(name,tuple):return self.supply[name[1]]
        return self.temps[NAMES.index(name)] if name in NAMES else 21.8
    def sync_visual(self):
        # Publish all geometry for this exposure in one USD change notice.
        with Sdf.ChangeBlock():self.view.sync(self)
    def force(self,i,f,arm):
        magnitude2=float(np.dot(f,f))
        if not math.isfinite(magnitude2) or magnitude2>16.**2:raise ValueError('Invalid applied force')
        point=self.p[i]+self.rot[i]@arm
        self.sim.apply_force_at_pos(self.sid,self.ids[i],carb.Float3(*f),carb.Float3(*point),'Force')
        self.loads.append((i,point.tolist(),f.tolist(),arm))
    def pre(self,valves,holds):
        self.loads=[]
        # Previous fetch supplies the wetted mass and incident momentum for this substep.
        from surfaces import XY
        m=self.material
        for j,i,face,ml,local in m.hit:
            normal=self.r[i].apply([0,0,1-2*face])
            speed=math.sqrt(1.15**2+2*9.81*max(0.,TIPS[j,2]-m.impact_z[j]))
            self.force(i,-normal*max(0.,normal[2])*speed*ml*.001/H,np.array(local))
        for i in range(2):
            by_cell=m.wet[i].sum(axis=0)
            ml=by_cell.sum()
            if ml>1e-6:
                local=np.r_[by_cell@XY/ml,(m.wet[i,0].sum()-m.wet[i,1].sum())*.007/ml]
                self.force(i,np.array([0.,0.,-.00981*ml]),local)
        if m.brush_g>1e-6:self.force(2,np.array([0.,0.,-.00981*m.brush_g]),[0,0,-.006])
        for j,angle in enumerate(valves):
            if angle is None:continue
            i=6+j;rv=self.r[i].as_rotvec()[2]
            tau=np.clip(.13*(math.radians(angle)-rv)-.012*self.w[i,2],-.035,.035)
            arm=np.array([-.064,0,0]) if j==1 else np.array([0,.064,0])
            world=self.r[i].apply(arm)
            f=np.cross([0,0,tau],world)/float(arm@arm)
            self.force(i,f,arm)
        for i,(xyz,rot) in holds.items():
            err=np.array(xyz)-self.p[i]
            a=limited(45*(limited(14*err,1.0)-self.v[i]),22.)
            net=MASS[i]*(a+[0,0,9.81])
            grip=np.array([0.,0.,.046]) if i in (2,3) else COM[i].copy()
            if i in (4,5):
                radius=.080 if i==4 else .040
                arm=np.array([radius,0,0])
                self.force(i,net*.5,grip+arm);self.force(i,net*.5,grip-arm)
            else:self.force(i,net,grip)
            # Opposed tangential force pairs provide the commanded wrist moment.
            angular=limited(340*(rot*self.r[i].inv()).as_rotvec()-31*self.w[i],115)
            basis=self.rot[i]
            omega=self.w[i]@basis
            torque=INERTIA[i]*(angular@basis)+np.cross(omega,INERTIA[i]*omega)
            if i in (2,3):torque-=np.cross(grip-COM[i],net@basis)
            lever=.014 if i in (2,3) else .035
            width=.013 if i in (2,3) else .018
            for arm,force in [(np.array([lever,0,0]),[0,torque[2]/(2*lever),-torque[1]/(2*lever)]),
                              (np.array([0,width,0]),[0,0,torque[0]/(2*width)])]:
                f=basis@force
                self.force(i,f,grip+arm);self.force(i,-f,grip-arm)
    def post(self):
        p,r=self.poses()
        self.v=(p-self.p)/H;self.w=(r*self.r.inv()).as_rotvec()/H
        self.p,self.r,self.rot=p,r,r.as_matrix()
        events=self.meter.read();self.time+=H
        flow=self.step_flow=self.flow();self.ledger+=flow*H
        for j in range(2):
            self.temps[6+j]+=(self.supply[j]-self.temps[6+j])*flow[j]*.0003*H
        self.material.step(self,events)
        self.view.grease.observe(self)
        force_work=[float(np.dot(f,self.p[i]+self.rot[i]@arm-point)) for i,point,f,arm in self.loads]
        return dict(t=self.time,pose=self.p,quat=self.r.as_quat(),v=self.v,w=self.w,loads=self.loads,work=force_work,contacts=events,transfers=self.material.history,hit=self.material.hit,flow=flow,volume=self.ledger.copy(),brush_dish_N=self.material.touch_N)
    def values(self):
        return dict(dirty_flow_ml_s=self.flow()[0],clean_flow_ml_s=self.flow()[1],**self.material.values(self))
