"""One fetch per pre/post pair. Force commands in world N and Nm."""
import math,time
import numpy as np
from pxr import PhysxSchema,UsdPhysics,PhysicsSchemaTools as PS,UsdGeom,Gf
import carb
from .spec import *
from .lamina import grip_joints
def prepare(stage):
    for p in stage.Traverse():
        if p.IsA(UsdPhysics.Scene):
            scene=PhysxSchema.PhysxSceneAPI.Apply(p)
            scene.CreateEnableGPUDynamicsAttr(False)
            scene.CreateBroadphaseTypeAttr('MBP')
            scene.CreateSolverTypeAttr('TGS')
        root=str(p.GetPath()).split('/')[2:3]
        if root and root[0] in V+('SideBySide','Quartz','FreezeDoor','OakBoards') and p.HasAPI(UsdPhysics.CollisionAPI):
            a=PhysxSchema.PhysxCollisionAPI.Apply(p)
            a.CreateContactOffsetAttr(.0027 if root[0] in ('SideBySide','OakBoards') else .0006);a.CreateRestOffsetAttr(0.)
    for path in PATHS.values():
        p=stage.GetPrimAtPath(path)
        PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.)
        rb=PhysxSchema.PhysxRigidBodyAPI.Apply(p)
        rb.CreateSolverPositionIterationCountAttr(12)
        rb.CreateSolverVelocityIterationCountAttr(4)
        rb.CreateSleepThresholdAttr(0.)
        rb.CreateAngularDampingAttr(.45 if path.endswith('Door') else .15)

def vec(v):return [v[0],v[1],v[2]]
def poses(eng):
    data=[]
    for p in PATHS.values():
        d=eng.get_rigidbody_transformation(p)
        if not d.get('ret_val'):raise RuntimeError(p)
        q=d['rotation'];data.append(vec(d['position'])+[q[0],q[1],q[2],q[3]])
    return np.array(data)
def rotate(q):
    x,y,z,w=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
        [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
        [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def clipped(v,cap):
    return v*min(1.,cap/max(1.e-10,math.sqrt(v@v)))
class Meter:
    def __init__(self,sim):
        self.contacts=[];self.labels={};self.error=None;self.cost=0
        self.subscription=sim.subscribe_contact_report_events(self.callback)
        if self.subscription is None:raise RuntimeError('contact channel')
    def label(self,i):
        if i not in self.labels:self.labels[i]=str(PS.intToSdfPath(i))
        return self.labels[i]
    def callback(self,headers,data):
        t=time.monotonic_ns()
        try:
            for h in headers:
                a,b=self.label(h.collider0),self.label(h.collider1)
                for n in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                    c=data[n]
                    self.contacts.append((a,b,vec(c.position),vec(c.normal),vec(c.impulse),c.separation))
        except Exception as e:self.error=e
        self.cost+=time.monotonic_ns()-t

class Live:
    def __init__(self,stage,sid,sim,eng,meter):
        self.stage,self.sid,self.sim,self.eng,self.meter=stage,sid,sim,eng,meter
        self.ids=[PS.sdfPathToInt(p) for p in PATHS.values()]
        self.pose=poses(eng)
        if np.max(abs(self.pose[:,:3]-START))>.0002:raise RuntimeError(self.pose)
        self.n=0;self.v=np.zeros((7,3));self.omega=np.zeros((7,3))
        self.days=[stage.GetPrimAtPath(PATHS[k]).GetAttribute('stock:useByDay').Get() for k in V[:3]]
        self.T=np.array([[5,4.8,4.3],[8.5,8.,7.],[8.8,8.4,7.4],[11.,10.,9.],[19.,18.,19.],[21.,21.,21.],[19.,5.4,9.]],float)
        self.buf=np.array([4.5,5.2,4.1],float)
        self.air=0.;self.work=0.;self.compression=0.;self.peak=0.;self.damage=np.zeros(3)
        self.fields()
        self.sealop=UsdGeom.Xformable(stage.GetPrimAtPath('/World/FreshDoor/Seal')).AddTransformOp()
        grip=stage.GetPrimAtPath('/World/head/GripResponse')
        self.grip_scales=grip.GetAttribute('scales')
        self.grip_rotations=grip.GetAttribute('rotations')
        self.grip_translations=grip.GetAttribute('translations')
        self.previous=0.
        self.seal_scale=None
    def fields(self):
        self.R=np.array([rotate(q) for q in self.pose[:,3:]])
        self.com=self.pose[:,:3]+(self.R@np.asarray(COM)[:,:,None])[:,:,0]
        self.theta=math.atan2(self.R[6,1,0],self.R[6,0,0])
        self.gaps=[.0665-.0695*math.cos(self.theta)+y*math.sin(self.theta) for y in (.012,.334)]
    def publish(self):
        # Compress the bellows against the fixed cabinet plane from its bonded edge.
        scale = 1 + min(0., max(self.gaps)) / .0225
        if scale != self.seal_scale:
            m = Gf.Matrix4d(1.)
            m[0,0] = scale
            m[3,0] = .047 * (1 - scale)
            self.sealop.Set(m)
            self.seal_scale = scale
        if abs(self.previous-self.compression) > .0001:
            transforms=grip_joints(self.compression)
            self.grip_scales.Set([Gf.Vec3h(1,scale,1) for c,s,scale,tx,ty in transforms])
            angles=[.5*math.atan2(s,c) for c,s,scale,tx,ty in transforms]
            self.grip_rotations.Set([Gf.Quatf(math.cos(a),0,0,math.sin(a)) for a in angles])
            self.grip_translations.Set([Gf.Vec3f(tx,ty,0) for c,s,scale,tx,ty in transforms])
            self.previous=self.compression
    def push(self,i,f,pt,src):
        self.sim.apply_force_at_pos(self.sid,self.ids[i],carb.Float3(*f),carb.Float3(*pt),'Force')
        self.loads.append((i,src,pt,f))
    def pre(self,cmd):
        self.loads=[];self.meter.contacts.clear()
        self.squeeze=0.
        i=cmd.get('id')
        if i is not None and i!=6:
            R=self.R[i];p=self.com[i]
            goal=np.array(cmd['target'])+COM[i]
            v=clipped(12*(goal-p),cmd.get('speed',.72))
            accel=clipped(40*(v-self.v[i]),7.5)
            F=KG[i]*(accel+[0,0,9.81])
            self.push(i,F,p,'lift')
            # Cartesian moments realized by three symmetric force couples.
            tau=clipped(np.asarray(I[i])*(-1450*self.pose[i,3:6]*2-71*self.omega[i]),.36 if i<4 else 2.4)
            length=.026 if i<4 else .083
            for j in range(3):
                d=length*R[:,(j+1)%3]
                f=R[:,(j+2)%3]*(tau[j]/(2*length))
                if abs(tau[j])>1e-7:
                    self.push(i,f,p+d,'level');self.push(i,-f,p-d,'level')
            if i==3:
                self.squeeze=cmd.get('grip',4.)
                for s in [-1,1]:
                    self.push(i,-s*self.squeeze*R[:,1],p+s*.058*(1-self.compression)*R[:,1],'leaf grip')
        if i==6:
            a=self.theta;v=self.omega[6,2]
            want=-min(1.34,max(0,5.6*a))
            f=np.clip((want-v)*17.,-10.,10.)
            self.push(6,-self.R[6,:,0]*f,self.pose[6,:3]+self.R[6]@[-.112,.309,.132],'pull')
        for y,g in zip((.012,.334),self.gaps):
            if g<.009:
                pt=self.pose[6,:3]+self.R[6]@[.0665,y,0.]
                magnet=9*(1-max(0.,g)/.009)**2
                contact=max(0.,-2000.*g-15*self.omega[6,2]*y) if g<=0 else 0.
                self.push(6,np.array([magnet-contact,0.,0.]),pt,'magnetic seal')
    def post(self):
        if self.meter.error:raise self.meter.error
        old=self.com;prev=self.R
        self.pose=poses(self.eng);self.fields()
        self.v=(self.com-old)/H
        d=self.R@prev.transpose(0,2,1)
        skew=(d-d.transpose(0,2,1))/(2*H)
        self.omega=skew[:,(2,0,1),(1,2,0)]
        work=[];self.n+=1
        for i,src,p,f in self.loads:
            dx=self.com[i]-old[i]+(d[i]-np.eye(3))@(p-old[i])
            if src=='leaf grip':dx+=f*.058*(self.squeeze/184-self.compression)*H/(.045*self.squeeze)
            work.append(f@dx)
        self.work+=sum(work)
        # Contact impulses by body, retaining raw vectors, depths and both shapes.
        normal=np.zeros(7);side=0.;pairs=set();tangent=[]
        for a,b,x,m,j,sep in self.meter.contacts:
            J=abs(j[0]*m[0]+j[1]*m[1]+j[2]*m[2])
            dot=j[0]*m[0]+j[1]*m[1]+j[2]*m[2]
            tangent.append([j[0]-m[0]*dot,j[1]-m[1]*dot,j[2]-m[2]*dot])
            if J<1e-9:continue
            names=(a.split('/')[2],b.split('/')[2])
            for n in names:
                if n in V:normal[V.index(n)]+=J
                if n=='head':side+=J*abs(m[1])
            pairs.add(tuple(sorted(names)))
        self.damage=np.maximum(self.damage,np.maximum(normal[:3]/H-65.,0.)/125)
        target=min(.34,(self.squeeze+side/H)/184)
        self.compression+=(target-self.compression)*H/.045
        self.peak=max(self.peak,self.compression)
        self.thermal(pairs)
        return dict(step=self.n,pose=self.pose,com=self.com,v=self.v,rad_s=self.omega,contacts=self.meter.contacts.copy(),tangent_Ns=tangent,
            normal_Ns=normal,applied=self.loads,work_J=work,T=self.T.copy(),shelf=self.buf.copy(),strain=self.compression,damage=self.damage,seal_m=self.gaps)
    def thermal(self,pairs):
        # W/K lumped conductances. Nodes are exposed shell, contact patch and core.
        T=self.T
        self.buf+=(np.array([3.4,3.8,3.1])-self.buf)*H/125
        C=np.array([[21,6,1814]]*3+[[190,42,2190],[490,270,220],[1450,1300,3400],[2800,900,4800]])
        cold=np.where((self.com[:,0]>2.77)&(self.com[:,1]<-2.9),self.buf[2]+min(3,abs(self.theta)*2.1),21.)
        D=np.zeros_like(T)
        D[:,0]=(cold-T[:,0])*[.5,.5,.5,.83,1.5,2.1,4]
        D[:,1]=.14*(cold-T[:,1]);D[6,1]=2*(self.buf[2]-T[6,1])
        self.air+=H*D.sum()
        for j in (0,1):
            q=(T[:,2]-T[:,j])*([1.7]*3+[.67,.9,3,.4] if j==0 else [.36]*3+[.37,.8,4,.65])
            D[:,j]+=q;D[:,2]-=q
        shelf_flux=np.zeros_like(self.buf)
        for a,b in sorted(pairs):
            if a=='SideBySide' and b in V[:4]:
                i=V.index(b);j=int(i==3)
                q=.85*(self.buf[j]-T[i,1]);D[i,1]+=q;shelf_flux[j]-=q
            if 'crate' in (a,b):
                other=a if b=='crate' else b
                if other in V[:4] or other=='base':
                    i,k=(4,5) if other=='base' else (V.index(other),4)
                    q=.41*(T[k,0]-T[i,1]);D[i,1]+=q;D[k,0]-=q
        self.buf+=H*shelf_flux/630
        self.T+=D*H/C
    def values(self):
        p=self.pose[:,:3]
        rel=(p[:4]-p[4])@self.R[4]
        inside=(abs(rel[:,0])<.2195)&(abs(rel[:,1])<.0985)&(rel[:,2]<.094)&(rel[:,2]>-.002)
        def bounds(i,half):
            e=abs(self.R[i])@np.asarray(half)
            return p[i]-e,p[i]+e
        L,U,Y,Z=AISLE
        def intrusion(lo,hi):
            return max(0,min(U,hi[0])-max(L,lo[0])) if hi[1]>Y and lo[1]<Z else 0.
        crate=bounds(4,[.231,.111,.102]);base=bounds(5,[.268,.182,.18])
        edge=min((p[6]+self.R[6]@[x,y,0])[0] for x,y in ((-.047,.35),(-.126,.323),(.143,.303)))
        blocked=max(intrusion(*crate),intrusion(*base),max(0,U-edge))
        clearance=max(L-base[1][0],base[0][0]-U,Y-base[1][1],base[0][1]-Z)
        trapped=0.
        for i in range(4):
            lo,hi=bounds(i,[.036,.036,.19] if i<3 else [.098,.062,.12])
            if lo[0]<2.774 and hi[0]>2.754 and max(self.gaps)<.02 and any(lo[1]<y<hi[1] for y in (-3.227,-2.905)):trapped+=KG[i]*1000
        return dict(door_deg=abs(math.degrees(self.theta)),aisle_blocked_mm=blocked*1000,crate_load_g=1000*(inside@KG[:4]),
            milk_in_crate=int(sum(inside[:3])),cabbage_in_crate=int(inside[3]),old_stock_advance_mm=1000*(START[0][0]-p[0,0]),
            date_depth_mm=1000*(min(p[1:3,0])-p[0,0]),gasket_gap_mm=1000*max(0.,*self.gaps),
            base_clearance_mm=1000*clearance,crate_bay_error_mm=1000*np.linalg.norm(p[4]-BAY),
            min_carton_upright_deg=math.degrees(math.asin(np.clip(min(self.R[:3,2,2]),-1,1))),
            leaf_compression_pct=self.peak*100,gasket_trapped_g=trapped)
