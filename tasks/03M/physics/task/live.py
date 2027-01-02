"""Closed-loop physical inputs. No stage stepping in callbacks."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from math import pi,sqrt,atan2,sin,cos,hypot,exp
from .spec import *
idx=NAMES.index
def prepare(stage):
    from pxr import UsdPhysics as P,PhysxSchema as X,UsdShade
    a=X.PhysxSceneAPI.Apply(stage.GetPrimAtPath('/World/Gravity'))
    a.CreateTimeStepsPerSecondAttr(SUB*20)
    a.CreateEnableGPUDynamicsAttr(False);a.CreateEnableCCDAttr(True)
    a.CreateBroadphaseTypeAttr('MBP')
    a.CreateSolverTypeAttr('TGS')
    m=UsdShade.Material.Define(stage,'/Finish/Grip')
    api=P.MaterialAPI.Apply(m.GetPrim());api.CreateStaticFrictionAttr(.62);api.CreateDynamicFrictionAttr(.43);api.CreateRestitutionAttr(.012)
    for p in stage.Traverse():
        if p.HasAPI(P.CollisionAPI):
            a=X.PhysxCollisionAPI.Apply(p);a.CreateContactOffsetAttr(.0025 if str(p.GetPath())=='/World/Catch/Base' else .00065 if str(p.GetPath()).startswith('/World/Scrap') else .00032);a.CreateRestOffsetAttr(.00013 if str(p.GetPath()).startswith('/World/Scrap') else 0.)
            if str(p.GetPath()).split('/')[2] in NAMES:
                UsdShade.MaterialBindingAPI.Apply(p).Bind(m,materialPurpose='physics')
    for path in PATH.values():
        p=stage.GetPrimAtPath(path)
        a=X.PhysxRigidBodyAPI.Apply(p);a.CreateSolverPositionIterationCountAttr(10)
        a.CreateSolverVelocityIterationCountAttr(3)
        if p.GetName() in SCRAPS:
            a.CreateEnableCCDAttr(True)
            # Keep the hull of these small, high-aspect wet solids as close
            # to the original surface as the PhysX face budget permits.
            for patch in p.GetChildren():
                if patch.HasAPI(P.CollisionAPI):
                    X.PhysxConvexHullCollisionAPI.Apply(patch).CreateHullVertexLimitAttr(128)
        X.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.)
def vec(v):
    return (v.x,v.y,v.z)
class Contacts:
    def __init__(self,sim):
        from pxr import PhysicsSchemaTools
        from carb import Float3
        self.xyz=Float3.__getstate__
        self.path=PhysicsSchemaTools.intToSdfPath
        self.cache={};self.events=[]
        self.subscription=sim.subscribe_contact_report_events(self.report)
        assert self.subscription is not None
    def name(self,i):
        if i not in self.cache:self.cache[i]=str(self.path(i))
        return self.cache[i]
    def report(self,headers,data):
        xyz=self.xyz;append=self.events.append
        for h in headers:
            count=h.num_contact_data
            if not count:continue
            a,b,u,v=self.name(h.actor0),self.name(h.actor1),self.name(h.collider0),self.name(h.collider1)
            offset=h.contact_data_offset
            for i in range(offset,offset+count):
                d=data[i]
                append((a,b,xyz(d.position),xyz(d.normal),xyz(d.impulse),d.separation,u,v))
def poses(eng):
    ret=[]
    for p in PATH.values():
        a=eng.get_rigidbody_transformation(p)
        if not a['ret_val']:raise RuntimeError(p)
        p=a['position'];q=a['rotation'];ret.append((p.x,p.y,p.z,q.x,q.y,q.z,q.w))
    return np.array(ret)
def clip(x,r):return max(-r,min(r,x))
def bound(x,r):
    norm=sqrt(x@x)
    return x if norm<=r else x*(r/norm)
def cross(a,b):return np.array([a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]])
class Live:
    def __init__(self,stage,sid,sim,eng,meter):
        import carb
        import omni.physics.tensors as tensors
        from pxr import PhysicsSchemaTools
        from .water import Circuit
        from .aperture import WashLoad
        self.unit_axes=np.eye(3)
        self.pumping=False;self.h=H;self.seconds=0.
        self.stage,self.sid,self.sim,self.eng,self.meter=stage,sid,sim,eng,meter
        self.handle=[PhysicsSchemaTools.sdfPathToInt(p) for p in PATH.values()]
        self.V=carb.Float3;self.n=0;self.work=0.
        self.tensor_scene=tensors.create_simulation_view('numpy',stage_id=sid)
        self.bodies=self.tensor_scene.create_rigid_body_view(list(PATH.values()))
        paths=list(self.bodies.prim_paths)
        if len(paths)!=len(PATH) or set(paths)!=set(PATH.values()):
            raise RuntimeError(f'Unexpected PhysX body view: {paths}')
        self.body_order=np.array([paths.index(path) for path in PATH.values()])
        self.C=np.array(list(COM.values()));self.pose=self.read_poses()
        self.rot=Rot.from_quat(self.pose[:,3:]);self.M=self.rot.as_matrix()
        self.com=self.pose[:,:3]+self.rot.apply(self.C)
        self.v=np.zeros_like(self.com);self.w=self.v.copy()
        self.T=np.array([22.,21.8,21.7,21.,22.2,21.9,22.,21.6,22.,21.9]+[20.7]*12)
        self.init_catch(stage)
        self.wash_load=WashLoad(stage)
        self.fluid=Circuit(stage)
        self.travel=0.;self.turn=0.;self.min_turn=self.max_turn=0.
        self.jam=0;self.obstruction_reports=0;self.obstruction_impulse=0.;self.latched=False;self.loads=[];self.summed={};self.film_energy=0.
    def init_catch(self,stage):
        from pxr import UsdGeom
        # Actual enclosing contact vertices in rigid-local metres.
        self.catch_shape=np.array([np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath(PATH[name]+'/hull')).GetPointsAttr().Get(),float)*.001 for name in SCRAPS])
        self.tissue=np.array([np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath(PATH[name]+'/Tissue')).GetPointsAttr().Get(),float) for name in SCRAPS])
        self.scrap_index={PATH[name]:i for i,name in enumerate(SCRAPS)}
        self.scrap_mass_g=np.array([1000*MASS[name] for name in SCRAPS])
        self.support_pose=np.zeros((len(SCRAPS),7))
        self.support_pose[:,2]=-100.
        self.scrap_radius=np.linalg.norm(self.catch_shape,axis=2).max(axis=1)
        from .support import Support
        self.stack=Support(self.scrap_radius,lambda i:self.sim.is_sleeping(self.sid,self.handle[i+10]))
        self.stack.still=np.zeros(len(SCRAPS),bool)
        self.catch_travel=np.clip(np.ptp(self.catch_shape,axis=1).min(axis=1)/3.,.0014,.0024)
        from .film_ops import load
        assert len(SCRAPS)==12 and self.catch_shape.shape[0]==12
        self.catch_shape=np.ascontiguousarray(self.catch_shape)
        self.tray=np.asarray(WASTE)
        self.pair_counts=np.zeros(4,np.int32)
        self.refine=load().refinement

    def read_poses(self):
        # The tensor interface reuses its output. Each contact interval owns
        # an ordered double-precision snapshot for the controller and archive.
        return self.bodies.get_transforms()[self.body_order].astype(np.float64)
    def angle(self,j):
        return atan2(self.M[j,1,0],self.M[j,0,0]) if j in (2,3) else atan2(self.M[j,0,2],self.M[j,2,2])
    def load(self,j,source,f,point,limit):
        assert f@f<=(limit+1e-7)**2
        self.sim.apply_force_at_pos(self.sid,self.handle[j],self.V(*f),self.V(*point),'Force')
        self.loads.append([NAMES[j],source,f,point,limit,cross(point-self.com[j],f)])
    def moment(self,j,source,m,limit,r):
        m=bound(m,limit)
        if m@m<1e-18:return
        b=self.unit_axes[np.argmin(abs(m))]
        a=cross(m,b);a*=r/sqrt(a@a)
        f=cross(m,a)/ (2*r*r)
        for s in (-1,1):self.load(j,source,f*s,self.com[j]+a*s,limit/(2*r))
    def begin_control(self,cmd):
        # Refine when loose fragments are at risk of high-speed contacts.
        # This changes solver resolution only, never the command or clock.
        # Preserve the original 4/8-step loose-fragment and rinse model.
        # Once water is collected and all scraps are supported, the rack
        # and appliance use three substeps, six during a rapid approach.
        self.pair_counts.fill(0)
        catch=self.fluid.receiver
        settled=(catch.ml>0. and not catch.film and not self.fluid.tap and not catch.air
                 and np.all(self.pose[10:,2]>.70) and 'lever' not in cmd)
        normal=3 if settled else SUB
        count=normal
        if settled and (self.fluid.drive or self.fluid.spray or 'switch' in cmd):
            # Preserve the original nozzle flight and interception horizon.
            count=SUB
        # Rolling during a loaded carry can close a gap inside the basket.
        # Use the motion relative to the basket rather than its travel speed.
        rel=self.pose[10:,:3]-self.pose[3,:3]
        in_screen=np.sum(rel*rel,axis=1)<.067**2
        if np.any(in_screen):
            relative=self.v[10:][in_screen]-self.v[3]-np.cross(self.w[3],rel[in_screen])
            spin=np.linalg.norm(self.w[10:][in_screen]-self.w[3],axis=1)
            if np.max(np.linalg.norm(relative,axis=1)+self.scrap_radius[in_screen]*spin)>.20:
                count=2*normal
        if self.M[3,2,2]<.975 and (np.any(self.pose[10:,2]>.759) or np.any(abs(self.v[10:,2])>.09)):
            count=2*normal
        scoop=self.pose[6,:3]+self.M[6]@np.array([.051,0.,-.085])
        relative=self.M[2].T@(scoop-self.pose[2,:3])
        approach_speed=abs(self.w[2,2]*relative[0])+np.linalg.norm(self.v[6])+.12*np.linalg.norm(self.w[6])
        if abs(relative[0])<.23 and abs(relative[1])<.062 and abs(relative[2])<.044 and approach_speed>.08:
            count=max(count,2*normal)
        self.h=.05/count
        return count
    def catch_substeps(self,interval):
        # A single call for all 12 posed hulls. No calls into PhysX, stage
        # synchronizations or changes to collision layers during refinement.
        required=self.refine(self.catch_shape.shape[1],self.catch_shape,self.pose[10:],
                             self.M[10:],self.v[10:],self.w[10:],self.scrap_radius,
                             self.catch_travel,self.tray,interval,self.pair_counts)
        # Subdivide only at integral stereo sample boundaries.
        samples=round(interval*48000)
        for count in (1,2,3,4,5,6,8,10,12,15,16,20):
            if samples%count:continue
            if count>=required:return count
        return 20

    def pre(self,cmd):
        self.loads=[]
        def one(j,F,limit,src='hand'):
            self.load(j,src,np.array(F,dtype=float),self.com[j],limit)
        # Passive return spring and over-centre hinge catch.
        depth=-1.372-self.pose[9,0]
        one(9,[clip(225*depth-2.1*self.v[9,0],5),0,0],5,'spring')
        a=self.angle(0);w=self.w[0,1]
        if a<.025:
            self.moment(0,'detent',np.array([0.,-3.3-1.8*w,0]),5,.25)
        if 'door' in cmd:
            u=clip(4.8*(cmd['door']-a),1.46)
            tau=clip(17*(u-w)-58.86*(.36*sin(a)+.024*cos(a)),45)
            f=self.M[0,:,0]*(tau/.579)
            self.load(0,'handle',f,self.pose[0,:3]+self.M[0]@np.array([.098,0,.579]),80.)
        if 'rack' not in cmd:one(1,[clip(-12*self.v[1,0],2),0,0],2,'guide')
        if 'rack' in cmd:
            d=cmd['rack']-(self.pose[1,0]-R[0]);vel=clip(5*d,.39)
            force=clip(32*(vel-self.v[1,0]),3.25)
            self.load(1,'pull',np.array([force,0,0]),self.pose[1,:3]+np.array([.241,0,.073]),3.25)
        if 'grip' in cmd:
            k,goal,rv=cmd['grip'];j=idx(k)
            dst=Rot.from_rotvec(rv);p=dst.apply(self.C[j])+goal
            speed=bound(12*(p-self.com[j])+cmd.get('grip_velocity',0.),.76 if k=='SumpScreen' else .40)
            acc=bound(55*(speed-self.v[j]),5.4)
            one(j,MASS[k]*(acc+[0,0,9.81]),5,'grip')
            err=(dst*self.rot[j].inv()).as_rotvec()
            angular=bound(19*err,4.)
            alpha=bound(62*(angular-self.w[j]),100.)
            t=self.M[j]@(np.array(I[k])*(self.M[j].T@alpha))
            self.moment(j,'wrist',t,.16,.021)
        # Cartridge return spring. The upright tap is unstable under gravity
        # without valve preload, even for a small residual lever angle.
        if abs(self.angle(7))>1e-5 or abs(self.w[7,1])>1e-4:
            drag=clip(-.040*self.angle(7)-.003*self.w[7,1],.09)
            self.moment(7,'cartridge',np.array([0.,drag,0.]),.09,.025)
        if 'lever' in cmd:
            torque=clip(.14*(cmd['lever']-self.angle(7))-.014*self.w[7,1]-.0216*sin(self.angle(7))+.040*self.angle(7)+.003*self.w[7,1],.15)
            self.moment(7,'tap',np.array([0.,torque,0]),.15,.026)
        if 'switch' in cmd:
            one(8,[0,clip(60*(cmd['switch']-self.pose[8,1])-3*self.v[8,1],2),0],2)
        torque=self.fluid.spray*.001*self.fluid.nozzle_speed*.12*.21-.00095*self.w[2,2]
        self.moment(2,'jet drag',np.array([0.,0.,torque]),.012,.105)
        if 'spin' in cmd:
            self.moment(2,'test',np.array([0.,0.,.015]),.015,.12)
        for j,point,impulse in self.fluid.reactions:
            self.load(j,'rinse' if j==3 else 'runoff' if j>=10 else 'jet impact',impulse/self.h,point,.6 if j==3 or j>=10 else 1.)
    def post(self):
        H=self.h;start=self.seconds;self.seconds+=H
        self.n+=1;prev=self.com;old=self.rot;self.pose=self.read_poses()
        self.rot=Rot.from_quat(self.pose[:,3:]);self.M=self.rot.as_matrix()
        self.com=self.pose[:,:3]+self.rot.apply(self.C)
        self.v=(self.com-prev)/H;self.w=(self.rot*old.inv()).as_rotvec()/H
        contacts=self.meter.events;self.meter.events=[]
        for l in self.loads:
            j=idx(l[0]);energy=H*(l[2]@self.v[j]+l[5]@self.w[j]);l.append(energy);self.work+=energy
        arm=PATH['Arm'];ladle=PATH['CrossLadle']
        for contact in contacts:
            if contact[6]=='/World/Catch/Base' or contact[7]=='/World/Catch/Base':
                other=contact[1] if contact[6]=='/World/Catch/Base' else contact[0]
                i=self.scrap_index.get(other)
                if i is not None and abs(contact[3][2])>.5 and abs(contact[4][2])>0.:
                    self.support_pose[i]=self.pose[10+i]
            if (contact[0]==arm and contact[1]==ladle) or (contact[0]==ladle and contact[1]==arm):
                self.obstruction_reports+=1
                normal=contact[3];impulse=contact[4]
                normal_impulse=abs(sum(a*b for a,b in zip(impulse,normal)))
                if normal_impulse>0.:
                    self.jam+=1
                    self.obstruction_impulse+=normal_impulse
        self.stack.observe(H,self.pose[10:],self.v[10:],self.w[10:],contacts)
        if self.pose[1,0]-R[0]<.004 and self.angle(0)>.15:
            self.turn+=self.w[2,2]*H
            self.min_turn=min(self.min_turn,self.turn);self.max_turn=max(self.max_turn,self.turn)
            self.travel=(self.max_turn-self.min_turn)*180/pi
        self.latched=self.angle(0)<.004 and self.depth()>=.002
        self.fluid.step(self,contacts)
        return dict(step=self.n,start_s=start,h=H,pose=self.pose,com=self.com,v=self.v,w=self.w,T_C=self.T.copy(),loads=self.loads,contacts=contacts,
            flow=self.fluid.log(),rinse_contacts=self.fluid.receiver.events,parcels=self.fluid.p,water_surface_hits=self.fluid.surface_hits,contact_heat_J=self.fluid.contact_heat_J,
            angle=self.angle(0),latch=self.depth(),turn=self.turn)
    def depth(self):return max(0.,-1.372-self.pose[9,0])
    def scrap_locations(self):
        # A piece keeps its identity while passing the screen lip. The whole
        # piece must enter the receiver and reach measured support to be waste.
        pose=self.pose[10:]
        world=self.tissue@self.M[10:].transpose(0,2,1)+pose[:,None,:3]
        near=np.linalg.norm(pose[:,:3]-self.pose[3,:3],axis=1)<.075
        retained=np.zeros(len(SCRAPS),dtype=bool)
        if near.any():
            local=(world[near]-self.pose[3,:3])@self.M[3]
            z=local[:,:,2]
            aperture=np.interp(z,[.005,.008,.043,.045,.052,.053],[.027,.029,.029,.026,.026,.027])
            retained[near]=np.any((z>=.005)&(z<=.053)&(local[:,:,0]**2+local[:,:,1]**2<=aperture**2),axis=1)
        in_tray=np.zeros(len(SCRAPS),dtype=bool)
        enclosed=np.zeros_like(in_tray)
        near=np.linalg.norm(pose[:,:3]-WASTE,axis=1)<.14
        if near.any():
            relative=world[near]-WASTE
            # A sleeping pose can continue to carry its real support. Limit
            # translation plus rotational edge travel since the last impulse.
            anchor=self.support_pose[near]
            rotation=pose[near,3:];reference=anchor[:,3:]
            delta=np.minimum(np.linalg.norm(rotation-reference,axis=1),np.linalg.norm(rotation+reference,axis=1))
            travel=np.linalg.norm(pose[near,:3]-anchor[:,:3],axis=1)+2*self.scrap_radius[near]*delta
            bottom=relative[:,:,2].min(axis=1)
            in_tray[near]=(travel<=.00015)&(bottom>=-.00002)&(bottom<=.00085)&(relative[:,:,2].max(axis=1)<.054)&np.all(relative[:,:,0]**2+relative[:,:,1]**2<.114**2,axis=1)
            enclosed[near]=(bottom>=-.00002)&(relative[:,:,2].max(axis=1)<.054)&np.all(
                relative[:,:,0]**2+relative[:,:,1]**2<.114**2,axis=1)
        stacked=self.stack.resolve(in_tray,enclosed & ~retained)
        received=(in_tray | stacked) & ~retained
        moving=~(received|retained)
        locations={key:[name for name,flag in zip(SCRAPS,mask) if flag] for key,mask in
                   [('filter',retained),('waste',received),('transfer',moving)]}
        return dict(stacked_scraps=[k for k,on in zip(SCRAPS,stacked) if on],stack_contacts=self.stack.held,
                    filter_scraps_g=self.scrap_mass_g[retained].sum(),waste_g=self.scrap_mass_g[received].sum(),
                    transfer_scraps_g=self.scrap_mass_g[moving].sum(),scrap_locations=locations)
    def values(self):
        p=self.pose[:,:3]
        offset=np.linalg.norm(p[3,:2]-S[:2])
        ang=abs((self.angle(3)-LOCK+pi/2)%pi-pi/2)
        lock=max(0,min(.0065-offset,.0065-abs(p[3,2]-S[2]),.039*(.50-ang))) if self.M[3,2,2]>.995 else 0
        nest=max(0,min(p[4,2]+.057,p[5,2]+.073)-max(p[4,2],p[5,2])) if np.linalg.norm(p[4,:2]-p[5,:2])<.103 else 0.
        gap,_=self.wash_load.clearance(self)
        E=self.fluid.exposure(self)
        return dict(**self.scrap_locations(),arm_clearance_mm=gap*1000,nested_depth_mm=nest*1000,
            rack_extension_mm=1000*(p[1,0]-R[0]),filter_lift_mm=1000*(p[3,2]-S[2]),filter_rinse_ml=self.fluid.rinse,
            lock_depth_mm=1000*lock,arm_travel_deg=self.travel,door_deg=abs(self.angle(0))*180/pi,
            latch_depth_mm=self.depth()*1000,min_exposure_pct=min(E),exposure=E,spray_ml_s=self.fluid.spray,
            unlatched_flow_ml=self.fluid.leak,drain_ml=self.fluid.drain,jam=self.jam,
            arm_ladle_reports=self.obstruction_reports,arm_ladle_normal_impulse_Ns=self.obstruction_impulse)
    def publish(self,catch_visible=True,door=None):
        from pxr import UsdGeom,Vt,Gf
        from .scene import latch_spring
        end=float(self.pose[9,0]-.006)
        if abs(end-getattr(self,'spring_end',0.))>1e-7:
            points,normals=latch_spring(end)
            coil=UsdGeom.Mesh(self.stage.GetPrimAtPath('/World/LatchSpring'))
            coil.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
            coil.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals))
            coil.GetExtentAttr().Set([Gf.Vec3f(*points.min(0).tolist()),Gf.Vec3f(*points.max(0).tolist())])
            self.spring_end=end
        self.fluid.publish(self.stage,catch_visible,door)
        on=self.fluid.drive
        if self.pumping!=on:
            from pxr import Gf
            self.stage.GetPrimAtPath(PATH['WashDoor']).GetAttribute('primvars:washEmission').Set(Gf.Vec3f(.07,2.4,1.8) if on else Gf.Vec3f(0))
            self.pumping=on
