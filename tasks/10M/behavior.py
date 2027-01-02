"""10M room adapter. No task controller, direct actuation, simulation or playback."""
from __future__ import annotations
from collections import defaultdict
from functools import lru_cache
import math
from pathlib import Path
import sys
import tempfile
import types

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdPhysics as P, UsdShade
from scipy.spatial.transform import Rotation


def _selected(payload):
    folder = Path(payload) / "task"
    name = "_residual_oven_" + str(id(folder))
    package = types.ModuleType(name)
    package.__path__ = [str(folder)]
    sys.modules[name] = package
    sources = ("spec", "geometry", "scene", "thermal", "contact_audio")
    try:
        for key in sources:
            m = types.ModuleType(name+"."+key)
            m.__package__ = name
            f = folder / (key+".py")
            m.__file__ = str(f)
            sys.modules[m.__name__] = m
            setattr(package,key,m)
            exec(compile(f.read_bytes(),str(f),"exec"),m.__dict__)
        return package
    finally:
        for key in sources:
            sys.modules.pop(name+"."+key,None)
        sys.modules.pop(name,None)


def _overlay(host, code, native):
    room, payload = Path(host.room).resolve(), Path(host.payload).resolve()
    refs = (room.parents[1]/"10M/files/ref/runtime", payload.parents[2]/"references/runtime",
            room.parents[1])
    ref = next((r for r in refs if (r/"assets/en_10m_damp_pad/model.usdc").is_file()),None)
    if ref is None:
        raise FileNotFoundError("10M damp trivet model")
    directory = Path(tempfile.mkdtemp(prefix="oven10_",dir=host.root))
    stage = Usd.Stage.CreateNew(str(directory/"oven.usda"))
    layer = stage.GetRootLayer()
    layer.subLayerPaths = [str(room/"scene.usda")]
    # The stand-alone builder edits the room. Run only on an isolated layer,
    # before adding it to the host. Never put its kitchen overrides on the robot.
    # scene.build imports geometry again inside the function.
    name=code.__name__
    sys.modules[name]=code
    sys.modules[name+".geometry"]=code.geometry
    try:
        code.scene.build(stage,directory,ref)
    finally:
        sys.modules.pop(name+".geometry",None)
        sys.modules.pop(name,None)
    if native:
        code.scene.prepare_physx(stage)
    for p in list(stage.GetPrimAtPath("/World").GetChildren()):
        if p.GetName() not in ("Roaster","Bake","DropIn","Quartz"):
            stage.RemovePrim(p.GetPath())
    for p in ("/Residual/Gravity","/Residual/LeftGrip/GuidedWrist","/Residual/RightGrip/GuidedWrist"):
        if not stage.RemovePrim(p):
            raise ValueError("Missing standalone fixture "+p)
    layer.Save()
    del stage
    layer=Sdf.Layer.FindOrOpen(str(directory/"oven.usda"))
    layer.subLayerPaths = []
    layer.Save()
    host.stage.GetSessionLayer().subLayerPaths.insert(0,layer.identifier)
    s = host.stage
    for path in code.spec.PATH.values():
        b = P.RigidBodyAPI(s.GetPrimAtPath(path))
        if not b or b.GetKinematicEnabledAttr().Get() or not b.GetRigidBodyEnabledAttr().Get():
            raise RuntimeError("Missing free dynamic body "+path)
    for key in ("left","right"):
        if not P.PrismaticJoint.Get(s,code.spec.PATH[key]+"/PressureSpring"):
            raise RuntimeError("Missing physical grip compliance")
    # A fixed passive hinge spring. No changing targets and no handle-force code.
    # Approximate the original 1.2+16.5*sin(a)+1.6*a Nm counterbalance over
    # the usable aperture by a preloaded spring, capped at its full-open moment.
    door = P.RevoluteJoint.Get(s,"/World/Roaster/joint")
    dial = P.RevoluteJoint.Get(s,"/World/Bake/joint")
    for axis,joint in (("X",door),("Z",dial)):
        if not joint or joint.GetAxisAttr().Get()!=axis or not joint.GetJointEnabledAttr().Get():
            raise RuntimeError("Door or bake valve is locked")
    spring = P.DriveAPI.Apply(door.GetPrim(),"angular")
    spring.CreateTypeAttr("force")
    spring.CreateTargetPositionAttr(math.degrees(-1.2/15.6))
    spring.CreateStiffnessAttr(math.radians(15.6))
    spring.CreateDampingAttr(math.radians(1.4))
    spring.CreateMaxForceAttr(20.1)
    if native:
        from pxr import PhysxSchema as X
        scene, = (p for p in s.Traverse() if p.IsA(P.Scene))
        X.PhysxSceneAPI.Apply(scene).CreateEnableCCDAttr(True)
    needles = [UsdGeom.XformOp(s.GetAttributeAtPath("/Residual/"+n+".xformOp:rotateY"))
               for n in ("Humidity","Thermometer")]
    steam = UsdGeom.Points.Get(s,"/Residual/Condensate")
    lamp = UsdShade.Shader.Get(s,"/Residual/Materials/AmberPilot/Surface").GetInput("emissiveColor")
    if not lamp or not steam or not all(needles):
        raise RuntimeError("Incomplete gauges")
    return layer,(needles,steam,lamp,{})


def _vec(v):
    if hasattr(v,"x"):return float(v.x),float(v.y),float(v.z)
    return float(v[0]),float(v[1]),float(v[2])


@lru_cache(maxsize=4096)
def _path(handle):
    from pxr import PhysicsSchemaTools
    return str(PhysicsSchemaTools.intToSdfPath(handle)) if handle else ""


def _robot(p):
    return p.startswith("/World/robot_") or p.startswith("/World/Robot/")


def _mast_ears(host):
    p,U = host.base_pose()
    c = p+U@np.array([.16,-.042,1.64])
    return np.stack((c+.085*U[:,1],c-.085*U[:,1]))


class Adapter:
    substeps=2

    def __init__(self,host):
        self.host,self.stage=host,host.stage
        self.code=_selected(host.payload)
        self.spec=self.code.spec
        self.oven=self.code.thermal.Oven()
        self.blocks=3*self.substeps
        self.layer=self.subscription=self.pcm=None
        self.mixer=_Sound(self.code)
        self.pending=False
        self._merged=False
        self._headers={}
        self.tick=0
        self._zero()

    def _zero(self):
        self.rows=[]
        self.hands=defaultdict(float)
        self.external=set()
        self.peak=defaultdict(float)
        self.support={}
        self.jaws={}
        self.pinch={}
        self.force=defaultdict(float)

    def install(self):
        if self.layer or UsdGeom.GetStageUpAxis(self.stage)!="Z" or UsdGeom.GetStageMetersPerUnit(self.stage)!=1:
            raise RuntimeError("One metric Z-up host required")
        with Usd.EditContext(self.stage,self.stage.GetSessionLayer()):
            self.layer,self.instruments=_overlay(self.host,self.code,True)
            self._surfaces()
            self.sync_display()

    def _raw(self,paths=None):
        p={}
        for key,path in (self.spec.PATH if paths is None else paths).items():
            live=self.host.eng.get_rigidbody_transformation(path)
            if not live["ret_val"]:
                raise RuntimeError("Missing native pose "+path)
            q=live["rotation"]
            p[key]=np.asarray((*_vec(live["position"]),*_vec(q),float(q.w if hasattr(q,"w") else q[3])))
        return p


    def _connect625(self):
        self._view625=self._bodies625=None
        try:
            import omni.physics.tensors as api
            v=api.create_simulation_view("numpy",stage_id=self.host.sid)
            keys=[*self.spec.PATH.values(),*self.fingers.values()]
            bodies=v.create_rigid_body_view(keys)
            idx={p:i for i,p in enumerate(bodies.prim_paths)}
            if len(idx)!=len(bodies.prim_paths):raise RuntimeError('duplicate names')
            self._order625=np.asarray([idx[p] for p in keys],dtype=np.intp)
            self._verify625=self.blocks
            self._view625,self._bodies625=v,bodies
            self._read625(check=True)
        except Exception as e:
            self._view625=self._bodies625=None
            print('10M pose fallback at reset',e,flush=True)

    def _read625(self,check=False):
        # One fetch of the same XYZW poses. Always copy before the next SDK update.
        if self._view625 is not None:
            try:
                if not self._view625.is_valid:raise RuntimeError('invalid view')
                pose=np.asarray(self._bodies625.get_transforms()[self._order625],dtype=float)
                if self._verify625 or check:
                    reference=np.asarray([*self._raw().values(),*self._raw(self.fingers).values()])
                    if not np.array_equal(reference,pose):raise RuntimeError('pose mismatch')
                    if not check:
                        self._verify625-=1
                        if not self._verify625:print('10M exact 625 inputs',len(pose),flush=True)
                n=len(self.spec.PATH)
                return dict(zip(self.spec.PATH,pose[:n])),dict(zip(self.fingers,pose[n:]))
            except Exception as exc:
                print('10M per-body pose fallback',exc,flush=True)
                self._view625=self._bodies625=None
        return self._raw(),self._raw(self.fingers)

    def _pose(self,new,dt=None):
        keys=list(self.spec.MASS)
        a=np.asarray([new[k]for k in keys],float)
        if not np.isfinite(a).all():
            raise ValueError("Invalid native pose")
        rot=Rotation.from_quat(a[:,3:])
        if dt is not None:
            v=(a[:,:3]-self.positions)/dt
            w=(rot*self.rotations.inv()).as_rotvec()/dt
        else:
            v=np.zeros_like(a[:,:3])
            w=np.zeros_like(v)
            self.initial_wet=np.asarray(new["wet"][:3]).copy()
        self.p=dict(zip(keys,a))
        self.rotations,self.positions=rot,a[:,:3]
        self.v,self.w=dict(zip(keys,v)),dict(zip(keys,w))
        self.R=dict(zip(keys,rot.as_matrix()))
        angles=rot.as_rotvec()
        self.door=math.degrees(angles[keys.index("door"),0])
        self.dial=math.degrees(angles[keys.index("dial"),2])

    def start(self):
        if self.subscription is not None:
            raise RuntimeError("Duplicate task subscription")
        self._pose(self._raw())
        self.fingers={q:q for k in ("fl","fr") for i in (7,8) for q in [f"/World/robot_{k}_link{i}"]}
        self.robot_prior=self._raw(self.fingers)
        self._connect625()
        self._sound625=None
        self.subscription=self.host.sim.subscribe_contact_report_events(self._receive)
        if self.subscription is None:
            raise RuntimeError("No native contacts")
        # ArmKitchen has an identical second walk of all contact reports.
        # Fold it into ours only for its independent, food-free arm. Unknown
        # hosts or other listeners still receive both native subscriptions.
        arm=getattr(type(self.host),"_contacts",None)
        if (getattr(arm,"__qualname__","")=="ArmKitchen._contacts"
                and self.host.independent and self.host.food is None
                and self.host.microphone is None and self.host.subscription is not None):
            self._merged=True
            self.host.subscription=None

    @lru_cache(maxsize=4096)
    def _body(self,path):
        return self.code.contact_audio._body(path)

    def _labels(self,key):
        # Only path labels are constant. The offsets, every point, normals,
        # impulses and separation are read again on every fetch.
        a,b=_path(key[2]),_path(key[3])
        first,second=_path(key[0]),_path(key[1])
        select=any(p==t or p.startswith(t+"/") for p in (first,second,a,b)
                   for t in self.spec.PATH.values())
        if _robot(first):a=first
        if _robot(second):b=second
        pair=None
        touch=()
        if self._merged:
            paths=self.host.actor_paths
            for handle in key[:2]:
                if handle not in paths:
                    from pxr import PhysicsSchemaTools
                    paths[handle]=str(PhysicsSchemaTools.intToSdfPath(handle))
            x,y=paths[key[0]],paths[key[1]]
            if x!=y:pair=tuple(sorted((x.rpartition("/")[2],y.rpartition("/")[2])))
            if "/World/fridge" in (x,y):
                touch=tuple(p.rpartition("/")[2] for p in (x,y) if p.startswith("/World/robot_"))
        self._headers[key]=labels=(a or first,b or second,select,pair,touch)
        return labels

    def _receive(self,headers,data):
        if not (self.pending or self._merged):return
        try:
            if self._merged:hits=self.host.hits
            for h in headers:
                count=h.num_contact_data
                if not count:continue
                key=h.actor0,h.actor1,h.collider0,h.collider1
                labels=self._headers.get(key)
                if labels is None:labels=self._labels(key)
                a,b,select,pair,touch=labels
                if touch:self.host.touch.update(touch)
                selected=select and self.pending
                if pair is None and not selected:continue
                if pair is not None:old,pos=hits.get(pair,(0.,None))
                first=h.contact_data_offset
                for i in range(first,first+count):
                    q=data[i]
                    j=q.impulse
                    x,y,z=j[0],j[1],j[2]
                    if pair is not None:
                        impulse=math.sqrt(x*x+y*y+z*z)
                        replace=impulse>old or pos is None
                        old+=impulse
                    if selected or (pair is not None and replace):
                        p=q.position
                        point=(p[0],p[1],p[2])
                        if pair is not None and replace:pos=point
                    if selected:
                        n=q.normal
                        self.contacts.append((a,b,point,(n[0],n[1],n[2]),(x,y,z),float(q.separation)))
                if pair is not None:hits[pair]=(old,pos)
        except Exception as e:
            self.error=e

    def before(self,dt):
        if self.pending or len(self.rows)>=self.blocks or self.subscription is None or not math.isclose(dt,.05/self.blocks):
            raise RuntimeError("Bad oven fetch cadence")
        if not self.rows:
            self._zero()
        self.contacts=[]
        self.error=None
        self.pending=True
        self.dt=dt

    def _normal(self,a,b):
        return self.force.get(tuple(sorted((a,b))),0.)

    def _solve(self,new,dt,contacts):
        self._pose(new,dt)
        self.force=defaultdict(float)
        self.pinch=defaultdict(float)
        patches=defaultdict(list)
        footprints=defaultdict(list)
        vertical=defaultdict(float)
        for p,q,x,n,j,sep in contacts:
            a,b=self._body(p),self._body(q)
            i,k=a.removesuffix("_face"),b.removesuffix("_face")
            impulse=abs(n[0]*j[0]+n[1]*j[1]+n[2]*j[2])
            load=impulse/dt
            self.force[tuple(sorted((i,k)))]+=load
            for path,body in ((p,b),(q,a)):
                if _robot(path) and (impulse>0 or sep<=0):
                    self.external.add(body)
                    self.hands[body]+=impulse/.05
            for tray,other,sign in ((i,k,1),(k,i,-1)):
                if tray not in ("hot","cold"):continue
                if other in ("dry","wet","stone","rack") and abs(n[2])>.65 and sep<=.001:
                    vertical[tray,other]+=sign*j[2]/dt
                if other in ("wet","dry","rack","stone","left","right"):
                    footprints[tray].append((other,x,impulse))
                if other in ("left","right") and other+"_face" in (a,b):
                    self.pinch[tray,other]+=load*abs(np.dot(n,self.R[other+"_face"][:,0]))
        # Project each tray's native patches in one batch. Use separate
        # vector-matrix products and keep the contact order within each
        # body. The heat solver still receives every point including zero.
        for tray,records in footprints.items():
            xyz=np.asarray([r[1] for r in records],float)
            delta=xyz-self.p[tray][:3]
            local=(delta[:,None,:]@self.R[tray])[:,0,:]
            ix=np.clip(((local[:,0]/.304+.5)*13).astype(int),0,12).tolist()
            iy=np.clip(((local[:,1]/.194+.5)*9).astype(int),0,8).tolist()
            for (other,_,impulse),y,x in zip(records,iy,ix):
                patches[tray,other].append((y,x,impulse))
        self.support={k:float(max(0.,vertical[k,m]))for k,m in (("hot","dry"),("cold","stone"))}
        self.jaws={}
        for side,sign in (("left",-1),("right",1)):
            face=side+"_face"
            axis=self.R[side][:,0]
            dx=self.p[face][:3]-self.p[side][:3]
            gap=.011+sign*float(dx@axis)
            speed=sign*float((self.v[face]-self.v[side]-np.cross(self.w[side],dx))@axis)
            self.jaws[side]=dict(compression_m=gap,spring_N=850*gap,damper_N=3.8*speed,
                                 on_hot_N=self.pinch["hot",side],on_cold_N=self.pinch["cold",side])
        self.oven.step(self.p,self.door,self.dial,self._normal,patches,dt)
        # A direct robot-to-tray path is unprotected, including a touching finger.
        for name,val in self._hazards().items():
            self.peak[name]=max(self.peak[name],val)

    def _hazards(self):
        return dict(heater_W=self.oven.heater,hot_damp_N=self._normal("hot","wet"),
                    unprotected_hot_N=sum(self._normal("hot",k)for k in ("door","dial","room","cold","stone","jamb")))

    def after(self,dt):
        if not self.pending or dt!=self.dt:raise RuntimeError("Mismatched oven substep")
        self.pending=False
        if self.error:raise self.error
        pose,current=self._read625()
        self._solve(pose,dt,self.contacts)
        motion=self.code.contact_audio._motion(self.robot_prior,current,dt)
        self.robot_prior=current
        motion.update((k,(self.p[k][:3],self.v[k],self.w[k]))for k in self.spec.MASS)
        self.rows.append(dict(motion=motion,ears=_mast_ears(self.host),dt_s=dt,pose=self.p,contact=self.contacts,
                              omega_door=self.w["door"][0],aperture_flow_m3_s=self.oven.flow))

    def finish_tick(self):
        if self.pending or len(self.rows)!=self.blocks:
            raise RuntimeError("Oven PCM missing native inputs")
        # The submitted contact, pose and velocity snapshots are immutable.
        # Nothing here reads USD, Kit, sensor buffers or future controls.
        if self._sound625 is not None:raise RuntimeError("Uncollected PCM")
        pool=getattr(self.host,'_audio_pool',None)
        if pool is not None and self.host.sensor is not None and (self.host.tick-self.host.sensor.last)>=2:
            self._sound625=pool.submit(self.mixer.tick,self.rows)
            self.pcm=None
        else:self.pcm=self.mixer.tick(self.rows)
        self.tick+=1
        self.last_ears=[x["ears"].tolist() for x in self.rows]
        self.rows=[]

    def _values(self):
        O=self.oven
        s=self.spec
        def gap(k,c,z,x,y):
            u=self.p[k][:3]
            return 1000*max(abs(u[2]-z),abs(u[0]-c[0])-x,abs(u[1]-c[1])-y)
        a=self.R["dry"].T@(self.p["hot"][:3]-self.p["dry"][:3])
        v=dict(meal_C=O.T["core"],tray_C=O.T["cold"],humidity_pct=O.rh_probe,rack_C=O.rack_probe,
               damp_g=O.water["wet"]*1000,dry_pad_g=O.water["dry"]*1000,
               damp_pad_offset_mm=np.linalg.norm(self.p["wet"][:2]-self.initial_wet[:2])*1000,
               grip_N=min(self.pinch.get(("hot",k),0.)for k in ("left","right")),
               hot_gap_mm=1000*max(abs(a[2]-.016),abs(a[0])-.027,abs(a[1])-.021),
               door_deg=self.door,rack_clearance_mm=gap("cold",s.RACK,s.RACK_TOP,.11,.10),
               service_gap_mm=gap("cold",s.SERVICE,s.COUNTER,.025,.026),
               max_tray_tilt_deg=max(math.degrees(math.acos(float(np.clip(self.R[k][2,2],-1,1)))) for k in ("hot","cold")))
        v.update(self._hazards())
        return {k:float(x)for k,x in v.items()}

    def measure(self):
        if self.pending or self.rows:
            raise RuntimeError("Cannot sample incomplete oven control")
        v=self._values()
        v.update({k:float(x)for k,x in self.peak.items()})
        # No direct task command. A nonempty constraint record blocks a free
        # release when pressure, assistance, or missing support contradicts it.
        held=[k for k in ("hot","cold") if self.support.get(k,0.)<=0 or
              any(self._normal(k,j)>.01 for j in ("left","right"))]
        cmd=dict(goals={},door=None,dial=None)
        if self.external or held:
            cmd["constraints"]=dict(robot=sorted(self.external),trays=held)
        return dict(physical=dict(tick=self.tick,values=v,cmd=cmd,pose={k:q.tolist() for k,q in self.p.items()},
                  velocity={k:q.tolist()for k,q in self.v.items()},jaw_contact=self.jaws,
                  pair_N={"/".join(k):float(x)for k,x in self.force.items()},
                  support_N=self.support,robot_N=dict(self.hands),ears_m=getattr(self,"last_ears",[]),
                  bake_deg=self.dial,heater_J=self.oven.energy,thermal=self.oven.T.copy(),
                  water=self.oven.water.copy(),water_balance_error_kg=self.oven.water_balance,
                  aperture_flow_m3_s=self.oven.flow))

    def audio(self):
        if self._sound625 is not None:
            self.pcm=self._sound625.result()
            self._sound625=None
        if self.pcm is not None and (self.pcm.shape!=(2400,2)or self.pcm.dtype!=np.int16):raise ValueError("Bad oven PCM")
        if self.pcm is None or self.pending or self.rows:raise RuntimeError("No completed PCM")
        return self.pcm

    def sync_display(self):
        with Usd.EditContext(self.stage,self.stage.GetSessionLayer()):
            self.code.scene.visual_state(self.instruments,self.oven)

    def close(self):
        self._view625=self._bodies625=None
        self.subscription=None
        self._body.cache_clear()
        self._headers.clear()
        self.mixer._source.cache_clear()

    def _surfaces(self):
        # Index once. Renderer instance ids may resolve a prim itself or an
        # ancestor, so include tray roots as well as specific surface meshes.
        names={}
        for prim in self.stage.Traverse():
            path=str(prim.GetPath())
            if _robot(path) or not path.startswith(("/World/","/Residual/")):continue
            if not prim.IsA(UsdGeom.Gprim) and prim.GetParent().GetName() not in ("World","Residual"):continue
            # Round14..57 are rack rods. Descendants inherit their rod.
            name=self._body("/".join(path.split("/")[:4]))
            if "BakedSurface" in path:name="skin"
            elif "PotatoAndCream" in path:name="core"
            elif path.startswith("/World/Roaster/Panel5") and path.split("/")[3]=="Panel5":name="glass"
            elif name in ("left","right") and path.endswith("/LowerLip"):name+="_face"
            elif name=="wet" and "/drop" in path:name="water_film"
            elif path.startswith("/Residual/Condensate"):name="plume"
            elif path.startswith("/World/DropIn/") and path.split("/")[3] in ("Panel67","Panel68","Panel77","Panel78","Panel79"):name="liner"
            elif name in ("room","dial","jamb"):name="ambient"
            names[path]=name
        self.names=names
        self.spatial_fields=frozenset(path for path,name in names.items()
                                      if name in ("hot","cold","wet","stone","plume"))

    def surface(self):
        fields={k:float(v)+273.15 for k,v in self.oven.T.items()}
        fields["ambient"]=fields["stone"]=self.spec.ROOM+273.15
        fields["plume"]=float(np.mean([m[6] for m in self.oven.mist]))+273.15 if self.oven.mist else 0.
        return {p:fields[n] for p,n in self.names.items()}

    def surface_at(self,path,xyz):
        n=self.names[path]
        T=self.oven.T
        xyz=np.asarray(xyz,dtype=float).reshape(-1,3)
        if n in ("hot","cold","wet"):
            local=(xyz-self.p[n][:3])@self.R[n]
            if n=="wet":
                film=(local[:,2]>=.01492)&(self.oven.water["wet"]>0.)
                return 273.15+np.where(film,T["water_film"],T[n])
            x=np.clip(((local[:,0]/.304+.5)*13).astype(int),0,12)
            y=np.clip(((local[:,1]/.194+.5)*9).astype(int),0,8)
            return 273.15+self.oven.plates[n][y,x]
        if n=="stone":
            z=np.full(len(xyz),self.spec.ROOM)
            for k,center in (("cold_stone",self.spec.COLD),("service_stone",self.spec.SERVICE)):
                on=(np.abs(xyz-np.asarray(center))<(.15,.095,.003)).all(axis=1)
                z[on]=T[k]
            return z+273.15
        if n!="plume":raise KeyError(path)
        z=np.zeros(len(xyz))
        if self.oven.mist:
            p=np.asarray(self.oven.mist)
            for i in range(0,len(xyz),256):
                r=np.linalg.norm(xyz[i:i+256,None,:]-p[None,:,:3],axis=-1)
                j=np.argmin(np.abs(r/p[:,4]-.5),axis=1)
                z[i:i+256]=p[j,6]+273.15
        return z


class _Sound:
    """Contact modes plus cavity flow and hinge motion, heard at moving ears."""
    keys=("hot","cold","door","wet","dry","left_face","right_face","left","right","dial")

    def __init__(self,code):
        self.a=code.contact_audio
        self.spec=code.spec
        self.bank=self.a.Sound()
        self.rng=self.bank.rng
        n=len(self.keys)+2
        self.tail=np.zeros((n,4096))
        self.ring=np.zeros((n,15000))
        self.samples=np.arange(1.,2401.)
        self.last=None
        self.loaded=None
        self.motion={}

    @lru_cache(maxsize=4096)
    def _source(self,u,v):
        a=u if _robot(u) else self.a._body(u)
        b=v if _robot(v) else self.a._body(v)
        if a==b or (a not in self.keys and b not in self.keys):return None
        return a,b,tuple(sorted((a,b)))

    @staticmethod
    def _relative(motion,a,b,x):
        # Same centre, linear velocity and spin at the actual old/current
        # substep. Slot zero is the stationary side of an untracked contact.
        body={name:i for i,name in enumerate(motion,1)}
        state=np.empty((len(body)+1,3,3))
        state[0]=0.
        state[1:]=list(motion.values())
        def velocity(names):
            centre,linear,omega=state[[body.get(k,0) for k in names]].transpose(1,0,2)
            dx,dy,dz=(x-centre).T
            u,v,w=omega.T
            return linear+np.column_stack((v*dz-w*dy,w*dx-u*dz,u*dy-v*dx))
        return velocity(a)-velocity(b)

    def _pairs(self,row):
        motion=row["motion"]
        prev=self.motion or motion
        self.motion=motion
        tags=[];points=[]
        for u,v,x,n,j,_ in row["contact"]:
            tag=self._source(u,v)
            if tag is not None:
                tags.append(tag)
                points.append((x,n,j))
        if not tags:return {}
        # Batched 1x3 @ 3x1 keeps the original dot-product arithmetic.
        def dot(x,y):
            return (x[:,None,:]@y[:,:,None])[:,0,0]
        x,n,j=np.asarray(points,dtype=float).transpose(1,0,2)
        impulse=np.abs(dot(n,j))
        keep=np.flatnonzero(impulse)
        if not keep.size:return {}
        a,b,pairs=zip(*(tags[i] for i in keep))
        x,n,impulse=x[keep],n[keep],impulse[keep]
        now=self._relative(motion,a,b,x)
        old=self._relative(prev,a,b,x)
        vn=dot(now,n)
        vt=now-vn[:,None]*n
        closing=np.maximum(0.,np.maximum(-dot(old,n),-vn))
        slip=np.sqrt(dot(vt,vt))
        order={}
        index=[order.setdefault(key,len(order)) for key in pairs]
        sums=np.zeros((len(order),3))
        # Accumulate repeated pair indices in original native order.
        np.add.at(sums,index,np.column_stack((impulse,impulse*closing,impulse*slip)))
        return dict(zip(order,sums))

    def tick(self,rows):
        if not rows or 2400%len(rows):raise ValueError("Bad PCM subdivision")
        block=2400//len(rows)
        xyz=np.empty((len(rows),len(self.keys)+2,3))
        mono=np.zeros_like(self.ring[:,:2400])
        for index,row in enumerate(rows):
            start=block*index
            span=slice(start,start+block)
            xyz[index,:-2]=[row["pose"][k][:3]for k in self.keys]
            xyz[index,-2:]=((1.44,.018,.187),(1.44,.022,.745))
            hinge=abs(row["omega_door"])
            flow=max(0.,row["aperture_flow_m3_s"]-.00015)
            if hinge>.003:mono[-2,span]+=self.rng.standard_normal(block)*min(.024,hinge*.009)
            if flow>0:mono[-1,span]+=self.rng.standard_normal(block)*min(.014,flow*.09)
            pairs=self._pairs(row)
            for pair,(impulse,closing,slip) in pairs.items():
                site=next(i for i,k in enumerate(self.keys) if k in pair)
                onset=self.loaded is not None and pair not in self.loaded
                if onset and closing/impulse>self.a.MOTION_FLOOR and impulse>.005:
                    key=self.keys[site]
                    if key not in ("hot","cold","door") or "dry" in pair or "wet" in pair:key="dull"
                    y=self.bank.modes[key]
                    self.ring[site,start:start+len(y)]+=np.tanh(1.8*(impulse-.004))*.52*y
                load=min(1.,impulse/(row["dt_s"]*self.spec.MASS["wet"]*9.81))
                rub=min(.034,.11*max(0.,slip/impulse-self.a.MOTION_FLOOR))*math.sqrt(load)
                if rub:mono[site,span]+=self.rng.standard_normal(block)*rub
            self.loaded=set(pairs)
        mono+=self.ring[:,:2400]
        self.ring[:,:-2400]=self.ring[:,2400:]
        self.ring[:,-2400:]=0.
        return self._transport(mono,np.asarray([r["ears"] for r in rows]),xyz)

    def _transport(self, mono, ears, xyz):
        # One trajectory knot per actual fetch. Delayed samples come from
        # already emitted audio, including the preceding PCM block.
        distances = np.linalg.norm(xyz[:,:,None,:]-ears[:,None,:,:], axis=3)
        if self.last is None:
            self.last = distances[0]
        d = np.concatenate((self.last[None], distances))
        self.last = distances[-1].copy()
        if not np.isfinite(d).all() or d.max()*48000/343 >= self.tail.shape[1]-1:
            raise ValueError("10M source outside kitchen audio delay line")
        y = np.zeros((2400, 2))
        knots = np.linspace(0, 2400, len(d))
        emit = np.arange(-self.tail.shape[1]+1., 2401.)
        for i, x in enumerate(mono):
            if not x.any() and not self.tail[i].any():
                continue
            samples = np.concatenate((self.tail[i], x))
            for ch in (0,1):
                radius = np.interp(self.samples, knots, d[:,i,ch])
                delayed = np.interp(self.samples-radius*(48000./343.), emit, samples)
                y[:,ch] += delayed / np.sqrt(.16+radius*radius)
            self.tail[i] = samples[-self.tail.shape[1]:]
        return np.rint(np.tanh(y)*32767.).astype("<i2")
