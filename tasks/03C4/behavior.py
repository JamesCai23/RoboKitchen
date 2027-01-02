"""03C4. Contact-only ALOHA instrument for the selected oven107 kitchen.

The host owns robot motion, the physical scene, stepping, cameras and timing.
The only external moments are the passive oven spring and spindle resistance.
"""
from __future__ import annotations

import ast
import time
import ctypes
import importlib
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace

import numpy as np
from pxr import Gf, Usd, UsdGeom as G, UsdLux, UsdPhysics as P, UsdShade as S
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

STATION = ([-.80, -1.485, 0.], math.pi)
FREE = {"OvenDoor", "Dial3"}
FISH = tuple(f"fillet_{i:02}" for i in range(1, 5))
PLATES = tuple(f"plate_{i:02}" for i in range(1, 5))
FINGERS = {f"/World/robot_{side}_link{i}": (side, i) for side in ("fl", "fr") for i in (7, 8)}
DRY = ("salt", "black_pepper")


def _selected(payload):
    """Isolate imports and take only observation methods from combined files."""
    folder = Path(payload).resolve() / "task"
    name = "_salmon_obs_" + str(id(folder))
    lib = ModuleType(name)
    lib.__path__ = [str(folder)]
    lib.__package__ = name
    lib.folder = folder
    sys.modules[name] = lib
    def module(k):
        return importlib.import_module("." + k, name)

    def read_only(k, functions, classes, **env):
        path = folder / (k + ".py")
        tree = ast.parse(path.read_bytes(), filename=str(path))
        selected = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in functions:
                selected.append(node)
            if isinstance(node, ast.ClassDef) and node.name in classes:
                methods = classes[node.name]
                node.body = [z for z in node.body if isinstance(z, ast.FunctionDef) and z.name in methods]
                if node.name == "Host":
                    node.bases = []
                if {m.name for m in node.body} != set(methods):
                    raise RuntimeError(f"unexpected selected observer in {path}")
                selected.append(node)
        ns = dict(__package__=name, __name__=name+"."+k, __file__=str(path), np=np,
                  math=math, Gf=Gf, Usd=Usd, UsdGeom=G, UsdPhysics=P, Rotation=Rotation,
                  NAMES=list(FISH), **env)
        exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), ns)
        return ns

    from dataclasses import replace
    import time
    for part in ("physics", "stage", "sensors", "granary", "grains", "balance", "wet", "juice",
                 "projector", "service_surface", "volume", "reset_guard", "airborne"):
        module(part)
    # Only measured dial and door positions enter the thermostat.
    appliance = read_only("appliance", set(), {"Appliance": {"__init__", "measure"}})
    keys = ["dish", "brush", "fork", "knife", "oil_bowl", "seasoning_bowl", "cloth", *FISH,
            *(f"{k}_{i:02}" for k in ("plate", "lemon", "broccoli", "herbs") for i in range(1, 5))]
    paths = {k: "/Salmon/"+k for k in keys}
    paths.update(OvenDoor="/World/OvenDoor", Dial3="/World/Dial3")
    joints = {"door": ("OvenDoor", 1), "dial": ("Dial3", 0)}
    base = read_only("host", {"support"}, {"Host": {"init_kitchen", "world", "local", "collect",
                        "rigid_impact", "observe"}}, KEYS=keys, Appliance=appliance["Appliance"],
                        Kitchen=lib.physics.Kitchen, Contact=lib.physics.Contact, Sound=lib.sensors.Sound,
                        Juice=lib.juice.Juice, Film=lib.wet.Film, tool_matrix=lib.balance.tool_matrix,
                        replace=replace)
    live = read_only("live", {"centroid", "prepare", "cross", "couple", "name", "xyz"},
                     {"Live": {"reset_readings", "get", "R", "read_bodies", "lookup", "on_contacts",
                               "material_contacts"}}, Host=base["Host"], PATHS=paths, JOINTS=joints,
                     NAMES_BY_PATH={v:k for k,v in paths.items()}, KEYS=keys, AXES=np.eye(3), time=time)
    # Reuse the complete read_bodies tail: only acquisition of its seven
    # floating values per body can be replaced by the validated SDK view.
    from inspect import getsource
    from textwrap import dedent
    read = live["Live"].read_bodies
    func = ast.parse(dedent(getsource(read))).body[0]
    if ast.unparse(func.body[2]) != "rows = np.array(data)":
        raise RuntimeError("Unknown oven107 pose acquisition")
    func.name="ingest"
    func.args.args.append(ast.arg(arg="rows"))
    func.body=func.body[3:]
    body=ast.fix_missing_locations(ast.Module(body=[func],type_ignores=[]))
    exec(compile(body,str(folder/"live.py"),"exec"),live)
    live["Live"].ingest=live["ingest"]
    lib.Live, lib.centroid, lib.prepare = live["Live"], live["centroid"], live["prepare"]
    lib.couple, lib.name, lib.paths, lib.keys = live["couple"], live["name"], paths, keys
    lib.joints = joints
    return lib


def _kernels(lib, root):
    # Use the exact selected projection and heat/flux kernels, excluding its
    # standalone file writer. Never build artifacts beside the selected code.
    dest = Path(tempfile.mkdtemp(prefix="salmon_", dir=root))
    cpp = (lib.folder/"raster.cpp").read_bytes().split(b"#include <sys/uio.h>")[0]
    if b'void render_detail' not in cpp:
        raise RuntimeError("unexpected 03C4 kernel source")
    darwin = sys.platform == "darwin"
    args = (["clang++", "-dynamiclib", "-fmodules-cache-path="+str(dest)] if darwin else
            ["g++", "-shared", "-march=native"])
    binary = dest / ("material.dylib" if darwin else "material.so")
    subprocess.run(args+["-fPIC", "-O3", "-std=c++17", "-x", "c++", "-", "-o", str(binary)],
                   input=cpp, check=True, cwd=dest, env=dict(os.environ, TMPDIR=str(dest)))
    kernel = ctypes.CDLL(str(binary))
    kernel.rays.argtypes = [ctypes.c_int]*5+[ctypes.c_void_p]*7
    kernel.rays.restype = None
    return kernel


def _install(s, lib, *, native=True):
    if G.GetStageUpAxis(s) != "Z" or G.GetStageMetersPerUnit(s) != 1:
        raise ValueError("03C4 expects Z-up metres")
    if s.GetPrimAtPath("/Salmon"):
        raise ValueError("03C4 requires the original room with no preloaded food")
    s.GetSessionLayer().subLayerPaths.insert(0, str(lib.folder/"reset.usdc"))
    with Usd.EditContext(s, s.GetSessionLayer()):
        if len([p for p in s.Traverse() if p.IsA(P.Scene)]) != 1:
            raise RuntimeError("need one host physics scene")
        for key,path in lib.paths.items():
            body = P.RigidBodyAPI.Get(s,path)
            if not body:
                raise ValueError("missing dynamic body "+path)
            body.CreateRigidBodyEnabledAttr(True)
            body.CreateKinematicEnabledAttr(False)
            if key in FREE:
                j=P.RevoluteJoint.Get(s,path+"/joint")
                if (not j or j.GetAxisAttr().Get() != ("Y" if key=="OvenDoor" else "X")
                        or P.DriveAPI.Get(j.GetPrim(),"angular")):
                    raise RuntimeError("unexpected motorized joint "+key)
                j.CreateJointEnabledAttr(True)
        # These three fixed lamps are from the selected kitchen installation.
        lamp=UsdLux.RectLight.Define(s,"/World/Range/CavityLight")
        lamp.CreateWidthAttr(.108)
        lamp.CreateHeightAttr(.056)
        lamp.CreateIntensityAttr(21000.)
        lamp.CreateColorAttr(Gf.Vec3f(1.,.853,.682))
        lamp.AddTranslateOp().Set(Gf.Vec3d(-1.653,-.607,.741))
        for side,x in (("West",-1.818),("East",-1.12)):
            strip=UsdLux.RectLight.Define(s,"/World/PrepStrip"+side)
            strip.CreateWidthAttr(.035)
            strip.CreateHeightAttr(.31)
            strip.CreateIntensityAttr(24500.)
            strip.CreateColorAttr(Gf.Vec3f(1.,.947,.884))
            v=Gf.Matrix4d().SetLookAt(Gf.Vec3d(x,-1.23,1.284),
                 Gf.Vec3d(-1.47,-1.362,.940),Gf.Vec3d(0.,1.,0.))
            strip.AddTransformOp().Set(v.GetInverse())
        if native:
            from pxr import PhysxSchema as X
            lib.prepare(s)
            # Stable plate, garnish, and robot release observations need
            # support impulses even when both actors would normally sleep.
            for path in lib.paths.values():
                prim=s.GetPrimAtPath(path)
                X.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
                X.PhysxRigidBodyAPI.Apply(prim).CreateSleepThresholdAttr(0.)
        else:
            lib.service_surface.install(s)
            for k in lib.keys:
                p=s.GetPrimAtPath(lib.paths[k])
                P.MassAPI(p).CreateCenterOfMassAttr(Gf.Vec3f(*map(float,lib.centroid(p))))
    if s.GetCompositionErrors():
        raise RuntimeError(str(s.GetCompositionErrors())[:1024])


def _plain(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {k:_plain(v) for k,v in obj.items()}
    if isinstance(obj, (list,tuple)):
        return [_plain(x) for x in obj]
    return obj


def _readout(env, lib, kernels):
    h=lib.Live()
    h.stage, h.eng = env.stage, env.eng
    h.cache={}
    h.positions, h.Rs, h.v, h.omega, h.start, h.com = {}, {}, {}, {}, {}, {}
    for key,path in lib.paths.items():
        p=h.stage.GetPrimAtPath(path)
        x=G.Xformable(p).GetLocalTransformation()
        h.positions[key]=np.array(x.ExtractTranslation())
        h.Rs[key]=np.asarray(x)[:3,:3].T.copy()
        if key in lib.keys:
            mass=float(P.MassAPI(p).GetMassAttr().Get())
            h.start[key]=(h.positions[key].copy(),math.atan2(h.Rs[key][1,0],h.Rs[key][0,0]),mass)
            h.com[key]=np.asarray(P.MassAPI(p).GetCenterOfMassAttr().Get())
            if not np.isfinite(h.com[key]).all():
                raise RuntimeError("missing COM "+path)
    h.joints={k:SimpleNamespace(qpos=[0.],qvel=[0.]) for k in lib.joints}
    h.d=SimpleNamespace(time=0.,joint=h.joints.__getitem__)
    h.sync=False
    h.inflight=False
    h.logs=[]
    h.work=0.
    h.reset_readings()
    h.poses=h.read_bodies(1.)
    for k in lib.paths:
        h.v[k]=h.omega[k]=np.zeros(3)
    for j in h.joints.values():
        j.qvel[0]=0.
    h.init_kitchen(None)
    for f in h.kitchen.fish:h.temperature[f.key]=float(f.temperature[:,:,-1].mean())
    h.rim_reading=None
    h.thermometry=lib.stage.SurfaceThermometry(h.stage,lib.keys)
    h.appliance.torque=dict(door=0.,dial=0.)
    h.reset_guard=lib.reset_guard.before_first_control(h)
    h.fields=lib.projector.Fields(kernels,h.kitchen)
    for f in h.kitchen.fish:
        f.step=lib.volume.Volume(f,kernels)
    h.film.bind_flux(kernels)
    h.fields.bind_optics(h.stage)
    return h


def _bench_surfaces(stage):
    result = []
    for p in stage.GetPrimAtPath("/World/Lab").GetChildren():
        if p.GetName().startswith(("top","west")) and p.HasAPI(P.CollisionAPI) and p.IsA(G.Cube):
            M=np.asarray(G.Xformable(p).ComputeLocalToWorldTransform(0.))
            half=np.abs(M[:3,:3]).sum(0)*G.Cube(p).GetSizeAttr().Get()*.5
            result.append((M[3,:3]-half,M[3,:3]+half))
    return result


def _receptors(h, points, radii=0.):
    """Rigid catch surfaces, with world height tested only inside each outline."""
    labels=np.full(len(points),"",dtype=object)
    for k in ("dish",*PLATES):
        xyz=(points-h.positions[k])@h.Rs[k]
        if k=="dish":
            inside=(abs(xyz[:,0])<.132)&(abs(xyz[:,1])<.097)
            top=.006
        else:
            inside=np.sum(xyz[:,:2]**2,axis=1)<.125**2
            top=.007
        labels[inside & (xyz[:,2]-radii<=top) & (xyz[:,2]>-.05)]=k
    for lo,hi in h.benches:
        mask=np.all((points[:,:2]>=lo[:2])&(points[:,:2]<=hi[:2]),axis=1)
        labels[mask & (points[:,2]-radii<=hi[2]) & (points[:,2]>=lo[2]-.06) & (labels=="")]="counter"
    labels[(points[:,2]-radii<=0.) & (labels=="")]="floor"
    return labels


class Dry:
    """Individual issued crystals. Gravity, bowl motion and the raised lip release them."""
    def __init__(self,h,lib,lot):
        self.lib=lib
        self.lot=lot
        layers=h.store[lot]
        self.mass,xyz,self.base,self.trans,self.rough=(
            np.concatenate([batch[j] for batch in layers]) for j in (0,1,3,4,5))
        self.faces=layers[0][2]
        self.center=xyz.mean(axis=1)
        self.shape=xyz-self.center[:,None]
        self.radius=-self.shape[:,:,2].min(1)
        self.stock=np.ones(len(self.mass),bool)
        self.live=np.zeros(len(self.mass),bool)
        self.pos=np.zeros_like(self.center)
        self.vel=np.zeros_like(self.center)
        self.slide=np.zeros(len(self.mass))
        self.chip_mu=np.clip(self.rough.mean(1),.20,.55)
        self.changed=False
        self.moved=False
        self.released=0.

    def _pour(self,h,dt):
        # Inner bowl profile from objects.vessel. Resolve the effective local
        # gravity along the downhill meridian, including the rise to the lip.
        R=h.Rs["seasoning_bowl"]
        g=-9.81*R[2]
        lateral=float(np.linalg.norm(g[:2]))
        if not self.stock.any() or (g[2]<0 and lateral<-.19*g[2] and not self.moved):
            return
        q=np.flatnonzero(self.stock)
        p=self.center[q].copy()
        r=np.linalg.norm(p[:,:2],axis=1)
        direction=g[:2]/max(lateral,1.e-8)
        # Friction on the sloping side acts on its compressive normal load.
        proj=(p[:,:2]@direction)/np.maximum(r,1.e-6)
        rise=np.interp(r,[0.,.0239,.0241,.027,.034,.037],[0.,0.,2.67,1.95,1.56,0.])*proj
        cosine=1./np.sqrt(1.+rise*rise)
        normal=np.maximum(0.,(rise*lateral-g[2])*cosine)
        accel=(lateral+rise*g[2])*cosine-normal*self.chip_mu[q]
        rate=self.slide[q]=np.maximum(0.,self.slide[q]+dt*accel)
        if g[2]<=0. and not np.any(rate>1.e-7):
            self.moved=False
            return
        self.moved=self.changed=True
        drift=rate[:,None]*cosine[:,None]*direction
        p[:,:2]+=drift*dt
        r=np.linalg.norm(p[:,:2],axis=1)
        floor=np.interp(r,[.024,.027,.034,.037],[.004,.012,.021,.029])
        p[:,2]=np.maximum(floor+self.radius[q],p[:,2]-.5*max(0.,-g[2])*dt**2)
        self.center[q]=p
        leave=(r>=.0369) | (g[2]>0.)
        if not np.any(leave):
            return
        selected=q[leave]
        self.stock[selected]=False
        self.live[selected]=True
        self.released+=float(self.mass[selected].sum())
        h.kitchen.available[self.lot]=float(self.mass[self.stock].sum())
        offset=p[leave]@R.T
        self.pos[selected]=offset+h.positions["seasoning_bowl"]
        local=np.column_stack((drift[leave],rate[leave]*rise[leave]*cosine[leave]))
        self.vel[selected]=(h.v["seasoning_bowl"]+np.cross(h.omega["seasoning_bowl"],offset)+local@R.T)
        self.shape[selected]=self.shape[selected]@R.T
        self.radius[selected]=-self.shape[selected,:,2].min(1)

    def land(self,h,j,key,point):
        self.live[j]=False
        mass=self.mass[j]
        speed=np.linalg.norm(self.vel[j])
        h.collect(self.lib.physics.Contact((self.lot,key),tuple(point),mass*speed/.0005,
                                           0.,0.,mass*speed,.5*mass*speed**2,moved_kg=mass))

    def step(self,h,dt,cache):
        if self.live.any():
            q=np.flatnonzero(self.live)
            self.pos[q]+=self.vel[q]*dt
            self.pos[q,2]-=.5*9.81*dt**2
            self.vel[q,2]-=9.81*dt
            # No destination index. Test current local intersections on all
            # cuts, highest first, then the tray, movable plates and bench.
            for f in sorted(h.kitchen.fish,key=lambda f:h.positions[f.key][2],reverse=True):
                q=np.flatnonzero(self.live)
                if not len(q):break
                p=(self.pos[q]-h.positions[f.key])@h.Rs[f.key]
                near=((abs(p[:,0])<.060)&(abs(p[:,1])<.146)&(p[:,2]<.057)&(p[:,2]>=-.014))
                if not near.any():continue
                if f.key not in cache:
                    idx,tri=f.impact_surface()
                    cache[f.key]=(idx,tri,cKDTree(tri[:,:,:2].mean(1)))
                self.indices,self.tri,self.tree=cache[f.key]
                self.f=f
                self.lib.airborne.Sprinkle.impact(self,h,q[near],p[near],p[near,2]-self.radius[q[near]])
            q=np.flatnonzero(self.live)
            if len(q):
                landed=_receptors(h,self.pos[q],self.radius[q])
                for j,key in zip(q,landed):
                    if key:
                        h.kitchen.residue[self.lot]+=self.mass[j]
                        self.land(h,j,key,self.pos[j])
        self._pour(h,dt)

    def _mesh(self,s,path,mask,pos,air):
        g=G.Mesh.Get(s,path)
        if not mask.any():
            if g and g.GetVisibilityAttr().Get()!="invisible":g.MakeInvisible()
            return
        if not g:
            g=G.Mesh.Define(s,path)
            S.MaterialBindingAPI.Apply(g.GetPrim()).Bind(S.Material.Get(s,"/Salmon/Looks/Nonmetal"))
        pts=pos[mask,None,:]+self.shape[mask]
        base=[.566,.477,.419] if air else [.617,.520,.373]
        rgb=np.clip(self.base[mask]+self.trans[mask,:,None]*base,.001,1.)
        faces=self.lib.grains.shard_faces(len(pts),self.faces)
        m=self.lib.anatomy.Mesh(pts.reshape(-1,3),faces,rgb.reshape(-1,3),self.rough[mask].ravel())
        g.MakeVisible()
        self.lib.stage.write_geometry(g,m,21.)

    def publish(self,h):
        if self.changed:
            self._mesh(h.stage,"/Salmon/seasoning_bowl/"+self.lot,self.stock,self.center,False)
            self.changed=False
        self._mesh(h.stage,"/Salmon/airborne_"+self.lot,self.live,self.pos,True)

    def inventory(self):
        return dict(remaining_kg=float(self.mass[self.stock].sum()),
                    in_flight_kg=float(self.mass[self.live].sum()),released_kg=self.released,
                    airborne=int(self.live.sum()),stock=int(self.stock.sum()))


def _squeeze(h,lib,forces,dt):
    """Selected compliant pulp law. The applied load comes from opposed finger impulses."""
    j=h.juice
    j.contact=[]
    for i,load in enumerate(forces):
        x,v=h.plunger[i]
        if not (x or v or load):continue
        start=x
        n=math.ceil(dt/.0007)
        step=dt/n
        for _ in range(n):
            v+=step*(load-910*x-5.1*v)/.016
            x+=v*step
            if x<=0:x=v=0.
            if x>.011:x=.011;v=0.
        h.plunger[i]=x,v
        dx=max(0.,x-j.max_depth[i])
        j.max_depth[i]=max(x,j.max_depth[i])
        j.work[i]+=load*(x-start)
        key=f"lemon_{i+1:02}"
        j.contact.append(dict(key=key,applied_N=load,closure_m=x,work_J=j.work[i]))
        if dx<=0 or load<=3.:continue
        work=(load-3.)*dx
        kg=min(h.kitchen.lemon_water[i],.051*work)
        h.kitchen.lemon_water[i]-=kg
        j.released[i]+=kg
        origin=h.world(key,[0.,0.,.00005])
        h.collect(lib.physics.Contact((key,"jaw"),tuple(origin),load,0.,dx,load*dt,work,moved_kg=kg))
        j.removed[i]+=kg
        if j.removed[i]>1.e-7:
            count=max(1,math.ceil(j.removed[i]/.000115))
            weights=j.rng.uniform(.65,1.25,count)
            weights*=j.removed[i]/weights.sum()
            j.removed[i]=0.
            for mass in weights:
                pt=h.world(key,[j.rng.uniform(-.023,.023),j.rng.uniform(-.003,.003),0.])
                speed=j.rng.normal([0.,0.,-.107],[.028,.024,.023])
                speed+=h.v[key]+np.cross(h.omega[key],pt-h.positions[key])
                j.drops.append((i,mass,pt,speed))
    remaining=[]
    for i,mass,p,v in j.drops:
        p+=v*dt
        p[2]-=.5*9.81*dt**2
        v[2]-=9.81*dt
        hit=None
        for f in sorted(h.kitchen.fish,key=lambda f:h.positions[f.key][2],reverse=True):
            local=h.local(f.key,p)
            if abs(local[0])>.060 or abs(local[1])>.146:continue
            dist=np.linalg.norm(f.top[:,:,:2]-local[:2],axis=2)
            q=np.unravel_index(dist.argmin(),dist.shape)
            surface=f.top[q][2]*(1-.032*f.set[q[0],q[1],-1])
            if dist[q]<.008 and -.004<local[2]<=surface:
                w=np.exp(-.5*(dist/.006)**2)*(dist<.015)
                f.add("juice",mass,w)
                hit=f.key
                break
        if hit is None:
            hit=_receptors(h,p[None])[0]
            if not hit:
                remaining.append((i,mass,p,v))
                continue
            h.kitchen.residue["juice"]+=mass
        speed=np.linalg.norm(v)
        h.collect(lib.physics.Contact(("juice",hit),tuple(p),min(32.,mass*speed/dt),
                                     0.,0.,mass*speed,.5*mass*speed**2,moved_kg=mass))
    j.drops=remaining


def _closure(h,pkt):
    k=h.kitchen
    errors={}
    for key,issued in h.start_dose.items():
        used=.001*sum(f["retained_dose_g"][key] for f in pkt["food"])
        used+=k.residue[key]
        if key=="juice":
            used+=float(k.lemon_water.sum()+h.juice.removed.sum())+sum(d[1] for d in h.juice.drops)
        else:
            used+=k.available[key]
            if key=="olive_oil":
                used+=k.brush+pkt["runoff"]["ceramic_kg"]+h.film.unresolved
            else:
                used+=h.dry[key].inventory()["in_flight_kg"]
        errors[key]=issued-used
    for f,summary in zip(k.fish,pkt["food"]):
        errors[f.key]=f.mass0-.001*sum(summary[field] for field in
                            ("retained_fish_g","drip_g","rendered_g","evaporated_g"))
    if max(map(abs,errors.values()))>2.e-10:
        raise ArithmeticError(("03C4 mass balance",errors))
    return errors


def _angle_drag(h,dt):
    angle=h.joints["door"].qpos[0]
    speed=h.joints["door"].qvel[0]
    hub=h.joints["dial"].qvel[0]
    return dict(door=max(-58.,min(58.,-31.*(angle+.1)-5.1*speed)),
                dial=max(-.03,min(.03,-.002*hub-.0018*math.tanh(.6*hub)))*min(1.,.008/dt))


def _xyz(v):
    return np.array((v[0],v[1],v[2]),dtype=float)


def _robot_pose(eng,path):
    r=eng.get_rigidbody_transformation(path)
    if not r.get("ret_val"):
        raise RuntimeError("no robot pose "+path)
    p,q=r["position"],r["rotation"]
    return dict(position=_xyz(p),q=(q[3],q[0],q[1],q[2]))


def _roster(h):
    issued=h.issued
    for key,tag in (("salmon_fillet","fillet"),("lemon_slice","lemon"),
                    ("steamed_broccoli","broccoli"),("herbs","herbs")):
        spec=issued[key]
        for j,grams in enumerate(spec["body_masses_g"],1):
            if abs(h.start[f"{tag}_{j:02}"][2]*1000-grams)>.0001:
                raise ValueError("wrong food allocation "+tag)
    for k,kg in h.kitchen.available.items():
        if abs(issued[k]["total_g"]-1000*kg)>1.e-7:
            raise ValueError("wrong dose "+k)


def _lots(h,dish,plates,sides):
    out={}
    for key,tag in (("salmon_fillet","fillet"),("lemon_slice","lemon"),
                    ("steamed_broccoli","broccoli"),("herbs","herbs")):
        spec=h.issued[key]
        used=h.used.setdefault(key,set())
        if tag=="fillet":
            used.update(f for f in FISH if dish[f]>0 or f in plates)
        else:
            used.update(sides[tag])
        unit=spec["unit"]
        q=sum(spec["body_masses_g"][int(n[-2:])-1] if unit=="g" else 1 for n in used)
        out[key.replace("_"," ")]=dict(issued=spec["issued"],used=q,
                                        remaining=max(0.,spec["issued"]-q),unit=unit)
    for key,kg in h.kitchen.available.items():
        spec=h.issued[key]
        total=spec["issued"]
        left=total*kg/h.start_dose[key]
        out[key.replace("_"," ")]=dict(issued=total,used=total-left,remaining=left,unit=spec["unit"])
    return out


def _measurement(h,up,contacts,robot_J,packet):
    # Each directed pair is the measured upward impulse on the first body.
    # Neither a side collision nor an index suffix is a serving witness.
    load=lambda a,b:20.*up.get((a,b),0.)
    fish=packet["food"]
    heat=packet["oven"]
    dishes={f:load(f,"dish") for f in FISH}
    hot={x["id"]:x["min_core_set"]>.95 for x in fish}
    raw={x["id"]:x["cooked_fraction"]==0. for x in fish}
    separate={f:raw[f] and dishes[f]>0. and not any(
        contacts.get("|".join(sorted((f,g))),{}).get("N",0.)>0 for g in FISH if g!=f) for f in FISH}
    serving={}
    weights=sorted(((load(f,p),f,p) for f in FISH for p in PLATES),reverse=True)
    for force,f,p in weights:
        if force>0 and f not in serving and p not in serving.values():
            serving[f]=p
    plated={f:p for f,p in serving.items() if hot[f]}
    sides={}
    for tag in ("lemon","herbs","broccoli"):
        sides[tag]={}
        for j in range(1,5):
            garnish=f"{tag}_{j:02}"
            candidates=[(load(garnish,s),s) for s in (*PLATES,*serving)]
            force,base=max(candidates)
            if force>0:
                sides[tag][garnish]=serving.get(base,base)
    def plate_mass(tag):
        return sum(1000.*(h.start[k][2]-(h.juice.released[int(k[-2:])-1] if tag=="lemon" else 0.))
                   for k,plate in sides[tag].items() if plate in plated.values())
    seam={f.key:float(np.sum(f.links[1][3]*(f.gap>2.e-6))*1.e6) for f in h.kitchen.fish}
    # Reduce the complete substep-level tine readings before acoustic filtering.
    # Retain contact on a previously open seam separately from evidence of a
    # newly separated flake. An empty set of pulses has zero opening load.
    pulses=packet["tine_pulses"]
    force=[e["normal_N"] for e in pulses if e["work_J"]>0. and e["slip_m"]>0.
           and seam[e["fish"]]>h.previous_area[e["fish"]]]
    h.previous_area=seam
    v=dict(raw_fillets=sum(raw.values()),fillets_in_dish=sum(a>0 for a in dishes.values()),
           cooked_fillets=sum(hot.values()),raw_loaded_separately=sum(separate.values()),
           uncovered_roast_s=h.roast_ticks*.05,opaque_fillets=sum(x["top_set"]>.95 for x in fish),
           opened_seam_mm2=sum(seam.values()),herbs_on_plate_g=plate_mass("herbs"),
           steamed_broccoli_g=plate_mass("broccoli"),lemon_on_plate_g=plate_mass("lemon"),
           squeezed_juice_g=1000.*float(h.juice.released.sum()),cooked_fillets_served=len(plated),
           oven_on=int(heat["oven_on"]))
    v["fork_flake_N"]=max(force,default=0.)
    for name,lot in (("min_brushed_oil_g","olive_oil"),("min_salt_g","salt"),
                     ("min_dark_pepper_g","black_pepper")):
        v[name]=min(x["retained_dose_g"][lot] for x in fish)
    speeds={k:float(np.linalg.norm(h.v[k])) for k in (*FISH,*PLATES,*(k for group in sides.values() for k in group))}
    reactions={f:sum(load(f,p) for p in PLATES) for f in FISH}
    return _plain(dict(tick=h.tick,values=v,lots=_lots(h,dishes,serving,sides),
        served_ids=sorted(plated),assist_N=sum(robot_J.values())*20.,
        min_support_N=min(reactions.values()),max_speed_m_s=max(speeds.values()),
        material_s=h.material_ticks*.05,rack_s=h.burn_s,rack_vertical_N=load("dish","rack"),
        plates=serving,plate_reaction_N=reactions,garnishes=sides,speed_m_s=speeds,
        dish_support_N=dishes,raw_separate=separate,seam_mm2=seam,oven=heat,
        oven_C=h.kitchen.oven_C,tray_C=h.kitchen.tray_C,
        fish=[{k:x[k]for k in ("id","core_C","min_interior_C","min_core_set","top_set","cooked_fraction",
                "retained_dose_g","largest_gap_mm","residual_J","retained_fish_g")} for x in fish],
        lost_kg=h.kitchen.residue,dry={k:q.inventory() for k,q in h.dry.items()},
        brush_kg=h.kitchen.brush,lemon_remaining_kg=h.kitchen.lemon_water,
        deposited_juice_g=sum(x["retained_dose_g"]["juice"]for x in fish),
        robot_load_N={pair:J*20 for pair,J in robot_J.items()},
        mass_residual_kg=packet["mass_residual_kg"],jaw=h.juice.contact,
        impact_events=len(packet["emissions"]),fork_opening_loads_N=force,tine_pulses=pulses))


class Adapter:
    substeps=2
    spatial_paths={f"/Salmon/{f}/{part}" for f in FISH for part in ("tissue","deposits")}

    def __init__(self,host):
        self.host=host
        self.s=host.stage
        self.lib=_selected(host.payload)
        self.installed=False
        self.h=None
        self.subscription=None
        self.n=0
        self.last_display=-1
        self.frame=None
        self._pcm=None
        self._routes={}
        self._combined=False
        self._sim_view=None
        self._bodies=None
        self._xyz=None

    def install(self):
        if self.installed:raise RuntimeError("duplicate 03C4 installation")
        _install(self.s,self.lib)
        self.kernels=_kernels(self.lib,self.host.root)
        self.installed=True

    def _connect(self):
        import json
        h=self.h=_readout(self.host,self.lib,self.kernels)
        h.benches=_bench_surfaces(self.s)
        h.used={}
        h.roast_ticks=0
        h.previous_area={f:0. for f in FISH}
        h.issued=json.loads((Path(self.host.payload)/"amounts.json").read_text())["lots"]
        _roster(h)
        h.dry={k:Dry(h,self.lib,k) for k in DRY}
        h.closure=lambda p:_closure(h,p)
        h.parcel_reading=lambda:{k:d.inventory() for k,d in h.dry.items()}
        initial=dict(oven=h.appliance.measure(h.d,h.kitchen.oven_C)[2],
                     food=[f.summary() for f in h.kitchen.fish],emissions=[],tine_pulses=[],runoff=h.film.reading())
        initial["mass_residual_kg"]=_closure(h,initial)
        self.frame=_measurement(h,{},{},{},initial)
        self.sync_display()

    def start(self):
        if not self.installed or self.h is not None or self.host.t or self.host.tick:
            raise RuntimeError("03C4 starts once at t=0 immediately after attach")
        from pxr import PhysicsSchemaTools as T
        from carb import Float3
        self._connect()
        self.vec=Float3
        self.ids={k:T.sdfPathToInt(self.lib.paths[k]) for k in FREE}
        self.h.path_for=T.intToSdfPath
        self.subscription=self.host.sim.subscribe_contact_report_events(self._contacts)
        if self.subscription is None:raise RuntimeError("missing 03C4 contact stream")

        room=self.host
        self._combined=bool(getattr(room,"independent",False)
           and getattr(room,"food",None) is None and getattr(room,"microphone",None) is None
           and getattr(room,"subscription",None) is not None
           and all(hasattr(room,k) for k in ("hits","actor_paths","touch"))
           and any(cls.__name__=="ArmKitchen" and "_contacts" in cls.__dict__ for cls in type(room).__mro__))
        if self._combined:room.subscription=None
        try:
            import omni.physics.tensors as api
            view=api.create_simulation_view("numpy",stage_id=room.sid)
            paths=list(self.lib.paths.values())
            bodies=view.create_rigid_body_view(paths)
            names=bodies.prim_paths
            index={p:i for i,p in enumerate(names)}
            if len(index)!=len(names):raise RuntimeError("duplicate rigid path")
            self._order=np.asarray([index[p] for p in paths],dtype=np.intp)
            if not np.array_equal(np.asarray(bodies.get_transforms()[self._order],float),self.h.poses):
                raise RuntimeError("reset pose disagreement")
            self._sim_view,self._bodies=view,bodies
            self._verify_substeps=3*self.substeps
        except Exception as exc:
            print("03C4 scalar rigid reads",exc,flush=True)

    def _sample(self,dt):
        h=self.h
        if self._bodies is not None:
            try:
                if not self._sim_view.is_valid:raise RuntimeError("rigid topology changed")
                poses=np.asarray(self._bodies.get_transforms()[self._order],float)
            except Exception as exc:
                self._bodies=self._sim_view=None
                print("03C4 scalar rigid fallback",exc,flush=True)
            else:
                if not self._verify_substeps:
                    return h.ingest(dt,poses)
                actual=h.read_bodies(dt)
                if not np.array_equal(actual,poses):
                    self._bodies=self._sim_view=None
                    print("03C4 scalar rigid fallback, unequal poses",flush=True)
                else:
                    self._verify_substeps-=1
                    if not self._verify_substeps:print("03C4 validated",len(poses),"rigids",flush=True)
                return actual
        return h.read_bodies(dt)

    def _route(self,i,j):
        h=self.h
        left,right=h.lookup(i),h.lookup(j)
        a,b=self.lib.name(left),self.lib.name(right)
        host_pair=touch=None
        if self._combined:
            self.host.actor_paths[i]=left
            self.host.actor_paths[j]=right
            if left!=right:
                host_pair=tuple(sorted((left.rsplit("/",1)[-1],right.rsplit("/",1)[-1])))
            if left=="/World/fridge" and right.startswith("/World/robot_"):touch=right.rsplit("/",1)[-1]
            if right=="/World/fridge" and left.startswith("/World/robot_"):touch=left.rsplit("/",1)[-1]
        target=a in self.lib.paths or b in self.lib.paths
        tool=a if a in ("fork","brush") else b if b in ("fork","brush") else None
        fish=a if a in FISH else b if b in FISH else None
        pair="|".join(sorted((a,b)))
        robot=a if a.startswith("/World/robot_") else b if b.startswith("/World/robot_") else None
        key=b if robot==a else a
        route=(host_pair,touch,target,a,b,pair,tool,fish,robot,key)
        self._routes[i,j]=route
        return route

    def _contacts(self,headers,data):
        # Single ordered walk. The support, rigid impact, appliance and
        # finger reducers have different thresholds. In particular a tiny
        # normal must not suppress a nonzero point from a robot or the host.
        h=self.h
        if not h.inflight:return
        start=time.monotonic_ns()
        try:
            if self._xyz is None and len(data):
                if hasattr(data[0].impulse,"x"):
                    self._xyz=lambda v:(v.x,v.y,v.z)
                else:
                    self._xyz=lambda v:(float(v[0]),float(v[1]),float(v[2]))
            xyz=self._xyz
            if self._combined:hits=self.host.hits
            for report in headers:
                count=report.num_contact_data
                if not count:continue
                i,j=report.actor0,report.actor1
                route=self._routes.get((i,j))
                if route is None:route=self._route(i,j)
                host_pair,touch,task,a,b,pair,tool,fish,robot,key=route
                if touch:self.host.touch.add(touch)
                if host_pair:total,pos=hits.get(host_pair,(0.,None))
                if task:
                    val=h.total.get(pair)
                    if val is None:val=h.total[pair]=[0.,0.,0.,0.,0.,0,0.,None]
                    h.headers+=1
                    h.point_count+=int(count)
                    if tool and fish:
                        collider=h.lookup(report.collider0 if a==tool else report.collider1)
                elif not host_pair:continue
                off=report.contact_data_offset
                for n in range(off,off+count):
                    pt=data[n]
                    ix,iy,iz=xyz(pt.impulse)
                    point=None
                    if host_pair:
                        impulse=math.sqrt(ix*ix+iy*iy+iz*iz)
                        if impulse>total or pos is None:pos=point=xyz(pt.position)
                        total+=impulse
                    if not task or not (ix or iy or iz):continue
                    nx,ny,nz=xyz(pt.normal)
                    jn=ix*nx+iy*ny+iz*nz
                    normal=abs(jn)
                    if normal>1.e-12:
                        if point is None:point=xyz(pt.position)
                        x,y,z=point
                        tang=(ix-jn*nx,iy-jn*ny,iz-jn*nz)
                        if val[7] is None:val[7]=h.d.time
                        val[0]+=normal
                        val[1]+=math.hypot(*tang)
                        val[2]+=x*normal
                        val[3]+=y*normal
                        val[4]+=z*normal
                        val[5]+=1
                        val[6]=min(val[6],float(pt.separation))
                        if tool and fish:
                            h.tool_contacts.append((tool,fish,collider,point,normal,tang,(nx,ny,nz)))
                    if abs(nz)>.5 and iz*nz>0:
                        support=(a,b) if nz>0 else (b,a)
                        self.up[support]=self.up.get(support,0.)+abs(iz)
                    if robot is None:continue
                    pair_robot=robot+"|"+key
                    J=np.array((ix,iy,iz),float)
                    self.robot_J[pair_robot]=self.robot_J.get(pair_robot,0.)+float(np.linalg.norm(J))
                    if key not in FREE and not (robot in FINGERS and key.startswith("lemon_")):continue
                    inward=J if key==a else -J
                    p=np.array(point if point is not None else xyz(pt.position),float)
                    if key in FREE:
                        axis=1 if key=="OvenDoor" else 0
                        item="door" if axis else "dial"
                        self.joint_J[item]+=float(np.cross(p-h.positions[key],inward)[axis])
                    if robot in FINGERS and key.startswith("lemon_"):
                        axis=h.Rs[key][:,1]
                        side=1 if (p-h.positions[key])@axis>0 else -1
                        force=-side*float(inward@axis)/h.dt
                        if force>0:
                            k=(int(key[-2:])-1,side,robot)
                            self.press[k]=self.press.get(k,0.)+force
                if host_pair:hits[host_pair]=total,pos
        except BaseException as exc:h.callback_error=exc
        h.timing=getattr(h,"timing",0.)+(time.monotonic_ns()-start)*1.e-6

    def before(self,dt):
        h=self.h
        if (not self.subscription or h.inflight or h.tick!=self.host.tick or self.n>=3*self.substeps
                or not math.isclose(dt,1./(60*self.substeps),rel_tol=1.e-6)):
            raise RuntimeError("03C4 unexpected step")
        if not self.n:
            self.up,self.robot_J={},{}
            self.joint_J=dict(door=0.,dial=0.)
            self.cache={}
            self.jaw_peak=np.zeros(4)
        h.dt=dt
        h.inflight=True
        self.press={}
        for joint,torque in _angle_drag(h,dt).items():
            body,axis=self.lib.joints[joint]
            # Only balanced, dissipative/passive moments. The host alone
            # actuates ALOHA. No squeezing, support or tool forces are applied.
            for force,arm in self.lib.couple(np.eye(3)[axis]*torque,.295 if axis else .031):
                self.host.sim.apply_force_at_pos(self.host.sid,self.ids[body],self.vec(*map(float,force)),
                                                  self.vec(*map(float,h.positions[body]+arm)),"Force")

    def after(self,dt):
        h=self.h
        if not h.inflight or dt!=h.dt:raise RuntimeError("unpaired 03C4 fetch")
        h.inflight=False
        if h.callback_error is not None:raise h.callback_error
        h.poses=self._sample(dt)
        self.n+=1
        h.substeps+=1
        h.d.time=float(self.host.t)
        if abs(h.d.time-(h.tick*.05+self.n*dt))>1.e-6:
            raise RuntimeError("03C4 step clock drift")
        # Dip by measured bristle immersion. Stroke, slip, tine compliance,
        # fracture and reaction limits come straight from oven107.
        h.material_contacts()
        for d in h.dry.values():
            d.step(h,dt,self.cache)
        jaw=np.zeros(4)
        for (i,side,link),x in self.press.items():
            if side<0:continue
            for (j,opp,other),y in self.press.items():
                if i==j and opp<0 and link!=other:
                    jaw[i]=max(jaw[i],min(18.,x,y))
        self.jaw_peak=np.maximum(self.jaw_peak,jaw)
        _squeeze(h,self.lib,jaw,dt)

    def finish_tick(self):
        h=self.h
        if (h.inflight or self.n!=3*self.substeps or h.tick+1!=self.host.tick
                or abs(h.d.time-self.host.tick*.05)>1.e-6):
            raise RuntimeError("missing 03C4 fetch")
        if not h.headers:raise RuntimeError("no contact reports for 50 ms")
        contacts={k:dict(N=p[0]*20.,friction_N=p[1]*20.,center_m=[x/p[0] for x in p[2:5]],
                         positive_points=p[5],minimum_separation_m=p[6],onset_s=p[7])
                  for k,p in h.total.items() if p[0]>0}
        bodies={k:dict(position=h.poses[j,:3].tolist(),q=[float(h.poses[j,6]),*h.poses[j,3:6].tolist()])
                for j,k in enumerate(self.lib.paths)}
        for pair in self.robot_J:
            robot=pair.partition("|")[0]
            if robot not in bodies:bodies[robot]=_robot_pose(h.eng,robot)
        for name,J in self.joint_J.items():
            tau=20.*J
            h.appliance.torque[name]=tau
            h.appliance.peak[name]=max(abs(tau),h.appliance.peak[name])
            h.appliance.work[name]+=J*h.joints[name].qvel[0]
        # All material_contacts() invocations have run at this point, and
        # the pairing with the last substep was checked above. Host.observe
        # clears h.pending, so capture the mechanical readings here.
        pulses=[dict(time_s=t,fish=e.pair[1],normal_N=e.normal_N,
                     slip_m=e.slip_m,work_J=e.work_J)
                for t,e in h.pending if e.pair[0]=="fork" and e.pair[1] in FISH]
        packet=dict(contacts=contacts,bodies=bodies,tine_pulses=pulses)
        h.logs.append(packet)
        h.observe()
        if h.tick!=self.host.tick or h.material_ticks!=h.tick:
            raise RuntimeError("03C4 thermal clock drift")
        cloth=h.local("dish",h.positions["cloth"])
        covered=(np.all(np.abs(cloth[:2])<[.14,.11]) and .018<cloth[2]<.090
                 and any("cloth" in pair and any(k in pair for k in ("dish",*FISH)) for pair in contacts))
        if (not covered and self.up.get(("dish","rack"),0.)>.05 and
                all(self.up.get((f,"dish"),0.)>0. for f in FISH) and packet["oven"]["oven_on"]):
            h.roast_ticks+=1
        self.frame=_measurement(h,self.up,contacts,self.robot_J,packet)
        self.frame.update(cloth_cover=bool(covered),opposed_pinch_peak_N=self.jaw_peak.tolist())
        self._pcm=h.audio
        if self._pcm.shape!=(2400,2) or self._pcm.dtype!=np.int16:
            raise RuntimeError("wrong 03C4 audio block")
        h.reset_readings()
        self.n=0

    def _ready(self):
        if not self.h or self.h.inflight or self.n or self.host.tick!=self.h.tick:
            raise RuntimeError("03C4 observation outside a control boundary")

    def measure(self):
        self._ready()
        return {"physical":self.frame}

    def audio(self):
        self._ready()
        if self._pcm is None:raise RuntimeError("no reset audio")
        return self._pcm

    def sync_display(self):
        self._ready()
        h=self.h
        if self.last_display==h.tick:return
        with Usd.EditContext(self.s,self.s.GetSessionLayer()):
            for k,d in h.dry.items():
                d.publish(h)
                # The selected publisher treats dry stock as four fixed
                # pinches. Individual grains in this adapter own that mesh.
                h.fields.dose[k]=h.kitchen.available[k]
            h.juice.publish(self.s,h)
            h.film.publish(self.s,h)
            h.thermometry.publish(h)
            h.fields.publish(self.s,h)
        self.last_display=h.tick
        self.thermal_planes={}

    def surface(self):
        self.sync_display()
        h=self.h
        out={self.lib.paths[k]:float(h.temperature[k]+273.15) for k in self.lib.paths}
        for j in range(21):out[f"/World/Range/grate{j}"]=float(h.temperature["rack"]+273.15)
        for k,p in h.fields.visible.items():
            path=self.lib.paths[k]
            out[path+"/tissue"]=float(p.display_C.mean()+273.15)
            if p.grains:out[path+"/deposits"]=float(np.mean(p.grains[1])+273.15)
        for name in ("airborne_salt","airborne_black_pepper","pressed_juice"):
            out["/Salmon/"+name]=294.15
        return out

    def raster_begin(self):
        from concurrent.futures import ThreadPoolExecutor
        if not hasattr(self,'raster_pool'):
            self.raster_pool=ThreadPoolExecutor(max_workers=2,thread_name_prefix='oven107r')
        if getattr(self,'jobs',None):raise RuntimeError('overlapping acquisition')
        self._ready()
        h=self.h
        if self.last_display!=h.tick:raise RuntimeError('unpublished thermal geometry')
        right,up,forward=self.host.basis()
        M=np.stack([right,-up,forward])
        eye=np.asarray(self.host.eye)
        fx=576./math.tan(math.radians(self.host.fov)/2)
        K=np.array([[fx,0.,575.5],[0.,fx,323.5],[0.,0.,1.]])
        cam=K@M
        self.map_tick=h.tick
        self.jobs={}
        for key,proj in h.fields.visible.items():
            transform=np.column_stack((cam@h.Rs[key],cam@(h.positions[key]-eye)))
            items=[('tissue',proj.display,proj.display_C)]
            if proj.grains:items.append(('deposits',*proj.grains))
            for part,mesh,c in items:
                args=tuple(np.ascontiguousarray(z,dtype=t) for z,t in
                        ((mesh.face,'i4'),(mesh.xyz,'f4'),(c,'f4'),(transform,'f4')))
                path=self.lib.paths[key]+'/'+part
                if path not in self.spatial_paths:raise RuntimeError(path)
                # Retain arrays through join. No physics update, geometry authoring
                # or USD API calls on worker threads. Each call owns its output.
                self.jobs[path]=(self.raster_pool.submit(self._raster,args),args)
    def _raster(self,args):
        result=np.zeros((162,288,5),np.float32)
        result[:,:,0]=np.inf
        self.kernels.rays(288,162,len(args[1]),len(args[0]),1,
            *(z.ctypes.data for z in args[:3]),None,None,
            args[3].ctypes.data,result.ctypes.data)
        return result
    def raster_join(self):
        self._ready()
        if self.h.tick!=self.map_tick:raise RuntimeError('stale geometry')
        if len(self.jobs)<4:raise RuntimeError('missing salmon mesh')
        for path,(ticket,args) in self.jobs.items():
            result=ticket.result()
            if self.h.tick==0 and not np.array_equal(result,self._raster(args),equal_nan=True):
                raise RuntimeError('raster result differs')
            self.thermal_planes[path]=result
        self.jobs={}
    def surface_at(self,path,xyz):
        self._ready()
        if self.h.tick!=self.map_tick or self.jobs or path not in self.thermal_planes:
            raise RuntimeError(('unsynchronized rays',path))
        right,up,forward=self.host.basis()
        M=np.stack([right,-up,forward])
        eye=np.asarray(self.host.eye)
        fx=576./math.tan(math.radians(self.host.fov)/2)
        K=np.array([[fx,0.,575.5],[0.,fx,323.5],[0.,0.,1.]])
        cam=K@M
        relative=(np.asarray(xyz)-eye)@cam.T
        px=np.rint((relative[:,:2]/relative[:,2,None]-2.)*.25).astype(int)
        ok=(px[:,0]>=0)&(px[:,1]>=0)&(px[:,0]<288)&(px[:,1]<162)
        samples=self.thermal_planes[path][np.clip(px[:,1],0,161),np.clip(px[:,0],0,287)]
        ok&=(samples[:,2]==1.)&(abs(samples[:,0]-relative[:,2])<=.0015)
        return np.where(ok,samples[:,1].astype(float)+273.15,np.nan)

    def close(self):
        if hasattr(self,"raster_pool"):self.raster_pool.shutdown(wait=True)
        self._bodies=self._sim_view=None
        self.subscription=None
        self.h=None
        for key in list(sys.modules):
            if key==self.lib.__name__ or key.startswith(self.lib.__name__+"."):
                sys.modules.pop(key,None)
