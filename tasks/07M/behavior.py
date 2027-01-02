"""07M heat7 / host638. Passive coupling only. The host owns all stepping."""
from __future__ import annotations
import importlib
import importlib.util
import math
from pathlib import Path
import sys
import numpy as np
from pxr import UsdPhysics as P


def selected(payload):
    """Load the selected task's native material solver without invoking its driver."""
    directory = Path(payload) / "task"
    name = "_en26_induction_644"
    if name in sys.modules:
        if Path(sys.modules[name].__file__).parent != directory:
            raise RuntimeError("mixed solver sources")
    else:
        source = importlib.util.spec_from_file_location(
            name, directory / "__init__.py", submodule_search_locations=[str(directory)])
        module = importlib.util.module_from_spec(source)
        sys.modules[name] = module
        source.loader.exec_module(module)
    live = importlib.import_module(name + ".live")
    if live.SUB != 4 or live.H != 1/80 or tuple(live.V) != ("AlloyPan", "Crepe", "Saucier"):
        raise RuntimeError("expected heat7 solver with 80 Hz native sampling")
    return live


def check_stage(stage, code):
    """Check the exact authored reset before attaching PhysX, including passive joints."""
    scenes = [str(p.GetPath()) for p in stage.Traverse() if p.IsA(P.Scene)]
    if scenes != ["/World/Gravity"]:
        raise RuntimeError(("one native scene required", scenes))
    for k in code.V + code.D + (code.RACK,):
        path = code.PATHS[k]
        body = stage.GetPrimAtPath(path)
        if not body or not body.HasAPI(P.RigidBodyAPI):
            raise ValueError("no body " + path)
        b = P.RigidBodyAPI(body)
        if not b.GetRigidBodyEnabledAttr().Get() or bool(b.GetKinematicEnabledAttr().Get()) != (k == code.RACK):
            raise ValueError("incorrect kinematic flag " + path)
        if k in code.V:
            mass = P.MassAPI(body).GetMassAttr().Get()
            if not math.isclose(mass, code.MASS[k], rel_tol=1e-6):
                raise ValueError("wrong vessel load " + path)
            for child in ("ContactDisk","HandleContact","TangContact"):
                if not body.GetChild(child).HasAPI(P.CollisionAPI):
                    raise ValueError("missing contact " + path + "/" + child)
            if not np.allclose(body.GetAttribute("xformOp:translate").Get(), code.START[k], rtol=0, atol=1e-6):
                raise ValueError("vessel reset drift " + path)
        if k in code.D:
            joint = P.RevoluteJoint.Get(stage, path + "/joint")
            if (not joint or not joint.GetJointEnabledAttr().Get()
                    or joint.GetAxisAttr().Get() != "Z" or joint.GetLowerLimitAttr().Get() != 0
                    or joint.GetUpperLimitAttr().Get() != 102
                    or list(map(str, joint.GetBody1Rel().GetTargets())) != [path]
                    or P.DriveAPI.Get(joint.GetPrim(), "angular")
                    or not body.GetChild("Dial").HasAPI(P.CollisionAPI)):
                raise ValueError("nonpassive dial or missing collision " + path)


def numbers(values):
    out = {k: float(v) for k,v in values.items()}
    if not all(map(math.isfinite, out.values())):
        raise ValueError("nonfinite induction reading")
    return out


def project(code, tick, steps):
    """One 638 dense packet per validated 20 Hz row. Support excludes fingers."""
    if len(steps) != 4 or [s["step"] for s in steps] != list(range(4*tick-3,4*tick+1)):
        raise ValueError("missing or reordered induction step")
    zones, contacts = [], []
    hand_ns = 0.
    fixture_n = 0.
    for step in steps:
        normal = [0.,0.,0.]
        for event in step["contacts"]:
            a,b,ca,cb,pos,direction,impulse,separation = event
            if not math.isfinite(separation) or any(not math.isfinite(x) for x in (*impulse,*direction,*pos)):
                raise ValueError("invalid contact")
            active = next((k for k in code.V+code.D+(code.RACK,) if code.PATHS[k] in (a,b)), None)
            if active is None:
                continue
            if a.startswith("/World/robot_") or b.startswith("/World/robot_"):
                hand_ns += math.hypot(*impulse)
                contacts.append(dict(step=step["step"], pair=[a,b], shapes=[ca,cb],
                    point_m=list(pos), impulse_Ns=list(impulse), gap_m=separation))
            if active not in code.V or direction[2]**2 < .7 or separation > .00015:
                continue
            i=code.V.index(active)
            paired = code.PATHS[code.RACK] in (a,b) if i==0 else any(
                p.startswith("/World/Flex/BlackGlass") for p in (ca,cb))
            if paired:
                normal[i] += abs(impulse[2])
        fixture_n += sum(math.hypot(*load[3]) for load in step["forces"])
        zones.append(dict(step=step["step"], values=numbers(step["values"]),
            seat=[bool(step["seated"][1][0]),bool(step["seated"][2][1])],
            rack=bool(step["rack"]), normal_Ns=normal, cover=list(step["cover"]),
            bodies=[list(p[:3]) for p in step["pose"][:3]]))
    supported = all(s["rack"] and all(s["seat"]) for s in zones)
    return dict(tick=tick, values=zones[-1]["values"].copy(), zone_steps=zones,
        support_N=80*min(min(s["normal_Ns"]) for s in zones) if supported else 0.,
        assist_N=hand_ns*20 + fixture_n/4, hand_contacts=contacts, pose=steps[-1]["pose"],
        temperature_C=steps[-1]["T_C"], glass_C=steps[-1]["glass_C"], controls=steps[-1]["controls"],
        indicator=steps[-1]["led"], water_ml=steps[-1]["ml"])


def fields(code, state):
    """Match the selected surface assignments, using kelvin for host638."""
    t = {code.PATHS[code.RACK]:273.15+code.TEMP}
    for i,k in enumerate(code.V):
        path=code.PATHS[k]
        t[path]=273.15+float(state.T[i,1])
        for piece in ("Sole","Heel","Floor"):
            t[path+"/"+piece]=273.15+float(state.T[i,0])
        t[path+"/Water"]=273.15+float(state.T[i,2])
        t[path+"/Grip"]=273.15+code.TEMP
    for i,k in enumerate(code.D):
        panel="/World/Indicator"+str(i)
        t[panel]=273.15+float(state.controls.C[i,1])
        t[code.PATHS[k]]=t[panel+"/Socket"]=273.15+float(state.controls.C[i,0])
    for p in Adapter.spatial_paths:
        t[p]=273.15+code.TEMP
    return t


class Sound:
    """Heat7 impact modes and induction drivers with delay to each moving mast ear."""
    def __init__(self,code):
        self.code = code
        self.rng = np.random.default_rng(706)
        self.t = np.arange(2400)/48000.
        self.speed = np.zeros(2)
        self.phase = np.zeros(2)
        self.previous = np.array([code.MASS[k]*9.81/80 for k in code.V])
        self.ring = np.zeros((3,24000))
        t = np.arange(22000)/48000.
        self.modes = [sum(a*np.sin(2*np.pi*t*f*r)*np.exp(-t*(17+i*5+m*13))
                          for m,(a,r) in enumerate(zip((.44,.23,.14,.09),(1.,2.34,3.89,6.15))))
                      for i,f in enumerate((610.,478.,383.))]
        self.delay = np.zeros((5,2048))
        self.last = None
        self.samples=np.arange(1.,2401.)
        self.times=np.arange(-2047.,2401.)

    def render(self,steps,ears):
        ears=np.asarray(ears)
        if len(steps)!=4 or ears.shape!=(4,2,3) or not np.isfinite(ears).all():
            raise ValueError("incomplete listening path")
        for j,row in enumerate(steps):
            for i,J in enumerate(row["normal_Ns"]):
                exc = max(0.,J-self.previous[i]-.003)
                self.previous[i]=J
                if exc>.001:
                    start=j*600
                    self.ring[i,start:start+22000] += (.66*math.tanh(4*exc))*self.modes[i]
        source=np.empty((5,2400))
        source[:3]=self.ring[:,:2400]
        self.ring[:,:-2400]=self.ring[:,2400:]
        self.ring[:,-2400:]=0.
        for j,key in enumerate(("a_W","b_W")):
            v=np.repeat([abs(row["rad_s"][3+j][2]) for row in steps],600)
            friction=self.rng.normal(size=2400)*np.minimum(.033,.0045*v)
            w=np.repeat([row["values"][key] for row in steps],600)
            amp=np.sqrt(w/1600.)
            speed=self.speed[j]+(amp-self.speed[j])*(1-np.exp(-self.t/.21))
            self.speed[j]=speed[-1]
            phi=self.phase[j]+np.cumsum(2*np.pi*(93+speed*30)/48000.)
            self.phase[j]=phi[-1]%(2*np.pi)
            t=self.t+(steps[0]["step"]-1)/80.
            signal=friction+amp*(.034*np.sin(200*np.pi*t+.7*j)+.013*np.sin(400*np.pi*t+.1*j))
            source[3+j]=signal+speed*(.014*np.sin(phi)+.009*np.sin(5*phi)+self.rng.normal(0,.002,2400))
        xyz=np.asarray([r["pose"] for r in steps])[:,:,:3]
        distances=np.linalg.norm(xyz[:,:,None,:]-ears[:,None,:,:],axis=-1).clip(.10)
        if not np.isfinite(distances).all() or distances.max()*48000/343 > 2047:
            raise ValueError("source outside acoustic delay buffer")
        if self.last is None:
            self.last=distances[0]
        knots=np.concatenate((self.last[None],distances))
        self.last=distances[-1].copy()
        audio=np.zeros((2400,2))
        for i,wave in enumerate(source):
            buf=np.concatenate((self.delay[i],wave))
            self.delay[i]=wave[-2048:]
            if not buf.any():
                continue
            for channel in range(2):
                r=np.interp(self.samples,(0.,600.,1200.,1800.,2400.),knots[:,i,channel])
                audio[:,channel]+=np.interp(self.samples-r*(48000/343),self.times,buf)/(.4+r)
        return np.rint(np.tanh(audio)*32767).astype("<i2")


class Adapter:
    # host638's private 07M copy uses steps_per_tick, preserving four full native solves.
    steps_per_tick=4
    substeps=1
    spatial_paths=("/World/Flex/BlackGlass","/World/Flex/Zone0","/World/Flex/Zone1")

    def __init__(self,host):
        self.host=host
        if host.task!="07M":
            raise ValueError("wrong task")
        self.code=selected(host.payload)
        self.sound=Sound(self.code)
        self.meter=None
        self.state=None
        self.tick=0
        self.display=-1
        self.pending=False
        self.rows=[]
        self.ears=[]
        self.pcm=None
        self.packet=None

    def install(self):
        check_stage(self.host.stage,self.code)
        self.code.prepare(self.host.stage)

    def start(self):
        if self.meter is not None:
            raise RuntimeError("duplicate induction start")
        h=self.host
        self.meter=self.code.Contacts(h.sim)
        self.state=self.code.Live(h.stage,h.sid,h.sim,h.eng,self.meter)
        self.packet=dict(tick=0, values=numbers(self.state.values()),
            pose=self.state.pose.tolist(), temperature_C=self.state.T.tolist(),
            glass_C=self.state.glass.tolist(), controls=self.state.controls.ledger(),
            water_ml=self.state.water.tolist(),indicator=list(self.state.led))

    def before(self,dt):
        if (self.state is None or self.pending or len(self.rows)>=4 or self.host.tick!=self.tick
                or not math.isclose(dt,self.code.H,rel_tol=1e-10)):
            raise RuntimeError("unexpected induction step")
        if self.state.loads:
            raise RuntimeError("external fixture load in joint-only station")
        self.pending=True

    def after(self,dt):
        if not self.pending or not math.isclose(dt,self.code.H,rel_tol=1e-10):
            raise RuntimeError("fetch without matching native step")
        # The selected thermal solver reads native body transforms and impulses.
        # No force commands are generated, and no scripted task driver is called.
        row=self.state.post()
        if row['forces'] or row['step']!=4*self.tick+len(self.rows)+1:
            raise RuntimeError("unexpected actuator or stale sample")
        self.rows.append(row)
        base,U=self.host.base_pose()
        self.ears.append(base+np.array([[.16,.043,1.64],[.16,-.127,1.64]])@U.T)
        self.pending=False

    def finish_tick(self):
        if self.pending or self.host.tick!=self.tick+1 or len(self.rows)!=4:
            raise RuntimeError("four 80 Hz native steps required")
        self.tick=self.host.tick
        self.packet=project(self.code,self.tick,self.rows)
        self.packet["ears_m"]=np.asarray(self.ears).tolist()
        self.pcm=self.sound.render(self.rows,self.ears)
        self.rows.clear()
        self.ears.clear()

    def ready(self):
        if self.packet is None or self.pending or self.rows or self.host.tick!=self.tick:
            raise RuntimeError("uncommitted induction measurements")

    def measure(self):
        self.ready()
        return {"physical":self.packet}

    def sync_display(self):
        self.ready()
        if self.display!=self.tick:
            self.state.publish()
            self.display=self.tick

    def surface(self):
        self.ready()
        return fields(self.code,self.state)

    def surface_at(self,path,xyz):
        from importlib import import_module
        if path not in self.spatial_paths:
            raise KeyError(path)
        fascia=import_module(self.code.__package__+".control_heat").fascia_weight
        x,y=xyz[:,:2].T
        temp=self.code.TEMP
        out=np.full(len(x),273.15+temp)
        for i,(cx,cy,_) in enumerate(self.code.ZONES):
            d2=(x-cx)**2+(y-cy)**2
            out+=np.where(d2<.14**2,(self.state.glass[i]-temp)*np.exp(-d2/.012),0.)
            out+=(self.state.controls.C[i,2]-temp)*fascia(i,x,y)
        return out

    def audio(self):
        self.ready()
        if self.pcm is None:
            raise RuntimeError("no completed sound interval")
        return self.pcm

    def close(self):
        if self.meter is not None:
            self.meter.subscription=None
            self.meter=None
