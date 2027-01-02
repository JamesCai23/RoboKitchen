"""09M oven. The host owns the stage, ALOHA, camera, clock, and PhysX fetches."""
from __future__ import annotations

import ast
import math
from pathlib import Path
from types import ModuleType, SimpleNamespace
import tempfile
import time

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom as G, UsdPhysics as P, UsdShade as S
from scipy.spatial.transform import Rotation

WORLD = "/World/"
FINGERS = {f"/World/robot_{s}_link{i}" for s in ("fl", "fr") for i in (7, 8)}
STATION = ([0., -1., 0.], math.pi / 2.)
FREE = {"Door", "Bake"}


def _models(payload):
    """Isolate just warm102's asset generator, sensors, acoustic and thermal solvers.

    machine.py also contains a trajectory follower. Build a separate class from
    the selected observation methods, without importing that module or its
    actuator methods. Registration similarly needs no demo camera or recorder.
    """
    folder = Path(payload) / "task"
    modules = {}
    for name in ("scene", "heat", "sound", "contacts"):
        path = folder / (name + ".py")
        m = ModuleType("_oven09_" + name)
        m.__file__ = str(path)
        exec(compile(path.read_bytes(), str(path), "exec"), m.__dict__)
        modules[name] = m
    art, heat = modules["scene"], modules["heat"]
    env = dict(np=np, math=math, Rotation=Rotation, Sdf=Sdf, Heat=heat.Heat,
               W=art.W, NAMES=art.NAMES, TRAYS=art.TRAYS, GRIPS=art.GRIPS,
               SEGS=art.SEGS, SIGNS=(-1, 1))
    path = folder / "machine.py"
    tree = ast.parse(path.read_bytes(), filename=str(path))
    cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == "Machine")
    names = {"reset_measurements", "point", "sense", "after", "values", "publish"}
    cls.body = [x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name in names]
    if {x.name for x in cls.body} != names:
        raise ValueError("09M observation method mismatch")
    angle = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == "unit_angle")
    exec(compile(ast.Module(body=[angle, cls], type_ignores=[]), str(path), "exec"), env)
    path = folder / "registered.py"
    tree = ast.parse(path.read_bytes(), filename=str(path))
    source = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == "source")
    exec(compile(ast.Module(body=[source], type_ignores=[]), str(path), "exec"), env)
    return SimpleNamespace(**modules, Observation=env["Machine"], source=env["source"])


def _overlay(host, art):
    room = Path(host.room).resolve()
    roots = (room.parents[1] / "09M/files/ref/runtime/assets",
             Path(host.payload).resolve().parents[2] / "references/runtime/assets",
             room.parents[1] / "assets")
    assets = next((p for p in roots if (p / "en_09m_low_bake_mitts/model.usdc").is_file()), None)
    if assets is None or not (room / "scene.usda").is_file():
        raise FileNotFoundError((room, roots))
    tmp = Path(tempfile.mkdtemp(prefix="09M_", dir=host.root))
    runtime = tmp / "ref/runtime"
    (runtime / "scenes").mkdir(parents=True)
    (runtime / "scenes/kitchen_09").symlink_to(room, target_is_directory=True)
    (runtime / "assets").symlink_to(assets, target_is_directory=True)
    path = tmp / "oven.usdc"
    art.build(path, tmp / "ref")
    layer = Sdf.Layer.FindOrOpen(str(path))
    # The room and a single physical world already exist in the host.
    layer.subLayerPaths = []
    remove = Sdf.BatchNamespaceEdit()
    remove.Add("/World/OvenPhysics", Sdf.Path.emptyPath)
    if not layer.Apply(remove):
        raise RuntimeError("could not remove standalone oven physics scene")
    layer.Save()
    host.stage.GetSessionLayer().subLayerPaths.insert(0, layer.identifier)
    return layer


def _cuff(stage, actor, art):
    """Convex pieces cut from the visible cuff. Leave the mouth and jaw gap open."""
    mesh = G.Mesh.Get(stage, actor + "/Cuff")
    pts = np.asarray(mesh.GetPointsAttr().Get()).reshape(9, 40, 3)
    elastomer = S.Material.Get(stage, "/World/Finish/Elastomer")
    # Ten 36-degree sectors span the silicone wall. The last four rings
    # turn back inside the pocket, leaving the central finger opening free.
    for part in range(10):
        a, b = part * 4, (part + 1) * 4 % 40
        vertices = np.concatenate((pts[:, a], pts[:, b]))
        faces = [[k, k+9, (k+1) % 9+9, (k+1) % 9] for k in range(9)]
        faces += [list(range(9)), list(range(17, 8, -1))]
        shape = art.mesh(stage, actor + f"/CuffWall{part}", vertices, faces, "silicone", True)
        shape.MakeInvisible()
        shape.CreatePurposeAttr(G.Tokens.guide)
        S.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(elastomer, materialPurpose="physics")


def _mechanics(stage, art):
    if G.GetStageMetersPerUnit(stage) != 1. or G.GetStageUpAxis(stage) != "Z":
        raise RuntimeError("09M requires metres and Z-up")
    for name, axis, limit in (("Door", "X", 87.), ("Bake", "Y", 111.3)):
        path = WORLD + name
        joint = P.RevoluteJoint.Get(stage, path + "/Mount")
        if (not joint or joint.GetAxisAttr().Get() != axis or
                joint.GetBody1Rel().GetTargets() != [Sdf.Path(path)] or
                joint.GetLowerLimitAttr().Get() != 0. or
                abs(joint.GetUpperLimitAttr().Get()-limit) > .001 or
                P.DriveAPI.Get(joint.GetPrim(), "angular")):
            raise ValueError("unexpected oven hinge or active dial at " + path)
        joint.CreateJointEnabledAttr(True)
    for name in art.NAMES:
        body = P.RigidBodyAPI.Get(stage, WORLD + name)
        if not body:
            raise ValueError("missing live body " + name)
        body.CreateRigidBodyEnabledAttr(True)
        body.CreateKinematicEnabledAttr(False)
    for k in art.GRIPS:
        _cuff(stage, WORLD + k, art)
        for piece in ("under", "cover", "spring", "band", "stop0", "stop1"):
            p = stage.GetPrimAtPath(WORLD + k + "/" + piece + "/Insert")
            if not p or not p.HasAPI(P.CollisionAPI):
                raise RuntimeError("missing mitt collider " + str(p))
    # The example manipulator had no mobile base. Its decorative stand
    # legs and feet must interact with a chassis, including when turning.
    for p in stage.GetPrimAtPath("/World").GetChildren():
        if p.GetName().startswith(("StagingLeg", "StagingFoot", "RestPost", "RestFoot")):
            P.CollisionAPI.Apply(p)
    if len([p for p in stage.Traverse() if p.IsA(P.Scene)]) != 1:
        raise RuntimeError("09M needs a single host physics scene")


def _native(stage, art):
    from pxr import PhysxSchema as X
    for k in art.NAMES:
        actor = stage.GetPrimAtPath(WORLD + k)
        X.PhysxContactReportAPI.Apply(actor).CreateThresholdAttr(0.)
        body = X.PhysxRigidBodyAPI.Apply(actor)
        body.CreateSleepThresholdAttr(0.)
        body.CreateSolverPositionIterationCountAttr(12)
        body.CreateSolverVelocityIterationCountAttr(4)
        body.CreateMaxDepenetrationVelocityAttr(.45)
        body.CreateEnableCCDAttr(True)
        if k == "Bake":
            # Dissipative spindle drag. No target, angular spring, or drive.
            body.CreateAngularDampingAttr(16.)
    for p in stage.Traverse():
        if p.IsA(P.Scene):
            X.PhysxSceneAPI.Apply(p).CreateEnableCCDAttr(True)
        if not p.HasAPI(P.CollisionAPI):
            continue
        name = str(p.GetPath()).split("/")[2]
        if (name in art.NAMES or name.startswith(("Cooker", "Jamb", "Seal", "Gasket",
                "RearStop", "Cheek", "Keeper", "GripRest", "Staging", "RestPost", "RestFoot"))):
            x = X.PhysxCollisionAPI.Apply(p)
            x.CreateContactOffsetAttr(.00045)
            x.CreateRestOffsetAttr(0.)


def _read(eng, path):
    pose = eng.get_rigidbody_transformation(path)
    if not pose.get("ret_val"):
        raise RuntimeError("no native rigid pose " + path)
    p, q = pose["position"], pose["rotation"]
    return np.array((p[0], p[1], p[2], q[0], q[1], q[2], q[3]), dtype=float)


def _passive(m):
    # Exactly the two internal torques in the selected oven. No commands.
    theta = math.radians(m.door)
    hinge = -3.16 * 9.81 * .265 * math.sin(theta) - .18 * m.omega["Door"][0]
    if m.door < 5.:
        hinge -= 1.05 * max(0., 1. - m.door/5.)
    spin = 86. if m.dial > 3. else 0.
    fan = min(.019, max(-.019, .00056 * (spin - m.omega["Rotor"][1])))
    return float(hinge), float(fan)


def _pair(m, k, local, force):
    arm = m.rot[k] @ local
    centre = m.pose[k][:3]
    # Opposed forces on the same rigid body, no resultant translation.
    return ((centre+arm, force), (centre-arm, -force))


def _mounts(m):
    door, rotor = _passive(m)
    return {"Door": _pair(m, "Door", np.array((0., 0., .0575)),
                          m.rot["Door"] @ np.array((0., -door/.115, 0.))),
            "Rotor": _pair(m, "Rotor", np.array((.040, 0., 0.)),
                           m.rot["Rotor"] @ np.array((0., 0., -rotor/.080)))}


def _fields(stage, code):
    indices = {k: i for i, k in enumerate(code.heat.NODES)}
    out = {}
    for p in stage.Traverse():
        if not p.IsA(G.Gprim):
            continue
        path = str(p.GetPath())
        k = code.source(path)
        if k is not None:
            out[path] = indices[k]
    return out


def _witness(stage, code, read, contacts):
    m = code.Observation()
    m.stage, m.read, m.contacts = stage, read, contacts
    m.reset_measurements(stage)
    return m


def _display(m):
    # The original seven-segment algorithm assumes all segments were dark at
    # t=0. Its material assignments are on the host session layer.
    return m.publish()


def _native_value(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {k: _native_value(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [_native_value(v) for v in x]
    return x


class _Batch:
    """One fetched contact stream, drained once by the selected observer."""
    def __init__(self):
        self.pending = []

    def read(self):
        rows, self.pending = self.pending, []
        return rows


def _robot(path):
    return path.startswith("/World/robot_")


def _velocity(before, after, dt, xyz):
    # Infer velocity of this material point from two fetched poses.
    R = Rotation.from_quat([before[3:], after[3:]]).as_matrix()
    previous = before[:3] + R[0] @ (R[1].T @ (xyz - after[:3]))
    return (xyz - previous) / dt


def _stream(adapter):
    """One SDK walk for both the original task stream and ArmKitchen."""
    host=adapter.h
    original=adapter.code.contacts.Contacts
    arm=getattr(type(host),"_contacts",None)
    if not (getattr(arm,"__qualname__","")=="ArmKitchen._contacts"
            and host.independent and host.food is None and host.microphone is None
            and host.subscription is not None):
        return original(host.sim)

    class JointStream(original):
        def __init__(self,sim):
            self.labels={}
            super().__init__(sim)

        def _labels(self,key):
            # The oven's absent actor is named 'static'. The robot host
            # resolves its handle even in that case, so keep both mappings.
            paths=host.actor_paths
            for actor in key[:2]:
                if actor not in paths:paths[actor]=str(self.cvt(actor))
            x,y=paths[key[0]],paths[key[1]]
            pair=tuple(sorted((x.rpartition("/")[2],y.rpartition("/")[2]))) if x!=y else None
            touch=tuple(p.rpartition("/")[2] for p in (x,y) if _robot(p)) if "/World/fridge" in (x,y) else ()
            value=(*(self.path(v) for v in key),pair,touch)
            self.labels[key]=value
            return value

        def receive(self,headers,data):
            start=time.monotonic_ns()
            try:
                hits=host.hits
                append=self.events.append
                for h in headers:
                    n=h.num_contact_data
                    if not n:continue
                    key=h.actor0,h.actor1,h.collider0,h.collider1
                    labels=self.labels.get(key)
                    if labels is None:labels=self._labels(key)
                    a,b,ca,cb,pair,touch=labels
                    if touch:host.touch.update(touch)
                    if pair is not None:old,pos=hits.get(pair,(0.,None))
                    offset=h.contact_data_offset
                    for i in range(offset,offset+n):
                        q=data[i]
                        p,v,j=q.position,q.normal,q.impulse
                        x,y,z=j.x,j.y,j.z
                        point=[p.x,p.y,p.z]
                        append([a,b,ca,cb,point,[v.x,v.y,v.z],[x,y,z],float(q.separation)])
                        # The host sums every impulse, including zero, in
                        # SDK order. Its point is selected before addition.
                        if pair is not None:
                            mag=math.sqrt(x*x+y*y+z*z)
                            if mag>old or pos is None:pos=tuple(point)
                            old+=mag
                    if pair is not None:hits[pair]=(old,pos)
            except Exception as exc:
                self.error=exc
            self.cost+=time.monotonic_ns()-start

    combined=JointStream(host.sim)
    host.subscription=None
    return combined


class Adapter:
    substeps = 2  # 120 Hz throughout, including both detent ramps

    def __init__(self, host):
        self.h = host
        self.s = host.stage
        self.code = _models(host.payload)
        self.art = self.code.scene
        self.sound = self.code.sound.Sound()
        self.blocks = 3 * self.substeps
        self.layer = self.stream = self.m = None
        self.batch = _Batch()
        self._view = self._bodies = self._frame = None
        self._allow_tensor = True
        self.tick, self.step = 0, 0
        self.pending = False
        self._pcm = None
        self._display_at = -1
        self._reset_block()

    def _reset_block(self):
        self.acoustic = []
        self.engaged = {}
        self.hand_J = np.zeros((2, 2))
        self.contact_details = []
        self.hot_peak = self.hot_J = 0.
        self.mounts = []
        self.hit_energy = {}

    def install(self):
        if self.layer is not None:
            raise RuntimeError("09M already installed")
        self.layer = _overlay(self.h, self.art)
        with Usd.EditContext(self.s, self.s.GetSessionLayer()):
            _mechanics(self.s, self.art)
            _native(self.s, self.art)
        self.fields = _fields(self.s, self.code)
        self.actors = {WORLD+k: k for k in self.art.NAMES}
        self.robot = [str(p.GetPath()) for p in self.s.GetPrimAtPath("/World").GetChildren()
                      if _robot(str(p.GetPath())) and p.HasAPI(P.RigidBodyAPI)]
        if not FINGERS.issubset(self.robot):
            raise RuntimeError("09M requires both physical ALOHA hands")
        from carb import Float3
        from pxr import PhysicsSchemaTools
        self.vec = Float3
        # Only these two built-in mechanisms receive an internal moment.
        self.axes = {k: PhysicsSchemaTools.sdfPathToInt(WORLD + k) for k in ("Door", "Rotor")}

    def _connect_view(self):
        if not self._allow_tensor:return
        try:
            import omni.physics.tensors as api
            view=api.create_simulation_view("numpy",stage_id=self.h.sid)
            paths=self.robot+list(self.actors)
            bodies=view.create_rigid_body_view(paths)
            known=bodies.prim_paths
            index={path:i for i,path in enumerate(known)}
            if len(index)!=len(known):raise RuntimeError("duplicate rigid path")
            self._order=np.asarray([index[p] for p in paths],dtype=np.intp)
            sample=np.asarray(bodies.get_transforms()[self._order],float)
            measured=np.asarray([*self.curr_robot.values(),*self.m.pose.values()])
            if not np.array_equal(sample,measured):raise RuntimeError("reset disagreement")
            self._view,self._bodies=view,bodies
            self._verify=self.blocks
        except Exception as exc:
            print("09M individual rigid reads",exc,flush=True)

    def _read_robot(self):
        # Only called after consuming the contact report with the inbound
        # motion. Both groups refer to this same completed physics fetch.
        if self._view is not None:
            try:
                if not self._view.is_valid:raise RuntimeError("invalid rigid view")
                frame=np.asarray(self._bodies.get_transforms()[self._order],float)
                if self._verify:
                    live=np.asarray([_read(self.h.eng,p) for p in self.robot+list(self.actors)])
                    if not np.array_equal(frame,live):raise RuntimeError("moving pose disagreement")
                    self._verify-=1
                    if not self._verify:print("09M validated",len(frame),"rigid poses",flush=True)
            except Exception as exc:
                self._view=self._bodies=None
                print("09M individual rigid fallback",exc,flush=True)
            else:
                self._frame=frame[len(self.robot):]
                return dict(zip(self.robot,frame))
        return {p:_read(self.h.eng,p) for p in self.robot}

    def _read(self):
        # Consumed exactly once by the original observation method.
        if self._frame is not None:
            rows,self._frame=self._frame,None
            return dict(zip(self.actors.values(),rows))
        return {key: _read(self.h.eng, path) for path, key in self.actors.items()}

    def start(self):
        if self.layer is None or self.m is not None or self.h.tick or self.h.t:
            raise RuntimeError("09M start must follow attach at t=0")
        self.stream = _stream(self)
        self.m = _witness(self.s, self.code, self._read, self.batch)
        self.prev_robot = {p: _read(self.h.eng, p) for p in self.robot}
        self.curr_robot = self.prev_robot
        self._connect_view()
        if (self.m.dial > 1. or abs(self.m.door-86) > .1 or
                max(abs(x) for x in self.m.travel) > 1. or sum(self.m.occupied)):
            raise ValueError("wrong physical oven reset")
        self.sync_display()

    def before(self, dt):
        if (not self.stream or self.pending or self.step >= self.blocks or
                self.h.tick != self.tick or not math.isclose(dt, .05/self.blocks, rel_tol=1e-6)):
            raise RuntimeError("unexpected oven step or timebase")
        if not self.step:
            self._reset_block()
        self.dt = dt
        self.pending = True
        self.mounts.append(_passive(self.m))
        for k, pair in _mounts(self.m).items():
            for pt, force in pair:
                if np.any(force):
                    self.h.sim.apply_force_at_pos(self.h.sid, self.axes[k],
                                                  self.vec(*force), self.vec(*pt), "Force")

    def _contacts(self, dt):
        grasp = set()
        impulses = np.zeros((2, 2))
        thermal = []
        energy = {}
        for event in self.stream.read():
            a, b, ca, cb, pos, n, j, sep = event
            # Pass unmodified shelf, pan, rail and mitt contacts to warm102.
            if not _robot(a) and not _robot(b):
                if a not in self.actors and b not in self.actors:
                    continue
                self.batch.pending.append(event)
                ko = self.actors.get(a)
                kt = self.actors.get(b)
                if ko in self.art.GRIPS:
                    ko, kt = kt, ko
                if ko in self.art.TRAYS and kt in self.art.GRIPS:
                    mag = math.sqrt(sum(x*x for x in j))
                    if mag > 1e-7:
                        impulses[self.art.TRAYS.index(ko), self.art.GRIPS.index(kt)] += mag
                continue
            # Normal and impulse are reported on actor0.
            if _robot(a):
                link, body, collider, sign = a, b, cb, 1.
            else:
                link, body, collider, sign = b, a, ca, -1.
            key = self.actors.get(body)
            index = self.fields.get(collider)
            if key is None and index is None:
                continue
            if key and index is None:
                raise RuntimeError("thermal contact on unregistered collider " + collider)
            mag = math.sqrt(sum(x*x for x in j))
            if mag == 0. and sep > 0.:
                continue
            self.contact_details.append((self.step, link, body, collider, pos, j, sign, sep))
            if key:
                self.engaged[key] = self.engaged.get(key, 0.) + mag
            if mag <= 0.:
                continue
            thermal.append((index, mag, float(self.m.heat.t[index])))
            if key in self.art.GRIPS and link in FINGERS:
                grasp.add(self.art.GRIPS.index(key))
            if key in self.sound.pcmodes and mag > 1e-5:
                # The original demonstrator had no inbound robot body. Here
                # the relative approach includes the real moving finger/link.
                xyz = np.asarray(pos)
                v = _velocity(self.prev_robot[link], self.curr_robot[link], dt, xyz)
                incoming = self.m.vel[key] + np.cross(
                    self.m.omega[key], xyz-self.m.pose[key][:3]) - v
                speed = sign * float(incoming @ n)
                if speed > .003:
                    energy[key] = energy.get(key, 0.) + .5*mag*speed
        for i in grasp:
            self.hand_J[:, i] += impulses[:, i]
        return thermal, energy

    def after(self, dt):
        if (not self.pending or dt != self.dt or
                abs(self.h.t-(self.tick/20+(self.step+1)*dt)) > 1e-6):
            raise RuntimeError("09M fetch did not advance one physical substep")
        thermal, hits = self._contacts(dt)
        self.prev_robot = self.curr_robot
        self.curr_robot = self._read_robot()
        m = self.m
        m.after(dt, float(self.h.t), self.step+1 == self.blocks)
        # No thermal time scaling in either paused or live mode.
        hot = sum(J for i, J, before in thermal if max(before, m.heat.t[i]) > 40.)
        self.hot_peak = max(self.hot_peak, hot/dt)
        self.hot_J += hot
        for name, E in hits.items():
            m.impacts[name] = m.impacts.get(name, 0.) + E
        for name, E in m.impacts.items():
            self.hit_energy[name] = self.hit_energy.get(name, 0.) + E
        self.acoustic.append((m.impacts, m.omega["Rotor"][1], m.heat.watts > 1.,
                              {k: p[0] for k, p in m.pose.items()}))
        self.step += 1
        self.pending = False

    def finish_tick(self):
        if (self.pending or self.step != self.blocks or self.h.tick != self.tick+1 or
                abs(self.h.t-self.h.tick/20.) > 1e-6):
            raise RuntimeError("missing 09M substep or control")
        if not np.isfinite(self.m.heat.t).all() or not np.isfinite(list(self.m.pose.values())).all():
            raise FloatingPointError("non-finite oven state")
        self._pcm = np.frombuffer(self.sound.emit(self.acoustic), dtype="<i2").reshape(2400, 2).copy()
        self.tick += 1
        self.step = 0

    def _boundary(self):
        if self.m is None or self.pending or self.step or self.h.tick != self.tick:
            raise RuntimeError("09M observation requested outside a completed control")

    def sync_display(self):
        self._boundary()
        if self._display_at != self.tick:
            with Usd.EditContext(self.s, self.s.GetSessionLayer()):
                _display(self.m)
            self._display_at = self.tick

    def surface(self):
        self._boundary()
        t = self.m.heat.t + 273.15
        return {path: float(t[i]) for path, i in self.fields.items()}

    def audio(self):
        self._boundary()
        if self._pcm is None:
            raise RuntimeError("no audio before the first complete control")
        return self._pcm

    def measure(self):
        self._boundary()
        m = self.m
        values = m.values()
        # Keep all mitt-on-tray loads for the strict release test. Only a
        # concurrent finger -> insulated mitt -> tray path can prove loading.
        raw = values["hand_load_N"]
        values["hand_load_N"] = self.hand_J * 20.
        values["unprotected_hot_N"] = self.hot_peak
        active = {k: J*20. for k, J in self.engaged.items()}
        return {"physical": _native_value(dict(
            tick=self.tick, sim_s=self.h.t, values=values, command=active,
            pose=m.pose, T_C=m.heat.t, input_J=m.heat.input, loss_J=m.heat.loss,
            energy_error_J=m.heat.audit(), cover=m.cover, inside=m.occupied,
            mitt_on_tray_N=raw, direct_hot_mean_N=self.hot_J*20.,
            robot_contacts=self.contact_details, impact_energy_J=self.hit_energy,
            hinge_fan_Nm=self.mounts))}

    def close(self):
        if self.stream is not None:
            self.stream.subscription = None
            self.stream = None
        self._view = self._bodies = self._frame = None
        self.m = None
