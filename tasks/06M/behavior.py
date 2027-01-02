"""06M bridge for the native robot host. Only the host steps or attaches PhysX."""
from __future__ import annotations

import functools
import math
import os
from pathlib import Path
import sys
import types
import tempfile

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt


def _selected(payload, blocks):
    # Load just the three data/solver/art modules. Never import the example
    # controller, worker, action scripts, or their force injection methods.
    folder = Path(payload) / "task"
    ns = "_kitchen06_passive_" + str(id(folder))
    pkg = types.ModuleType(ns)
    pkg.__path__ = [str(folder)]
    sys.modules[ns] = pkg
    try:
        for key in ("spec", "scene", "material"):
            m = types.ModuleType(ns + "." + key)
            m.__package__ = ns
            file = folder / (key + ".py")
            m.__file__ = str(file)
            sys.modules[m.__name__] = m
            setattr(pkg, key, m)
            exec(compile(file.read_bytes(), str(file), "exec"), m.__dict__)
        # Same sound filter, same 48 kHz and 50 ms, one input per actual fetch.
        # Charge.step receives dt explicitly, also for non-default substeps.
        if 2400 % blocks:
            raise ValueError("substeps must partition one PCM frame exactly")
        pkg.material.BLOCK = 2400 // blocks
        return pkg
    finally:
        for suffix in ("", ".spec", ".scene", ".material"):
            sys.modules.pop(ns + suffix, None)


def _overlay(host, art, vessels):
    """Only the selected pot/valve/pad/light opinions. Room and clock stay host-owned."""
    room = Path(host.room).resolve()
    payload = Path(host.payload).resolve()
    roots = [room.parents[1] / "06M/files/ref/runtime/assets",
             payload.parents[2] / "references/runtime/assets",
             room.parents[1] / "assets"]
    assets = next((d for d in roots if all(
        (d / ("en_06m_" + v.rest.lower()) / "model.usdc").is_file() for v in vessels)), None)
    if assets is None or not (room / "scene.usda").is_file():
        raise FileNotFoundError((room, roots))
    dst = Path(tempfile.mkdtemp(prefix="06M_", dir=host.root))
    runtime = dst / "ref/runtime"
    (runtime / "scenes").mkdir(parents=True)
    (runtime / "scenes/kitchen_06").symlink_to(room, target_is_directory=True)
    (runtime / "assets").symlink_to(assets, target_is_directory=True)
    layer = Sdf.Layer.FindOrOpen(str(art.build(dst / "ref", dst / "task.usdc")))
    layer.subLayerPaths = []
    # No second physics scene. The source defines gravity for its standalone stage.
    edit = Sdf.BatchNamespaceEdit()
    edit.Add("/World/Gravity", Sdf.Path.emptyPath)
    if not layer.Apply(edit):
        raise RuntimeError("cannot detach standalone scene settings")
    layer.Save()
    host.stage.GetSessionLayer().subLayerPaths.insert(0, layer.identifier)
    for v in vessels:
        for path in (v.knob + "/Link", v.path + "/Water", v.mat + "/Insulator",
                     v.path + "/Grip", v.crown + "/Flame"):
            if not host.stage.GetPrimAtPath(path):
                raise RuntimeError("unresolved 06M prim: " + path)
    return layer


def _shape(stage, parent, key, xyz, dims, finish="iron"):
    # The supplied cylindrical spindle does not include the wider skirt, raised
    # index or top cap. These collision solids remain children of the same body.
    path = parent + "/Contact" + key
    if len(dims) == 2:
        g = UsdGeom.Cylinder.Define(stage, path)
        g.CreateRadiusAttr(dims[0])
        g.CreateHeightAttr(dims[1])
    else:
        g = UsdGeom.Cube.Define(stage, path)
        g.CreateSizeAttr(1.)
    g.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    if len(dims) == 3:
        g.AddScaleOp().Set(Gf.Vec3f(*dims))
    g.CreatePurposeAttr(UsdGeom.Tokens.guide)
    g.MakeInvisible()
    p = g.GetPrim()
    UsdPhysics.CollisionAPI.Apply(p)
    material = UsdShade.Material.Get(stage, "/World/Surface/" + finish)
    UsdShade.MaterialBindingAPI.Apply(p).Bind(material, materialPurpose="physics")


def _mechanics(stage, vessels):
    for v in vessels:
        joint = UsdPhysics.RevoluteJoint.Get(stage, v.knob + "/Link")
        if (not joint or joint.GetAxisAttr().Get() != "Z" or
                joint.GetBody1Rel().GetTargets() != [Sdf.Path(v.knob)] or
                joint.GetLowerLimitAttr().Get() != 0 or
                abs(joint.GetUpperLimitAttr().Get() - 103.68) > .001):
            raise RuntimeError("wrong kitchen valve " + v.knob)
        if UsdPhysics.DriveAPI.Get(joint.GetPrim(), "angular"):
            raise RuntimeError("06M requires a passive spindle")
        joint.CreateJointEnabledAttr(True)
        for path in (v.path, v.knob):
            rigid = UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(path))
            rigid.CreateRigidBodyEnabledAttr(True)
            rigid.CreateKinematicEnabledAttr(False)
        _shape(stage, v.knob, "Skirt", (0., 0., .004), (.021, .005))
        _shape(stage, v.knob, "Tab", (0., .01625, .01575), (.007, .0045, .0195))
        _shape(stage, v.knob, "Index", (0., .0195, .0208), (.0034, .0034, .009))
        _shape(stage, v.knob, "Top", (0., 0., .02615), (.012, .0033))
        # A contact cannot pass through the front of the mounted thermometer.
        for part in ("Case", "Display", "Shell", "Frame", "Housing"):
            prim = stage.GetPrimAtPath(v.path + "/Probe/" + part)
            if prim and prim.IsA(UsdGeom.Mesh):
                pts = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
                lo, hi = pts.min(0), pts.max(0)
                _shape(stage, v.path, "Meter", tuple(map(float, (lo+hi)/2)),
                       tuple(map(float, hi-lo)))
                break


def _native_rules(stage, vessels):
    from pxr import PhysxSchema as X
    for v in vessels:
        for path in (v.path, v.knob):
            prim = stage.GetPrimAtPath(path)
            X.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
            body = X.PhysxRigidBodyAPI.Apply(prim)
            body.CreateSleepThresholdAttr(0.)
            body.CreateSolverPositionIterationCountAttr(12)
            body.CreateSolverVelocityIterationCountAttr(4)
            if path == v.knob:
                # Dissipative spindle drag only. No drive, set point or restoring torque.
                body.CreateAngularDampingAttr(16.)
    for path in [p for v in vessels for p in (v.path, v.knob, v.mat)] + [
            "/World/GasOnGlass", "/World/Bow/Deck"]:
        p = stage.GetPrimAtPath(path)
        if p:
            for child in Usd.PrimRange(p):
                if child.HasAPI(UsdPhysics.CollisionAPI):
                    X.PhysxCollisionAPI.Apply(child).CreateContactOffsetAttr(.00065)


def _vec(x):
    return (float(x[0]), float(x[1]), float(x[2]))


def _rot(q):
    x, y, z, w = q.tolist() if isinstance(q, np.ndarray) else q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


@functools.lru_cache(maxsize=4096)
def _decode(handle):
    from pxr import PhysicsSchemaTools
    return str(PhysicsSchemaTools.intToSdfPath(handle)) if handle else ""


def _robot(path):
    return path.startswith("/World/robot_") or path.startswith("/World/Robot/")


def _angle(q):
    # Project the actual spindle attitude onto the world-Z joint, wrap q and -q.
    a = 2. * math.atan2(q[2], q[3])
    return (a + math.pi) % (2.*math.pi) - math.pi


_EAR_CENTRE = np.array((.16,-.042,1.64))


def _mast_ears(host):
    """World metres, rows L/R. Public base +X forward, +Y robot left, +Z up."""
    p, U = host.base_pose()
    centre = p + U @ _EAR_CENTRE
    half = .085 * U[:, 1]
    ears = np.array((centre+half, centre-half))
    if not np.isfinite(ears).all():
        raise FloatingPointError("missing moving robot ear pose")
    return ears


class _Acoustics:
    """Two jets, two moving vessels, two damped spindles. All positions in metres."""
    def __init__(self, code):
        # Preserve the selected gas spectra and vessel impulse responses.
        self.bank = code.material.Sound()
        self.noise = np.random.default_rng(code.spec.SEED+1)
        self.ring = np.zeros((2, 14400))
        self.tail = np.zeros((6, 4096))
        self.last = None
        self.samples = np.arange(1., 2401.)
        self._emit = np.arange(-self.tail.shape[1]+1., 2401.)
        self._knots = {}
        self.water_history = np.zeros((2, 20))
        self.valve_history = np.zeros((2, 6))
        self.pending = None

    def _excitation(self):
        # Only the independent seeded excitation and its IIR filter. No
        # microphone, actuator state, physics, gain or PCM on this worker.
        impulses = self.bank.rng.standard_normal((2,2400))
        random = self.noise.standard_normal((2,2,2400))
        for j in (0,1):
            impulses[j],self.bank.state[j] = self.bank.filter(
                self.bank.bands[j],impulses[j],zi=self.bank.state[j])
        return impulses,random

    def begin(self,pool):
        if self.pending is not None:raise RuntimeError("undrained acoustic block")
        if pool is not None:self.pending=pool.submit(self._excitation)

    def _transport(self, mono, ears, xyz):
        # One trajectory knot per actual fetch. Delayed samples come from
        # already emitted audio, including the preceding PCM block.
        distances = np.linalg.norm(xyz[:,:,None,:]-ears[:,None,:,:], axis=3)
        if self.last is None:
            self.last = distances[0]
        d = np.concatenate((self.last[None], distances))
        self.last = distances[-1].copy()
        if not np.isfinite(d).all() or d.max()*48000/343 >= self.tail.shape[1]-1:
            raise ValueError("06M source outside kitchen audio delay line")
        # The silent sum is exactly zero only when every input AND every
        # delay line is zero. The moving-ear history above still advances.
        if not mono.any() and not self.tail.any():
            return np.zeros((2400, 2), dtype="<i2")
        y = np.zeros((2400, 2))
        knots = self._knots.get(len(d))
        if knots is None:
            self._knots[len(d)] = knots = np.linspace(0, 2400, len(d))
        emit = self._emit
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

    def pcm(self, values, impacts, poses, vessels):
        # Each physical interval supplies gas W, boiling W, wet rim speed,
        # surface slip power and measured shaft speed. Silent sources add zero.
        ns = len(poses)
        if ns < 1 or 2400 % ns or len(values)!=ns:
            raise ValueError("missing acoustic substep")
        block = 2400//ns
        raw=np.asarray(values)
        quiet=not raw.any()
        if not quiet:env=np.repeat(raw, block, axis=0)
        ears = np.asarray([p[0] for p in poses])
        xyz = np.asarray([p[1] for p in poses])
        mono = np.zeros((6, 2400))
        for sub,j,_,impulse,soft in impacts:
            start = sub*block
            mode = self.bank.modes[j,int(soft)]
            self.ring[j,start:start+len(mode)] += mode * min(.64, impulse*4.8)
        # Keep the same two generators, number of draws and sample order.
        # Noise is never substituted for physical excitation.
        if self.pending is None:
            gas_inputs,liquids_shafts=self._excitation()
        else:
            gas_inputs,liquids_shafts=self.pending.result()
            self.pending=None
        for j,v in enumerate(vessels):
            # A struck pot continues ringing in its own frame while carried.
            mono[2+j] = self.ring[j,:2400]
            gas = gas_inputs[j]
            # Even for unexcited water/valve/jet tracks consume the same
            # noise and advance the same IIR histories. Impacts and all
            # propagation tails are always evaluated at the measured poses.
            if quiet:
                self.water_history[j] = liquids_shafts[j,0,-20:]
                self.valve_history[j] = liquids_shafts[j,1,-6:]
                continue
            mono[j] = gas*.061*np.sqrt(env[:,j]/v.watts)
            liquid = np.concatenate((self.water_history[j],liquids_shafts[j,0]))
            self.water_history[j] = liquid[-20:]
            low = np.convolve(liquid,np.ones(21)/21.,mode="valid")
            mono[2+j] += low*(.18*np.sqrt(env[:,2+j]/1250.)+.06*env[:,4+j])
            mono[2+j] += liquid[20:]*.009*np.sqrt(env[:,6+j])
            shaft = np.concatenate((self.valve_history[j],liquids_shafts[j,1]))
            self.valve_history[j] = shaft[-6:]
            mono[4+j] = np.convolve(shaft,np.ones(7)/7.,mode="valid")*.003*env[:,8+j]
        self.ring[:,:-2400] = self.ring[:,2400:]
        self.ring[:,-2400:] = 0.
        return self._transport(mono, ears, xyz)


class Adapter:
    substeps = 2

    def __init__(self, host):
        self.host = host
        self.s = host.stage
        self.blocks = 3 * self.substeps
        self.code = _selected(host.payload, self.blocks)
        self.V = self.code.spec.V
        self.paths = list(self.code.spec.PATHS)
        self.room_c = self.code.material.ROOM
        self.sub = None
        self.layer = None
        self.open_step = False
        self.phase = 0
        self.tick = 0
        self.pcm = None
        self.contacts = []
        self.pots = [self.code.material.Charge(v) for v in self.V]
        self.sound = _Acoustics(self.code)
        self._audio_overlap = os.getenv("RK_AUX_SOUND613")=="pool"
        self.grates = [self.room_c]*2
        self.pads = [self.room_c]*2
        self.mass_ml = [v.ml for v in self.V]
        self.support = ["air", "air"]
        self.thermal_contact = ["air", "air"]
        self.release = [None, None]
        self.prev_contact = {}
        self._contacts_by_paths = {}
        self._body_index = {path:j for j,path in enumerate(self.paths)}
        self._pads = tuple(v.mat for v in self.V)
        self._supports = ("grate", *self._pads)
        self._burners = tuple(np.asarray(v.xy) for v in self.V)
        self._areas = tuple(v.area for v in self.V)
        self._visual_tick=0
        self._last_flame=[None,None]
        self._last_water=[None,None]
        self.vel = np.zeros((4,3))
        self.spill = [0., 0.]
        self._zero_tick()

    def _zero_tick(self):
        self.press = [0.]*4
        self.touched = [False]*4
        self.acoustic, self.hits, self.samples = [], [], []
        self.receivers, self.audible_hits = [], []
        self.reactions = [0., 0.]

    def install(self):
        if self.layer or self.sub is not None:
            raise RuntimeError("adapter installed twice")
        if UsdGeom.GetStageMetersPerUnit(self.s) != 1 or UsdGeom.GetStageUpAxis(self.s) != "Z":
            raise ValueError("06M requires metres and Z up")
        self.layer = _overlay(self.host, self.code.scene, self.V)
        with Usd.EditContext(self.s, self.s.GetSessionLayer()):
            _mechanics(self.s, self.V)
            _native_rules(self.s, self.V)
        self._visuals()

    def _raw(self):
        a = []
        for path in self.paths:
            pose = self.host.eng.get_rigidbody_transformation(path)
            if not pose.get("ret_val"):
                raise RuntimeError("no live rigid body " + path)
            q = pose["rotation"]
            a.append((*_vec(pose["position"]), *_vec(q), float(q[3])))
        a = np.asarray(a)
        if not np.isfinite(a).all():
            raise FloatingPointError("nonfinite 06M pose")
        return a

    def start(self):
        if self.sub is not None:
            raise RuntimeError("duplicate subscription")
        self.p = self._raw()
        self.angles = [_angle(q) for q in self.p[2:, 3:]]
        self._power()
        self.sub = self.host.sim.subscribe_contact_report_events(self._on_contact)
        if self.sub is None:
            raise RuntimeError("contact stream unavailable")

    def _power(self):
        for v, c, a in zip(self.V, self.pots, self.angles):
            c.power = v.watts * max(0., min(1., (a - .035)/1.745))

    def _on_contact(self, headers, data):
        if not self.open_step:
            return
        for h in headers:
            if not h.num_contact_data:
                continue
            a, b = _decode(h.actor0), _decode(h.actor1)
            if a not in self.paths and b not in self.paths:
                continue
            ca, cb = _decode(h.collider0), _decode(h.collider1)
            for k in range(h.contact_data_offset, h.contact_data_offset+h.num_contact_data):
                u = data[k]
                self.contacts.append((a, b, ca, cb, _vec(u.position), _vec(u.impulse),
                                      _vec(u.normal), float(u.separation)))

    def before(self, dt):
        if (self.sub is None or self.open_step or self.phase >= self.blocks or
                not math.isclose(dt, .05/self.blocks, rel_tol=1.e-6)):
            raise RuntimeError("06M before/fetch sequencing or timestep")
        if not self.phase:
            self._zero_tick()
            # Use the existing motor-audio worker for this tick only. All
            # results are consumed by finish_tick before the next control.
            if self._audio_overlap:
                self.sound.begin(getattr(self.host,"_audio_pool",None))
        self.contacts = []
        for j, (v, c) in enumerate(zip(self.V, self.pots)):
            if self.mass_ml[j]-c.ml > .20 or (c.ml == 0. and self.mass_ml[j] > 0.):
                with Usd.EditContext(self.s, self.s.GetSessionLayer()):
                    self.s.GetPrimAtPath(v.path).GetAttribute("physics:mass").Set(v.tare+c.ml*.001)
                    self.mass_ml[j] = c.ml
        self.dt = dt
        self.open_step = True

    def _classify(self, key):
        # Static path classification only. Contact order, per-point impulse,
        # separation, normal and load tests all stay on the actual fetch.
        a,b,ca,cb = key
        sides = []
        for item,other,collider in ((a,b,cb),(b,a,ca)):
            j = self._body_index.get(item)
            if j is None:continue
            robot = _robot(other) or _robot(collider)
            label = other or collider
            if any(s.startswith("/World/GasOnGlass/") or s=="/World/GasOnGlass"
                   for s in (other,collider)):
                label = "grate"
            for pad in self._pads:
                if other==pad or collider.startswith(pad+"/"):
                    label=pad
            sides.append((j,(j,label),label in self._supports,
                          (item,other,collider) if robot else None))
        self._contacts_by_paths[key]=sides
        return sides

    def _loads(self, dt, new):
        # Real reported impulses only. Robot pressure never serves as a trivet.
        force = [{}, {}]
        self.thermal_contact = ["air", "air"]
        self.bearing = [0.,0.]
        impulse = {}
        details = []
        for a, b, ca, cb, point, imp, normal, sep in self.contacts:
            ix,iy,iz = imp
            mag = math.sqrt(sum((ix*ix,iy*iy,iz*iz)))
            if mag == 0. and sep > .00025:
                continue
            key=(a,b,ca,cb)
            sides = self._contacts_by_paths.get(key)
            if sides is None:sides=self._classify(key)
            for j,k,is_load,robot in sides:
                if robot and (sep <= 0. or mag > 0.):
                    self.touched[j] = True
                    self.press[j] += mag/.05
                    details.append((*robot, point, imp, sep))
                if j>=2:continue
                impulse[k]=impulse.get(k,0.)+mag
                if not is_load:continue
                label=k[1]
                # Use the selected quarter-millimetre thermal contact criterion,
                # including a resolved close pair just before load transfer.
                # A near pair with zero impulse never counts as bearing weight.
                if sep <= .00025 or abs(imp[2]) >= 1.e-8:
                    self.thermal_contact[j] = label
                # Exclude tangential strikes and side pressure.
                if point[2] > new[j, 2]+.002 or abs(normal[2]) < .5 or not abs(imp[2]):
                    continue
                force[j][label] = force[j].get(label, 0.) + abs(imp[2])/dt
        for j, loads in enumerate(force):
            self.support[j] = max(loads, key=loads.get) if loads else "air"
            self.bearing[j] = loads.get(self.support[j], 0.)
            self.reactions[j] += self.bearing[j]/self.blocks
        for (j, name), value in impulse.items():
            rise = value-self.prev_contact.get((j, name), 0.)
            if name in self._supports:
                rise = min(rise, value-(self.V[j].tare+self.mass_ml[j]*.001)*9.81*dt)
                if (j, name) in self.prev_contact and self.vel[j,2] >= -.008:
                    continue
            if rise > .002:
                hit = (self.phase, j, float(new[j,0]), rise,
                       name in self._pads)
                self.hits.append(hit)
                # Initial solver settlement may report a large normal impulse
                # twice at zero approach velocity. Keep those raw impulses,
                # but they do not excite a new audible vessel impact.
                closing = min(self.vel[j,2], (new[j,2]-self.p[j,2])/dt)
                if name not in self._supports or closing < -.008:
                    self.audible_hits.append(hit)
        self.prev_contact = impulse
        return details

    def _heat(self, dt, new, velocity):
        # Valve j feeds burner j, independently of the vessel actually on it.
        ambient = self.room_c
        grate_flux = [0., 0.]
        pad_flux = [0., 0.]
        self._orientation = [_rot(q) for q in new[:2,3:]]
        for j, (c, v) in enumerate(zip(self.pots, self.V)):
            heat = grate = pad = 0.
            R = self._orientation[j]
            if self.thermal_contact[j] == "grate":
                for k, xy in enumerate(self._burners):
                    if np.linalg.norm(new[j,:2]-xy) < .05:
                        heat = .505*self.pots[k].power
                        grate = 1.15*(c.base-self.grates[k])
                        grate_flux[k] += grate
                        break
            else:
                for k, trivet in enumerate(self._pads):
                    if self.thermal_contact[j] == trivet:
                        pad = .84*(c.base-self.pads[k])
                        pad_flux[k] += pad
                        break
            c.step(heat, grate, pad, R.T @ ((velocity[j]-self.vel[j])/dt), -9.81*R[2], h=dt)
            # A robot can overturn a pan. The free volume below the lowest lip
            # is the integral of the clipped hydrostatic head over the disk.
            up = float(R[2,2])
            tangent = math.sqrt(max(0., 1.-up*up))/max(up, 1.e-9)
            height = v.height-v.floor
            if c.ml > 0. and (up <= 0 or c.ml*1.e-6/self._areas[j]+v.r*tangent > height):
                if up <= 0:
                    kept = 0.
                else:
                    # Integral over circular segments [x0, r], depth=(x-x0)tan(theta).
                    x0 = v.r-height/tangent
                    if x0 <= -v.r:
                        volume = v.area*(height-v.r*tangent)
                    else:
                        s = math.sqrt(max(0.,v.r*v.r-x0*x0))
                        area = v.r*v.r*math.acos(min(1.,x0/v.r))-x0*s
                        volume = tangent*(2.*s**3/3.-x0*area)
                    kept = min(c.ml, max(0.,volume*1.e6))
                lost = c.ml-kept
                self.spill[j] += lost
                c.loss += lost*4.18*(c.bulk-ambient)
                c.ml = kept
                if kept == 0.:
                    c.probe_wet = False
        for j in (0, 1):
            self.grates[j] += (.094*self.pots[j].power+grate_flux[j]
                               -1.1*(self.grates[j]-ambient))*dt/238.
            self.pads[j] += (pad_flux[j]-.70*(self.pads[j]-ambient))*dt/360.

    def _listen(self, new, velocity, dt):
        ears = _mast_ears(self.host)
        # The burner stays at its crown even if a different pot is carried
        # over it. Vessel sound follows the body including its actual tilt.
        xyz = np.empty((6,3))
        xyz[:2] = self.ports
        xyz[4:] = new[2:,:3]
        wet, slide, shaft = [], [], []
        for j,(c,v) in enumerate(zip(self.pots,self.V)):
            normal = self._orientation[j][:,2]
            xyz[2+j] = new[j,:3] + normal*(v.floor+c.ml*1.e-6/self._areas[j])
            # First-mode free surface velocity times sqrt(water mass).
            # Exclude sub-mm/s solver chatter, not genuine decaying motion.
            u = max(0.,v.r*math.hypot(*c.flow)-.001)
            wet.append(min(1.,u/.08)*math.sqrt(c.ml/v.ml))
            slip = max(0.,math.hypot(*velocity[j,:2])-.001)
            slide.append(min(5.,self.bearing[j]*slip))
            angle = self.angles[j]-_angle(self.p[2+j,3:])
            shaft.append(min(6.,max(0.,abs(angle)/dt-.002)))
        self.receivers.append((ears,xyz))
        self.acoustic.append([c.power for c in self.pots]+[c.boil for c in self.pots]+wet+slide+shaft)

    def after(self, dt):
        if not self.open_step or dt != self.dt:
            raise RuntimeError("06M after without corresponding before")
        self.open_step = False
        new = self._raw()
        velocity = (new[:,:3]-self.p[:,:3])/dt
        self.angles = [_angle(q) for q in new[2:, 3:]]
        self._power()
        touch = self._loads(dt, new)
        self._heat(dt, new, velocity)
        self._listen(new, velocity, dt)
        self.p = new
        self.vel = velocity
        self.samples.append(dict(angle_rad=list(self.angles), support=list(self.support),
                                 thermal_contact=self.thermal_contact[:], robot_contacts=touch, power_W=[c.power for c in self.pots]))
        self.phase += 1

    def finish_tick(self):
        if self.phase != self.blocks or self.open_step:
            raise RuntimeError("06M PCM requires one complete 50 ms control")
        self.tick += 1
        for j, v in enumerate(self.V):
            # Never latch a release while a hand still touches a vessel or its
            # valve. Every control records both substep contacts and endpoint support.
            free = not self.touched[j] and not self.touched[j+2]
            placed = (self.support[j] == v.mat and np.linalg.norm(self.vel[j]) < .02)
            if not (free and placed):
                self.release[j] = None
            elif self.release[j] is None:
                self.release[j] = self.tick
        self.pcm = self.sound.pcm(self.acoustic, self.audible_hits, self.receivers, self.V)
        if self.pcm.dtype != np.int16 or self.pcm.shape != (2400, 2):
            raise RuntimeError("bad PCM block")
        self.phase = 0
        # Retain the last nonempty hidden shape across an off-exposure
        # shutoff or a spill, exactly as if it had already been authored.
        for j,(v,c) in enumerate(zip(self.V,self.pots)):
            if c.power>0.:self._last_flame[j]=np.float32(c.power/v.watts)
            if c.ml>0.:self._last_water[j]=(c.ml,c.slope.copy(),c.ripple)
        if not getattr(self.host,"on_demand_visuals",False):
            self.sync_display()

    def sync_display(self):
        if self.open_step or self.phase:
            raise RuntimeError("Incomplete 06M visual state")
        if self._visual_tick!=self.tick:
            self._publish()
            self._visual_tick=self.tick

    def measure(self):
        if self.phase or self.open_step:
            raise RuntimeError("06M measurement before tick completion")
        values = {}
        for j, (v,c) in enumerate(zip(self.V,self.pots)):
            for name, value in dict(C=c.bulk, W=c.power, J=c.J, ml=c.ml,
                                    gap_mm=abs(self.p[j,2]-self.code.spec.ZPAD)*1000,
                                    offset_mm=np.linalg.norm(self.p[j,:2]-v.pad)*1000).items():
                values[v.key+"_"+name] = float(value)
        return {"physical": dict(
            tick=self.tick, readings=values, support=self.support[:], release=self.release[:],
            command=[c.power/v.watts for c,v in zip(self.pots,self.V)],
            valve_rad=self.angles[:], poses=self.p.tolist(), velocity=self.vel.tolist(),
            charges=[c.fields() for c in self.pots], pads=self.pads[:], grates=self.grates[:],
            support_N=self.reactions[:], robot_load_N=self.press[:], spill_ml=self.spill[:],
            touched=self.touched[:], substeps=list(self.samples), hits=self.hits[:],
            audible_hits=self.audible_hits[:], ears_m=[p[0].tolist() for p in self.receivers],
            acoustic_inputs=self.acoustic[:])}

    def audio(self):
        if self.pcm is None or self.open_step or self.phase:
            raise RuntimeError("PCM only exists after a complete tick")
        return self.pcm

    def _visuals(self):
        self.water, self.points, self.fire = [], [], []
        self._specs = []
        session=self.s.GetSessionLayer()

        def bind(attr):
            # Resolve the original time-independent opinion once. Author
            # the exact same value on the same target used for live updates.
            reset=attr.Get()
            if reset is None:raise RuntimeError(("missing visual attribute",attr.GetPath()))
            if not attr.Set(reset):raise RuntimeError(("cannot bind visual attribute",attr.GetPath()))
            spec=session.GetAttributeAtPath(attr.GetPath())
            if spec is None:raise RuntimeError("missing session opinion")
            return spec
        self.ports = []
        xforms = UsdGeom.XformCache()
        self.lamp, self.gas, self.digits = [], [], []
        self.surfaces = {}
        self.visible = [True]*2
        self.lit = [False]*2
        self.fraction = [None]*2
        self.readout = [round(v.temp*10) for v in self.V]
        for j, v in enumerate(self.V):
            mesh = UsdGeom.Mesh.Get(self.s, v.path + "/Water")
            self.water.append(mesh)
            attr=mesh.GetPointsAttr()
            reset=attr.Get()
            self.points.append(np.array(reset,dtype=np.float32))
            prim = self.s.GetPrimAtPath(v.crown + "/Flame")
            origin = np.asarray(prim.GetAttribute("fuel:origins").Get())[:,None,:]
            local = Gf.Vec3d(*map(float,origin[:,0].mean(0)))
            self.ports.append(_vec(xforms.GetLocalToWorldTransform(prim).Transform(local)))
            axis = np.asarray(prim.GetAttribute("fuel:axes").Get())[:,None,:]
            nominal = np.asarray(prim.GetAttribute("points").Get()).reshape(21,-1,3)
            height = np.sum((nominal-origin)*axis, axis=2, keepdims=True)*axis
            self.fire.append((prim.GetAttribute("points"), nominal-height, height))
            self.gas.append(UsdGeom.Imageable(self.s.GetPrimAtPath(v.crown)).GetVisibilityAttr())
            self.lamp.append(self.s.GetPrimAtPath(v.knob+"/Pilot").GetAttribute("primvars:lampRadiance"))
            self.digits.append(self.s.GetPrimAtPath(v.path+"/Probe/Segments").GetAttribute("primvars:segmentOutput"))
            with Usd.EditContext(self.s,session):
                self._specs.append(tuple(bind(item) for item in (
                    attr,mesh.GetVisibilityAttr(),self.fire[j][0],self.gas[j],self.lamp[j],self.digits[j])))
            for path, kind in ((v.path,"pot"), (v.mat,"pad"), (v.knob,"valve")):
                for node in Usd.PrimRange(self.s.GetPrimAtPath(path)):
                    prim = str(node.GetPath())
                    self.surfaces[prim] = (j,kind,node.GetName(),"/Probe/" in prim)
        # Classify fixed paths only. The nine temperatures for each body
        # below still come directly from the present solved state.
        self._surface_index = {}
        for path,(j,kind,name,probe) in self.surfaces.items():
            channel=(0 if kind=="pad" else 1 if kind=="valve" else 2 if name=="Water"
                     else 3 if name=="Tip" else 4 if name=="Stem" else 5 if probe
                     else 6 if name=="Grip" else 7 if name=="Ink" else 8)
            self._surface_index[path]=9*j+channel
        self.hob = [str(p.GetPath()) for p in Usd.PrimRange(self.s.GetPrimAtPath("/World/GasOnGlass"))]

    def _publish(self):
        # Only visual and thermal attributes. Rigid transforms remain with PhysX.
        art = self.code.scene
        edits=[]
        for j,(v,c) in enumerate(zip(self.V,self.pots)):
            points,visible,flame,gas,pilot,digits=self._specs[j]
            on = c.power > 0.
            if on != self.lit[j]:
                edits.append((gas,"inherited" if on else "invisible"))
                edits.append((pilot,Gf.Vec3f(8.,.36,.04) if on else Gf.Vec3f(0.)))
                self.lit[j] = on
            fraction = self._last_flame[j]
            if fraction is not None and self.fraction[j] != fraction:
                attr, base, height = self.fire[j]
                edits.append((flame,art.array((base+fraction*height).reshape(-1,3))))
                self.fraction[j] = fraction
            digit = min(999,max(0,round(c.tip*10)))
            if digit != self.readout[j]:
                edits.append((digits,art.segment_colors(digit)))
                self.readout[j] = digit
            if self._last_water[j] is not None:
                art.update_water_points(self.points[j],v,*self._last_water[j])
                self._last_water[j]=None
                edits.append((points,art.array(self.points[j])))
            if c.ml<=0 and self.visible[j]:
                edits.append((visible,"invisible"))
                self.visible[j] = False
        # One notice for the complete exposure. Sdf edits only while
        # the block is open. No stage queries or partial exposures.
        if edits:
            with Sdf.ChangeBlock():
                for spec,val in edits:
                    spec.default=val

    def surface(self):
        room=self.room_c
        values=[]
        for j,c in enumerate(self.pots):
            measures=(self.pads[j], room+.01*(self.grates[j]-room), c.skin, c.tip,
                      .5*(c.tip+c.wall), room+.08*(c.wall-room),
                      room+.42*(c.wall-room), room+.11*(c.wall-room), c.wall)
            values.extend(float(t+273.15)for t in measures)
        out={path:values[i] for path,i in self._surface_index.items()}
        # The common hob meshes span multiple zones. Centre-independent room
        # background only for the unheated plate. Host applies hob_temperature
        # to actual hits once the pose/depth reconstruction is available.
        if all(t == room for t in self.grates):
            out.update(dict.fromkeys(self.hob,room+273.15))
        return out

    def hob_temperature(self, world_xyz):
        q = np.asarray(world_xyz, dtype=np.float64)
        temp = np.full(q.shape[:-1], self.room_c+273.15, dtype=np.float64)
        x,y=q[...,0],q[...,1]
        above=q[...,2]>.945
        for j,v in enumerate(self.V):
            dx=x-v.xy[0]
            dy=y-v.xy[1]
            dsq=dx*dx+dy*dy
            frac = np.where(above&(dsq<.127**2), 1., .23*np.exp(-dsq/.010))
            temp += frac*(self.grates[j]-self.room_c)
        return temp

    def close(self):
        self.open_step = False
        self.sub = None
