"""r0010 sink. CPU parcel jet, depth-averaged basin and reversible USD visuals.

All geometry and positions use the kitchen's SI, Z-up world coordinates. Water
leaving the tap exists in the air until impact. The balance includes in-flight
droplets, basin storage, drain, rim overflow and misses. No PhysX topology edits.
"""

import math
from dataclasses import dataclass

import numpy as np

G = 9.81
ML = 1.0e6  # m³ to mL
RHO_KG_ML = 1.0e-3
DEFAULT_OUTLET = (0.82990116253, 0.47357757974, 1.141)
STATIC_GEOMETRY = (0.3095, 1.1305, 0.0045, 0.549, 0.729, 0.910, 0.72, 0.282, 0.048)


def _measure(stage):
    """Use the thin bottom collider's footprint and the actual drain disc."""
    from pxr import Usd, UsdGeom, UsdPhysics

    basin = stage.GetPrimAtPath("/World/basin")
    if not basin or not stage.GetPrimAtPath("/World/water"):
        raise ValueError("Missing r0010 sink or legacy water prim")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
    boxes, discs = [], []
    for p in basin.GetChildren():
        if p.IsA(UsdGeom.Cube) and p.HasAPI(UsdPhysics.CollisionAPI):
            boxes.append(cache.ComputeWorldBound(p).ComputeAlignedRange())
        if p.IsA(UsdGeom.Cylinder):
            discs.append(cache.ComputeWorldBound(p).ComputeAlignedRange())
    if len(boxes) != 5 or not discs:
        raise ValueError("Expected r0010 floor, four walls and drain")
    slab = max(boxes, key=lambda b: b.GetSize()[0] * b.GetSize()[1])
    disc = max(discs, key=lambda b: min(b.GetSize()[0], b.GetSize()[1]))
    lo, hi = slab.GetMin(), slab.GetMax()
    rim = min(b.GetMax()[2] for b in boxes if b is not slab)
    center = disc.GetMidpoint()
    return (
        lo[0],
        hi[0],
        lo[1],
        hi[1],
        hi[2],
        rim,
        center[0],
        center[1],
        disc.GetSize()[0] / 2,
    )


@dataclass(slots=True)
class Parcel:
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float
    ml: float
    q: float  # mL/s. 0 for a secondary droplet.
    born: float


class Sink:
    """Call step(dt, tap_deg, outlet_world_xyz, drain_open) then publish()."""

    ny, nx = 32, 48
    max_rate = 105.0  # mL/s
    dead_deg = 1.0
    max_deg = 57.0
    outlet_radius = 0.006
    orifice_diameter = 0.028  # effective opening behind the strainer
    discharge_coeff = 0.60
    plug_travel_mm = 22.0
    film_grade = 0.025  # effective inward pitch of shallow drainage paths
    film_scale_m = 0.0008

    def __init__(self, stage=None):
        self.stage = stage
        (
            self.x0,
            self.x1,
            self.y0,
            self.y1,
            self.z0,
            self.rim,
            self.drain_x,
            self.drain_y,
            dr,
        ) = _measure(stage) if stage else STATIC_GEOMETRY
        self.dx, self.dy = (self.x1 - self.x0) / self.nx, (self.y1 - self.y0) / self.ny
        self.max_h = self.rim - self.z0
        self.ml_per_m = self.dx * self.dy * ML
        self.capacity_ml = self.ml_per_m * self.nx * self.ny * self.max_h
        xx = self.x0 + (np.arange(self.nx) + 0.5) * self.dx
        yy = self.y0 + (np.arange(self.ny) + 0.5) * self.dy
        self.x, self.y = np.meshgrid(xx, yy)
        distance = np.hypot(self.x - self.drain_x, self.y - self.drain_y)
        self.drain_cells = np.where(distance < dr)
        # The original collision slab is flat. Only the bottom film feels
        # this subgrid hydraulic grade. Never change the authored collider.
        bed = self.film_grade * np.maximum(
            0.0, distance - dr + 0.5 * min(self.dx, self.dy)
        )
        self.grade_x = np.diff(bed, axis=1)
        self.grade_y = np.diff(bed, axis=0)
        if not len(self.drain_cells[0]) or self.max_h <= 0:
            raise ValueError("Sink drain or height is outside the measured basin")
        self.drain_factor = (
            self.discharge_coeff
            * math.pi
            * (self.orifice_diameter / 2) ** 2
            * math.sqrt(2 * G)
        )
        self.h = np.zeros((self.ny, self.nx))
        self.fx = np.zeros((self.ny, self.nx - 1))
        self.fy = np.zeros((self.ny - 1, self.nx))
        self._draw = None
        self._drain_attr = None
        self._default_drain = 1.0
        if stage:
            self._drain_attr = stage.GetPrimAtPath("/World/basin").GetAttribute(
                "plumbing:drainOpen"
            )
            if self._drain_attr and self._drain_attr.Get() is not None:
                self._default_drain = float(self._drain_attr.Get())
        self.reset()
        if stage:
            self._draw = _Visuals(stage, self)
            self.publish()

    def reset(self, volume_ml=0.0):
        if not 0 <= volume_ml <= self.capacity_ml:
            raise ValueError("Initial volume outside capacity")
        self.h.fill(volume_ml / (self.ml_per_m * self.nx * self.ny))
        self.fx.fill(0.0)
        self.fy.fill(0.0)
        self.initial = self.volume = float(volume_ml)
        self.parcels = []
        self.outlet = None
        self.t = self.supplied = self.drained = self.overflow = self.missed = 0.0
        self.flow = self.drain_rate = self.impact_N = self.jet_speed = 0.0
        self.last_contact = None
        self.contacts = 0
        self.set_drain(self._default_drain)
        self._surface_dirty = True
        if self._draw:
            self.publish()

    def set_drain(self, open_fraction):
        """Set the stopper, including the live runtime's USD control, until changed."""
        value = float(open_fraction)
        if not 0.0 <= value <= 1.0:
            raise ValueError("Drain fraction must be between 0 and 1")
        self.drain_open = value
        if self._drain_attr and self._drain_attr.Get() != value:
            from pxr import Usd

            with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
                self._drain_attr.Set(value)

    def _face(self, q, a, b, d, dt, grade):
        # Local inertia with hydrostatic gradients, viscosity and donor limiting.
        # Each cell may lose at most 4 * 0.24 of its store in one substep.
        h = np.maximum(a, b)
        # Thin films on stamped metal run down small grooves towards the
        # strainer. Use the upstream depth so a dry cell never drives water
        # inward. This is a face flux, not a volume decay or a remote sink.
        upstream = np.where(grade < 0, a, b)
        grade_term = upstream * grade / (1.0 + (upstream / self.film_scale_m) ** 2)
        q -= G * (dt / d) * (h * (b - a) + grade_term)
        q /= 1.0 + dt * (1.4 + 3.0e-6 / (h * h + 1.0e-9))
        lim = 0.24 * d / dt
        np.clip(q, -lim * b, lim * a, out=q)

    def _spread(self, dt):
        if not self.h.any():
            return
        self._surface_dirty = True
        h = self.h
        n = max(
            1, math.ceil(dt * math.sqrt(G * h.max()) / (0.32 * min(self.dx, self.dy)))
        )
        dt /= n
        for _ in range(n):
            self._face(self.fx, h[:, :-1], h[:, 1:], self.dx, dt, self.grade_x)
            self._face(self.fy, h[:-1], h[1:], self.dy, dt, self.grade_y)
            x, y = self.fx * (dt / self.dx), self.fy * (dt / self.dy)
            h[:, :-1] -= x
            h[:, 1:] += x
            h[:-1] -= y
            h[1:] += y
            if self.drain_open:
                local = h[self.drain_cells]
                store = local.sum()
                if store > 0:
                    out = (
                        self.drain_open
                        * self.drain_factor
                        * math.sqrt(store / local.size)
                        * dt
                    )
                    taken = min(out / (self.dx * self.dy), store)
                    self.drained += taken * self.ml_per_m
                    h[self.drain_cells] = local * (1.0 - taken / store)
            if h.max() > self.max_h:
                # If only a local crest rises past the lip, redistribute into free
                # headroom before discharging any net excess through the rim.
                excess = h.sum()
                np.minimum(h, self.max_h, out=h)
                excess -= h.sum()
                vacant = self.max_h - h
                room = vacant.sum()
                if excess > 0 and room > 0:
                    h += min(1.0, excess / room) * vacant
                self.overflow += max(0.0, excess - room) * self.ml_per_m

    def _fly(self, dt):
        """Integrate free flight exactly under uniform gravity between impacts."""
        result = []
        impulse = 0.0
        for p in self.parcels:
            # A new parcel represents the middle of its emission interval.
            tau = min(dt, self.t - p.born)
            under_lip = (
                p.z <= self.rim
                and self.x0 <= p.x < self.x1
                and self.y0 <= p.y < self.y1
            )
            p.x += p.vx * tau
            p.y += p.vy * tau
            p.z += (p.vz - 0.5 * G * tau) * tau
            p.vz -= G * tau
            if under_lip and p.z <= self.rim:
                # A parcel already inside the basin cannot leak through a side wall.
                if not (self.x0 <= p.x < self.x1):
                    p.x = max(self.x0, min(self.x1 - 1.0e-8, p.x))
                    p.vx *= -0.15
                if not (self.y0 <= p.y < self.y1):
                    p.y = max(self.y0, min(self.y1 - 1.0e-8, p.y))
                    p.vy *= -0.15
            inside = self.x0 <= p.x < self.x1 and self.y0 <= p.y < self.y1
            if not inside and p.z <= self.rim:
                self.missed += p.ml
                continue
            if not inside:
                result.append(p)
                continue
            i = min(self.nx - 1, int((p.x - self.x0) / self.dx))
            j = min(self.ny - 1, int((p.y - self.y0) / self.dy))
            surface = self.z0 + self.h[j, i]
            if p.z > surface or p.vz > 0:
                result.append(p)
                continue
            if p.q > 0:
                impulse += p.ml * RHO_KG_ML * (-p.vz)
                self.last_contact = (p.x, p.y, surface, self.t)
                self.contacts += 1
                # Secondary spray is debited from the incoming parcel. Seed-free,
                # bounded trajectories; the splash fraction is an approximation.
                if p.ml > 0.08:
                    spray = p.ml * 0.024
                    p.ml -= spray
                    for k in range(2):
                        phi = (2 * self.contacts + k) * 2.39996323
                        u = min(0.7, -p.vz * (0.14 + 0.05 * math.sin(phi * 3)))
                        vz = min(0.94, -p.vz * (0.20 + 0.10 * math.cos(phi * 7)))
                        result.append(
                            Parcel(
                                p.x,
                                p.y,
                                surface + 0.0002,
                                u * math.cos(phi),
                                u * math.sin(phi),
                                vz,
                                spray * 0.5,
                                0.0,
                                self.t,
                            )
                        )
            self.h[j, i] += p.ml / self.ml_per_m
        self.parcels = result
        return impulse

    def step(self, dt, tap_deg, outlet_world_xyz, drain_open=None):
        """Use the last drain command or the live USD control unless overridden."""
        if drain_open is None:
            drain_open = self._drain_attr.Get() if self._drain_attr else self.drain_open
        xyz = tuple(map(float, outlet_world_xyz))
        if len(xyz) != 3 or not all(
            map(math.isfinite, (*xyz, tap_deg, dt, drain_open))
        ):
            raise ValueError("Non-finite or malformed sink input")
        if not 0 < dt <= 1 or not 0 <= drain_open <= 1:
            raise ValueError("Use 0 < dt <= 1 and drain fraction between 0 and 1")
        self.set_drain(drain_open)
        f = min(
            1.0, max(0.0, (tap_deg - self.dead_deg) / (self.max_deg - self.dead_deg))
        )
        self.flow = self.max_rate * f
        self.jet_speed = (
            self.flow / (ML * math.pi * self.outlet_radius**2) if f else 0.0
        )
        prev = self.outlet or xyz
        self.outlet = xyz
        vx = (xyz[0] - prev[0]) / dt
        vy = (xyz[1] - prev[1]) / dt
        # Do not turn a reset or teleported spout into an unbounded jet velocity.
        if math.hypot(vx, vy) > 1.5:
            prev, vx, vy = xyz, 0.0, 0.0
        n = max(1, math.ceil(120 * dt - 1e-10))
        tau = dt / n
        old_drained = self.drained
        impulse = 0.0
        for m in range(n):
            self.t += tau
            if f:
                x, y, z = (a + (b - a) * (m + 0.5) / n for a, b in zip(prev, xyz))
                self.parcels.append(
                    Parcel(
                        x,
                        y,
                        z,
                        vx,
                        vy,
                        -self.jet_speed,
                        self.flow * tau,
                        self.flow,
                        self.t - tau * 0.5,
                    )
                )
                self.supplied += self.flow * tau
            if self.parcels:
                impulse += self._fly(tau)
            self._spread(tau)
        self.impact_N = impulse / dt
        self.drain_rate = (self.drained - old_drained) / dt
        self.volume = self.h.sum() * self.ml_per_m
        return self.state()

    def state(self):
        airborne = sum(p.ml for p in self.parcels)
        balance = (
            self.initial
            + self.supplied
            - self.volume
            - airborne
            - self.drained
            - self.overflow
            - self.missed
        )
        return dict(
            initial_ml=self.initial,
            flow_ml_s=self.flow,
            volume_ml=float(self.volume),
            drained_ml=float(self.drained),
            supplied_ml=self.supplied,
            airborne_ml=airborne,
            overflow_ml=float(self.overflow),
            missed_ml=self.missed,
            residual_ml=float(balance),
            impact_N=self.impact_N,
            depth_mm=float(self.h.mean() * 1000),
            max_depth_mm=float(self.h.max() * 1000),
            drain_ml_s=float(self.drain_rate),
            jet_speed_m_s=self.jet_speed,
            drain_open=self.drain_open,
            plug_lift_mm=self.plug_travel_mm * self.drain_open,
        )

    def publish(self):
        if self._draw:
            self._draw.update(self)


class _Visuals:
    """Render-only geometry in a session layer. Water never owns a PhysX actor."""

    base = "/World/basin/sinkWater"
    jet_rings, sides = 72, 16

    def __init__(self, stage, s):
        from pxr import Gf, Sdf, Usd, Vt
        from pxr import UsdGeom as U
        from pxr import UsdShade as S

        self.Vt, self.stage = Vt, stage
        t = Sdf.ValueTypeNames
        self.shift = Gf.Vec3d(
            *U.Xformable(stage.GetPrimAtPath("/World/basin"))
            .ComputeLocalToWorldTransform(0)
            .ExtractTranslation()
        )
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            for p in stage.GetPrimAtPath("/World/water").GetChildren():
                if p.IsA(U.Cylinder):
                    U.Imageable(p).MakeInvisible()
            root = U.Xform.Define(stage, self.base)
            self.attrs = {
                k: root.GetPrim().CreateAttribute("water:" + k, t.Double, custom=True)
                for k in s.state()
            }

            def material(name, color, opacity, roughness, metallic=0.03):
                path = self.base + "/" + name
                mat = S.Material.Define(stage, path)
                sh = S.Shader.Define(stage, path + "/surface")
                sh.CreateIdAttr("UsdPreviewSurface")
                sh.CreateInput("diffuseColor", t.Color3f).Set(Gf.Vec3f(*color))
                sh.CreateInput("roughness", t.Float).Set(roughness)
                sh.CreateInput("opacity", t.Float).Set(opacity)
                sh.CreateInput("ior", t.Float).Set(1.333)
                sh.CreateInput("metallic", t.Float).Set(metallic)
                if name == "aeratedWater":
                    sh.CreateInput("emissiveColor", t.Color3f).Set(
                        Gf.Vec3f(0.06, 0.11, 0.15)
                    )
                mat.CreateSurfaceOutput().ConnectToSource(
                    sh.ConnectableAPI(), "surface"
                )
                return mat

            def mesh(name, faces, mat):
                m = U.Mesh.Define(stage, self.base + "/" + name)
                m.CreateFaceVertexCountsAttr(
                    self.Vt.IntArray.FromNumpy(np.full(len(faces), 4, np.int32))
                )
                m.CreateFaceVertexIndicesAttr(
                    self.Vt.IntArray.FromNumpy(np.array(faces, np.int32).ravel())
                )
                m.CreateSubdivisionSchemeAttr("none")
                m.CreateDoubleSidedAttr(True)
                m.SetNormalsInterpolation("vertex")
                count = int(np.max(faces)) + 1
                m.CreatePointsAttr(self.Vt.Vec3fArray(count))
                m.CreateNormalsAttr(self.Vt.Vec3fArray(count, Gf.Vec3f(0, 0, 1)))
                m.MakeInvisible()
                S.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
                return m

            jet = material("aeratedWater", (0.59, 0.79, 0.88), 0.72, 0.085)
            water = material("clearWater", (0.25, 0.34, 0.38), 0.18, 0.055)
            self.opacity = stage.GetPrimAtPath(
                self.base + "/clearWater/surface"
            ).GetAttribute("inputs:opacity")
            metal = material("steel", (0.56, 0.58, 0.61), 1.0, 0.22, 0.94)
            seal = material("rubber", (0.02, 0.023, 0.027), 1.0, 0.56, 0.0)

            def translation(obj):
                attr = obj.GetPrim().GetAttribute("xformOp:translate")
                return attr if attr else obj.AddTranslateOp().GetAttr()

            def cylinder(name, radius, height, z, mat):
                c = U.Cylinder.Define(stage, self.base + "/" + name)
                c.CreateRadiusAttr(radius)
                c.CreateHeightAttr(height)
                translation(c).Set(Gf.Vec3d(0, 0, z))
                S.MaterialBindingAPI.Apply(c.GetPrim()).Bind(mat)
                return c

            def disc(name, radius, height, z, mat):
                # Deliberately tessellate the rounded lip. The RTX primitive
                # cylinder is visibly polygonal at the inspection distance.
                count = 72
                theta = np.arange(count) * (2 * math.pi / count)
                bevel = min(0.0008, 0.45 * height)
                points, normals, quads = [], [], []
                for ring, angle in enumerate((-90, -45, 0, 0, 45, 90)):
                    az = math.radians(angle)
                    radius_at = radius + bevel * (math.cos(az) - 1)
                    center = z + (bevel - height / 2) * (1 if ring < 3 else -1)
                    for i, a in enumerate(theta):
                        x, y = math.cos(a), math.sin(a)
                        points.append(
                            (
                                radius_at * x,
                                radius_at * y,
                                center + bevel * math.sin(az),
                            )
                        )
                        normals.append(
                            (x * math.cos(az), y * math.cos(az), math.sin(az))
                        )
                        if ring:
                            j = (ring - 1) * count + i
                            k = (ring - 1) * count + (i + 1) % count
                            quads.append((j, k, k + count, j + count))
                c = U.Mesh.Define(stage, self.base + "/stopper/" + name)
                c.CreateFaceVertexCountsAttr([4] * len(quads) + [count, count])
                indices = np.array(quads).ravel().tolist()
                indices.extend(reversed(range(count)))
                indices.extend(range(len(points) - count, len(points)))
                c.CreateFaceVertexIndicesAttr(indices)
                c.CreatePointsAttr(self._array(np.array(points)))
                c.CreateNormalsAttr(self._array(np.array(normals)))
                c.SetNormalsInterpolation("vertex")
                c.CreateSubdivisionSchemeAttr("none")
                S.MaterialBindingAPI.Apply(c.GetPrim()).Bind(mat)

            # The r0010 strainer has a 43 mm lip 13 mm above the bottom.
            # The gasket rests there when sealed. In the open position a
            # central post supports the cap and water enters around its edge.
            self.plug = translation(U.Xform.Define(stage, self.base + "/stopper"))
            disc("gasket", 0.045, 0.002, 0.001, seal)
            disc("cap", 0.045, 0.004, 0.004, metal)
            disc("shoulder", 0.041, 0.001, 0.0065, metal)
            disc("button", 0.012, 0.005, 0.0095, metal)
            self.stem = cylinder("spindle", 0.003, 0.009, 0, metal)
            self.stem_xyz = translation(self.stem)
            self.plug_position = None
            n = self.sides
            self.jet = mesh(
                "jet",
                [
                    (i, i + n, r + n, r)
                    for i in range((self.jet_rings - 1) * n)
                    for r in [i + 1 if i % n != n - 1 else i + 1 - n]
                ],
                jet,
            )
            w = s.nx + 2
            self.pool = mesh(
                "freeSurface",
                [
                    (i, i + 1, i + 1 + w, i + w)
                    for i in range((s.ny + 1) * w)
                    if i % w != w - 1
                ],
                water,
            )
            self.pts = U.PointInstancer.Define(stage, self.base + "/spray")
            shape = U.Sphere.Define(stage, self.base + "/spray/drop")
            shape.CreateRadiusAttr(1.0)
            S.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(jet)
            self.pts.CreatePrototypesRel().SetTargets([shape.GetPath()])
            self.pts.CreateProtoIndicesAttr([])
            self.pts.CreatePositionsAttr([])
            self.pts.CreateScalesAttr([])
            self.pts.MakeInvisible()
            self.theta = np.arange(n)[None, :] * (2 * math.pi / n)
            self.ring = np.linspace(0.0, 1.0, self.jet_rings)
            self.surface_x, self.surface_y = np.meshgrid(
                np.r_[s.x0, s.x[0], s.x1], np.r_[s.y0, s.y[:, 0], s.y1]
            )
            self.shift = np.array(self.shift)
            self.visible = set()

    def _set(self, obj, on):
        key = str(obj.GetPath())
        if on and key not in self.visible:
            obj.MakeVisible()
            self.visible.add(key)
        elif not on and key in self.visible:
            obj.MakeInvisible()
            self.visible.remove(key)

    def _array(self, a):
        return self.Vt.Vec3fArray.FromNumpy(
            np.ascontiguousarray(a.reshape(-1, 3), dtype="f")
        )

    def _stream(self, s, stream):
        # Sample all in-flight parcels from youngest to oldest. Width follows
        # Q=A*v; the slight circumferential variation only perturbs the normals.
        a = np.array(
            [
                (
                    p.x,
                    p.y,
                    p.z,
                    math.sqrt(p.q / (ML * math.pi * max(1.0e-6, -p.vz))),
                    p.born,
                )
                for p in reversed(stream)
            ]
        )
        if s.flow:
            a = np.vstack(([*s.outlet, s.outlet_radius, s.t], a))
        if (
            s.last_contact
            and s.t - s.last_contact[3] <= 0.012
            and a[-1, 2] > s.last_contact[2]
        ):
            a = np.vstack((a, [*s.last_contact[:3], a[-1, 3], a[-1, 4] - 0.004]))
        if len(a) == 1:
            a = np.vstack((a, a[0].copy()))
            a[-1, 2] -= 0.001
        u = self.ring * (len(a) - 1)
        v = np.minimum(u.astype(int), len(a) - 2)
        f = (u - v)[:, None]
        b = a[v] * (1 - f) + a[v + 1] * f
        theta = self.theta
        wiggle = b[:, 4:5] * 165
        rad = b[:, 3:4] * (
            1.0
            + 0.041 * np.cos(theta * 3 + wiggle)
            + 0.04 * np.sin(theta * 5 - wiggle * 0.78)
        )
        rad[np.abs(a[v, 4] - a[v + 1, 4]) > 0.018] = 0.0
        p = np.empty((self.jet_rings, self.sides, 3))
        p[:, :, 0] = b[:, 0:1] + rad * np.cos(theta)
        p[:, :, 1] = b[:, 1:2] + rad * np.sin(theta)
        p[:, :, 2] = b[:, 2:3]
        normal = np.empty_like(p)
        normal[:, :, 0] = np.cos(theta + 0.11 * np.sin(2 * theta + wiggle))
        normal[:, :, 1] = np.sin(theta + 0.11 * np.sin(2 * theta + wiggle))
        normal[:, :, 2] = 0.065 * np.cos(wiggle + theta)
        self.jet.GetPointsAttr().Set(self._array(p - self.shift))
        self.jet.GetNormalsAttr().Set(self._array(normal))

    def _surface(self, s):
        h = np.pad(s.h, 1, mode="edge")
        z = s.z0 + np.where(h > 1e-6, h, -0.0002)
        dy, dx = np.gradient(z, s.dy, s.dx)
        normals = np.stack((-dx, -dy, np.ones_like(z)), axis=-1)
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
        points = np.stack((self.surface_x, self.surface_y, z), axis=-1) - self.shift
        self.pool.GetPointsAttr().Set(self._array(points))
        self.pool.GetNormalsAttr().Set(self._array(normals))

    def update(self, s):
        from pxr import Gf, Usd

        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            for key, value in s.state().items():
                self.attrs[key].Set(float(value))
            if self.plug_position != s.drain_open:
                lift = s.plug_travel_mm * 0.001 * s.drain_open
                stem_height = 0.009 + lift
                x, y, z = np.array((s.drain_x, s.drain_y, s.z0)) - self.shift
                self.plug.Set(Gf.Vec3d(x, y, z + 0.013 + lift))
                self.stem.GetHeightAttr().Set(stem_height)
                self.stem_xyz.Set(Gf.Vec3d(x, y, z + 0.004 + stem_height / 2))
                self.plug_position = s.drain_open
            stream = [p for p in s.parcels if p.q]
            drops = [p for p in s.parcels if not p.q]
            self._set(self.jet, bool(stream))
            self._set(self.pts, bool(drops))
            self._set(self.pool, s.volume > 0.001)
            if stream:
                self._stream(s, stream)
            if drops:
                r = np.cbrt(np.array([p.ml for p in drops]) * (0.75 / ML / math.pi))
                pos = np.array([(p.x, p.y, p.z) for p in drops]) - self.shift
                self.pts.GetPositionsAttr().Set(self._array(pos))
                self.pts.GetScalesAttr().Set(
                    self._array(r[:, None] * np.array([[0.92, 0.92, 1.18]]))
                )
                self.pts.GetProtoIndicesAttr().Set(
                    self.Vt.IntArray.FromNumpy(np.zeros(len(drops), np.int32))
                )
            if s.volume > 0.001 and s._surface_dirty:
                # Let the visible tint recede with the final wet film.
                self.opacity.Set(0.18 * min(1.0, float(s.h.max()) / 0.001))
                self._surface(s)
                s._surface_dirty = False
