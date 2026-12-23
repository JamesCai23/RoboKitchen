"""Reduced thermal models for the r0010 oven and top-freezer refrigerator.

Use once per thermal step. The caller owns the sheet and room heat capacities.
All returned *_W values are interval means, positive in the indicated direction.
The core works without USD. Attach an SI Z-up stage to author optional session data.
"""

import math

import numpy as np

SIGMA = 5.670374419e-8
# Oven-local metres. Index order in the field is z, depth y, width x.
FLOOR, TOP, LEFT, RIGHT, REAR, DOOR, LOWER, UPPER = range(36, 44)
FRESH, LOAD, FROZEN, ICE = range(44, 48)
SHAPE = (4, 3, 3)
N = 36
LIMITS = ((-0.3545, 0.004, 0.246), (0.3545, 0.5885, 0.803))

# Engineering priors, not identified values. Override via the static cabinet prim.
OVEN_DEFAULTS = {
    "heaterW": 2650.0,
    "lampW": 8.0,
    "lampIntensity": 67500.0,
    "thermostatBandK": 3.0,
    "elementEmissivity": 0.81,
    "linerEmissivity": 0.82,
    "sheetEmissivity": 0.38,
    "sheetUA": 3.95,
    "closedUA": 4.8,
    "openUA": 72.0,
}
COLD_DEFAULTS = {
    "freshTargetC": 4.0,
    "freezerTargetC": -18.0,
    "freshCapacityW": 95.0,
    "freezerCapacityW": 78.0,
    "freshCOP": 1.80,
    "freezerCOP": 1.15,
    "freshClosedUA": 0.72,
    "freezerClosedUA": 0.44,
    "freshOpenUA": 52.0,
    "freezerOpenUA": 28.0,
}


def _opening(deg):
    """Handle small spring or drive residuals without phantom bulk flow."""
    return math.sin(math.radians(min(90.0, max(0.0, abs(deg) - 0.5))))


def _control(previous, measured, target, band, cooling=False):
    error = measured - target if cooling else target - measured
    if error > band:
        return True
    if error < -band:
        return False
    return previous


class Cabinets:
    """Independent states per instance. Only publish() and construction touch USD."""

    def __init__(
        self,
        stage=None,
        oven_C=22.0,
        fridge_C=4.0,
        freezer_C=-18.0,
        oven_params=None,
        cold_params=None,
        *,
        visual=True,
    ):
        self.stage = stage
        self.oven = dict(OVEN_DEFAULTS)
        self.cold = dict(COLD_DEFAULTS)
        self._placement = None
        self._attrs = {}
        self._light = None
        self._initial = oven_C, fridge_C, freezer_C
        if stage is not None:
            self._read_properties()
        for props, values in [(self.oven, oven_params), (self.cold, cold_params)]:
            for k, v in (values or {}).items():
                if k not in props:
                    raise KeyError(k)
                props[k] = float(v)
        for name, value in {**self.oven, **self.cold}.items():
            if not math.isfinite(value):
                raise ValueError("Non-finite cabinet parameter " + name)
            if not name.endswith("TargetC") and value < 0:
                raise ValueError("Negative cabinet parameter " + name)
            if name.endswith("COP") and value <= 0:
                raise ValueError("Invalid COP")
            if name.endswith("Emissivity") and value > 1:
                raise ValueError("Invalid emissivity")
        if stage is not None and visual:
            self._bind()
        else:
            self.stage = None
        self._build()
        self.reset()

    def _read_properties(self):
        from pxr import UsdGeom

        s = self.stage
        oven, cold = [s.GetPrimAtPath("/World/" + k) for k in ("range", "cold_storage")]
        if not oven or not cold:
            raise ValueError("Expected r0010 /World/range and /World/cold_storage")
        pose = np.asarray(
            UsdGeom.Xformable(oven).ComputeLocalToWorldTransform(0), float
        )
        self._placement = np.linalg.inv(pose)
        sheet = s.GetPrimAtPath("/World/sheet")
        if sheet:
            epsilon = sheet.GetAttribute("thermal:emissivity").Get()
            if epsilon is not None:
                self.oven["sheetEmissivity"] = float(epsilon)
        for prim, params in [(oven, self.oven), (cold, self.cold)]:
            for key in params:
                authored = prim.GetAttribute("thermal:" + key).Get()
                if authored is not None:
                    params[key] = float(authored)

    def _bind(self):
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

        s = self.stage
        oven, cold = [s.GetPrimAtPath("/World/" + k) for k in ("range", "cold_storage")]
        # These are local stage opinions. Never edit the sealed stove or door.
        with Usd.EditContext(s, s.GetSessionLayer()):
            for prim, params in [(oven, self.oven), (cold, self.cold)]:
                for k, v in params.items():
                    prim.CreateAttribute("thermal:" + k, Sdf.ValueTypeNames.Double).Set(
                        v
                    )
            for prim, keys in [
                (
                    oven,
                    (
                        "oven_C",
                        "radiation_W",
                        "element_radiation_W",
                        "heater_W",
                        "to_sheet_W",
                        "oven_to_room_W",
                    ),
                ),
                (
                    cold,
                    (
                        "fridge_C",
                        "freezer_C",
                        "fridge_to_room_W",
                        "condenser_W",
                        "compressor_W",
                    ),
                ),
            ]:
                for key in keys:
                    self._attrs[key] = prim.CreateAttribute(
                        "thermal:" + key, Sdf.ValueTypeNames.Double
                    )
            self._field = oven.CreateAttribute(
                "thermal:cavityC", Sdf.ValueTypeNames.FloatArray
            )
            self._shape = oven.CreateAttribute(
                "thermal:cavityShapeZYX", Sdf.ValueTypeNames.Int3
            )
            self._shape.Set(Gf.Vec3i(*SHAPE))
            lamp = UsdLux.RectLight.Define(
                s, oven.GetPath().AppendChild("interiorLight")
            )
            lamp.CreateWidthAttr(0.240)
            lamp.CreateHeightAttr(0.175)
            lamp.CreateColorAttr(Gf.Vec3f(1.0, 0.665, 0.38))
            lamp.CreateNormalizeAttr(False)
            self._light = lamp.CreateIntensityAttr(0.0)
            UsdGeom.XformCommonAPI(lamp.GetPrim()).SetTranslate(
                Gf.Vec3d(0.0, 0.222, 0.789)
            )
        self._last_lamp = None

    def sheet_inside(self, position_m):
        """Use receiver centre in the range frame, not the moving door frame."""
        x, y, z = position_m
        if self._placement is None:
            # r0010 default yaw +90 deg, range origin (-1.3,-.815,0).
            x, y, z = y + 0.815, -x - 1.30, z
        else:
            x, y, z = (np.array([x, y, z, 1.0]) @ self._placement)[:3]
        return all(a < v < b for v, a, b in zip((x, y, z), *LIMITS))

    def _build(self):
        # Build pairwise reciprocal sensible and grey radiation conductances.
        # For radiative terms the independent variable is blackbody emissive power.
        shape = np.array(SHAPE)
        dims = (np.array(LIMITS[1]) - np.array(LIMITS[0]))[::-1]
        dx = dims / shape
        self.capacity = np.r_[
            np.full(N, 1.10 * 1006.0 * dx.prod()),
            [1820.0, 1510.0, 1190.0, 1190.0, 1360.0, 1800.0, 306.0, 264.0],
            [
                1.25 * 1006 * 0.742 * 0.6225 * 1.114,
                42000.0,
                1.37 * 1006 * 0.742 * 0.6225 * 0.524,
                25500.0,
            ],
        ]
        self._invC = 1.0 / self.capacity
        self._L = M = np.zeros((48, 48))
        self._R = Q = np.zeros((8, 8))
        o = self.oven

        def connect(i, j, g):
            M[i, j] += g
            M[j, i] += g
            M[i, i] -= g
            M[j, j] -= g

        ids = np.arange(N).reshape(SHAPE)
        sides = [(FLOOR, TOP), (DOOR, REAR), (LEFT, RIGHT)]
        for idx in np.ndindex(SHAPE):
            i = ids[idx]
            for k, (low, high) in enumerate(sides):
                area = dx.prod() / dx[k]
                if idx[k] == 0:
                    connect(i, low, 11.5 * area)
                if idx[k] == shape[k] - 1:
                    connect(i, high, 11.5 * area)
                else:
                    neighbour = list(idx)
                    neighbour[k] += 1
                    connect(i, ids[tuple(neighbour)], 15.0 * area / dx[k])
            if idx[0] == 0 or idx[0] == shape[0] - 1:
                connect(i, LOWER if idx[0] == 0 else UPPER, 1.9 / 9.0)
        # Recirculating front-to-back path, conserves energy around each loop.
        # Effective recirculation is prescribed, not a separately solved velocity.
        for x in range(SHAPE[2]):
            ring = [
                *ids[0, :-1, x],
                *ids[:-1, -1, x],
                *ids[-1, :0:-1, x],
                *ids[:0:-1, 0, x],
            ]
            for i, j in zip(ring, ring[1:] + ring[:1]):
                M[i, i] -= 7.0
                M[j, i] += 7.0
        connect(FRESH, LOAD, 15.0)
        connect(FROZEN, ICE, 12.0)
        connect(FRESH, FROZEN, 0.085)

        def radiation(i, j, effective_area):
            i -= N
            j -= N
            Q[i, j] += effective_area
            Q[j, i] += effective_area
            Q[i, i] -= effective_area
            Q[j, j] -= effective_area

        for i in range(FLOOR, DOOR + 1):
            for j in range(i + 1, DOOR + 1):
                radiation(
                    i,
                    j,
                    0.046 / (2.0 / o["linerEmissivity"] - 1)
                    if o["linerEmissivity"] > 0
                    else 0.0,
                )
            for heater in (LOWER, UPPER):
                area = 0.034 if (heater, i) in ((LOWER, FLOOR), (UPPER, TOP)) else 0.014
                radiation(
                    i, heater, area * o["elementEmissivity"] * o["linerEmissivity"]
                )
        self._front = ids[:, 0, :].ravel()
        self._door_UA = float(-M[DOOR, DOOR])
        self._sheet_cells = ids[1:3, 1:, :].ravel()
        receiver_area = 2 * 0.489 * 0.369
        # Effective hemispherical weights sum to one. Reciprocity on the sheet
        # and the corresponding surfaces is ensured by equal/opposite fluxes.
        self._view = (
            receiver_area
            * o["sheetEmissivity"]
            * np.array([0.25, 0.25, 0.09, 0.09, 0.09, 0.09, 0.07, 0.07])
        )
        self._wall_loss = o["closedUA"] * np.array([0.12, 0.12, 0.14, 0.14, 0.14, 0.34])
        # The open part of the door is replaced by an ambient radiative boundary.
        self._opening_rad = Q[DOOR - N].clip(min=0.0)
        self._heater_split = np.array([0.61, 0.39])

    def reset(self):
        oven, fridge, freezer = self._initial
        self.T = np.r_[np.full(44, oven, dtype=float), fridge, fridge, freezer, freezer]
        self._start = self.T.copy()
        self._heat = self._fresh = self._ice = self._lamp = False
        self._balance_J = 0.0
        self._last = self._read(np.zeros(13))
        self.publish()

    @property
    def air_field_C(self):
        return self.T[:N].reshape(SHAPE).copy()

    @property
    def stored_J(self):
        return float(self.capacity @ (self.T - self._start))

    def publish(self):
        """Publish to the in-memory session only. Skip this for scalar benchmarks."""
        if self.stage is None:
            return
        from pxr import Usd, Vt

        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            for k, a in self._attrs.items():
                a.Set(float(self._last[k]))
            self._field.Set(Vt.FloatArray.FromNumpy(self.T[:N].astype("f")))
            if self._last_lamp != self._lamp:
                self._light.Set(
                    float(self.oven["lampIntensity"]) if self._lamp else 0.0
                )
                self._last_lamp = self._lamp

    def _read(self, values):
        (
            heater,
            lamp,
            door,
            wall,
            rad_open,
            sheet_rad,
            sheet_conv,
            comp,
            cold_in,
            cond,
            cold_lamp,
            cool,
            elem_rad,
        ) = map(float, values)
        temp = self.T
        return dict(
            oven_C=float(temp[:N].mean()),
            oven_min_C=float(temp[:N].min()),
            oven_max_C=float(temp[:N].max()),
            oven_liner_C=float(temp[N:LOWER].mean()),
            upper_C=float(temp[UPPER]),
            lower_C=float(temp[LOWER]),
            oven_lamp=bool(self._lamp),
            oven_heating=bool(self._heat),
            heater_W=heater,
            oven_lamp_W=lamp,
            door_exchange_W=door,
            oven_wall_W=wall,
            opening_radiation_W=rad_open,
            element_radiation_W=elem_rad,
            radiation_W=sheet_rad,
            convection_W=sheet_conv,
            to_sheet_W=sheet_rad + sheet_conv,
            oven_to_room_W=door + wall + rad_open,
            fridge_C=float(temp[FRESH]),
            fridge_load_C=float(temp[LOAD]),
            freezer_C=float(temp[FROZEN]),
            freezer_load_C=float(temp[ICE]),
            fridge_cooling=bool(self._fresh),
            freezer_cooling=bool(self._ice),
            cooling_W=cool,
            compressor_W=comp,
            fridge_lamp_W=cold_lamp,
            cold_ingress_W=cold_in,
            condenser_W=cond,
            fridge_to_room_W=cond - cold_in,
            appliance_input_W=heater + lamp + comp + cold_lamp,
            stored_J=self.stored_J,
            cabinet_residual_J=float(self.stored_J - self._balance_J),
        )

    def step(
        self,
        dt,
        oven_angle_deg,
        oven_on,
        setpoint_C,
        fridge_angle_deg,
        freezer_angle_deg,
        sheet_C,
        sheet_inside,
        ambient_C,
    ):
        """Inputs are held for dt s. Returns mean flux, final temperatures and states."""
        if not (
            0 < dt <= 10
            and all(
                math.isfinite(v)
                for v in (
                    oven_angle_deg,
                    fridge_angle_deg,
                    freezer_angle_deg,
                    sheet_C,
                    ambient_C,
                )
            )
        ):
            raise ValueError("Invalid time step, angle or temperature")
        if setpoint_C is not None and not (0 <= setpoint_C <= 350):
            raise ValueError("Oven setpoint out of model range")
        t = self.T
        n = max(1, math.ceil(dt / 0.05))
        h = dt / n
        averages = np.zeros(13)
        o, c = self.oven, self.cold
        opening = _opening(oven_angle_deg)
        ajar = abs(oven_angle_deg) > math.degrees(0.065)
        self._lamp = ajar or bool(oven_on)
        lamp = o["lampW"] if self._lamp else 0.0
        ff, fi = _opening(fridge_angle_deg), _opening(freezer_angle_deg)
        cold_lamp = 2.0 if abs(fridge_angle_deg) > 5.0 else 0.0
        ambient_emission = SIGMA * (ambient_C + 273.15) ** 4
        sheet_emission = SIGMA * (sheet_C + 273.15) ** 4
        for _ in range(n):
            power = self._L @ t
            air = float(t[:N].mean())
            self._heat = bool(
                oven_on
                and setpoint_C is not None
                and not ajar
                and _control(self._heat, air, setpoint_C, o["thermostatBandK"])
            )
            heater = o["heaterW"] if self._heat else 0.0
            power[LOWER : UPPER + 1] += heater * self._heater_split
            power[TOP] += lamp
            emit = SIGMA * (t[N : UPPER + 1] + 273.15) ** 4
            net_surface_rad = self._R @ emit
            power[N : UPPER + 1] += net_surface_rad
            wall_loss = self._wall_loss * (t[N : DOOR + 1] - ambient_C)
            power[N : DOOR + 1] -= wall_loss
            wall = float(wall_loss.sum())
            door = (
                opening * o["openUA"] * (t[self._front] - ambient_C) / len(self._front)
            )
            power[self._front] -= door
            # A fraction of the diffuse exchange through the opening now views
            # the room instead of the door. Optical lamp is a separate term.
            if opening:
                # Remove convection into the swinging door from the room opening.
                lost = (
                    opening
                    * self._door_UA
                    * (t[self._front] - t[DOOR])
                    / len(self._front)
                )
                power[self._front] += lost
                power[DOOR] -= lost.sum()
                # Cancel the previous exchange and replace the opening by the room.
                lost_rad = opening * self._opening_rad * (emit - emit[DOOR - N])
                open_rad = opening * self._opening_rad * (emit - ambient_emission)
                rad_change = lost_rad - open_rad
                power[N : UPPER + 1] += rad_change
                power[DOOR] -= lost_rad.sum()
                rad_open = float(open_rad.sum())
                net_surface_rad += rad_change
            else:
                rad_open = 0.0
            elem_rad = -float(net_surface_rad[-2:].sum())
            sheet_rad = sheet_conv = 0.0
            if sheet_inside:
                radiation = self._view * (emit - sheet_emission)
                if opening:
                    # The visible part of the doorway exchanges directly with
                    # the sheet. Its equal and opposite contribution goes to the room.
                    radiation[DOOR - N] *= 1.0 - opening
                    via_door = (
                        opening
                        * self._view[DOOR - N]
                        * (ambient_emission - sheet_emission)
                    )
                    rad_open -= via_door
                    sheet_rad += via_door
                power[N : UPPER + 1] -= radiation
                elem_rad += float(radiation[-2:].sum())
                sheet_rad += float(radiation.sum())
                conv = (
                    o["sheetUA"]
                    * (t[self._sheet_cells] - sheet_C)
                    / len(self._sheet_cells)
                )
                power[self._sheet_cells] -= conv
                sheet_conv = float(conv.sum())
            self._fresh = c["freshCapacityW"] > 0 and _control(
                self._fresh, t[FRESH], c["freshTargetC"], 0.7, True
            )
            self._ice = c["freezerCapacityW"] > 0 and _control(
                self._ice, t[FROZEN], c["freezerTargetC"], 1.1, True
            )
            qf = c["freshCapacityW"] if self._fresh else 0.0
            qi = c["freezerCapacityW"] if self._ice else 0.0
            comp = qf / c["freshCOP"] + qi / c["freezerCOP"]
            cond = qf + qi + comp
            fresh_in = (c["freshClosedUA"] + ff * c["freshOpenUA"]) * (
                ambient_C - t[FRESH]
            )
            ice_in = (c["freezerClosedUA"] + fi * c["freezerOpenUA"]) * (
                ambient_C - t[FROZEN]
            )
            power[FRESH] += fresh_in + cold_lamp - qf
            power[FROZEN] += ice_in - qi
            door_net = float(door.sum())
            net = heater + lamp - door_net - wall - rad_open - sheet_rad - sheet_conv
            net += comp + cold_lamp + fresh_in + ice_in - cond
            self._balance_J += h * net
            t += h * self._invC * power
            averages += (
                heater,
                lamp,
                door_net,
                wall,
                rad_open,
                sheet_rad,
                sheet_conv,
                comp,
                fresh_in + ice_in,
                cond,
                cold_lamp,
                qf + qi,
                elem_rad,
            )
        if not np.all(np.isfinite(t)):
            raise RuntimeError("Invalid cabinet thermal state")
        self._last = self._read(averages / n)
        return self._last.copy()
