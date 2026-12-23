"""Two-way coupling between burner, sheet, cabinet loads and indoor air."""

import numpy as np

from robokitchen.behaviors.appliances import induction
from robokitchen.behaviors.appliances.cabinets import Cabinets
from robokitchen.behaviors.appliances.stove import Combustion, Sheet, prim
from robokitchen.solvers.atmosphere.field import Volume
from robokitchen.solvers.thermal.thermo import LV

from .binding import compile_stage


def block(volume, low, high):
    g = volume.g
    low = np.maximum(0, np.floor((np.asarray(low) - g["origin"]) / g["dx"])).astype(int)
    high = np.minimum(
        g["n"], np.ceil((np.asarray(high) - g["origin"]) / g["dx"])
    ).astype(int)
    xyz = np.indices(tuple(high - low)).reshape(3, -1).T + low
    xyz = xyz[~g["solid"][tuple(xyz.T[::-1])]]
    if not len(xyz):
        raise ValueError("Blocked heat source")
    return np.column_stack((xyz, np.full(len(xyz), 1 / len(xyz))))


class System:
    """Do not advance these components from render time. Call with physical seconds."""

    def __init__(self, stage, smoke=True, visual=False, *, air_factory=Volume):
        self.stage = stage
        self.grid, self.meta = compile_stage(stage)
        self.s = s = self.meta["binding"]
        self.sites = np.array(s["sites"])
        self.hood = prim(stage, "over_range")
        self.receiver = prim(stage, "sheet")
        stove = prim(stage, "range")
        self.induction = stove.GetAttribute("thermal:technology").Get() == "induction"
        self.burner = None if self.induction else Combustion(stove, s)
        if self.induction:
            s["transfer"] = 0.84
            self.full_scale = np.array(
                [
                    prim(stage, k + "/joint").GetAttribute("physics:upperLimit").Get()
                    for k in s["dials"]
                ],
                float,
            )
            if not np.all(np.isfinite(self.full_scale) & (self.full_scale > 0)):
                raise ValueError("Invalid induction control limits")
        self.cab = Cabinets(stage, visual=visual)
        self.sheet = Sheet(self.receiver, s)
        self.air = air_factory(self.grid)
        self.smoke = smoke
        self.kernels = [self.air.kernel(pt + [0, 0, 0.18]) for pt in self.sites]
        self.room_sources = [
            block(self.air, *pair)
            for pair in self.meta["config"].get(
                "heat_source_boxes_m",
                (
                    ([-1.20, -1.36, 0.22], [-0.52, -0.26, 1.43]),
                    ([-1.13, -2.54, 0.14], [-0.43, -1.52, 1.85]),
                    ([-1.4, -2.44, 1.81], [-0.85, -1.61, 2.43]),
                ),
            )
        ]
        self.ambient = 22.0
        self.joules = self.water = self.elapsed = self.methane = self.co2 = 0.0
        self.fire = None

    def source(self, dt, angles, deck):
        if not self.induction:
            return self.burner.burn(dt, angles)
        # Model a single upright induction-compatible load on the thermal deck.
        # The separate live session queries both moving vessels directly.
        zero = np.zeros(len(self.sites))
        pan = getattr(deck, "pan", None)
        weight = zero[:, None]
        if hasattr(pan, "inner") and hasattr(deck, "origin"):
            weight = induction.coupling(
                pan, self.sites, (deck.origin, np.eye(3)), self.s["transfer"]
            )
        result = induction.supply(angles, [weight], self.s["power_W"], self.full_scale)
        result.update(fuel_kg_s=zero, co2_kg_s=zero, water_kg_s=zero, o2_kg_s=zero)
        return result

    def advance(
        self,
        dt,
        angles,
        pose,
        oven_deg=0.0,
        oven_on=False,
        setpoint=None,
        fridge_deg=0.0,
        freezer_deg=0.0,
        fan=0.0,
        smoke_test=0.0,
        deck=None,
    ):
        if not 0 < dt <= 0.05 or not 0 <= fan <= 600 or not 0 <= smoke_test <= 100:
            raise ValueError("Check units dt in seconds, hood m3/h, smoke in mg/s")
        pos, R = pose
        fire = self.source(dt, angles, deck)
        self.fire = fire
        W = fire["power_W"]
        inside = self.cab.sheet_inside(pos)
        state = self.cab.step(
            dt,
            oven_deg,
            oven_on,
            setpoint,
            fridge_deg,
            freezer_deg,
            float(self.sheet.T.mean()),
            inside,
            self.ambient,
        )
        if inside:
            near = (state["oven_C"], 0, 0)
            footprint = np.zeros((len(W), *self.sheet.T.shape))
        else:
            origin = pos + R[:, 2] * 0.155
            try:
                near = self.air.sample(origin)
            except ValueError:
                near = (self.ambient, 0, 8.22)
            footprint = (
                np.zeros((len(W), *self.sheet.T.shape))
                if self.induction
                else self.sheet.weights(self.sites, pose)
            )
        captured, heat, evap, release = self.sheet.step(
            dt,
            footprint,
            W,
            near[0],
            near[2] * 0.001,
            state["to_sheet_W"] if inside else None,
        )
        # Optional pan/food load. The tray retains its share if present over a burner.
        pan_W = np.zeros_like(W)
        food_evap = 0.0
        extra = []
        smoke = []
        if deck is not None:
            surface = getattr(deck, "pan", None)
            cavity = getattr(surface, "cavity", False)
            if cavity and (not inside or surface.sheet is not self.sheet):
                raise ValueError(
                    "Oven cooking requires the bound sheet inside the cavity"
                )
            source = (
                deck.origin if getattr(deck, "local_humidity", False) else self.sites[0]
            )
            near_pan = self.air.sample(
                source + [0.0, 0.0, 0.25]
                if not cavity
                else self.sites[0] + [0.31, 0, 0.19]
            )
            pan_W, returns = deck.step(
                dt,
                self.sites,
                W - captured,
                self.s["transfer"],
                surface.boundary(self.cab) if cavity else self.ambient,
                near_pan[2] * 0.001,
            )
            plume = getattr(deck, "plume", None)
            for point, sensible, water in returns:
                food_evap += water
                if cavity:
                    # Zero storage vent model for water vapour in the oven.
                    surface.return_heat(self.cab, sensible * dt, deck.radiation_J)
                    state["stored_J"] = self.cab.stored_J
                    state["oven_C"] = float(self.cab.air_field_C.mean())
                    extra.append((self.kernels[0], 0.0, water))
                elif plume is None:
                    extra.append((self.air.kernel(point), sensible, water))
                else:
                    # Wide sensible heat footprint, localized evaporation at the
                    # skillet rim. Never inject the same water into both ports.
                    extra.append((self.air.kernel(point), sensible, 0.0))
                    rim = self.air.kernel(
                        deck.origin + [0.126, -0.03, 0.086], width_m=0.11
                    )
                    extra.append((rim, 0.0, water))
            if plume is not None and plume.kg_s:
                smoke.append(
                    (
                        self.kernels[0]
                        if cavity
                        else self.air.kernel(deck.origin + [0, 0, 0.12], width_m=0.17),
                        plume.kg_s,
                    )
                )
        flux = extra + [
            (k, float(w), float(v))
            for k, w, v in zip(self.kernels, W - captured - pan_W, fire["water_kg_s"])
            if w or v
        ]
        flux.extend(
            (k, float(h), 0.0)
            for k, h in zip(
                self.room_sources,
                [
                    state["oven_to_room_W"],
                    -state["cold_ingress_W"],
                    state["condenser_W"],
                ],
            )
            if h
        )
        if not inside:
            sheet_port = self.air.kernel(origin)
            flux.append((sheet_port, heat, evap))
            if release + smoke_test > 0:
                smoke.append((sheet_port, (release + smoke_test) * 1e-6))
        if self.smoke:
            self.air.smoke_sources(smoke)
        self.air.advance(dt, fan, flux)
        air = self.air.read()
        self.ambient = air["mean_C"]
        # Room vapor datum is 22 C liquid. Combustion table gives sensible heat
        # after cooling to vapor at 22 C, so explicitly add that vapor enthalpy.
        self.joules += dt * (
            W.sum() + LV * fire["water_kg_s"].sum() + state["appliance_input_W"]
        )
        self.water += dt * (fire["water_kg_s"].sum() + evap + food_evap)
        self.methane += dt * fire["fuel_kg_s"].sum()
        self.co2 += dt * fire["co2_kg_s"].sum()
        self.elapsed += dt
        aerosol = self.air.aerosol()
        t = self.sheet.T
        return dict(
            **state,
            **air,
            **aerosol,
            **(deck.last if deck is not None else {}),
            gas_W=0.0 if self.induction else float(W.sum()),
            induction_W=float(W.sum()) if self.induction else 0.0,
            to_tray_W=float(captured.sum()),
            sheet_mean_C=float(t.mean()),
            sheet_hot_C=float(t.max()),
            sheet_min_C=float(t.min()),
            inside=bool(inside),
            fuel_g=self.methane * 1000,
            co2_g=self.co2 * 1000,
            oil_mg=self.sheet.oil_mg,
            total_energy_error_J=float(
                self.sheet.stored()
                + (deck.stored() if deck is not None else 0.0)
                + state["stored_J"]
                + 1000 * air["energy_in_kJ"]
                + air["energy_residual_J"]
                - self.joules
            ),
            total_water_error_g=float(
                air["water_residual_g"] + air["vapor_in_g"] - self.water * 1000
            ),
            smoke_error_mg=aerosol["emitted_mg"]
            - aerosol["extracted_mg"]
            - aerosol["suspended_mg"],
        )
