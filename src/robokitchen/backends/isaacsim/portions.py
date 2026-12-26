"""USD session bodies whose support and energy exchange follow live contacts."""

from types import SimpleNamespace

import numpy as np
from pxr import Gf, PhysxSchema, UsdGeom, Vt
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from robokitchen.behaviors.appliances.portions import Portion, validate_portions
from robokitchen.data import asset_path

from .room import pose


class PortionSet:
    def __init__(self, room, items):
        import json

        self.room = room
        self.parts = {}
        self.supports = {}
        self.by_body = {}
        validate_portions(items)
        for item in items:
            key, kind, site = item["id"], item["kind"], item["support"]
            folder = asset_path("assets/portions/" + kind)
            profile = json.loads((folder / "properties.json").read_bytes())
            height = profile["height_m"]
            xy = item["xy_m"]
            if site in room.vessels:
                v = room.vessels[site]
                if np.linalg.norm(xy) >= v["radius_m"]:
                    raise ValueError(f"{key} starts beyond {site}")
                p, r = pose(room.prim(site))
                p += r @ np.array([*xy, v["floor_m"]])
            elif site in room.fn["stations"]:
                p = np.array(room.fn["stations"][site]) + [*xy, 0.0]
                r = np.eye(3)
            else:
                raise ValueError(f"unknown support {site}")
            p += r[:, 2] * (height / 2 + 0.001)
            body = "portion_" + key
            if room.prim(body):
                raise ValueError(f"occupied prim {body}")
            node = UsdGeom.Xform.Define(room.stage, "/World/" + body)
            prim = node.GetPrim()
            prim.GetReferences().AddReference(str(folder / "model.usdc"))
            node.AddTranslateOp().Set(Gf.Vec3d(*p.tolist()))
            rot = Rotation.from_matrix(r) * Rotation.from_euler(
                "z", item.get("yaw_rad", 0.0)
            )
            x, y, z, w = rot.as_quat().tolist()
            node.AddOrientOp().Set(Gf.Quatf(w, x, y, z))
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
            rb = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            rb.CreateSleepThresholdAttr(0.0)
            rb.CreateSolverPositionIterationCountAttr(16)
            mesh = UsdGeom.Mesh(prim.GetChild("surface"))
            raw = np.array(mesh.GetDisplayColorAttr().Get(), dtype=np.float32)
            pts = np.array(mesh.GetPointsAttr().Get())
            food = Portion(profile, item.get("temperature_C", 22))
            room.model.portions[key] = food
            room.pans[body] = SimpleNamespace(
                xyz=pts,
                material_tree=cKDTree(pts),
                T=np.full(len(pts), food.core),
                h=0.009,
            )
            self.parts[key] = SimpleNamespace(
                body=body,
                kind=kind,
                height=height,
                mesh=mesh,
                raw=raw,
                food=food,
                weight=np.clip(0.5 + pts[:, 2] / height, 0, 1),
                contacts=[],
            )
            self.by_body[body] = key

    def measure(self, read, pans):
        self.supports = {}
        for obj in self.parts.values():
            obj.contacts.clear()
        # PhysX can report a speculative pair within the contact margin.
        # A zero-impulse near miss carries neither the food nor its heat.
        for (a, b), (impulse, _) in self.room.k.hits.items():
            if impulse <= 0.0:
                continue
            if a in self.by_body:
                self.parts[self.by_body[a]].contacts.append(b)
            if b in self.by_body:
                self.parts[self.by_body[b]].contacts.append(a)
        for key, obj in self.parts.items():
            obj.p, obj.r = read(obj.body)
            for name in obj.contacts:
                if name not in pans:
                    continue
                p, r = pans[name]
                v = self.room.vessels[name]
                delta = r.T @ (obj.p - p)
                # Reject reports from the outer hull and underside. A tipped
                # pan can still conduct heat after it loses burner coupling.
                if (
                    -0.002 < delta[2] - v["floor_m"] < obj.height + 0.009
                    and np.linalg.norm(delta[:2]) < v["radius_m"] + 0.002
                ):
                    self.supports[key] = (name, float(obj.r[:, 2] @ r[:, 2]))
                    break
        return self.supports

    def state(self):
        rows = {}
        for key, obj in self.parts.items():
            f = obj.food
            rows[key] = {
                "kind": obj.kind,
                "body": obj.body,
                "xyz_m": obj.p.tolist(),
                "on": self.supports.get(key, (None,))[0],
                "contacts": sorted(obj.contacts),
                "normal_z": float(obj.r[2, 2]),
                "core_C": f.core,
                "surface_C": f.surface,
                "moisture_g": f.water_g,
                "soft": f.soft,
                "brown": f.brown,
                "char": f.char,
                "dwell_s": f.seconds,
                "received_J": f.received,
                "face_C": f.faces.copy(),
                "set_fraction": f.set_fraction.copy(),
                "face_brown": f.sear.copy(),
                "face_s": f.face_s.copy(),
            }
        return rows

    def publish(self):
        for obj in self.parts.values():
            f = obj.food
            w = obj.weight
            T = f.faces[0] + w * (f.faces[1] - f.faces[0])
            self.room.pans[obj.body].T[:] = T
            browning = (f.sear[0] + w * (f.sear[1] - f.sear[0]))[:, None]
            scorch = (f.scorch[0] + w * (f.scorch[1] - f.scorch[0]))[:, None]
            cooked = (f.set_fraction[0] + w * (f.set_fraction[1] - f.set_fraction[0]))[
                :, None
            ]
            if obj.kind == "shrimp":
                # Pigment and opacity change throughout the original muscle pattern.
                grey = obj.raw.mean(axis=1, keepdims=True)
                raw = grey * [0.65, 0.68, 0.66] + obj.raw * 0.15
                rgb = raw * (1 - cooked) + cooked * obj.raw
            else:
                rgb = obj.raw * (1 - 0.2 * cooked) + cooked * [0.15, 0.095, 0.04]
            rgb = (rgb * (1 - 0.84 * browning) + browning * [0.156, 0.052, 0.009]) * (
                1 - 0.95 * scorch
            )
            obj.mesh.GetDisplayColorAttr().Set(
                Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(rgb, dtype="f"))
            )
