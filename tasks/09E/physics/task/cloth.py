"""Local grip and contact correction for the two compatible 09E sources."""
import numpy as np
from scipy.spatial.transform import Rotation
from task import plant, sensors
from task.scene import TOP, PAD, PATHS, REST, TIP, SUB, H, BASIN

class Plant(plant.Plant):
    def __init__(self, *args):
        super().__init__(*args)
        pad = self.stage.GetPrimAtPath(PATHS["pad"])
        linen = pad.GetChild("linen")
        self.kg = float(pad.GetAttribute("physics:mass").Get())
        self.size = (np.asarray(linen.GetAttribute("xformOp:scale").Get(), float)
                     * linen.GetAttribute("size").Get())
        # Native linen is one homogeneous block. Ixx = m (y² + z²) / 12.
        self.Ipad = self.kg * (self.size @ self.size - self.size**2) / 12
        self.press = 0.

    def valve_drive(self):
        if self.valve_target != 0.:
            return super().valve_drive()
        # The old closing command reversed every fetch and kept replenishing
        # the jet during wipe/release. Brake the real lever at the same point.
        arm = Rotation.from_quat(self.valve_pose[3:]).apply([-.018, .006, .080])
        tangent = np.cross([1., 0., 0.], arm)
        moment = float(np.clip(-.045*self.valve_angle - .0027*self.valve_speed, -.019, .019))
        force = moment*tangent/(tangent @ tangent)
        point = self.valve_pose[:3] + arm
        self.sim.apply_force_at_pos(self.sid, self.valve_key, self.f3(*force), self.f3(*point), "Force")
        self.valve_load = [point.tolist(), force.tolist(), moment]

    def pre(self, cmd):
        if cmd is None or cmd[0] != "pad":
            return super().pre(cmd)
        super().pre(None)  # same vessel, food, jet and absorbed stock reactions
        p, r = self.pose[2, :3], self.rot[2]
        v = plant.bound((cmd[1]-p)*8., .44)
        acc = plant.bound(38.*(v-self.vel[2]), 4.)
        f = self.kg*(acc+[0., 0., 9.81])
        f[2] += self.absorbed*plant.RHO*1e-6*9.81 - self.press
        f = plant.bound(f, 6.)
        # Bounded distributed clamp on the top fold. Cancel its moment arm.
        # H = 1/60 s. The former nominal roll inertia was 5.9 times too large.
        arm = r[:, 2]*(.5*self.size[2])
        err = Rotation.from_matrix(r.T).as_rotvec()
        tau = r @ (self.Ipad * (r.T @ (360.*err - 34.*self.omega[2])))
        self.load(2, f, p+arm, "grip")
        self.couple(2, plant.bound(tau-np.cross(arm, f), .024), p+arm)

class Sound(sensors.Sound):
    """Retain the original friction and fluid sound, include pad landing impulses."""
    last_pad = 0.

    def block(self, rows):
        for i, row in enumerate(rows):
            impulse = H*row["pad_support_N"]
            onset = max(0., impulse-self.last_pad-.0015)
            if onset:
                self.emit(min(.12, 2*onset)*self.rings["soft"], i*(2400//len(rows)), row["pose"][2][:3])
            self.last_pad = impulse
        return super().block(rows)
