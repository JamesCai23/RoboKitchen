"""Private robot initial conditions. Called before the workspace is opened."""

import math


def setup(app, spec, env=None):
    from scipy.spatial.transform import Rotation

    from robokitchen.backends.isaacsim.arm import ArmKitchen

    station = spec["scene"] != "scenes/kitchen_01/scene.usda"
    if env is not None and station != bool(getattr(env, "independent", False)):
        env.subscription = None
        env.rgb.detach(env.rp)
        env.rp.destroy()
        env.sim.detach_stage()
        env.ctx.close_stage()
        env = None
    if station:
        from robokitchen.backends.isaacsim.galley import Station

        if env is None:
            env = Station(app, spec)
        else:
            env.subscription = None
            env.configure(spec)
            env.reset()
        env.initialize()
        return env
    heading = spec.get("heading_rad", math.pi)
    if env is None:
        env = ArmKitchen(
            app, parking=spec["parking_m"], heading=heading, layout=spec.get("food")
        )
    else:
        env.subscription = None
        env.food = None
        env.microphone = None
        env.layout = spec.get("food")
        env.heading = heading
        env.origin = Rotation.from_rotvec([0, 0, heading]).as_matrix()
        env.parking = spec["parking_m"]
        env.reset()
    # Batch judges read the active definition in both engine paths.
    env.spec = spec
    if "opening_deg" in spec:
        env.live.set("freezer", spec["freezer_deg"] / 101)
        env.open_fixture(spec["opening_deg"])
        env.live.free_door("freezer")
        for _ in range(10):
            env.step(3)
    else:
        env.settle_tote()
    if "running_tap" in spec:
        env.live.set("tap", spec["running_tap"])
        for _ in range(18):
            env.step(3)
    # Expose passive physical valves. Leaving the viewer spring engaged silently
    # returns knobs to zero whenever the hand lets go.
    for d, _ in env.live.valves.values():
        d.GetStiffnessAttr().Set(0.0)
        d.GetDampingAttr().Set(0.055)
        d.CreateTargetVelocityAttr(0.0)
    if env.live.goal:
        raise RuntimeError("Reset left a door drive active")
    env.step(3)
    return env
