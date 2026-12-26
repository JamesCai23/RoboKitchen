"""Geometry and signal primitives for independent operation replay.

Every contact is read from the original PhysX pair, before normalization. These
helpers do not read the action phase, target, controller status or reward.
"""
from math import dist, acos, degrees, sqrt
from .scoring import number, vector, require, contacts
from .offsets import anchored, rotation_ok


def impulse(r, a, b):
    c = r["contacts_Ns"]
    return c.get(a + "/" + b, c.get(b + "/" + a, 0.))


def contact(r, a, b=None):
    if b is not None:
        return impulse(r, a, b) >= 1e-6
    return any(v >= 1e-6 and a in k.split("/") for k, v in r["contacts_Ns"].items())


def supported(rows, a, b=None, hz=20):
    """No unobserved support interval as long as 200 ms, including either end."""
    count = 0
    if not rows:
        return False
    for r in rows:
        count = 0 if contact(r, a, b) else count + 1
        if count >= round(.2*hz):
            return False
    return count < len(rows)


def applied(r):
    load = r.get("load")
    return load.get("items", [load]) if load else []


def gripped(r, actor):
    return any(f["body"] == actor and f["peak_N"] > .01 for f in applied(r))


def xyz(r, actor):
    return r["xyz_m"][actor]


def local(r, actor, frame):
    R = r["rot"][frame]
    d = [x-y for x, y in zip(xyz(r, actor), xyz(r, frame))]
    return tuple(sum(v*w[i] for v, w in zip(d, R)) for i in range(3))


def point(r, actor, offset):
    R = r["rot"][actor]
    return tuple(x+sum(v*w for v, w in zip(axis, offset)) for x, axis in zip(xyz(r, actor), R))


def inclination(r, actor):
    return degrees(acos(max(-1., min(1., r["rot"][actor][2][2]))))


def rotation_travel(a, b):
    """Angle between two local-to-world matrices, insensitive to the hinge axis."""
    return degrees(acos(max(-1., min(1., (sum(x*y for u,v in zip(a,b)
                                             for x,y in zip(u,v))-1.)/2.))))


def first(rows, predicate, start=0):
    return next((i for i in range(start, len(rows)) if predicate(rows[i])), len(rows))


def elapsed(rows, index):
    return rows[index]["time_s"] if index < len(rows) else None


def longest(rows, predicate):
    start = None
    best = 0.
    for r in rows:
        if predicate(r):
            if start is None:
                start = r["time_s"]
            best = max(best, r["time_s"]-start)
        else:
            start = None
    return best


def test(passed, **evidence):
    return dict(status="pass" if passed else "fail", **evidence)


def model(passed, reason, **evidence):
    return dict(status="partial" if passed else "fail", gap=reason, **evidence)


def absent(reason):
    return dict(status="missing", gap=reason)


def within(obj, width):
    return all(abs(x) <= limit for x, limit in zip(obj, width))


def peak_travel(rows, actor):
    reset = xyz(rows[0], actor)
    return max(dist(reset, xyz(r, actor)) for r in rows)


def zone_origin(key,r,body,name):
    """Use the centre of the physical receiver in its own local frame."""
    zones=r.get("policy_zones",r.get("zones",{}))
    dims=zones[name]
    declared=r.get("zones",{}).get(name)
    if isinstance(declared,dict) and declared.get("body")==body:
        require(vector(declared["offset_m"]),"zones:missing_offset")
        return declared["offset_m"]
    if body in ("Order0","Order1"):
        # Each pair of compartments shares one actor. The alias's signed
        # lateral offset determines the side, even after the dish turns.
        side=0.
        if key=="04E":side=-.07225 if name.endswith("_red") else .07225
        if key=="10P":side=-.06625 if name.endswith("_cucumber") else .06625
        if key=="05P":
            width=.0575 if "PrepStation" not in r["rot"] else .07225
            side=-width if name.endswith("_apple") else width
        if key=="05E" and "PrepStation" not in r["rot"]:return 0.,0.,.023
        return side,0.,dims[2]/2.+.004
    if key=="05M" and body in ("SlideBasket0","SlideBasket1") and name in ("lower","upper"):
        return -.066,0.,.095
    if key=="05P" and body=="ProduceDrawer":return 0.,0.,dims[2]/2.+.004
    height={"Colander":.037,"BoxA":.0365,"BoxB":.0365,"Rack0":.1555,"CornPlateA":.02475,
            "CornPlateB":.02475,"Comal":.02475,"EggHolder":.036,"HalfShelf":.189,
            "ChowderPot":.0575,"Serving0":.0395,"Serving1":.0395,"Serving2":.0395,
            "UpperGrid":.08,"Parcel1":.0275,"Parcel2":.0275,"Parcel3":.0275,"DeliveryTote":.112}
    if body in height:return 0.,0.,height[body]
    return local(r,name,body)


def zone_frames(key,rows):
    """A moving volume must rotate with its receiver, even at fixed radius."""
    a=rows[0]
    zones=a.get("policy_zones",a.get("zones",{}))
    roles={}
    for n in a["rot"]:
        names={a.get("aliases",{}).get(n)}|set(a.get("contact_aliases",{}).get(n,[]))
        for label in names.intersection(zones):
            roles[(n,label)]=zone_origin(key,a,n,label)
    bad=[]
    worst=0.
    for (body,label),offset in sorted(roles.items()):
        error=max(dist(point(r,body,offset),xyz(r,label)) for r in rows)
        worst=max(worst,error)
        if error>.001:bad.append(dict(body=body,role=label,peak_error_mm=error*1000.))
    return test(not bad,moving_receivers=len(roles),peak_error_mm=1000.*worst,mismatched=bad)


def history(key, rows):
    """Validate every measured body and load, including secondary grippers."""
    require(len(rows) >= 3, "trace:short")
    start = rows[0]
    actors = set(start["rot"])
    require(bool(actors), "trace:no_bodies")
    hz = min((10, 20), key=lambda h:abs(rows[1]["time_s"]-1/h))
    n_tail = (5 if key=="06M" else 1)*hz+1
    tail = rows[-n_tail:]
    supported_names = set()
    robot_contacts = {}
    cap_peak = net_mismatch = reported_error = 0.
    max_speed = max_excursion = 0.
    force_ok = held_ok = q_ok = time_ok = contact_ok = True
    shape = len(start["q"])
    for i, r in enumerate(rows):
        require(set(r["rot"]) == actors, "pose:changed_actors")
        require(all(rotation_ok(r["rot"][a]) and vector(xyz(r,a)) for a in actors),
                "pose:invalid_transform")
        anchored(key,r)
        require(all(r.get(n) == start.get(n) for n in
            ("aliases", "contact_aliases", "pieces", "policy_pieces", "policy_zones",
             "mass_g", "fresh_kg")), "inventory:changed")
        q = r["q"]
        q_ok &= (shape > 0 and shape == len(q)
                 and all(number(v) for v in (q.values() if isinstance(q,dict) else q)))
        time_ok &= (number(r["time_s"]) and number(r["sim_s"]) and
                    abs(r["time_s"]-i/hz) <= .0005 and
                    abs(r["sim_s"]-start["sim_s"]-r["time_s"]) <= .0005)
        contacts(r)
        c = r["contacts_Ns"]
        for pair,value in c.items():
            if value>1e-6 and actors.intersection(pair.split("/")) and any(
                    n.startswith(("robot_fr_", "robot_fl_", "robot_franka_", "robot_gripper"))
                    for n in pair.split("/")):
                robot_contacts[pair]=max(robot_contacts.get(pair,0.),value*hz)
        locations = r.get("contact_m",{})
        contact_ok &= (set(c) == set(locations) and all(vector(p) for p in locations.values())
                       and all(b + "/" + a not in c for a,b in (k.split("/") for k in c)))
        parts = applied(r)
        held = [p["body"] for p in parts]
        held_ok &= (set(held) <= actors and len(held) == len(set(held))
                    and sorted(r.get("held_all",[])) == sorted(held)
                    and (r["held"] in held+[r.get("aliases",{}).get(a,a) for a in held]
                         if held else r["held"] is None))
        require(number(r["drive_N"]), "force:drive_missing")
        force = sum(p["peak_N"] for p in parts)
        reported_error = max(reported_error,abs(force-r["drive_N"]))
        cap_peak = max(cap_peak,force)
        for p in parts:
            require(all(number(p[v]) for v in ("peak_N","mean_N","cap_N","work_J"))
                    and vector(p["net_N"]), "force:nonfinite")
            net = sqrt(sum(v*v for v in p["net_N"]))
            net_mismatch = max(net_mismatch, net-p["mean_N"], p["mean_N"]-p["peak_N"])
            force_ok &= (0 <= p["peak_N"] <= p["cap_N"]+1e-6 and
                         0 < p["cap_N"] <= 120. and ("payload_kg" not in p or
                         (number(p["payload_kg"]) and p["payload_kg"] >= 0.)))
            if p["peak_N"] > .01:
                supported_names.add(p["body"])
        if i:
            prev = rows[i-1]
            max_speed = max(max_speed,max(dist(xyz(prev,n),xyz(r,n))*hz for n in actors))
        if i >= len(rows)-n_tail:
            max_excursion = max(max_excursion,max(dist(xyz(rows[-1],n),xyz(r,n)) for n in actors))
    released = all(not applied(r) and not r["held"] and not r["held_all"] and
                   r["drive_N"] <= 1e-6 and not r.get("controls") for r in tail)
    stage = {
        "zone_frames":zone_frames(key,rows),
        "clock":test(time_ok, frames=len(rows), sample_hz=hz, duration_s=rows[-1]["time_s"]),
        "arm_clearance":test(not robot_contacts,peak_N=robot_contacts),
        "joint_stream":test(q_ok, joint_count=shape),
        "body_frames":test(True, bodies=len(actors), local_offsets=len(start.get("alias_offset_m",{}))),
        "contact_stream":test(contact_ok and any(r["contacts_Ns"] for r in rows)),
        "bounded_assist":test(bool(supported_names) and force_ok and reported_error < 1e-5
                              and cap_peak <= 120. and net_mismatch <= .0001,
                              actors=sorted(supported_names), peak_N=cap_peak,
                              net_force_error_N=net_mismatch, aggregate_error_N=reported_error),
        "held_consistent":test(held_ok),
        "continuity":test(max_speed <= 3.+1e-6, peak_m_s=max_speed),
        "release":test(len(tail) >= n_tail and released and max_excursion <= .006,
                       max_final_excursion_mm=1000.*max_excursion,
                       observed_tail_s=tail[-1]["time_s"]-tail[0]["time_s"])
    }
    return stage, hz, tail
