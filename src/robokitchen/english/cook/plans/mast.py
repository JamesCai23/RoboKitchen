"""Observe prepared loads and served dishes from the native mobile camera."""
import math
import numpy as np

# Degrees in world coordinates. The mast's local optical frame is unchanged.
ROUTES={
    '06C2':[(-1.08,-.558,-66.),(.48,-.558,-66.)],
    '09C2':[(-1.49,-.64,60.),(.09,-.76,-57.)],
    '10C5':[(1.75,-.988,156.),(1.51,-2.068,264.)],
}


def targets(key):
    waypoints=ROUTES[key]
    for a,b in zip(waypoints,waypoints[1:]):
        n=max(20,math.ceil(math.dist(a[:2],b[:2])/.008),math.ceil(abs(a[2]-b[2])/1.35))
        for j in range(1,n+1):
            v=j/n
            u=v**3*(10.+v*(-15.+6.*v))
            yield tuple(s+u*(d-s) for s,d in zip(a,b))


def parking(key):
    x,y,d=ROUTES[key][0]
    return dict(parking_m=[x,y,0.],heading_rad=math.radians(d))


def approach(t):
    """Only after tray delivery and door closure, using the ordinary base servos."""
    from ..serving_view import local_target
    k=t.k
    home=ROUTES[t.key][0]
    joints=k.joints[-3:]
    if tuple(j['name'] for j in joints)!=('base_x','base_y','base_yaw'):
        raise RuntimeError('unexpected planar controls')
    if np.linalg.norm(local_target(k,home))>.00001:
        raise RuntimeError('unexpected oven parking')
    if t.plan.oven.grip is not None or t.row['oven']['door']>.04 or t.row['oven']['dial']>.04:
        raise RuntimeError('oven approach requires a released tray and a closed, powered-off oven')
    if t.row['contacts_Ns'].get('ENDish/ENMix',0.)<=1.e-9:
        return dict(attempted=False,settled=False,reason='no measured serving support')
    increments=np.asarray([j['increment'] for j in joints])
    last=np.asarray(t.row['q'][-3:])
    started=t.row['t']
    for world in targets(t.key):
        goal=local_target(k,world)
        if np.any(abs(goal-last)>increments+1.e-7):
            raise RuntimeError('base command exceeds per-tick limit')
        for drive,value in zip(k.drives[-3:],(*goal[:2],math.degrees(goal[2])),strict=True):
            drive.Set(float(value))
        t.base_target=goal
        t.mast_last=False
        t.tick('observe_served_dish')
        last=goal
    for _ in range(24):
        t.mast_last=False
        t.tick('serving_base_settle')
    t.mast_last=False
    t.capture('service_mast','plate')
    delta=np.asarray(t.row['q'][-3:])-last
    return dict(attempted=True,settled=bool(np.linalg.norm(delta[:2])<.03 and abs(delta[2])<.05),
                started_s=started,arrival_s=t.row['t'],target_xy_yaw=last.tolist(),error_xy_yaw=delta.tolist())
