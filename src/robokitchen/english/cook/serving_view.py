"""Observe the side counter after releasing the serving tray in room 07.

Mast extrinsics are fixed on the base. Set the native planar joint targets,
advance physics, and keep measured odometry distinct from each command.
"""
import math
import numpy as np

HOME = (0., 1.245, -134.)
SIDE_X = .52
SIDE_DEG = -42.


def route():
    def ramp(n):
        for i in range(1, n+1):
            u = i/n
            yield u*u*(3.-2.*u)
    x,y,a = HOME
    for f in ramp(62):
        yield 'view_turn', (x,y,a+(SIDE_DEG-a)*f)
    for f in ramp(52):
        yield 'view_approach', (x+(SIDE_X-x)*f,y,SIDE_DEG)


def local_target(k, world):
    x,y,angle=world
    odom=k.origin.T @ (np.array([x,y,0.])-k.parking)
    return np.array([odom[0],odom[1],math.radians(angle)-k.heading])


def approach(t):
    if t.key!='07C1' or getattr(t.plan,'tray_grip',None) is not None:
        raise RuntimeError('service view requires a released 07C1 tray')
    return drive_to_view(t,HOME,route())


def drive_to_view(t,home,commands,tag='service_mast',site='plate'):
    k=t.k
    axes=('base_x','base_y','base_yaw')
    joints=k.joints[-3:]
    if tuple(j['name'] for j in joints)!=axes or np.linalg.norm(local_target(k,home))>1.e-5:
        raise RuntimeError('changed parking or planar control contract')
    steps=np.array([j['increment'] for j in joints])
    prev=np.array(t.row['q'][-3:])
    for phase,world in commands:
        target=local_target(k,world)
        if np.any(np.abs(target-prev)>steps+1.e-7):
            raise RuntimeError('planar target increment out of bounds')
        for drive,value in zip(k.drives[-3:],(target[0],target[1],math.degrees(target[2])),strict=True):
            drive.Set(float(value))
        t.base_target=target
        t.mast_last=False
        t.tick(phase)
        prev=target
    for _ in range(24):
        t.mast_last=False
        t.tick('view_settle')
    t.mast_last=False
    t.capture(tag,site)
    err=np.asarray(t.row['q'][-3:])-target
    if np.linalg.norm(err[:2])>.03 or abs(err[2])>.05:
        raise RuntimeError(f'base did not settle at the observation station: {err.tolist()}')
