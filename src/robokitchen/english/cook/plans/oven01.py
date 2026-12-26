"""Opt-in thermal extension for kitchen 01's existing mechanical oven.

The door, thermostat shaft, sliding rack and loose sheet are native USD bodies.
There is no native energy binding for this oven. This module adds a private
control and thermal adapter. It reads measured poses, never target angles, for
the energy input. It cannot be used to certify upstream brownie preparation.
"""
from __future__ import annotations
import math
import os
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation

PANEL,KNOB,RACK,SHEET = "oven","oven_dial","oven_rack","sheet"
WATCH = (PANEL,KNOB,RACK,SHEET)
MODE = 'native-01-thermal-extension-1'
PREP = [-1.483,-1.418,.910]
SERVE = [-1.770,-1.418,.910]
BLOCKED = ('Kitchen 01 has native oven hardware but no native thermal binding. '
           'EN_OVEN01=1 enables the private measured-joint thermal extension.')


def enabled():
    return os.getenv('EN_OVEN01','0')=='1'


def geometry(stage=None):
    from pxr import Usd,UsdGeom as G,UsdPhysics as P
    from ....data import asset_path
    from ....scenes.kitchen.live import pose
    if stage is None:
        stage = Usd.Stage.Open(str(asset_path('scenes/kitchen_01/scene.usda')))
    site = dict(room='01',blocked=None,thermal_extension=MODE,
                oven=PANEL,oven_dial=KNOB,rack_path='/World/sheet/panel_1533')
    capacity = 0.
    for name in WATCH:
        body = stage.GetPrimAtPath('/World/'+name)
        if not body or not body.HasAPI(P.RigidBodyAPI):
            raise ValueError('missing original rigid body '+name)
        pos,rot = pose(body)
        site[name+'_rest'] = dict(xyz_m=pos.tolist(),quat=Rotation.from_matrix(rot).as_quat().tolist())
        if name in (SHEET,RACK):
            # Use the authored sheet specific heat. Assume the same steel
            # heat capacity for the 1 kg rack in thermal contact with it.
            steel = stage.GetPrimAtPath('/World/sheet').GetAttribute('thermal:specificHeatJkgK').Get()
            capacity += float(P.MassAPI(body).GetMassAttr().Get())*float(steel)
        if name==SHEET:
            site.update(sheet_emissivity=float(body.GetAttribute('thermal:emissivity').Get()),
                        sheet_air_WK=float(body.GetAttribute('thermal:airConductanceWK').Get()))
            continue
        j = body.GetChild('joint')
        joint = P.PrismaticJoint if name==RACK else P.RevoluteJoint
        if not j or not j.IsA(joint) or list(j.GetRelationship('physics:body1').GetTargets())!=[body.GetPath()]:
            raise ValueError('missing original joint '+name)
        axis = str(j.GetAttribute('physics:axis').Get())
        limits = [float(j.GetAttribute('physics:'+s+'Limit').Get()) for s in ('lower','upper')]
        direction = rot[:, 'XYZ'.index(axis)]
        info = dict(joint=str(j.GetPath()),axis='XYZ'[int(abs(direction).argmax())],
                    local_axis=axis,world_axis=direction.tolist(),
                    anchor=list(j.GetAttribute('physics:localPos0').Get()),target=limits[1])
        info['limits_m' if name==RACK else 'limits_deg'] = limits
        site[name+'_joint'] = info
    if (site['oven_joint']['limits_deg']!=[0.,90.] or site['oven_dial_joint']['limits_deg']!=[0.,145.]
            or abs(site['oven_joint']['world_axis'][1]-1.)>1.e-6):
        raise ValueError('unsupported joint configuration')
    support = stage.GetPrimAtPath(site['rack_path'])
    if not support or not support.HasAPI(P.CollisionAPI):
        raise ValueError('native sheet lacks its support collider')
    cache = G.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy','guide'],False,True)
    bounds = cache.ComputeWorldBound(support).ComputeAlignedRange()
    centre = (np.array(bounds.GetMin())+np.array(bounds.GetMax()))/2
    centre[2] = bounds.GetMax()[2]
    site.update(rack_xyz=centre.tolist(),outward=[1.,0.,0.],approach=[-.919,float(centre[1]),.604],
                bottom_m=.604,rack_capacity=capacity,prep=PREP,serve=SERVE)
    return site


def angle(site,name,quat):
    a = Rotation.from_quat(site[name+'_rest']['quat'])
    b = Rotation.from_quat(quat)
    j = site[name+'_joint']
    relative = (a.inv()*b).as_rotvec(degrees=True)
    return float(np.clip(relative['XYZ'.index(j['local_axis'])]/j['target'],0.,1.))


class Extension:
    def __init__(self,stage,site,usd_only):
        from pxr import UsdPhysics as P
        self.site = site
        self.model = SimpleNamespace(oven_C=22.,rack_C=22.,oven_J=0.,humidity_g=0.)
        self.state = {PANEL:0., KNOB:0.}
        self.drives = {}
        self.requested = dict(self.state)
        for name in (PANEL, KNOB):
            joint = stage.GetPrimAtPath(site[name+'_joint']['joint'])
            driver = P.DriveAPI.Get(joint,'angular')
            if not driver:
                raise ValueError('native joint missing angular drive')
            self.drives[name] = driver
            # Session-only actuator gains. Retain the original physical
            # counterweight springs, joint limits and maximum torque.
            driver.GetStiffnessAttr().Set(45. if name==PANEL else 1.35)
            driver.GetDampingAttr().Set(1.8 if name==PANEL else .082)
            driver.GetTargetPositionAttr().Set(0.)
        if not usd_only:
            from pxr import PhysxSchema as X
            for name in (SHEET,RACK):
                root = stage.GetPrimAtPath('/World/'+name)
                X.PhysxContactReportAPI.Apply(root).CreateThresholdAttr(0.)
                X.PhysxRigidBodyAPI.Apply(root).CreateSleepThresholdAttr(0.)

    def command(self,name,level):
        if name not in self.drives or not 0.<=level<=1.:
            raise ValueError('invalid oven command')
        self.requested[name] = float(level)
        self._servo(name)

    def _servo(self,name):
        j = self.site[name+'_joint']
        actual = self.state[name]
        step = .075 if name==PANEL else .24
        level = float(np.clip(self.requested[name],actual-step,actual+step))
        self.drives[name].GetTargetPositionAttr().Set(j['target']*level)

    def observe(self,row):
        for name in self.drives:
            self.state[name] = angle(self.site,name,row['tools'][name]['quat'])
            self._servo(name)
        door,dial = self.state[PANEL],self.state[KNOB]
        dt = .05 if row['t'] else 0.
        m = self.model
        air,rack = m.oven_C,m.rack_C
        power = 2900.*max(0.,dial-.025)/.975 if door<=.1 and air<265. else 0.
        room = dt*(8.+125.*door)*(air-22.)
        convection = self.site['sheet_air_WK']*(air-rack)
        radiation = self.site['sheet_emissivity']*5.67e-8*.28*((air+273.15)**4-(rack+273.15)**4)
        to_rack = dt*(convection+radiation)
        m.oven_J += dt*power
        m.oven_C += (dt*power-room-to_rack)/3100.
        m.rack_C += to_rack/self.site['rack_capacity']
        row['chamber'] = dict(model=MODE,element_W=power,loss_J=room,air_to_metal_J=to_rack,
            physical_door_deg=90.*door,physical_dial_deg=145.*dial,
            rack_sheet_contact_Ns=row['contacts_Ns'].get('oven_rack/sheet',0.))


def audit(row,last,site):
    """Reconstruct both angles and the metal, air and leakage changes from the trace."""
    o,c = row['oven'],row['chamber']
    door,dial = (angle(site,k,row['tools'][k]['quat']) for k in (PANEL,KNOB))
    match = lambda a,b: math.isclose(a,b,abs_tol=1.e-6,rel_tol=1.e-7)
    if not (c.get('model')==MODE and match(door,o['door']) and match(dial,o['dial'])
            and match(c['physical_door_deg'],door*90.) and match(c['physical_dial_deg'],dial*145.)):
        return False
    if last is None:
        return o['oven_J']==0. and match(o['air0_C'],22.) and match(o['rack0_C'],22.)
    dt = row['t']-last['t']
    p = last['oven']
    a,b = p['air_C'],p['rack_C']
    incoming = o['oven_J']-p['oven_J']
    expected = 0. if door>.1 or a>=265. or dial<.025 else (dial-.025)*(2900./.975)
    delta_air = (o['air0_C']-a)*3100.
    delta_metal = (o['rack0_C']-b)*site['rack_capacity']
    radiation = .28*site['sheet_emissivity']*5.67e-8*((a+273.15)**4-(b+273.15)**4)
    return all([match(dt*expected,incoming),match(c['element_W'],expected),
                match(delta_metal,dt*(site['sheet_air_WK']*(a-b)+radiation)),
                match(c['air_to_metal_J'],delta_metal),match(c['loss_J'],dt*(a-22.)*(8.+125.*door)),
                match(incoming,delta_metal+delta_air+c['loss_J'])])


def smoke(t,oven):
    """Mechanical cycle with brief heating. This cannot qualify as a recipe run."""
    t.target = None
    t.wait(1.,'start')
    t.capture('cold-load','prep')
    oven._open(t,False)
    oven._dial(t,170.)
    t.wait(6.,'smoke_heat_empty')
    oven._open(t,True)
    oven._transfer(t,True)
    t.capture('smoke-loaded','oven')
    oven._open(t,False)
    oven._dial(t,170.)
    t.wait(12.,'smoke_heat_loaded')
    oven._open(t,True)
    oven._transfer(t,False)
    oven._open(t,False)
    t.wait(1.5,'rest')
    t.capture('smoke-unloaded','plate')
