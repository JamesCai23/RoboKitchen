"""Private oven fixture and native appliance binding, read-only outside the USD session.

Geometry uses actual collider tops, not the old light position in rack_m.
Thermal feedback debits the Galley air/rack nodes on each measured sample.
The auxiliary plate is a dynamic 390 g baking dish supported by the fitted rack.
"""
from __future__ import annotations
import json
import os
import math
from pathlib import Path

import numpy as np
from .oven_stage import LOADS

from . import oven01,stack,mast
BLOCKED = oven01.BLOCKED
TRAY = 'ENMix'
SALMON_DWELL = 615.  # 10 min in band plus 15 s of control margin.
# rack collider, transfer bottom height, safe front hold distance from hinge,
# parking x, y, heading. 03–05 use the native oven test parking.
_SITES = {
    '03': ('Range/grate10',     .627, .315, -.31, -.73, math.pi),
    '04': ('DualFuel/Pin_424',  .534, .302, .636, -1.105, 0.),
    '05': ('range/p951',        .579, .302, .786, -.828, math.pi),
    '06': ('Range/Proxy166',    .542, .315, 1.44, -.558, math.pi/2),
    '07': ('Towers/Rack3',     1.188, .302, .25, 1.295, -math.pi/2),
    '08': ('Cooker/Plate_050',  .565, .315, .99, -.648, math.pi/2),
    '09': ('Cooker/Rack_shape', .562, .315, -1.25, -.76, math.pi/2),
    '10': ('DropIn/Round46',    .574, .315, 2.35, -.628, math.pi/2),
}


def parking(key):
    if key in mast.ROUTES:
        return mast.parking(key)
    if key=='01C3' and oven01.enabled():
        return dict(parking_m=[.08,-.82,0.],heading_rad=math.pi)
    if key[:2] not in _SITES:
        return {}
    x,y,heading = _SITES[key[:2]][-3:]
    if key=='04C5' and os.getenv('EN_TRAYBAKE')=='1' and os.getenv('EN_OVEN_TRANSFER_PROBE')!='1':
        heading=.16
    if key=='04C1' and os.getenv('EN_YORKSHIRE','0')=='1':
        # Rotate the parked base toward both prep stations. The native 82°
        # mast projection otherwise clips the oil and the mixing tool.
        heading=.24
    return dict(parking_m=[x,y,0.],heading_rad=heading)


def geometry(key, stage=None, *, extended=False):
    """Read joint axes and support heights directly from the selected frozen scene."""
    room = key[:2]
    if room == '01':
        return oven01.geometry(stage) if extended else dict(blocked=BLOCKED)
    from ....data import asset_path
    from pxr import Usd, UsdGeom, UsdPhysics as P
    scene = asset_path('scenes/kitchen_'+room+'/scene.usda')
    if stage is None:
        stage = Usd.Stage.Open(str(scene))
    fn = json.loads((scene.parent/'function.json').read_bytes())
    joints = json.loads((scene.parent/'interaction.json').read_bytes())['joints']
    rack, bottom, reach, *_ = _SITES[room]
    result = {'blocked':None, 'rack_path':'/World/'+rack, 'bottom_m':bottom, 'room':room}
    for label in ('oven','oven_dial'):
        name = fn[label]
        joint = next(j for j in joints if j['joint'].startswith('/World/'+name+'/'))
        p = stage.GetPrimAtPath(joint['joint'])
        if not p or not p.IsA(P.RevoluteJoint) or str(p.GetRelationship('physics:body1').GetTargets()[0])!='/World/'+name:
            raise ValueError(f'{key} invalid {label} joint')
        result[label] = name
        result[label+'_joint'] = dict(joint,axis=str(p.GetAttribute('physics:axis').Get()),
            anchor=list(p.GetAttribute('physics:localPos0').Get()),
            limits_deg=[float(p.GetAttribute('physics:'+s+'Limit').Get()) for s in ('lower','upper')])
    prim = stage.GetPrimAtPath(result['rack_path'])
    if not prim or not prim.HasAPI(P.CollisionAPI):
        raise ValueError(f'{key} unsupported rack')
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','guide','proxy'],False,True)
    b = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    c = (np.array(b.GetMin())+np.array(b.GetMax()))*.5
    j = result['oven_joint']
    hinge = np.array(j['anchor'])
    normal = np.cross(np.eye(3)['XYZ'.index(j['axis'])],[0.,0.,1.])*np.sign(j['target'])
    lateral = 1-int(np.argmax(np.abs(normal)))
    c[lateral] = hinge[lateral]
    c[2] = b.GetMax()[2]
    approach = hinge + normal*reach
    approach[2] = bottom
    result.update(rack_xyz=c.tolist(),outward=normal.tolist(),approach=approach.tolist())
    return result


class Oven:
    def __init__(self,spec,tray=TRAY):
        self.tray = tray
        self.spec = spec
        self.key = spec['id']
        self.transfer_probe=(os.getenv('EN_OVEN_TRANSFER_PROBE')=='1'
                             and spec.get('diagnostic') is True and spec.get('mode')=='oven'
                             and self.key not in ('01C3','04C1'))
        self.negative=(os.getenv('EN_NEGATIVE','') if spec.get('mode')=='oven' else '')
        if self.negative and (self.negative not in ('raw','burnt')
                or self.transfer_probe or (self.negative=='burnt' and self.key!='03C4')):
            raise ValueError('unsupported oven negative or incompatible probe')
        self.extended = self.key=='01C3' and oven01.enabled()
        self.adapter = None
        self.smoke = self.extended and not self.negative and os.getenv('EN_OVEN01_SMOKE','0')=='1'
        self.blocked = BLOCKED if self.key[:2]=='01' and not self.extended else None
        self.site = None
        self.dish_C = 22.
        self.goal = None
        self.command = None
        self.grip = None
        self.limits = [BLOCKED] if self.blocked else [
            'Ingredients enter in one dynamic baking dish. Scoring covers the appliance stage only.',
            'Door and dial are driven through their private joint targets. No robot arm execution.']

    def install(self,stage,*,usd_only=False):
        if self.blocked:
            return
        from pxr import UsdGeom, Gf
        if stage.GetEditTarget().GetLayer() != stage.GetSessionLayer():
            raise RuntimeError('an isolated USD session layer is required')
        self.site = geometry(self.key,stage,extended=self.extended)
        if self.extended:
            self.adapter = oven01.Extension(stage,self.site,usd_only)
        root = stage.GetPrimAtPath('/World/'+self.tray)
        surface = UsdGeom.Mesh(root.GetChild('surface'))
        if self.key not in LOADS and self.key!='03C4':
            surface.GetDisplayColorPrimvar().Set([Gf.Vec3f(.155,.20,.24)]*len(surface.GetPointsAttr().Get()))
        if not usd_only:
            from pxr import PhysxSchema as X
            rb = X.PhysxRigidBodyAPI.Apply(root)
            rb.CreateSleepThresholdAttr(0.)
            rb.CreateSolverPositionIterationCountAttr(18)
            rb.CreateSolverVelocityIterationCountAttr(5)

    def _dial(self,t,target):
        self.goal = target
        v = self.adapter or t.k.live
        m = v.model
        # Native Galley has an ambient leak of 8 W/K and a 2900 W element.
        level = 0. if target is None else float(np.clip(
            (8.*(target-22.) + 110.*(target-m.oven_C) + 6.*(target-m.rack_C))/2900.,0.,1.))
        if self.command is None or abs(self.command-level)>.003 or (level==0 and self.command>0):
            v.command(self.site['oven_dial'], level)
            self.command = level

    def respond(self,t,row):
        """Read the measured joint states, contact pulses and temperatures once per step."""
        if self.blocked:
            row['oven'] = {'blocked':self.blocked}
            row['heat_J'] = 0.
            return
        v = self.adapter or t.k.live
        if self.adapter:
            self.adapter.observe(row)
        m = v.model
        panel, knob = self.site['oven'], self.site['oven_dial']
        pos,rot = t.k.read(self.tray)
        rack = np.asarray(self.site['rack_xyz'])
        door = float(v.state[panel])
        dt = .05 if row['t'] else 0.
        contacts = {'/'.join(k):[float(j),p] for k,(j,p) in t.k.hits.items() if self.tray in k and j>1e-9}
        supported = _seated(self.site,pos,rot[2,2],contacts,self.tray)
        air,rack_T = float(m.oven_C),float(m.rack_C)
        dish = self.dish_C
        # Convection/radiation from the air and conduction through the rack
        # feed the baking dish. No contact or room geometry => no rack conduction.
        within = np.linalg.norm(pos-rack)<.15
        qa = _exposure(air,dish,.056)*dt if within else 0.
        dish_loss = 0. if within else _exposure(dish,22.,.056)*dt
        qr = 3.*(rack_T-dish)*dt if supported else 0.
        draw_air, draw_tray = qa, 0.
        energy = 0.
        escaped = dish_loss
        parts=t.plan.parts
        links,support,shade = stack.exchange(
            [p.name for p in parts],[p['xyz'] for p in row['pieces']],
            [p.C for p in parts],[p.radius for p in parts],[p.grams for p in parts],
            row['contacts_Ns'],dt)
        staged=self.key=='04C5' and hasattr(self,'grill_flux')
        if staged:
            links,support,shade,ir=self.grill_flux(row,dt,parts,door,supported,v)
            draw_air+=sum(ir)
        for i,(part,item) in enumerate(zip(parts,row['pieces'],strict=True)):
            xyz = item['xyz']
            touching = _touching(row['contacts_Ns'],part.name,self.tray)
            if support[i]:
                item['support'] = 'oven_tray'
                item['supported_by'] = support[i]
            inside = _inside(xyz,rack)
            absorbed=ir[i] if staged else 0.
            qair,qtray,loss,evap = _advance(part,air,dish,inside,touching,dt,links[i]+absorbed,shade[i])
            if staged:
                item['top_J']=absorbed
                energy+=absorbed
            if self.key=='10C5' and hasattr(part,'crust_vapor'):
                item.update(crust_vapor_g=part.crust_vapor,crumb_vapor_g=part.crumb_vapor)
            if getattr(part,'dry_surface',False):
                item.update(apple_vapor_g=part.apple_vapor,crumb_vapor_g=part.sand_vapor)
            escaped += loss
            draw_air += qair
            draw_tray += qtray
            energy += qair+qtray
            m.humidity_g += evap
            item.update(heat_J=qair+qtray+links[i]+absorbed,air_J=qair,tray_J=qtray,loss_J=loss,
                        food_contact_J=links[i],sheltered_m2=shade[i],
                        input_C=dish if touching else air if inside else None)
        self.dish_C += (qa+qr-draw_tray-dish_loss)/DISH_CAP
        m.oven_C -= draw_air/AIR_CAP
        m.rack_C -= qr/self.site.get('rack_capacity',RACK_CAP)
        cap,peak,force,torque = 0.,0.,[0.]*3,[0.]*3
        if self.grip is not None:
            grip = self.grip
            cap,peak = grip.cap,grip.peak
            force,torque = (grip.net/grip.n).tolist(),(grip.torque/grip.n).tolist()
            t.peak = max(t.peak,peak)
        row.update(heat_J=energy,oven_xyz=pos.tolist(),
                   oven=dict(door=door,dial=float(v.state[knob]),door_id=panel,dial_id=knob,
                             air0_C=air,rack0_C=rack_T,air_C=m.oven_C,rack_C=m.rack_C,
                             tray_C=self.dish_C,tray_nz=float(rot[2,2]),tray_contacts=contacts,
                             tray_seated=supported,oven_J=m.oven_J,ambient_loss_J=escaped,
                             tray_force_N=force,tray_peak_N=peak,tray_cap_N=cap,tray_moment_Nm=torque,
                             air_to_dish_J=qa,rack_to_dish_J=qr))
        self._dial(t,self.goal)

    def _open(self,t,opened):
        self._dial(t,None)
        v = self.adapter or t.k.live
        door = self.site['oven']
        t.until('element_off',lambda:v.state[self.site['oven_dial']]<.04,4.)
        v.command(door,float(opened))
        t.wait(1.,'open' if opened else 'close')
        t.until('door_settle',lambda:(v.state[door]>.98 if opened else v.state[door]<.04),5.)
        t.wait(.35,'door_settle')

    def _transfer(self,t,into):
        total_kg = .39+sum(p.grams for p in t.plan.parts)*.001
        radius = .111 if self.key[:2] in {'05','08','10'} else .122
        if self.key in LOADS:
            l = LOADS[self.key]
            radius = np.array([l.width,l.depth,0.])
        grip = TrayGrip(t,self.tray,total_kg,radius)
        origin = t.pos(self.tray) if into else t.pos(t.plan.plate)+[0.,0.,.0058]
        if max(p.height for p in t.plan.parts)>{'03':.087,'05':.102,'08':.118}.get(self.key[:2],.068):
            raise ValueError('parcel height exceeds checked oven aperture')
        # The whole tray passes over the folded door and under the lintel.
        # The food is never an actuator target.
        path = entry_path(self.site,origin) if into else exit_path(self.site,origin)
        self.grip = grip
        try:
            grip.move(t,path,'oven_load' if into else 'oven_unload')
        finally:
            self.grip = None
        t.wait(1.,'settle')

    def run(self,t):
        t.target = None
        if self.blocked:
            t.wait(1.,'thermal_extension_disabled')
            t.capture('thermal-extension-off','prep')
            return
        if self.smoke:
            return oven01.smoke(t,self)
        s = self.spec
        t.wait(1.,'start')
        t.capture('before-baking','prep')
        # Single physical carrier. Distinguish its contents and receiving surface.
        self._open(t,False)
        target = s['setpoint_C']
        self._dial(t,target)
        t.until('oven_preheat',lambda:(self.adapter or t.k.live).model.oven_C>=target-4.,680.)
        self._open(t,True)
        self._transfer(t,True)
        t.capture('loaded','oven')
        self._open(t,False)
        self._dial(t,target)
        if self.transfer_probe:
            t.wait(45.,'closed_transfer_probe')
            self._open(t,True)
            t.capture('transfer-probe','oven')
            self._transfer(t,False)
            self._open(t,False)
            t.wait(1.25,'rest')
            if self.key in mast.ROUTES:
                self.observation=mast.approach(t)
            t.capture('probe-landed','plate')
            return
        if self.negative=='raw':
            # Preserve prep, preheat, loaded door, measured service and test.
            # Shorten the loaded heating interval alone for 03C4.
            t.wait(45.,'oven_cook')
            self._open(t,True)
            t.capture('baked','oven')
            self._transfer(t,False)
            self._open(t,False)
            t.wait(1.25,'rest')
            if self.key in mast.ROUTES:
                self.observation=mast.approach(t)
            t.capture('served','plate')
            return
        t.wait(float(s['duration_s'])/s['batches'],'oven_cook')
        hold=LOADS[self.key].dwell+1. if self.key in LOADS else None
        if self.key=='03C5':
            from .bake_window import goal
            hold=goal(self.key)
        if hold is not None and t.plan.exposure.best<hold:
            # When the door opens the native chamber cools. Do not count
            # that time as qualified exposure. Stop on failed rack contact.
            for _ in range(20*420):
                if t.plan.exposure.best>=hold or not t.row['oven']['tray_seated']:
                    break
                t.tick('recover_oven_temperature')
        if self.key=='03C4':
            for _ in range(20*420):
                if t.plan.baked_s>=SALMON_DWELL or not t.row['oven']['tray_seated']:
                    break
                t.tick('recover_oven_temperature')
        if self.negative=='burnt':
            # Keep normal in-band roasting first, then leave the element on.
            # The native 265 C cutoff and the unmodified food model still apply.
            self._dial(t,260.)
            for _ in range(20*2700):
                if min(p.brown for p in t.plan.parts)>=.85 or not t.row['oven']['tray_seated']:
                    break
                t.tick('oven_overrun')
        if self.key=='09C5':
            self._dial(t,None)
            t.until('cool_in_closed_oven',lambda:max(max(p.C,p.core) for p in t.plan.parts)<=40.,3600.)
        self._open(t,True)
        t.capture('baked','oven')
        self._transfer(t,False)
        self._open(t,False)
        t.wait(1.25,'rest')
        if self.key in mast.ROUTES:
            self.observation=mast.approach(t)
        if self.key in LOADS and LOADS[self.key].rest:
            t.capture('start-cooling','plate')
            t.wait(LOADS[self.key].rest,'cool_in_tin')
        t.capture('served','plate')


# Galley capacities in J/K. The auxiliary dish is 390 g of ceramic.
AIR_CAP, RACK_CAP, DISH_CAP = 3100.,640.,390.*.85
CP, LATENT = 3.32,2257.  # J/(g K), J/g


def _seated(site,pos,nz,contacts,tray=TRAY):
    c = site['rack_xyz']
    if abs(pos[0]-c[0])>.055 or abs(pos[1]-c[1])>.055 or abs(pos[2]-c[2]-.005)>.009 or nz<.97:
        return False
    for names,(impulse,point) in contacts.items():
        if site.get('room')=='01' and set(names.split('/'))!={tray,oven01.SHEET}:
            continue
        if tray not in names.split('/') or impulse<=0 or point is None:
            continue
        if abs(point[2]-c[2])<.0038 and max(abs(point[i]-c[i]) for i in range(2))<.17:
            return True
    return False


def _touching(impulses,name,tray=TRAY):
    return impulses.get('/'.join(sorted((name,tray))),0.)>1e-9


def _inside(xyz,c):
    return abs(xyz[0]-c[0])<.17 and abs(xyz[1]-c[1])<.17 and -.003<xyz[2]-c[2]<.123


def _exposure(a,b,area):
    return area*(11.*(a-b)+.87*5.67e-8*((a+273.15)**4-(b+273.15)**4))


def _advance(p,air,tray,inside,touch,dt,food_J=0.,covered_m2=0.):
    area = math.pi*p.radius**2
    sides = 2.*math.pi*p.radius*p.height
    capacity = p.grams*CP
    qa = _exposure(air,p.C,max(0.,area-covered_m2)+.6*sides)*dt if inside else 0.
    qt = (tray-p.C)*area*105.*dt if touch else 0.
    loss = 0. if inside else _exposure(p.C,22.,area+sides)*dt
    # Two nodes exchange heat across a half thickness with a food-like
    # conductivity. Evaporation consumes the surface energy above boiling.
    p.received += qa+qt+food_J
    if getattr(p,'group',None)=='dimpled_bread' and hasattr(p,'crust_vapor'):
        from . import focaccia
        evap=focaccia.advance(p,qa+food_J,qt,loss,dt,capacity,LATENT)
    elif getattr(p,'dry_surface',False):
        from . import crumble
        evap=crumble.advance(p,qa+food_J,qt,loss,dt,capacity,LATENT)
    else:
        link = (p.C-p.core)*2.*area*.49*dt/max(.001,.25*p.height)
        p.C += (qa+qt+food_J-link-loss)/(.4*capacity)
        p.core += link/(.6*capacity)
        evap = min(max(0.,p.C-100.)*.4*capacity/LATENT,max(0.,.24*p.grams-p.vapor))
        p.C -= evap*LATENT/(.4*capacity)
    p.vapor += evap
    p.set_frac += (1-p.set_frac)*(-math.expm1(-dt*.00055*max(0.,p.core-60.)))
    p.brown += (1-p.brown)*(-math.expm1(-dt*.00015*max(0.,p.C-120.)))
    return qa,qt,loss,evap


def _aisle(site,origin,slots):
    room = site['room']
    z = 1.292 if room=='07' else 1.164
    x,y = origin[:2]
    ax,ay = site['approach'][:2]
    path = [(x,y)]
    if room in {'01','03','04','05'}:
        path.append((ax,y))
    elif room=='06':
        path.append((x,ay))
    elif room=='07':
        path.extend([(x,1.77),(ax,1.77)])
    elif room=='10' and y<-1:
        path.extend([(.908,y),(.908,ay)])
    else:
        path.append((x,ay))
    path.append((ax,ay))
    return [slots+[px,py,z] for px,py in path]


class TrayGrip:
    """Four bounded loads on the tray rim. Commanding ingredient bodies is forbidden."""
    ids = ()

    def __init__(self,t,tray_name,total_kg,radius):
        import carb
        from pxr import PhysicsSchemaTools
        self.carb = carb
        self.k = t.k
        self.tray = tray_name
        self.uid = PhysicsSchemaTools.sdfPathToInt('/World/'+tray_name)
        self.kg = float(total_kg)
        self.cap = min(112.,20.*total_kg)
        if self.kg<=0 or self.kg*9.81>=self.cap:
            raise ValueError('loaded baking tray exceeds fixture capacity')
        self.offset = np.array([[-1.,-1.,0.],[-1.,1.,0.],[1.,1.,0.],[1.,-1.,0.]])*(.60*radius)
        self.goal,rot = self.k.read(self.tray)
        self.last = self.goal+self.offset@rot.T
        self.reset()

    def reset(self):
        self.peak = 0.
        self.net = np.zeros(3)
        self.torque = np.zeros(3)
        self.n = 0

    def __call__(self):
        p,r = self.k.read(self.tray)
        sites = p+self.offset@r.T
        vel = (sites-self.last)*(60.*self.k.substeps)
        self.last = sites
        # Limit feedback gains on heavy loads. Gravity support uses gross mass,
        # while the effectively moving tray can momentarily lose its payload.
        m = min(1.12,self.kg)
        forces = .25*m*(215.*(self.goal+self.offset-sites)-23.*vel)
        forces[:,2] += .25*self.kg*9.81
        norm = float(np.linalg.norm(forces,axis=1).sum())
        forces *= min(1.,self.cap/max(norm,1.e-10))
        self.peak = max(self.peak,min(norm,self.cap))
        self.net += forces.sum(0)
        self.torque += np.cross(sites-p,forces).sum(0)
        self.n += 1
        for q,f in zip(sites,forces):
            self.k.sim.apply_force_at_pos(self.k.sid,self.uid,
                self.carb.Float3(*f),self.carb.Float3(*q),'Force')

    def move(self,t,path,phase):
        start = np.array(self.goal)
        for end in map(np.asarray,path):
            distance = np.linalg.norm(end-start)
            if distance<1e-5:
                continue
            # Minimum-jerk transit with peak speed <= 0.30 m/s and
            # acceleration <= 0.65 m/s². Slow down near touchdown.
            n = math.ceil(20.*max(.75,6.3*distance,3.*math.sqrt(distance)))
            for j in range(1,n+1):
                u = j/n
                self.goal = start+(end-start)*(u**3*(10.+u*(-15.+6.*u)))
                t.tick(phase,self)
            start = end
        for _ in range(14):
            t.tick('tray_settle',self)


def exit_path(site,landing):
    """Ordered world-space targets for a loaded dish starting on the open rack."""
    landing = np.asarray(landing,dtype=float)
    outside = np.asarray(site['approach'])
    above = np.asarray(site['rack_xyz'])
    above[2] = outside[2]
    return [above,outside,*reversed(_aisle(site,landing,np.zeros(3))),landing]


def entry_path(site,source):
    rack = np.asarray(site['rack_xyz'])+[0.,0.,.0058]
    return [*reversed(exit_path(site,source)[:-1]),rack]


def score(spec,meta,rows):
    if spec['id']=='04C5' and meta.get('variant')=='staged-traybake-1':
        from .traybake_eval import judge
        return judge(spec,meta,rows)
    if spec['id']=='04C1' and meta.get('variant')=='yorkshire-meter-1':
        from .pudding_eval import judge
        return judge(spec,meta,rows)
    from .oven_eval import score as evaluate
    result,negative=evaluate(spec,meta,rows)
    if meta.get('transfer_probe') or spec.get('diagnostic') is True:
        result.update(success=False,appliance_stage=False)
        if meta.get('transfer_probe'):
            required=('native_joints','clock','energy','cold_start','bound','continuous',
                      'off_while_open','preheat','open_load','closed_bake','open_unload',
                      'release','loaded_tray','delivered','stable','all_carried')
            ok=all(result.get('checks',{}).get(k,False) for k in required)
            result.update(transfer_probe=True,scope='ineligible 45 s closed-door oven transfer probe',
                          transfer_mechanics_ok=bool(ok and result.get('loaded_closed_s',0.)>=44.9))
    return result,negative
