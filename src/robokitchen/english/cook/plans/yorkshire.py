"""04C1 alternate worker controlled by EN_YORKSHIRE=1.

Short nonqualifying diagnostic: EN_YORKSHIRE_SMOKE=1. It skips the heat
cycle and ends at cold filling. Only the fleet may launch this worker.
"""
from __future__ import annotations
from robokitchen.english.recipe_policy.review import _rules as _recipe_rules
import json
import math
import os
import numpy as np
from scipy.spatial.transform import Rotation

from ..wet.utensil import Guide
from .oven import Oven,TrayGrip,entry_path,exit_path
from . import meter as m,pudding_scene as scene,pudding_audio,oven_audio
from .pudding_heat import Assembly


class Yorkshire:
    def __init__(self,spec):
        self.spec=spec
        self.key=spec['id']
        self.oven=Oven(spec)
        self.oven_sound=oven_audio.enabled(self.key)
        self.plate=m.PLATE
        self.parts=scene.parts()
        self.tools=[m.CARRIER,*m.TINS,*scene.PARK]
        self.process=None
        self.grip=None
        self.grasp=None
        self.births=[]
        self.rules=_recipe_rules()[self.key]
        self.smoke=not self.oven.negative and os.getenv('EN_YORKSHIRE_SMOKE','0')=='1'
        self.limits=[
            'Four cracked eggs and dry flour begin in separate bowl sectors. The measured milk supply carries the salt and pepper.',
            'Mixing uses bowl-relative whisk travel during measured base contact, with conservative sector exchange and shear breakup.',
            'Metered inversion valves replace free-pouring. Airborne charges use measured mouth velocities and gravity. Misses count as waste.',
            'Each valid charge levels within a physical mould. The new contact core remains rigid. Steam-driven rim inflation is a surface model.',
            'Oil shares the thermal node of each metal tin. No oil uptake, splashes, tearing, or resolved bubble nucleation.',
            'Vapour and whisk-motion source gains are estimates. No room or oven-door acoustic calibration.',
            'Service uses a breakaway contact pad. The carrier and implements alone receive external actuator forces.']
        if self.smoke:
            self.limits.append('Cold-fill diagnostic only. Full recipe and heat gates necessarily fail.')

    def install(self,stage,k,usd_only=False):
        scene.attach(stage,self,usd_only)
        self.process=Assembly(self.oven.site)

    def respond(self,t,row):
        from pxr import Usd
        v=t.k.live
        site=self.oven.site
        a=self.process
        o=dict(air0_C=float(v.model.oven_C),rack0_C=float(v.model.rack_C),
               door=float(v.state[site['oven']]),dial=float(v.state[site['oven_dial']]),
               door_id=site['oven'],dial_id=site['oven_dial'],oven_J=float(v.model.oven_J))
        g=self.grip
        if g is not None:
            row['fixture']=dict(body=m.CARRIER,force_N=g.net/g.n,moment_Nm=g.torque/g.n,
                                peak_N=g.peak,cap_N=g.cap)
            t.peak=max(t.peak,g.peak)
        row.update(oven=o,oven_xyz=np.asarray(row['tools'][m.CARRIER]['xyz_m']).tolist(),
                   jug_xyz=np.asarray(row['tools'][m.JUG]['xyz_m']).tolist(),
                   bowl_xyz=np.asarray(row['tools'][m.BOWL]['xyz_m']).tolist(),suction=self.grasp)
        tip=a.batch.signature
        incoming=a.draw
        sig,spawn=a.step(row)
        o.update(a.ledger())
        v.model.oven_C=a.air
        v.model.rack_C=a.metal
        self.oven.dish_C=a.tray
        for j,p in enumerate(self.parts[:2]):
            p.C=p.core=float(a.tin[j])
            if m.impulse(row,m.CARRIER,p.name)>1.e-9:
                row['pieces'][j]['support']='oven_tray'
        for j,p in enumerate(self.parts[2:]):
            i=a.batch.filled[j]
            food=a.food[i]
            v.model.humidity_g+=food.vapor-p.vapor
            p.C,p.core,p.vapor,p.brown,p.set_frac=food.C,food.core,food.vapor,food.brown,food.set_frac
            if m.impulse(row,m.name(i),m.TINS[i//4])>1.e-9:
                row['pieces'][j+2]['support']=i//4
        if tip!=a.batch.signature:
            with Usd.EditContext(t.k.stage,t.k.stage.GetSessionLayer()):
                scene.update_loads(self)
                for i in spawn:
                    pos=scene.deposit(t.k.stage,self,i,*m.well(row,i))
                    self.births.append(dict(t=row['t'],well=i,origin=pos))
        row.update(signals=sig,food_signals=sig,heat_J=a.draw-incoming,
                   dispensing=dict(cells_g=a.batch.cells.sum(0),lumps_g=a.batch.lumps.sum(),
                         reservoir_g={key:lot.copy() for key,lot in a.batch.stock.items()},
                         spilled_g=a.batch.waste.copy(),number=len(a.batch.events),
                         per_well_g=a.batch.wells.sum(1),landed=spawn))
        self.oven._dial(t,self.oven.goal)

    def audio_sources(self,t,row):
        added=pudding_audio.emit(t,row)
        if self.oven_sound:
            oven_audio.supplement(added,row['sound_inputs'],row,t.row,self.oven.site)
        return added

    def paint(self,t):
        scene.draw(self,t.row)
        b=self.process.batch
        return dict(tin_C=self.process.tin.copy(),filled=list(b.filled),
                    bowl_g=b.cells.sum(),mass_in_air_g=sum(p['g'].sum() for p in b.in_air))

    def view(self,t,site,tag):
        at=np.asarray(t.row[site+'_xyz'])
        if site=='oven':
            eye=at+.46*np.array(self.oven.site['outward'])+[0.,0.,.105]
        elif site in ('bowl','jug'):
            eye=at+[-.078,-.152,.351]
        else:
            eye=at+[-.149,-.095,.402]
        d=at-eye
        t.k.eye=eye
        t.k.yaw=math.atan2(d[0],d[1])
        t.k.pitch=math.atan2(d[2],np.linalg.norm(d[:2]))
        t.k.fov=52.

    def measurements(self,t):
        a=self.process
        inputs,outputs=a.fates(self.rules)
        return dict(task_id=self.key,variant='yorkshire-meter-1',smoke_only=self.smoke,
                    recipe_url=self.spec['source']['url'],tools=self.tools,negative_control=self.oven.negative,
                    material_audio=pudding_audio.WITH_OVEN if self.oven_sound else pudding_audio.VERSION,
                    assisted_bodies=[m.CARRIER,*scene.PARK],inputs=inputs,outputs=outputs,
                    initial_ingredient_g=m.INPUT,births=self.births,dispensing_events=a.batch.events,
                    contact_model='two separate tins, four open wells each, coupled only by contact',
                    declarative_checks=a.batch.checks(),carrier_rack_s=a.support_s,
                    in_band_s=a.longest,yield_count=len(a.food),
                    reference_frames_s=[15.7,42.,72.2,93.2,107.6,119.4])

    def transfer(self,t,into):
        a=self.process
        total=.390+.330+sum(a.oil)*.001+sum(p.grams for p in self.parts[2:])*.001
        g=TrayGrip(t,m.CARRIER,total,np.array([.156,.087,0.]))
        path=entry_path(self.oven.site,t.pos(m.CARRIER)) if into else exit_path(self.oven.site,scene.PREP)
        self.grip=g
        try:
            g.move(t,path,'insert_tins' if into else 'remove_tins')
        finally:
            self.grip=None
        t.wait(1.,'settle_tins')

    def run(self,t):
        t.target=None
        t.wait(1.,'settle')
        b=self.process.batch
        oven=self.oven
        if not self.smoke:
            oven._open(t,False)
            oven._dial(t,230.)
        dropper=Vessel(t,m.OIL)
        for i in range(8):
            dropper.dispense(m.well(t.row,i)[0]+[0.,0.,.102])
            if b.wells[i,3]<2.2:
                t.capture('missed-oil','prep')
                return
        dropper.stow()
        t.capture('oiled-wells','prep')
        if not self.smoke:
            t.until('preheat_empty',lambda:t.row['oven']['air_C']>=225.,650.)
            oven._open(t,True)
            self.transfer(t,True)
            t.capture('oven-empty-tins','oven')
            oven._open(t,False)
            oven._dial(t,230.)
        whisk(t,22.,15)
        t.capture('first-beat','bowl')
        milk=Vessel(t,m.MILK)
        for _ in range(4):
            milk.dispense(t.pos(m.BOWL)+[0.,0.,.145])
        milk.stow()
        t.capture('milk-in','bowl')
        whisk(t,24.,16)
        t.capture('smooth-batter','bowl')
        if not self.smoke:
            t.until('heat_oil',lambda:min(self.process.tin)>181. and self.process.air>=215.,650.)
            t.wait(1.5,'hot_oil_hold')
        bowl=Vessel(t,m.BOWL)
        bowl.dispense(t.pos(m.JUG)+[0.,0.,.207])
        bowl.stow()
        t.capture('transfer-jug','jug')
        if b.stock[m.JUG].sum()<530.:
            return
        if not self.smoke:
            oven._open(t,True)
            self.transfer(t,False)
            oven._open(t,False)
            oven._dial(t,230.)
        dispenser=Vessel(t,m.JUG)
        for i in range(8):
            dispenser.dispense(m.well(t.row,i)[0]+[0.,0.,.104])
            if i not in b.filled:
                t.capture('missed-batter','prep')
                return
        dispenser.stow()
        t.wait(.7,'settled_portions')
        t.capture('filled-wells','prep')
        if self.smoke:
            return
        oven._open(t,True)
        self.transfer(t,True)
        t.capture('oven-filled','oven')
        oven._open(t,False)
        oven._dial(t,230.)
        if oven.negative=='raw':
            t.wait(45.,'closed_bake')
        else:
            t.wait(1250.,'closed_bake')
            t.until('undisturbed_bake',lambda:self.process.longest>=1190.,340.)
        oven._open(t,True)
        t.capture('hot-rims','oven')
        self.transfer(t,False)
        oven._open(t,False)
        t.capture('baked-puddings','prep')
        unload(t)
        t.wait(2.5,'released')
        t.capture('served','plate')


class Vessel:
    def __init__(self,t,key):
        self.t=t
        self.key=key
        self.batch=t.plan.process.batch
        kg,r,h,_=scene.GEOM[key]
        self.h=h
        self.home=t.pos(key).copy()
        self.g=Guide(t,key,float(t.plan.masses[key].Get()),[0.,0.,.5*h],
                     [r*.86,r*.86,max(.5*h,.03)],18.)
        self.up=np.eye(3)
        self.down=Rotation.from_euler('x',180.,degrees=True).as_matrix()
        self.g.go(t,'lift_meter',self.home+[0.,0.,.255],self.up)

    def dispense(self,mouth):
        g=self.g
        t=self.t
        start=len(self.batch.events)
        q=mouth+[0.,0.,self.h]
        high=np.maximum(q,[q[0],q[1],1.207])
        g.go(t,'meter_above',high,self.up)
        g.pause(t,'charge_valve',.16)
        g.go(t,'invert_meter',q,self.down,duration=1.65)
        captured=False
        for _ in range(35):
            g.pause(t,'drain_meter',.05)
            g.mass=float(t.plan.masses[self.key].Get())
            if self.batch.in_air and not captured and t.row['t']-self.batch.in_air[0]['t']>.04:
                captured=True
                site={m.MILK:'bowl',m.BOWL:'jug'}.get(self.key,'prep')
                t.capture(f'{self.key}-pour{start:02d}',site)
            if len(self.batch.events)>start:
                break
        g.pause(t,'valve_rest',.22)
        g.go(t,'upright_meter',high,self.up,duration=1.62)

    def stow(self):
        self.g.go(self.t,'return_meter',self.home+[0.,0.,.255],self.up)
        self.g.go(self.t,'set_down_meter',self.home)
        self.t.wait(.6,'release_meter')


def whisk(t,seconds,cycles):
    name=m.WHISK
    home=t.pos(name).copy()
    g=Guide(t,name,.092,[0.,0.,.075],[.017,.017,.085],6.)
    g.go(t,'lift_whisk',home+[0.,0.,.182],np.eye(3))
    start=t.pos(m.BOWL)+[0.,0.,.145]
    g.go(t,'aim_whisk',start)
    g.go(t,'lower_whisk',start-[0.,0.,.138],duration=.77)
    for j in range(round(seconds*20)):
        u=(j+1)/(seconds*20.)
        angle=u*math.tau*cycles
        radius=.038*min(1.,u*12.,(1.-u)*12.)
        g.pos=t.pos(m.BOWL)+[radius*math.cos(angle),radius*math.sin(angle),.006]
        t.tick('whisk',g)
    g.go(t,'withdraw_whisk',start)
    g.go(t,'return_whisk',home+[0.,0.,.182])
    g.go(t,'place_whisk',home)
    t.wait(.55,'release_whisk')


def unload(t):
    """Lift by contact on a breakaway pad, never by forcing food."""
    from pxr import Usd,UsdPhysics as P,Gf
    plan=t.plan
    pad=m.PICK
    home=t.pos(pad).copy()
    g=Guide(t,pad,.08,[0.,0.,.075],[.013,.013,.08],6.)
    g.go(t,'pick_pad',home+[0.,0.,.197],np.eye(3))
    for j,i in enumerate(plan.process.batch.filled):
        name=m.name(i)
        at=t.pos(name)
        g.go(t,'align_pad',at+[0.,0.,.141])
        g.go(t,'press_pad',at+[0.,0.,.009],duration=.80)
        g.pause(t,'pad_contact',.28)
        if m.impulse(t.row,pad,name)<1.e-6:
            return
        stage=t.k.stage
        a,ra=t.k.read(pad)
        b,rb=t.k.read(name)
        q=Rotation.from_matrix(ra.T@rb).as_quat()
        with Usd.EditContext(stage,stage.GetSessionLayer()):
            joint=P.FixedJoint.Define(stage,'/World/ENPastrySeal%d'%i)
            joint.CreateBody0Rel().SetTargets(['/World/'+pad])
            joint.CreateBody1Rel().SetTargets(['/World/'+name])
            joint.CreateLocalPos0Attr(Gf.Vec3f(*map(float,ra.T@(b-a))))
            joint.CreateLocalRot0Attr(Gf.Quatf(float(q[3]),Gf.Vec3f(*map(float,q[:3]))))
            joint.CreateBreakForceAttr(4.)
            joint.CreateBreakTorqueAttr(.20)
            joint.CreateCollisionEnabledAttr(False)
        plan.grasp=name
        g.payload=plan.parts[j+2].grams*.001
        g.go(t,'raise_pudding',at+[0.,0.,.124])
        dest=t.pos(m.PLATE)+[.071*(2*(i//4)-1),0.,0.]+m.WELLS[i%4]
        g.go(t,'transfer_pudding',dest+[0.,0.,.124])
        g.go(t,'rest_pudding',dest+[0.,0.,.033])
        with Usd.EditContext(stage,stage.GetSessionLayer()):
            stage.RemovePrim(joint.GetPath())
        plan.grasp=None
        g.payload=0.
        g.go(t,'release_pudding',dest+[0.,0.,.130])
    g.go(t,'return_pad',home+[0.,0.,.197])
    g.go(t,'stow_pad',home)
    t.wait(.5,'release_pad')
