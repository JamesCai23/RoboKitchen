"""04C5. Cook the potatoes alone, stack on the counter, then grill the loaded dish.

EN_TRAYBAKE=1 selects this path. EN_TRAYBAKE_SMOKE=1 selects a nonqualifying
two-pass mechanical check. EN_NEGATIVE=raw reduces only the last heating hold
unless EN_TRAYBAKE_SHORT_POTATO=1 selects a short potato roast instead.
"""
from __future__ import annotations
from robokitchen.english.recipe_policy.review import _rules as _recipe_rules
import json,math,os
import numpy as np
from scipy.spatial.transform import Rotation
from ..wet.utensil import Guide
from . import traybake_physics as b,traybake_mesh as mesh
from . import oven_audio,pudding_scene,fillet_f
from .oven import Oven,TrayGrip,entry_path,exit_path,TRAY
from .oven_stage import inventory,LOADS
from .roasting import dish

# Independent staging saucers on Panel_40. ENDish receives only the cooked tray.
CREAM_AT=np.array([1.672,.109,.933])
RAW_AT=np.array([1.912,.109,.933])


class Broiler(Oven):
    def _dial(self,t,target):
        if target!='grill':
            return super()._dial(t,target)
        self.goal=target
        if self.command!=b.DIAL:
            t.k.live.command(self.site['oven_dial'],b.DIAL)
            self.command=b.DIAL

    def grill_flux(self,row,dt,parts,door,seated,v):
        xyz=[p['xyz'] for p in row['pieces']]
        q,self.support,shade=b.contact_graph(xyz,[p.C for p in parts],row['contacts_Ns'],dt)
        observed=dict(door=door,tray_seated=seated,dial=float(v.state[self.site['oven_dial']]))
        energy=float(v.model.oven_J)
        direct=b.radiant(dict(oven=observed,pieces=row['pieces']),self.site,
                         energy-getattr(self,'previous_J',energy),shade)
        self.previous_J=energy
        return q,self.support,shade,direct

    def carry(self,t,into,final):
        # Never compensate for a payload waiting on another dish.
        kg=.39+sum(p.grams for p in t.plan.parts[:12 if final else 8])*.001
        self.grip=TrayGrip(t,TRAY,kg,np.array([.108,.107,0.]))
        if into:
            path=entry_path(self.site,t.pos(TRAY))
        else:
            aim=t.pos(t.plan.plate)+[0.,0.,.0058] if final else t.plan.home
            path=exit_path(self.site,aim)
        try:self.grip.move(t,path,'oven_load' if into else 'oven_unload')
        finally:self.grip=None
        t.wait(1.,'rest_carrier')


class TrayBake:
    def __init__(self,spec):
        if spec['id']!='04C5':raise ValueError('04C5 only')
        self.spec=spec
        self.key=spec['id']
        self.rules=_recipe_rules()[self.key]
        self.oven=Broiler(spec)
        self.plate='ENDish'
        self.parts,self.slots=b.layout()
        self.tools=[TRAY,b.PAD,b.CREAM,b.RAW]
        self.grasp=None
        self.smoke=os.getenv('EN_TRAYBAKE_SMOKE')=='1'
        if self.smoke and self.oven.negative:raise ValueError('diagnostic cannot be a negative')
        # Both switches are required for the alternate physical intervention.
        # Only a dwell target changes. No command, force, sensor or start state
        # is altered until the observed temperature-qualified dwell ends.
        raw=self.oven.negative=='raw'
        self.short_potato=raw and os.getenv('EN_TRAYBAKE_SHORT_POTATO')=='1'
        self.roast_s=45. if self.short_potato else b.ROAST
        self.grill_s=45. if raw and not self.short_potato else b.GRILL
        self.audio_sources=oven_audio.emit
        self.limits=[
            'Two oven stages only. The potatoes are supplied cut and oiled. Eight contact bodies carry paired slices.',
            'Two prepared portions of leek cream are cohesive solids held by a contact pad. This does not verify making the sauce or pouring liquid.',
            'Parboiling, drainage, halfway toss and final herb garnish remain unverified. One serving dish, no individual plating.',
            'The original door and dial are actuated. A 74% dial detent redirects a bounded share of measured Galley power onto exposed faces. This reduced grill is not native.',
            'Only the carrier and breakaway pickup tool receive bounded external action. No robot arm trajectory is implied.',
            'Heat, friction sound, doneness and colour are model estimates.']
        if self.smoke:self.limits.append('Abbreviated transfer diagnostic. No qualification.')

    def install(self,stage,k,usd_only=False):
        if stage.GetEditTarget().GetLayer()!=stage.GetSessionLayer():
            raise RuntimeError('04C5 fixtures require the private session')
        stations=k.live.fn['stations']
        self.home=np.asarray(stations['prep'])+[0.,0.,.006]
        self.service=np.asarray(stations['serve'])+[0.,0.,.006]
        dish(stage,TRAY,self.home,.108,.107,.035,.39,usd_only,self.key)
        dish(stage,self.plate,self.service,.125,.124,.009,.5,usd_only)
        dish(stage,b.CREAM,CREAM_AT,.105,.106,.014,.27,usd_only)
        dish(stage,b.RAW,RAW_AT,.105,.106,.014,.27,usd_only)
        pudding_scene.tool(stage,b.PAD,usd_only)
        self.oven.install(stage,usd_only=usd_only)
        self.meter=b.Meter(self.oven.site)
        for i,p in enumerate(self.parts):
            start=self.home+self.slots[i] if i<8 else (
                 (CREAM_AT if i<10 else RAW_AT)+[b.X[i%2],0.,p.height*.5+.0008])
            mesh.spawn(stage,p,i,start,usd_only)

    def respond(self,t,row):
        self.oven.respond(t,row)
        row['suction']=self.grasp
        row['charge_xyz']=CREAM_AT.tolist()
        row['raw_xyz']=RAW_AT.tolist()
        for i,(p,item) in enumerate(zip(self.parts,row['pieces'],strict=True)):
            item.update(C=p.C,core_C=p.core,set_frac=p.set_frac,brown=p.brown,vapor_g=p.vapor)
            if i>=10:
                p.opacity=p.set_frac
                fillet_f.advance(p,row,i,.05 if row['t'] else 0.)
        signals=self.meter.update(row,self.oven.support,[p['top_J'] for p in row['pieces']])
        row['signals']=row['food_signals']=signals

    def paint(self,t):
        for i,p in enumerate(self.parts):mesh.paint(p,i)
        return dict(food=[p.group for p in self.parts],oven_dish_C=self.oven.dish_C,
                    grill_s=self.meter.best,potato_s=self.meter.roast,
                    fish_surface_set=[p.shell_set for p in self.parts[10:]])

    def view(self,t,site,tag):
        aim=np.array(t.row[site+'_xyz'])
        if site=='oven':
            eye=aim+.54*np.array(self.oven.site['outward'])+[0.,0.,.132]
            fov=50.
        elif tag=='separate-charges':
            aim=(CREAM_AT+RAW_AT)*.5
            eye=aim+[.04,-.28,.462]
            fov=53.
        else:
            eye=aim+[.073,-.21,.355]
            fov=49.
        t.k.eye=eye
        d=aim-eye
        t.k.yaw=math.atan2(d[0],d[1])
        t.k.pitch=math.atan2(d[2],np.linalg.norm(d[:2]))
        t.k.fov=fov

    def assemble(self,t):
        """No suction before a measured mechanical press at the actual site."""
        from pxr import Usd,UsdPhysics as P,Gf
        pad=b.PAD
        home=t.pos(pad).copy()
        g=Guide(t,pad,.08,[0.,0.,.075],[.013,.013,.08],7.)
        g.stiff=True
        g.go(t,'pick_pad',home+[0.,0.,.171],np.eye(3))
        stage=t.k.stage
        for i in range(8,12):
            food=self.parts[i]
            name=food.name
            at=t.pos(name).copy()
            g.go(t,'align_charge',at+[0.,0.,.148],speed=.24)
            g.go(t,'load_pad',at+[0.,0.,.5*food.height-.0035],duration=.94)
            g.pause(t,'pad_contact',.30)
            if b.impulse(t.row,pad,name)<=1.e-6:
                g.go(t,'miss_retreat',at+[0.,0.,.14])
                return False
            a,ra=t.k.read(pad)
            x,rb=t.k.read(name)
            offset=np.array(a)-x
            q=Rotation.from_matrix(ra.T@rb).as_quat()
            with Usd.EditContext(stage,stage.GetSessionLayer()):
                joint=P.FixedJoint.Define(stage,f'/World/ENChargeSeal{i}')
                joint.CreateBody0Rel().SetTargets(['/World/'+pad])
                joint.CreateBody1Rel().SetTargets(['/World/'+name])
                joint.CreateLocalPos0Attr(Gf.Vec3f(*map(float,ra.T@(x-a))))
                joint.CreateLocalRot0Attr(Gf.Quatf(float(q[3]),Gf.Vec3f(*map(float,q[:3]))))
                joint.CreateBreakForceAttr(5.)
                joint.CreateBreakTorqueAttr(.23)
                joint.CreateCollisionEnabledAttr(False)
            self.grasp=name
            g.payload=food.grams*.001
            g.go(t,'raise_charge',at+[0.,0.,.153],duration=1.24)
            tray,r=t.k.read(TRAY)
            dest=tray+r@self.slots[i]+offset
            g.go(t,'carry_charge',dest+[0.,0.,.127],speed=.218)
            g.go(t,'rest_charge',dest+[0.,0.,.0014],duration=1.10)
            g.pause(t,'lower_charge',.22)
            with Usd.EditContext(stage,stage.GetSessionLayer()):
                stage.RemovePrim(joint.GetPath())
            self.grasp=None
            g.payload=0.
            g.go(t,'release_charge',dest+[0.,0.,.142],duration=1.)
            if i in (9,11):t.capture('leeks-added' if i==9 else 'salmon-added','prep')
        g.go(t,'return_pad',home+[0.,0.,.168],speed=.29)
        g.go(t,'stow_pad',home)
        t.wait(.55,'release_pad')
        return True

    def run(self,t):
        o=self.oven
        t.target=None
        t.wait(1.,'start')
        t.capture('potatoes-only','prep')
        t.wait(.2,'staging')
        t.capture('separate-charges','charge')
        o._open(t,False)
        o._dial(t,200.)
        if self.smoke:
            t.wait(4.,'diagnostic_preheat')
        else:
            t.until('oven_preheat',lambda:t.k.live.model.oven_C>=196.,680.)
        o._open(t,True)
        o.carry(t,True,False)
        t.capture('potatoes-loaded','oven')
        o._open(t,False)
        o._dial(t,200.)
        if self.smoke:t.wait(5.,'diagnostic_roast')
        else:
            for _ in range(20*1720):
                if self.meter.roast>=self.roast_s or not t.row['oven']['tray_seated']:break
                t.tick('potato_roast')
        o._open(t,True)
        o.carry(t,False,False)
        o._open(t,False)
        t.capture('potatoes-roasted','prep')
        assembled=self.assemble(t)
        if not assembled or not all(o.support):
            t.wait(1.2,'unsupported_charge')
            t.capture('failed-load','prep')
            return
        o._open(t,True)
        o.carry(t,True,True)
        t.capture('second-load','oven')
        o._open(t,False)
        o._dial(t,'grill')
        seconds=5. if self.smoke else self.grill_s
        t.wait(seconds,'overhead_heat')
        o._open(t,True)
        t.capture('grilled','oven')
        o.carry(t,False,True)
        o._open(t,False)
        t.wait(2.,'released')
        t.capture('served','plate')

    def measurements(self,t):
        served=bool(t.row['signals']['served_fraction'])
        info=inventory(self.spec,self.rules,self.parts,served)
        info.update(task_id=self.key,variant=b.VARIANT,recipe_url=self.spec['source']['url'],
                    tools=self.tools,assisted_bodies=[TRAY,b.PAD],native_oven=self.oven.site,
                    material_audio=oven_audio.VERSION,qualified_exposure_s=self.meter.roast,
                    grill_qualified_s=self.meter.best,direct_radiation_J=self.meter.total_J,
                    first_fish_entry_s=self.meter.first_fish,oven_entries=self.meter.rack_entries,
                    reference_frames_s=list(LOADS[self.key].frames),
                    reference_observation='Potatoes roast alone. Creamed leeks are poured over, then two fillets grill on top.',
                    inventory_scope='Potato, leek and salmon charges staged separately. Proportional water tracers estimate losses.',
                    cavity_extension='Measured 74% knob detent, exposed-area fraction of electric input, 0.18 upper bound.',
                    diagnostic=self.smoke,eligible_for_batch_success=False,
                    terminal_core_C=[p.core for p in self.parts],
                    terminal_surface_C=[p.C for p in self.parts])
        if self.oven.negative:
            info.update(negative_control=self.oven.negative,
                        physical_intervention='short_potato' if self.short_potato else 'short_grill')
        info.update(requested_roast_s=self.roast_s,requested_grill_s=self.grill_s)
        return info
