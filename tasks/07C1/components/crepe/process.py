"""Conservative transfer, spring scale, pan enthalpy, and appliance control."""
import math
import numpy as np
from .design import *
from .material import Sheet
from . import contact,hydro,wipe
from .mixing import Egg,BowlMaterial,lot

class Process:
    def __init__(self,bodies):
        self.b=bodies; self.t=0.
        self.eggs=[Egg(0),Egg(1)]
        self.slurry=BowlMaterial()
        self.left={k:v[0] for k,v in LOTS.items()}
        self.bowl={k:0. for k in LOTS if k!='FryingOil'}
        self.flight=[];self.spill={k:0. for k in [*LOTS,'Ladle']}
        self.ladle=self.picked=self.oil=self.paper_oil=self.oil_in_food=0.
        self.film=wipe.Film()
        self.oil_contact=None
        self.wipe_travel=self.whisk_travel=self.mix=0.
        self.sheet=Sheet(); self.pan_temp=AMBIENT
        self.first_contact=None
        self.scale=0.;self.scale_n=0.;self.scale_g=None
        self.temp_paper=AMBIENT;self.temp_blade=AMBIENT;self.heat=0.;self.from_pan=0.
        self.act={}; self.signal={};self.normal_prev={}
        self.event=[]
        self.mass_at_pick={};self.watt_seconds=0.;self.last_grip=False
        self.displaced=self.wet_peak=0.
        self.wet_min=1.
        self.first_wet=self.pick_step=None
        self.strikes=[];self.taps=[];self.rim_min=None
        self.shell_force=0.
        self.dial=self.second_dial=0.
        self.fields=None
        self.vacuum=False
        self.last_dir=0.
        self.plate_site=PLATE.copy()
        self.touch_point=self.b['Bowl'].p.copy()
        self.flow_point=self.touch_point.copy()
        self.paper_pan_N=0.

    @property
    def bowl_mass(self):return sum(self.bowl.values())
    def depth(self):
        # Integrate over the actual inner bowl above the 3 mm base.
        vol=sum(g/(LOTS[k][1] if k!='Flour' else .70) for k,g in self.bowl.items())*1e-6
        vol=(1-self.mix)*vol+self.mix*self.bowl_mass/1.055*1e-6
        return hydro.depth(vol+self.displaced)

    def outlet(self,key):
        o=self.b[key];r,h=(.042,hydro.H) if key=='Ladle' else (LOTS[key][2],HEIGHT[key])
        c,s=math.cos(o.a),math.sin(o.a)
        # Open ingredient cups discharge at the lower of their two rim points.
        # A left pour must mirror the local rim, not the cup translational velocity.
        sign = -1. if key != "Ladle" and s < 0. else 1.
        r *= sign
        return o.p+np.array([c*r+s*h,0,-s*r+c*h]),o.v+np.array([sign*.045,0,-.06])

    def transfer(self,dt):
        for egg in self.eggs:egg.advance(self,dt)
        for name,available in [*self.left.items(),('Ladle',self.ladle)]:
            if available<=0 or name=='Eggs':continue
            o=self.b[name]
            # The ladle has a separate scoop and loading process.
            inclination = o.a if name == 'Ladle' else abs(o.a)
            if inclination<.56:continue
            dest=self.b['Pan'] if name in ('Ladle','FryingOil') else self.b['Bowl']
            p,v=self.outlet(name)
            capacity=LOTS[name][0] if name in LOTS else 62.
            # Gravity-dependent outflow with a dry angle of repose for flour/salt.
            head=max(0.,math.sin(min(1.57,inclination)-(.55 if name in ('Salt','Flour') else .36)))
            flow=min(available,dt*capacity*1.52*head)
            if not flow:continue
            if name=='Ladle':self.ladle-=flow
            else:self.left[name]-=flow
            self.flight.append([name,flow,p,v])
        flying=[]
        for key,g,p,v in self.flight:
            v[2]-=9.81*dt;p+=dt*v
            into_pan=key in ('FryingOil','Ladle')
            dest=self.b['Pan' if into_pan else 'Bowl']
            dx=p[0]-dest.p[0]
            level=(dest.p[2]+(.004-dx*math.tan(dest.a) if into_pan else .003+self.depth()))
            if key.startswith('Yolk'):level+=.013
            if p[2]>level:
                flying.append([key,g,p,v]);continue
            r=math.hypot(dx,p[1]-dest.p[1])
            if r>(R_PAN if into_pan else .109):
                self.spill[lot(key)]+=g
                if key.startswith('Yolk'):
                    egg=self.eggs[int(key[-1])]
                    egg.state='spilled'
                    egg.spilled_position=p.copy()
                    egg.blob=0.
                continue
            self.flow_point=p.copy()
            self.signal['flow']+=g*.001*abs(v[2])/dt
            if key=='Ladle':
                if self.first_contact is None:
                    self.first_contact=self.t;self.event.append(('first_batter_pan',self.t))
                # Oil enters the first skin at the actual pan footprint below.
                self.sheet.deposit(g,dx,0.,self.pan_temp)
            elif key=='FryingOil':
                self.film.add(g,dx,p[1]-dest.p[1])
                self.oil+=g
            else:
                self.bowl[lot(key)]+=g
                self.slurry.add(self,key,g,p[:2]-dest.p[:2])
        self.flight=flying

    def before(self,dt):
        self.signal={'crack':0.,'whisk':0.,'wipe':0.,'flow':0.,'tap':0.,'sizzle':0.,'plate':0.,'turn':0.}
        p,w,l,b,pa,bl=[self.b[n] for n in ('Pan','Whisk','Ladle','Bowl','Paper','Turner')]
        self.transfer(dt)
        level=b.p[2]+.003+self.depth()
        self.slurry.motion(self,w,b,level,dt)
        self.whisk_travel=self.slurry.distance
        self.mix=1-math.exp(-.92*self.slurry.shear)
        buoyancy=0.
        self.pick_step=None
        self.displaced=0.
        if self.mix>.88 and not any(e.blob for e in self.eggs) and np.linalg.norm(l.p[:2]-b.p[:2])<.095:
            buoyancy=hydro.exchange(self,dt)
            if buoyancy:self.flow_point=l.p.copy()
        # Broad phase only. The returning step resolves pressure, slip and wet area.
        self.film.last=None
        near=self.oil>0 and np.linalg.norm(pa.p[:2]-p.p[:2])<.16
        self.pad_state=(wipe.pose(p,pa),pa.v.copy()) if near else None
        self.temp_paper+=dt*(AMBIENT-self.temp_paper)*.014
        if self.sheet.gripped:
            self.temp_blade+=dt*.13*(self.sheet.temp.mean()-self.temp_blade)
        self.temp_blade+=dt*.012*(AMBIENT-self.temp_blade)
        # Correct for a raised or offset pan over the induction zone.
        # Preserve the selected thermostat and the actual distance law.
        # The second in-room field has a lower nameplate rating.
        self.heat=0.
        for setting,(site,limit) in zip((self.dial,self.second_dial),self.fields):
            if setting<=0:continue
            distance=np.linalg.norm(p.p[:2]-site[:2])
            if distance>.128 or p.p[2]<site[2]-.02:continue
            coupling=math.exp(-(distance/.12)**2-max(0,p.p[2]-site[2])/.032)
            self.heat+=coupling*max(0.,min(limit*setting,(190-self.pan_temp)*44))
        self.watt_seconds+=dt*self.heat
        self.pan_temp+=dt*(self.heat-2.1*(self.pan_temp-AMBIENT))/(.52*790)
        self.scale_n=max(0.,SCALE_K*(BOWL[2]-b.p[2]))
        scale_force=self.scale_n-36*b.v[2]-buoyancy
        b.force((0,0,scale_force-self.bowl_mass*.00981))
        self.scale=(self.scale_n/9.81-BOWL_TARE)*1000
        for key,o in self.b.items():
            if key=='Bowl':continue
            # Return the food load to each body. Robot and support reactions
            # are determined by the same PhysX step that advances the arms.
            extra=self.left.get(key,0)*.00981
            if key=='Pan':extra=(self.sheet.stat[15] if self.sheet.yawless else self.sheet.load[0])+self.oil*.00981-self.sheet.stat[1]
            if key=='Turner':extra=self.sheet.stat[10]
            if key=='Ladle':extra=self.ladle*.00981-buoyancy
            if key=='Paper':extra=self.paper_oil*.00981
            xload=self.sheet.stat[9] if key=='Turner' else (self.sheet.stat[12] if key=='Pan' else 0.)
            # Gravity and actual material reactions only. No hand servo.
            if xload or extra:o.force((-xload,0,-extra))
        contact.reaction(self,l,b,dt,scale_force-self.bowl_mass*.00981)

    def after(self,dt):
        self.t+=dt
        p,bl=self.b['Pan'],self.b['Turner']
        if self.pad_state is not None:self.film.advance(self,*self.pad_state,dt)
        self.sheet.mechanics(dt,p,bl,self.vacuum,'robot',self.oil)
        self.oil_contact=None
        if self.oil>0. and self.sheet.mass_in:
            self.oil_contact=self.film.wick_into_batter(self.sheet,self.pan_temp)
            if self.oil_contact is not None:
                self.oil=self.oil_contact['remaining_g']
                self.oil_in_food=self.sheet.oil_g
        if self.sheet.gripped!=self.last_grip:
            self.event.append(('acquire' if self.sheet.gripped else 'drop',self.t))
            self.last_grip=self.sheet.gripped
        # Dissipative soft contact landing and edge engagement excite the audio model.
        normal=self.sheet.load[1]
        self.signal['plate']=max(0.,normal-self.normal_prev.get('plate',0))
        self.normal_prev['plate']=normal
        self.signal['turn']=max(0.,self.sheet.load[2]-self.normal_prev.get('grip',0))
        self.normal_prev['grip']=self.sheet.load[2]
        self.signal['sizzle']=self.sheet.sizzle*float(np.mean(self.sheet.supports==1)) if self.sheet.sizzle else self.sheet.sizzle
        self.signal['peel']=self.sheet.stat[2]

    def observation(self):
        sh=self.sheet
        geom=sh.geometry()[1] if sh.mass_in else None
        x_span=float(np.ptp(sh.x)); y_span=float(np.ptp(geom[:,:,1])) if geom is not None else 0.
        plate_r=float(np.max(np.linalg.norm(geom[:,:,:2]-PLATE[:2],axis=2))) if geom is not None else 0.
        return dict(eggs=[e.log(self) for e in self.eggs],whisk=self.slurry.log(),contact=sh.contact_record(),ladle_wall_impacts=self.taps,ladle_wall_min_gap_m=self.rim_min,
            pickup=self.pick_step,wet_head_range_m=[self.wet_min,self.wet_peak] if self.first_wet else None,
            bowl_origin_m=self.b['Bowl'].p.tolist(),ladle_pose_xza=[*self.b['Ladle'].p[[0,2]],self.b['Ladle'].a],
            served_span_xy_m=[x_span,y_span],arc_to_projected_ratio=x_span/max(.0001,2*sh.radius),
            sheet_midline_relief_m=float(np.ptp(sh.z)),max_plate_radius_m=plate_r,t=self.t,Tpan_C=self.pan_temp,induction_W=self.heat,burner_J=self.watt_seconds,
            left_g=self.left,bowl_lots_g=self.bowl,bowl_g=self.bowl_mass,spring_scale_net_g=self.scale,
            ladle_g=self.ladle,picked_g=self.picked,portion_lots_g=self.mass_at_pick,mixed_fraction=self.mix,
            whisk_travel_m=self.whisk_travel,pan_oil_g=self.oil,paper_gained_g=self.paper_oil,
            paper_C=self.temp_paper,wipe_contact=self.film.last,wipe_work_J=self.film.rub_J,
            pan_to_paper_J=self.film.conduct_J,film_balance_g=float(self.film.g.sum()-self.oil),
            wipe_travel_m=self.wipe_travel,food_oil_g=self.oil_in_food,airborne_g=sum(q[1] for q in self.flight),
            spill_g=self.spill,film_input_g=sh.mass_in,film_g=sh.mass,thermal=sh.heat_record(),vapour_g=sh.vapour,
            face_contact_s=sh.face_s.tolist(),surface_C=sh.temp.mean(axis=(1,2)).tolist(),
            brown=sh.brown.mean(axis=(1,2)).tolist(),gel=float(sh.gel.mean()),radius_m=sh.radius,
            supported_by_pan=float((sh.supports==1).mean()),supported_by_plate=float((sh.supports==2).mean()),
            gripped=sh.gripped,gripped_once=sh.grasped_once,support_N=sh.load.tolist(),
            max_sheet_speed_m_s=float(sh.stat[16]),sheet_centre_xz_m=[sh.x[sh.n//2],sh.z[sh.n//2]],
            scale_deflection_m=self.scale_n/SCALE_K,external=self.act,excitation=self.signal,
            pan_pose_xza=[*self.b['Pan'].p[[0,2]],self.b['Pan'].a],
            turner_pose_xza=[*self.b['Turner'].p[[0,2]],self.b['Turner'].a])
