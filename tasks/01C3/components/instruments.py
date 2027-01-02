"""Quantities exported to the production judge, in SI except explicit suffixes."""
from collections import defaultdict
import numpy as np
import math

def _n(x):return int(np.count_nonzero(x))

class SearClock:
    """Measure the loaded sear separately from hot contact in the butter finish.

    No elapsed-time cutoff. A new butter lift from rest must coincide with a
    reduction in actual burner input. Alternatively a fresh arrival of butter
    in the skillet marks finishing. Earlier actions on cold/raw food do not arm
    a future transition. Loading through plating is always counted separately.
    """
    def __init__(self,n):
        self.all_ticks=np.zeros((n,2),np.int64)
        self.sear_ticks=np.zeros_like(self.all_ticks)
        self.finish_tick=None
        self.transition=None
        self.prev=None
        self.quiet=0
        self.tick=0

    def advance(self,tick,loads,pan_C,power_W,butter_position,butter_kg,core_set,brown):
        if tick!=self.tick+1:raise ValueError("non-consecutive skillet observation")
        self.tick=tick
        loads=np.asarray(loads)
        if loads.shape!=self.sear_ticks.shape or np.any(loads<0) or not np.isfinite(loads).all():
            raise ValueError("invalid per-animal face loads")
        pan_C=float(pan_C);power_W=float(power_W);butter_kg=float(butter_kg)
        p=np.asarray(butter_position,float)
        if p.shape!=(3,) or not np.isfinite(p).all() or not all(map(math.isfinite,(pan_C,power_W,butter_kg))):
            raise ValueError("missing pan or butter measurement")
        if self.prev is not None:
            prior,prior_power,prior_mass=self.prev
            dz=p[2]-prior[2]
            delta=float(np.linalg.norm(p-prior))
            # Resolve a fresh lift from support, above solver contact jitter.
            # A cup parked elsewhere or held in the air does not stay armed.
            lift=self.quiet>=2 and dz>.001 and prior_mass<=1.e-9
            reduced=prior_power>0. and power_W<.5*prior_power
            landed=prior_mass<=1.e-9 and butter_kg>1.e-9
            if (self.finish_tick is None and ((lift and reduced) or landed)
                    and pan_C>=90. and np.all(self.sear_ticks.sum(axis=1)>0)
                    and np.min(core_set)>.88 and np.min(brown)>0):
                self.finish_tick=int(tick)
                self.transition=dict(tick=int(tick),source='butter_arrival' if landed else 'butter_lift_with_power_drop',
                    cup_rise_m=float(dz),previous_W=prior_power,watts=power_W,
                    butter_in_pan_kg=butter_kg,minimum_core_set=float(np.min(core_set)),
                    minimum_browning=float(np.min(brown)))
            self.quiet=self.quiet+1 if delta<.00025 else 0
        self.prev=p.copy(),power_W,butter_kg
        hot=(loads.sum(axis=1)>0)&(pan_C>=90.)
        # A control on both faces is counted once for the dominant load.
        rows=np.nonzero(hot)[0]
        col=loads.argmax(axis=1)[rows]
        self.all_ticks[rows,col]+=1
        if self.finish_tick is None:self.sear_ticks[rows,col]+=1
        return hot


class Instrument:
    def __init__(self,s):
        self.sear_clock=SearClock(len(s.food.IDS))
        self.contact_ticks=self.sear_clock.all_ticks
        self.inverted=np.zeros(14,np.int64)
        self.hot_start=np.full(14,-1,np.int64)
        self.marination=np.zeros(14,np.int64)
        self.raw_batch=0
        self.soaking=np.zeros(14,bool)
        self.plate=np.zeros(14)
        self.clean=defaultdict(float)
        self.drain=0.
        self.in_oil_J=0.
        self.toss_J=0.
        self.lemon_N=self.fork_N=self.assist=0.
        self.hot_ids=set()
        self.stacked=set()
        self.line=0
        self.curl=np.zeros(14)
        self.fans=0
        self.opacity0=s.k.set[:,:,2].min(axis=1).copy()
        self.count=len(s.food.IDS)
    def articulation(self,s):
        local=s.rot[:,:-1].swapaxes(2,3)@s.rot[:,1:]
        self.curl=np.abs(np.arctan2(local[:,:,1,0],local[:,:,0,0]).sum(1))
        self.curl[self.curl<1.e-7]=0.
        # Five rigid fan sections of each terminal link. No detachable meshes
        # are counted from a rendered image. A pulled-apart joint disqualifies it.
        anchors=s.xyz[:,:-1]+np.einsum('ijkl,ijl->ijk',s.rot[:,:-1],np.diff(s.origins,axis=1))
        errs=np.linalg.norm(s.xyz[:,1:]-anchors,axis=2)
        self.fans=_n((errs.max(1)<.002)&s.complete_fans)
    def update(self,s,contacts,force,absorbed_J):
        k=s.k
        uids=s.food.IDS
        b=k.ledger.balance
        # Only advances on the same positive hot load used by Kitchen.step.
        loads=k.last_force.sum(axis=1)
        hot=self.sear_clock.advance(k.tick,loads,s.pan_at_start,s.average_watts,
            s.pos[s.keys['cup_salted_butter']],b.get(('skillet','salted_butter'),0.),
            k.set[:,:,2].min(axis=1),k.brown.mean(axis=(1,2)))
        self.hot_start[(self.hot_start<0)&hot]=k.tick
        self.inverted=(k.flip>=0).astype('i')
        self.plate=np.array([force['plate',u] for u in uids])
        self.lemon_N=force['plate','lemon']
        self.assist=s.robot_food_N
        self.hot_ids={u for u in uids if force['skillet',u]>0}
        self.stacked={c.b for c in contacts if c.b in uids and c.a in uids and c.b not in self.hot_ids}
        self.fork_N=0.
        for i,u in enumerate(uids):
            if s.xyz[i,:,2].min()>max(.94,s.pan[2]+.018) and not k.support[i].intersection(
                    set(k.fixed_C)|set(uids)|{'skillet'}) and s.fork_z[i]>0:
                self.fork_N=max(self.fork_N,float(s.fork_z[i]))
        # Distinguish actual transfers from ingredients sitting in a cup or
        # spilled onto the worktop. Transfers between animals do not add dose.
        for _,lot,src,dst,kg in k.ledger.history[self.line:]:
            if dst in uids and src not in uids:
                self.clean[lot]+=kg
            if lot=='sake' and dst=='drain' and (src=='mix_bowl' or src in uids):
                self.drain+=kg
        self.line=len(k.ledger.history)
        # Measured wetting and bath occupancy, not elapsed scene time.
        wet=np.array([all(b[u,l]>0 for l in ('marinade_salt','black_pepper'))
                     and b[u,'sake']+k.marinated_kg[i]>0 for i,u in enumerate(uids)])
        mix=s.in_mix() & wet
        self.soaking=mix & (self.hot_start<0) & (k.set[:,:,2].max(axis=1)<.01)
        eligible=self.soaking & (k.adhesion.sum((1,2))==0)
        self.marination+=eligible
        self.raw_batch+=int(eligible.all())
        if b['skillet','garlic']>0 and b['skillet','olive_oil']>0 and 0<s.average_watts<=s.low_watts:
            self.in_oil_J+=absorbed_J
        if k.butter_melt>0 and k.condiment['parsley'].sum()>0:
            self.toss_J+=s.mixed_work
        self.articulation(s)
    def measure(self,s):
        k=s.k
        ids=s.food.IDS
        b=k.ledger.balance
        on=self.plate>0
        lemon=self.lemon_N>0
        served=[uid for i,uid in enumerate(ids) if on[i]]
        lots={}
        for key,row in s.amounts.items():
            qty=float(row['issued'])
            if key=='shrimp':left=float(_n(k.has_vein))
            elif key=='lemon':left=0. if lemon else qty
            else:left=max(0.,min(qty,qty*b['stock',key]/k.ledger.initial[key]))
            lots[key.replace('_',' ')]=dict(unit=row['unit'],issued=qty,used=qty-left,remaining=left)
        flour=k.adhesion.sum((1,2))*1000
        opacity=k.set[:,:,2].min(axis=1)-self.opacity0
        brown=k.brown.mean((1,2))
        seconds=self.sear_clock.sear_ticks*.05
        all_seconds=self.sear_clock.all_ticks*.05
        total=seconds.sum(1)
        raw=(k.set.max((1,2))==0)
        animals={u:dict(face_a_s=float(seconds[i,0]),face_b_s=float(seconds[i,1]),
                    all_hot_face_a_s=float(all_seconds[i,0]),all_hot_face_b_s=float(all_seconds[i,1]),
                    raw_marination_s=float(self.marination[i]*.05),
                    vein_g=float(k.veins[i]*k.has_vein[i]*1000),flour_g=float(flour[i]),
                    brown_fraction=float(brown[i]),opacity_gain=float(opacity[i]),
                    inversions=int(self.inverted[i]),support_on_plate_N=float(self.plate[i]))
                    for i,u in enumerate(ids)}
        gain=lambda key:float(self.clean[key]*1000.)
        plated=_n(on)
        values=dict(raw_shrimp=_n(raw),coated_shrimp=_n(flour>0),cooked_shrimp=_n(~raw),
            veins_removed=_n(~k.has_vein),minced_garlic_g=float(s.mince_kg*1000),
            garlic_germs_left=int(not s.germ_removed),starch_rub_g=gain('wash_potato_starch'),
            salt_rub_g=gain('wash_salt'),rinse_ml=gain('water'),paper_gain_g=float(k.absorbed_kg.sum()*1000),
            marinating_raw=_n(self.soaking),sake_g=gain('sake'),marinade_salt_g=gain('marinade_salt'),
            pepper_g=gain('black_pepper'),floured_in_marinade=_n(self.soaking&(flour>0)),
            raw_marination_s=self.raw_batch*.05,drained_liquid_g=float(self.drain*1000),
            drained_floured=_n((flour>0)&~s.in_mix()&(self.drain>0)),
            min_flour_g=float(flour.min()),low_heat_garlic_oil_J=float(self.in_oil_J),
            garlic_in_oil_g=float(1000*b['skillet','garlic'] if b['skillet','olive_oil']>0 else 0),
            distinct_pan_contacts=len(self.hot_ids),stacked_shrimp=len(self.stacked),
            turned_shrimp=_n(self.inverted),min_reverse_contact_s=float(seconds.min()),
            shortest_sear_s=float(total.min()),longest_sear_s=float(total.max()),
            opaque_centres=_n(opacity>.88),min_browned_fraction=float(brown.min()),
            toss_work_J=float(self.toss_J),melted_butter_on_shrimp_g=float(1000*k.butter_melt*k.condiment['salted_butter'].sum()),
            parsley_on_shrimp_g=float(1000*k.condiment['parsley'].sum()),fork_lift_N=float(self.fork_N),
            curl_change_rad=float(self.curl.min()),intact_fans=self.fans,
            lemon_on_plate_g=float(s.amounts['lemon']['total_g']) if lemon else 0.,
            plated_shrimp=plated,plated_lemon_wedges=int(lemon))
        speed=float(np.linalg.norm(s.vel,axis=-1).max())
        speed=max(speed,float(np.linalg.norm(s.velocity('lemon'))))
        return {'physical':dict(tick=int(k.tick),values=values,lots=lots,served_ids=served,
            finish_boundary=None if self.sear_clock.transition is None else self.sear_clock.transition.copy(),
            assist_N=float(self.assist),min_support_N=min(float(self.plate.min()),float(self.lemon_N)),
            max_speed_m_s=speed,shrimp=animals)}
