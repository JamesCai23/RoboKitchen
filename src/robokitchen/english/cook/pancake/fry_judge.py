"""Independent measured-state audit for isolated frying. No full recipe credit."""
import math
import numpy as np
from scipy.spatial.transform import Rotation

from .fry_model import Batch,PAD,PLATE,RULES,RECIPES,name,hit
from .fry_brush import ALLOCATION,BRUSH,Wetting,MASS
from . import fry_dip,fry_finish,fry_pour


def _pass(checks):
    return bool(checks and all(checks.values()))


def evaluate(meta,replay):
    key=meta['key']
    d=RECIPES[key]
    parts=meta['parts']
    missing=list(d.gaps)
    result=dict(success=False,stage_only=True,missing_steps=missing,
                scope='heat stage beginning with formed food',recipe_checked=False)
    errors=set()
    checks={}
    neg={}
    try:
        grams=[p['input_g'] for p in parts[1:]]
        n=len(grams)
        if n!=(2 if key=='08C3' else 4) or [p['name'] for p in parts]!=[PAD]+[name(i) for i in range(n)]:
            raise ValueError('wrong units')
        if (meta['recipe_url']!=RULES[key]['source']['recipe_url'] or
             meta['expected_recipe_lots']!=RULES[key]['lots']):
            raise ValueError('recipe revision mismatch')
        reserve=0.
        if key=='08C3':
            reserve=14.
            if (grams!=[185.,185.] or meta['oil_brush']!=dict(lots=ALLOCATION,tool=BRUSH,
                     charge_g=7.,revision='pressure-v1') or
                    meta['assisted_bodies']!=[PAD,BRUSH]):
                raise ValueError('unverified brush inventory')
            result['scope']='physical olive-oil rub and two-sided chicken sear'
        if key=='03C2':
            reserve=155.
            if (grams!=[176.]*4 or meta['egg_wash']!=dict(lots=fry_dip.LOTS,bowl=fry_dip.BOWL,
                tool=fry_dip.WHISK,retained_target_g=155.,revision='wash-v1') or
                    meta['assisted_bodies']!=[PAD,fry_dip.WHISK,fry_pour.BOTTLE,fry_finish.BOTTLE] or
                    meta['oil_charge']!=fry_pour.L08 or
                    meta['milk_charge']!=dict(id='03C2.L09',quantity_ml=75.,mass_g=75.*fry_finish.MILK_G_ML)):
                raise ValueError('unverified egg wash inventory')
            result['scope']='six-lot whisking, measured oil pour, dipping, pan frying, paper draining and measured milk release'
        if (not math.isclose(sum(grams)+reserve,meta['stage_mass_g'],abs_tol=.001)
             or not math.isclose(sum(g['mass_g'] for g in meta['preformed_groups']),sum(grams)+reserve,abs_tol=.001)):
            raise ValueError('input mass mismatch')
        b=Batch(key,grams)
        checks=dict(clock=True,contact=True,forces=True,pose=True,seal=True,inventory=True,
                    energy=True,raw_response=True,observed_lid=key!='02C3')
        initial=[False]*n
        touched=[False]*n
        if b.wet:
            checks['oil_mass_and_pose']=True
        if b.wash:
            checks['wash_mass_and_pose']=True
            checks['hot_oil_balance']=True
            checks['paper_and_milk_balance']=True
        count=0
        peak=0.
        total=0.
        edits=Edits(key,grams)
        for row in replay():
            checks['clock'] &= abs(row['t']-count*.05)<1.e-6 and row['t']==row['time_s']
            checks['contact'] &= row['contacts_Ns']=={k:v[0] for k,v in row['contacts'].items()}
            count+=1
            ps=row['pieces']
            if len(ps)!=len(parts):
                raise ValueError('inventory change')
            for p,part in zip(ps,parts):
                x,y,z,w=p['quat']
                checks['pose'] &= (abs(math.hypot(x,y,z,w)-1)<.0001 and
                    abs((1-2*(x*x+y*y))-p['nz'])<1.e-5 and p['xyz']==row['xyz_m'][part['name']])
            for i in range(n):
                if row['t']<.8 and hit(row,name(i),'ENMix'):
                    initial[i]=True
                if hit(row,name(i),PAD):
                    touched[i]=True
            g=row.get('fixture')
            if g:
                checks['forces'] &= (g['body'] in meta['assisted_bodies'] and
                    math.hypot(*g['force_N'])<=g['peak_N']+1.e-5 and
                    0.<=g['peak_N']<=g['cap_N']+1.e-5 and g['cap_N']<=9.)
                peak=max(peak,g['peak_N'])
            if key=='02C3' and hit(row,'ENLidRest','Lid1'):
                checks['observed_lid']=True
            active=row['seal_id']
            if active is not None:
                a=ps[0]
                lever=Rotation.from_quat(a['quat']).inv().apply(np.subtract(ps[active+1]['xyz'],a['xyz']))
                centered=bool(np.linalg.norm(lever+[0.,0.,d.height*.5+.0025])<.004)
                checks['seal'] &= centered and row['seal_alignment']
            edits.advance(row)
            q=b.advance(row)
            total+=sum(q)
            oil=b.oil.snapshot()
            checks['energy'] &= (abs(oil['residual_J'])<1.e-5 and
                  math.dist(oil['metal_to_food_J'],row['oil']['metal_to_food_J'])<1.e-5 and
                  all(abs(v-row['oil'][k])<1.e-5 for k,v in oil.items() if k!='metal_to_food_J'))
            if b.wet:
                pos=row['tools'][BRUSH]
                checks['oil_mass_and_pose'] &= (b.wet.snapshot()==row['oil_rub'] and
                    abs(math.hypot(*pos['quat'])-1.)<.0001 and
                    all(map(math.isfinite,pos['xyz_m'])) and
                    abs(sum(f.coating for f in b.food)+row['oil_rub']['brush_g']-14.)<1.e-5 and
                    all(abs(sum(v[2] for v in f.spots)-f.coating)<1.e-5 for f in b.food))
                if g and g['body']==BRUSH:
                    checks['forces'] &= abs(g['cap_N']-MASS*20.)<1.e-6
            if b.wash:
                checks['wash_mass_and_pose'] &= (b.wash.snapshot()==row['egg_wash'] and
                    b.wash.residue()<1.e-7 and row['wash_xyz']==row['tools'][fry_dip.BOWL]['xyz_m'] and
                    all(abs(math.hypot(*row['tools'][k]['quat'])-1.)<.0001 for k in
                        (fry_dip.WHISK,fry_dip.BOWL)))
                pour=b.pour.snapshot()
                checks['hot_oil_balance'] &= (pour==row['oil_pour'] and abs(pour['residual_ml'])<1.e-6 and
                    abs(math.hypot(*row['tools'][fry_pour.BOTTLE]['quat'])-1.)<.0001)
                if g and g['body']==fry_pour.BOTTLE:
                    checks['forces'] &= abs(g['cap_N']-fry_pour.CAP)<1.e-6
                state=b.finish.snapshot(b)
                checks['paper_and_milk_balance'] &= (state==row['finish'] and
                     all(abs(state[k])<1.e-6 for k in ('uptake_residual_J','oil_residual_g','milk_residual_ml')))
                if g and g['body']==fry_finish.BOTTLE:
                    checks['forces'] &= abs(g['cap_N']-fry_finish.MASS*20.)<1.e-6
                if g and g['body']==fry_dip.WHISK:
                    checks['forces'] &= abs(g['cap_N']-fry_dip.WHISK_KG*20.)<1.e-6
            checks['energy'] &= abs(sum(q)-row['heat_J'])<1.e-5
            for i,(p,v,f) in enumerate(zip(ps[1:],q,b.food)):
                checks['raw_response'] &= (abs(v-p['heat_J'])<1.e-5 and
                    abs(f.C[2]-p['core_C'])<1.e-5 and math.dist(f.C[:2],p['face_C'])<1.e-5 and
                    math.dist(f.pigment,p['pigment'])<1.e-5 and math.dist(f.contact,p['face_s'])<1.e-5)
                checks['inventory'] &= abs(p['vapor_g']-sum(f.vapor))<1.e-5
            checks['raw_response'] &= all(abs(v-row['food_signals'][k])<1.e-5 for k,v in b.signals.items())
        checks.update(clock=checks['clock'] and count==meta['samples']+1,
            measured_start=all(initial),measured_pad_contact=all(touched),force_budget=peak>0.,
            thermal_balance=total>0 and all(abs(f.residual())<1.e-4 for f in b.food),
            face_a=all(f.contact[0]>=d.dwell for f in b.food),face_b=all(f.contact[1]>=d.dwell for f in b.food),
            shared_time=d.per_batch==1 or min(b.shared)>=d.dwell,
            all_portions=len(b.seen)==n,turns=all(x==1 for x in b.flips),
            seals=all(x==3 for x in b.seals),released=len(b.released)==3*n and b.active is None,
            browned=all(min(f.pigment)>.10 for f in b.food),
            service=b.plate_s>=1. and b.last['power_W']==0,
            physical=not b.errors,finished=bool(meta.get('complete')) and not meta.get('failed_stage'))
        if b.wet:
            checks['brush_before_heat']=b.wet.valid()
            checks['preheat_duration']=bool(b.starts and b.wet.first_hot is not None and
                    min(b.starts)-b.wet.first_hot>=60.-1.e-6)
            result['chicken_oil']=b.wet.snapshot()
        if b.wash:
            checks['whisk']=b.wash.cv<=.18 and b.wash.path>.1
            checks['two_sided_coating']=all(b.wash.prepared(i) for i in range(n))
            checks['retained_coating']=abs(float(b.wash.absorbed.sum())-155.)<.04
            result['egg_wash']=b.wash.snapshot()
            result['absorbed_lots_g']=b.wash.absorbed.tolist()
            checks['hot_oil_pour']=b.pour.valid()
            result['oil_pour']=b.pour.snapshot()
            checks['paper_drain']=b.finish.drained==4
            checks['measured_drizzle']=(min(b.finish.drip)>=18.70 and b.finish.lost<=.05 and
                                not b.finish.flights and b.finish.reserve+b.finish.charge<.05)
            result['finish']=b.finish.snapshot(b)
        errors.update(b.errors)
        neg=edits.decisions()
        result['counterfactual_scope']='offline raw channel omissions, stage predicates only'
        result.update(stage_success=_pass(checks),checks={k:bool(v) for k,v in checks.items()},
            heat_J=total,max_load_N=peak,raw_samples=count,turns=b.flips,pan_peak_C=b.maximum,
            per_side_s=[f.contact for f in b.food],longest_simultaneous_s=b.shared,
            core_peak_C=[f.peak for f in b.food],browning=[f.pigment for f in b.food],
            vapor_g=[sum(f.vapor) for f in b.food],released_plate_s=b.plate_s,
            errors=sorted(errors),seal_counts=b.seals,limits=meta['limitations'])
    except (KeyError,ValueError,TypeError,IndexError,ArithmeticError) as e:
        result.update(stage_success=False,error=str(e))
    return result,neg

class Edits:
    """Distinct stateful replays. No verdict, phase or derived signal edits."""
    def __init__(self,key,grams):
        self.states={k:Batch(key,grams) for k in ('first_reverse_absent','missing_pad',
            'inert_pan','no_final_release','burner_left_on','missing_last')}
        self.pan=RECIPES[key].pan
        self.last=len(grams)-1
        self.bound=RECIPES[key].dwell
        self.dry=Wetting() if key=='08C3' else None
        self.no_whisk=fry_dip.Wash() if key=='03C2' else None
        self.raised=fry_dip.Wash() if key=='03C2' else None
        if self.raised is not None:
            self.cold_oil=fry_pour.Pour()
            self.oil=Batch(key,grams).oil
            self.states['upright_nozzle']=Batch(key,grams)

    def advance(self,r):
        pan=self.pan
        def suppress(a,b):
            k='/'.join(sorted((a,b)))
            q=dict(r)
            for channel in ('contacts_Ns','contacts'):
                q[channel]=dict(r[channel])
                q[channel].pop(k,None)
            return q
        if self.dry is not None:
            self.dry.step(suppress(name(0),BRUSH),.05 if r['t'] else 0.)
        if self.no_whisk is not None:
            dt=.05 if r['t'] else 0.
            self.cold_oil.step(dict(r,pan_C=22.),self.oil,dt)
            no_grip=(r.get('fixture') or {}).get('body')==fry_dip.WHISK
            self.no_whisk.advance(dict(r,fixture=None) if no_grip else r,dt)
            lifted=r
            if r.get('seal_id')==0 and r['pieces'][1]['nz']<-.96:
                pieces=r['pieces'].copy()
                pieces[1]=dict(pieces[1],xyz=np.add(pieces[1]['xyz'],[0.,0.,.055]))
                lifted=dict(r,pieces=pieces)
            self.raised.advance(lifted,dt)
            tools=r['tools'].copy()
            n=fry_finish.BOTTLE
            tools[n]=dict(tools[n],quat=[0.,0.,0.,1.])
            self.states['upright_nozzle'].advance(dict(r,tools=tools))
        q=suppress(name(0),pan) if r['pieces'][1]['nz']<0 else r
        self.states['first_reverse_absent'].advance(q)
        self.states['missing_pad'].advance(suppress(PAD,name(0)))
        self.states['inert_pan'].advance(dict(r,pan_C=22.,contact_C=[22.]*(self.last+1)))
        self.states['no_final_release'].advance(suppress(name(0),fry_finish.PAPER if self.raised else PLATE))
        self.states['burner_left_on'].advance(dict(r,power_W=max(20.,r['power_W'])))
        self.states['missing_last'].advance(suppress(name(self.last),pan))

    def decisions(self):
        s=self.states
        return dict(**({'one_breast_dry':self.dry.valid()} if self.dry else {}),
            **({'cold_oil':self.cold_oil.valid(),'missing_whisk':self.no_whisk.cv<=.18,'one_face_raised':self.raised.prepared(0),
                'upright_nozzle':min(s['upright_nozzle'].finish.drip)>=18.7}
                if self.no_whisk else {}),
            first_reverse_absent=s['first_reverse_absent'].food[0].contact[1]>=self.bound,
            missing_pad='unwitnessed_seal' not in s['missing_pad'].errors and all(s['missing_pad'].seals),
            inert_pan=all(min(f.pigment)>.10 for f in s['inert_pan'].food),
            no_final_release=s['no_final_release'].plate_s>=1.,
            burner_left_on=s['burner_left_on'].plate_s>=1.,
            missing_last=len(s['missing_last'].seen)==self.last+1)
