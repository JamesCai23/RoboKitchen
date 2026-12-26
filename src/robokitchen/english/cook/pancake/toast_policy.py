"""03C2 material ledger, independent recipe interface and underfry diagnosis.

The evaporated quantity comes from the thermal solver. Its attribution
between milk and egg is a water-fraction estimate, not a separate sensor.
No assay, acceptance flag or phase label is used as an ingredient input.
"""
from array import array
import math
import numpy as np
from robokitchen.english.recipe_policy.review import review
from .fry_model import RULES,RECIPES
from . import fry_dip as bath,fry_pour as oil,fry_finish as milk,toast_loaf as s

CARD=RULES['03C2']
WASH=[2,3,4,5,6,9]
MASS=np.array([sum(s.W),s.LOAD*1000.,*bath.FILL[:5],
               oil.CHARGE_ML*oil.G_ML,4*milk.CHARGE*milk.MILK_G_ML,bath.FILL[-1]])
# The policy consumes only these physical channels and the absolute clock.
FIELDS=tuple(sorted({test[0] for step in CARD['stages'] for test in step['all_of']}))


class Signals:
    def __init__(self):
        self.rows=array('d')

    def append(self,row,loaf):
        bread=loaf.signals()
        data=row['food_signals']
        if any(abs(v-data[k])>1.e-6 for k,v in bread.items()):
            raise ValueError('unmatched bread signal')
        if loaf.end is None:
            values={**bread,'active_power_W':row['power_W']}
        else:
            # Other channels are separately reconstructed in fry_judge.
            values={**data,**bread}
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError('non-finite measured signal')
        self.rows.append(row['time_s'])
        self.rows.extend(values.get(k,math.nan) for k in FIELDS)

    def __iter__(self):
        stride=1+len(FIELDS)
        for j in range(0,len(self.rows),stride):
            row=self.rows[j:j+stride]
            yield dict(time_s=row[0],signals={k:v for k,v in zip(FIELDS,row[1:]) if not math.isnan(v)})


def outputs(result,loaf,final_heat):
    served=np.zeros(10)
    vapor=np.zeros(10)
    waste=np.zeros(10)
    trailer=result['finish']
    waste[7]=oil.G_ML*result['oil_pour']['lost_ml']
    waste[8]=milk.MILK_G_ML*trailer['missed_ml']
    # Four independently measured plate-support chains. A served unit
    # contributes its own local coating, oil, syrup and filling only once.
    supported=[]
    for j,units in enumerate(result['absorbed_lots_g']):
        load=np.sum(units,axis=0)
        weight=load*np.array([.75,0.,.88,0.,0.,0.])
        loss=result['vapor_g'][j]
        loss=weight*(loss/max(1.e-9,weight.sum()))
        if np.any(loss>load+1.e-6):
            raise ValueError('evaporation exceeds aqueous charge')
        vapor[WASH]+=loss
        p=final_heat['pieces'][j+1]
        released=(final_heat.get('seal_id')!=j and abs(p['nz'])>.91 and
                  math.dist(p['xyz'][:2],final_heat['plate_xyz'][:2])<.110)
        if not (milk.supported(final_heat,j) and released and loaf.closed[j]>=0.):
            continue
        supported.append(j)
        served[0]+=s.W[j]+s.W[4+j]
        served[1]+=loaf.counts[j]
        served[WASH]+=load-loss
        served[7]+=trailer['retained_oil_g'][j]
        served[8]+=trailer['drip_toast_ml'][j]*milk.MILK_G_ML
    # Remaining crusts are recoverable. Oil on paper is not served.
    waste[7]+=sum(trailer['paper_oil_g'])
    retained=MASS-served-vapor-waste
    if np.any(retained<-.00001):
        raise ValueError('material created in delivery')
    out=[dict(id=a['id'],served_g=float(served[i]),retained_g=float(max(0.,retained[i])),
              waste_g=float(waste[i]),evaporated_g=float(vapor[i])) for i,a in enumerate(CARD['lots'])]
    return out,supported


def diagnose(result):
    checks=result['checks']
    # A failed setup or an interrupted load is not a controlled underfry.
    complete=all(checks.get(k,False) for k in ('finished','all_portions','service','turns',
        'released','paper_drain','measured_drizzle','two_sided_coating','hot_oil_pour',
        'raw_response','thermal_balance','forces','energy','contact','pose'))
    out=[]
    for i,(contact,colour) in enumerate(zip(result['per_side_s'],result['browning'],strict=True)):
        for j in (0,1):
            short=contact[j]<RECIPES['03C2'].dwell
            pale=colour[j]<=.10
            if short or pale:
                out.append(dict(unit=i,face=j,contact_s=contact[j],pigment=colour[j],
                                short_contact=short,insufficient_browning=pale))
    return dict(plated_cycle_complete=complete,failed_faces=out,
                plated_underfried=bool(complete and out))


def audit(result,loaf,seq,final_heat):
    pairs,supported=outputs(result,loaf,final_heat)
    # Use the measured inventory already cross-checked against the recorded
    # masses, with explicit per-spoon and per-item conversion assumptions.
    factors=(1.,16.,50.,12.5,1.03,1.,5.,15.*oil.G_ML,15.*milk.MILK_G_ML,1.)
    inputs=[dict(a,mass_g=float(g),quantity=float(g/scale))
            for a,g,scale in zip(CARD['lots'],MASS,factors,strict=True)]
    data=dict(task_id='03C2',recipe_url=CARD['source']['recipe_url'],
              inputs=inputs,outputs=pairs,rows=seq)
    verdict=review('03C2',data)
    result.update(recipe=verdict,recipe_checked=True,inputs=inputs,outputs=pairs,
                  supported_sandwich_ids=supported,heat_diagnosis=diagnose(result))
    return bool(verdict['passed'] and supported==[0,1,2,3])
