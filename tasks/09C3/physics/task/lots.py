import json
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
ROOT=next(r for r in D.parents if r.name=='09C3' and (r/'references/quantities.json').is_file())
def enc(x):
    if isinstance(x,np.ndarray): return x.tolist()
    return x.item()
def dump(path,obj):
    Path(path).write_text(json.dumps(obj,default=enc,allow_nan=False,separators=(',',':')))
def allocation():
    q=json.loads((ROOT/'references/quantities.json').read_text())['lots']
    masses=dict(minute_steak=[v for m in (9,11,10,12,9,8,11,10,10,9,11,10,10,9,12,11,8,5) for v in (m,m)],
       red_pepper=[125],cooked_noodles=[150,150],prawn_crackers=[3.5,4.1,3.8,3.6,3.7,4.2,3.1,4.],
       spring_onion=[13,14,14,13],red_chilli=[9],garlic_clove=[4.7,5.2],ginger=[15])
    rho=dict(cornflour=8/15,five_spice=.4,vegetable_oil=.92,rice_wine_vinegar=1.01,soy_sauce=1.16,sweet_chilli_sauce=1.18,ketchup=1.13,sauce_water=1.)
    data={}
    for k,a in q.items():
        u=a['unit']; n=a['quantity']
        if k in rho:
            ml=n*dict(tsp=5,tbsp=15,ml=1)[u]
            m=[rho[k]*ml]
            why=f'{ml:g} ml measured at estimated {rho[k]:.6f} g/ml'
        else:
            m=masses[k];why='Net parent weights estimated from edible dimensions' if u=='count' else 'Net portions weighed in g, tare excluded'
        data[k]=dict(unit=u,issued=n,body_masses_g=m,total_g=sum(m),asset='payload/task/surfaces.py#'+k,resolution=why)
    return data
