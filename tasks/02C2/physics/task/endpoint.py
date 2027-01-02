"""Cross-check the material ledger and piece identities separately from the script."""
from collections import Counter
import numpy as np
from stations import SOLIDS, AROMATICS, PANS
from process import DT, KI

EXPECTED={k:n//2 for k,(n,_) in SOLIDS.items() if k not in AROMATICS}

def portion(issued,lots,counts):
    # Each broth portion must carry dissolved extract from all three solids.
    return dict(missing_lots=[k for k in issued if lots.get(k,0.)<=1e-6],
                piece_count_deltas={k:counts.get(k,0)-EXPECTED.get(k,0)
                                    for k in SOLIDS if counts.get(k,0)!=EXPECTED.get(k,0)})

def bowls(k,p,d):
    ledger=p.ledger()
    result={}
    for side in ('left','right'):
        names=[n for n,f in p.food.items() if f['where']==side]
        counts=Counter(k.parts[n][0] for n in names)
        lots=ledger['locations_g'][side]
        result[side]=dict(**portion(ledger['issued_g'],lots,counts),counts=counts,lots_g=lots,
                          tofu_second_face={n:float(np.sort(p.food[n]['brown'])[-2]) for n in names
                                            if k.parts[n][0]=='firm_tofu'},
                          liquid_ml=p.ml(side),fluid_C=p.temp[side],pieces=names,
                          solids_above_rim={n:p.on_top[n] for n in names if n in p.on_top},
                          max_speed_m_s=max((float(np.linalg.norm(d.vel[n][:3])) for n in names),default=0.),
                          broth_g={key:float(p.f[side][i]) for key,i in KI.items() if p.f[side][i]>1.e-6})
    return result

def extraction(p):
    return dict(covered_s=p.simmer,lid=p.cover,lid_C=p.lid_C,stock_C=p.temp['extract'],
                material={n:dict(covered_immersed_s=t*DT,hot_s=p.food[n]['hot_s'],
                                 T_C=p.food[n]['T'],soft=p.food[n]['soft'],water_g=p.food[n]['water'],
                                 where=p.food[n]['where'],immersed=p.food[n]['immersed'],
                                 crush=p.food[n]['crush'],mass_g=p.food[n]['lots'].sum())
                          for n,t in p.exposed.items()})

def missing(portions):
    return [side+' '+str({field:b[field] for field in ('missing_lots','piece_count_deltas','liquid_ml')})
            for side,b in portions.items()
            if b['missing_lots'] or b['piece_count_deltas'] or b['liquid_ml']<=0]
