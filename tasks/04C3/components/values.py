"""One fresh private measurement for production task_judge, without route labels."""
import numpy as np
from _rk04selected import model as m
def physical(env):
    b=env.b
    hinged=(b.cut.repeat(2)>.99)&(b.trim.repeat(2)>.95)&(b.notch>.84)&b.hinge
    filled=hinged&b.bond&(b.pack>.99)&~b.shed
    cooked=(b.T[:,4]>=72.)&(b.set>.85)
    g=b.mass[6:12]*1000
    shredded=float(b.mass[m.SH]*1000) if b.leafcut>=20 and b.petiole else 0.
    served=np.flatnonzero(b.served)
    garnish=b.herb_on in served and b.support[m.SH]>.005
    count=lambda a:int(np.count_nonzero(a))
    mixed=b.stir>.7 and all(b.dispensed[k]>0 for k in m.SAUCE)
    values=dict(whole_aubergines=count(b.cut==0),filled_halves=count(filled),
        cooked_pork_g=float(g[cooked].sum()),raw_pork_g=float(g[~cooked].sum()),
        hinged_pockets=count(hinged),shredded_shiso_g=shredded,
        meat_mix_J=float(b.shear),separate_sauce_g=float((b.mass[m.SB]-b.base_mass[m.SB])*1000) if mixed else 0.,
        min_starch_g=float(b.dust.min()),min_filling_g=float((g*b.pack).min()),
        turned_halves=count(env.turned),covered_first_s=float(b.covered[0]),
        covered_second_s=float(b.covered[1]),sauce_reduction_g=float(b.boil),
        shiso_on_plate_g=shredded if garnish else 0.,intact_filled=count(filled&b.served),
        min_sauce_g=float(b.film.sum(1).min()),
        cooked_filled_halves=count(filled&b.served&cooked&(b.brown[:,0]>.1)))
    frac={k:1-b.reserve[k]/m.G[k] for k in m.DOSES}
    frac.update(aubergine=count(b.cut>.99)/3.,pork_mince=float(b.pack.mean()),long_onion=b.leek_g/m.G['long_onion'],
                shiso=float(shredded>0))
    lots={}
    for k,r in m.L.items():
        q=float(r['issued'])
        used=float(q*np.clip(frac[k],0.,1.))
        lots[k.replace('_',' ')]=dict(unit=r['unit'],issued=q,used=used,remaining=q-used)
    return dict(physical=dict(tick=int(b.t),values=values,lots=lots,
                served_ids=['half'+str(i) for i in served],
                assist_N=float(env.assist),min_support_N=float(env.plate_N.min()),
                max_speed_m_s=float(np.linalg.norm(b.v[[*range(12),m.SH]],axis=1).max())))
