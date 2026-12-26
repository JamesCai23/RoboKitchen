"""04C1 source terms at the same 20 Hz interval as the material ledger."""
from __future__ import annotations
import math
import numpy as np

from . import meter as m


VERSION='pudding-material-1'
WITH_OVEN='pudding-material-2'


def emit(t,row):
    from ..pancake.acoustics import food_sources
    speed=0.
    if t.row is not None:
        dt=row['t']-t.row['t']
        speed=(row['signals']['mix_travel_m']-t.row['signals']['mix_travel_m'])/dt
    # Entries 0 and 1 are metal tins. Only batter entries may evaporate.
    return food_sources(t,row,range(2,len(row['pieces'])),stir_m_s=speed,
                        stir_xyz=row['tools'][m.WHISK]['xyz_m'])


def expected(row,previous,travel,site=None):
    """Compute source terms from independently replayed whisk travel and mass."""
    dg=0.
    weighted=np.zeros(3)
    sources={}
    speed=0.
    if previous:
        dt=row['t']-previous['t']
        if not math.isclose(dt,.05,abs_tol=1.e-6):
            raise ValueError('pudding audio clock')
        speed=travel/dt
        if speed>.002:
            sources['en_wet_stir']=dict(xyz_m=list(row['tools'][m.WHISK]['xyz_m']),
                gain=min(.026,.060*(speed-.002)))
        for p,q in zip(row['pieces'][2:],previous['pieces'][2:]):
            loss=p['vapor_g']-q['vapor_g']
            if loss>0.:
                dg+=loss
                weighted+=np.asarray(p['xyz'])*loss
        if dg>0.:
            sources['en_surface_vapor']=dict(xyz_m=(weighted/dg).tolist(),gain=min(.048,1.8*dg/dt))
    inputs=dict(evaporated_g=dg,vapor_g_s=dg/.05,immersed_speed_m_s=speed)
    if site is not None:
        from . import oven_audio
        added={k:(v['xyz_m'],v['gain']) for k,v in sources.items()}
        oven_audio.supplement(added,inputs,row,previous,site)
        sources={k:dict(xyz_m=list(p),gain=g) for k,(p,g) in added.items()}
    return (inputs,
            dict(sources=sources,end_sample=round(row['t']*48000),lag_s=0.))
