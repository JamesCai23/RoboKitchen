"""Same-clock coupling between EN material responses and the native microphone.

There is one pending block at most, no extra sample, and no editing of
rendered PCM. The normal native contacts, tap, hood and burners are preserved.
An unmodified Microphone.advance does the actual mixing and stereo rendering.
"""
from math import isfinite
import numpy as np

from robokitchen.english.modal.acoustics import TickMicrophone

RATE=48000
VAPOR='en_surface_vapor'
STIR='en_wet_stir'


def food_sources(t,row,indices,*,stir_m_s=0.,stir_xyz=None,pan_contact=False):
    """Use current cumulative evaporated grams and measured wet tool speed.

    t.row must still be the previous control record. A new food piece has
    no measured mass history, so it emits nothing on its creation tick.
    """
    prev=t.row
    dt=0. if prev is None else row['t']-prev['t']
    if dt<0. or (prev is not None and abs(dt-.05)>1.e-6):
        raise ValueError('invalid microphone material interval')
    v=float(stir_m_s)
    if not isfinite(v) or v<0.:
        raise ValueError('invalid immersed stirring speed')
    if v>0. and stir_xyz is None:
        raise ValueError('missing stir position')
    xyz=np.zeros(3)
    g=0.
    seen=set()
    if dt>0.:
        for i in indices:
            if i in seen or not 0<=i<len(row['pieces']):
                raise ValueError('invalid audio material index')
            seen.add(i)
            p=row['pieces'][i]
            if i>=len(prev['pieces']) or (pan_contact and p['support']!='pan'):
                continue
            dg=float(p['vapor_g']-prev['pieces'][i]['vapor_g'])
            if not isfinite(dg):
                raise ValueError('non-finite vapor increment')
            if dg>0.:
                g+=dg
                xyz+=dg*np.asarray(p['xyz'],dtype=float)
    rate=g/dt if dt else 0.
    sources={}
    if rate>0.:
        # Same units and gain as the native RoomDevices.sounds portion branch.
        sources[VAPOR]=(xyz/g,min(.048,1.8*rate))
    if dt>0. and v>.002:
        # Bounded empirical wet-agitation gain, not an acoustic calibration.
        sources[STIR]=(np.asarray(stir_xyz,dtype=float),min(.026,.060*(v-.002)))
    row['sound_inputs']=dict(evaporated_g=g,vapor_g_s=rate,immersed_speed_m_s=v)
    return sources


def mix_tick(t,row):
    """Call after plan.respond and vapor_g updates, before t.row assignment."""
    if not hasattr(t.plan,'audio_sources'):
        return
    if row['t']==0.:
        if isinstance(t.k.microphone,TickMicrophone):
            raise RuntimeError('repeated microphone reset')
        t.k.microphone=TickMicrophone(t.k.microphone)
    mic=t.k.microphone
    if not isinstance(mic,TickMicrophone):
        raise RuntimeError('lost native microphone coupling')
    sources=t.plan.audio_sources(t,row)
    if row['t']>0.:
        mic.commit(row,sources)
    elif sources:
        raise RuntimeError('material source before first physical step')
    row['sound_block']=dict(end_sample=mic.samples,lag_s=0.,
        sources={k:dict(xyz_m=np.asarray(p).tolist(),gain=float(g)) for k,(p,g) in sources.items()})
