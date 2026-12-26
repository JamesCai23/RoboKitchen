"""Oven sound source terms. No command, timer, target or phase is audible.

The native stereo mixer receives the current 50 ms block through TickMicrophone.
Energy and force proxies control empirical amplitudes, not calibrated SPL. Static
support is quiet. The original transient impact channel remains untouched.
"""
from __future__ import annotations
from collections import Counter
import math
import os
import numpy as np

from ..pancake.acoustics import food_sources, VAPOR
from . import salmon, bread, potato

VERSION='oven-material-1'
UNITS={salmon.BRUSH:'brush',salmon.FORK:'fork',potato.KNIFE:'knife',
       bread.BLADES['06C5']:'lame',bread.BLADES['10C5']:'dock'}
TRAY='ENMix'


def enabled(key):
    return os.getenv('EN_OVEN_SOUND','0' if key=='03C4' else '1')=='1'


def terms(row,prev,site):
    """Reconstruct source strengths and positions from successive measurements."""
    inputs=dict(oven_leak_W=0.,hinge_per_s=0.,tray_speed_m_s=0.,tray_drag_W=0.,
                slide_W=0.,implement_W=0.,vapor_transmission=1.)
    sources={}
    if prev is None or not site or site.get('blocked'):
        return inputs,sources
    dt=float(row['t']-prev['t'])
    if not math.isclose(dt,.05,abs_tol=1.e-6):
        raise ValueError('oven acoustics clock')
    o=row['oven']
    # Galley envelope conductance plus the measured door opening. Only a
    # fraction of the closed-cavity loss drives the vent. No fan is assumed.
    rack=site['rack_xyz']
    opening=float(o['door'])
    leak=(.4+125.*opening)*max(0.,o['air_C']-22.)
    hinge=abs(opening-prev['oven']['door'])/dt
    inputs.update(oven_leak_W=leak,hinge_per_s=hinge)
    if leak>1.:
        sources['en_oven_vent']=(rack,min(.006,.000038*math.sqrt(leak)))
    if hinge>.012:
        sources['en_oven_hinge']=(site['oven_joint']['anchor'],min(.013,.004*math.sqrt(hinge-.012)))
    now=row['oven_xyz']
    before=prev['oven_xyz']
    speed=math.dist(now,before)/dt
    # Aerodynamic work proxy, C_d ~1 and 0.025 m² representative projected
    # area. No fictitious robot motor. Distinguish this from tray rubbing.
    drag=.5*1.2*.025*max(0.,speed-.008)**3
    inputs.update(tray_speed_m_s=speed,tray_drag_W=drag)
    if drag>1.e-9:
        sources['en_oven_tray_air']=(now,min(.003,.08*math.sqrt(drag)))
    if math.dist(now,rack)<.19:
        inputs['vapor_transmission']=.14+.86*opening
    # Relative sliding against static supports or loaded tools. Use measured
    # impulses and actual contact centroids. Exclude co-moving portions.
    slip=max(0.,math.dist(now[:2],before[:2])/dt-.001)
    foods=row['xyz_m']
    previous_foods=prev['xyz_m']
    for key,(impulse,point) in row['contacts'].items():
        if impulse<=1.e-6:
            continue
        a,b=key.split('/')
        if a==TRAY or b==TRAY:
            other=b if a==TRAY else a
            if other in foods or other in UNITS or not slip:
                continue
            # Conservative dry sliding coefficient on a rack or counter.
            inputs['slide_W']+=.25*slip*impulse/dt
        else:
            tool,food=(a,b) if a in UNITS else (b,a)
            if tool not in UNITS or food not in foods or food not in previous_foods:
                continue
            delta=[(p-q)-(r-s) for p,q,r,s in zip(
                row['tools'][tool]['xyz_m'],prev['tools'][tool]['xyz_m'],
                foods[food],previous_foods[food])]
            # The jaws press the surface as well as sliding across it.
            shear=max(0.,math.hypot(*delta[:2])/dt-.00035)
            press=max(0.,abs(delta[2])/dt-.001)
            work=(.32*shear+.18*press)*impulse/dt
            inputs['implement_W']+=work
            if work>1.e-8:
                # The loudest contact of one implement represents its patch.
                name='en_oven_'+UNITS[tool]
                gain=min(.023,.19*math.sqrt(work))
                if gain>sources.get(name,(None,0.))[1]:
                    sources[name]=(point,gain)
    if inputs['slide_W']>1.e-8:
        sources['en_oven_slide']=(now,min(.026,.032*math.sqrt(inputs['slide_W'])))
    return inputs,sources


def supplement(sources,inputs,row,prev,site):
    physics,other=terms(row,prev,site)
    if VAPOR in sources:
        pos,gain=sources[VAPOR]
        sources[VAPOR]=(pos,gain*physics['vapor_transmission'])
    inputs.update(physics)
    sources.update(other)
    return sources


def emit(t,row):
    sources=food_sources(t,row,range(len(row['pieces'])))
    return supplement(sources,row['sound_inputs'],row,t.row,t.plan.oven.site)


def matches(a,b):
    if isinstance(a,dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(matches(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple,np.ndarray)):
        return isinstance(b,(list,tuple,np.ndarray)) and len(a)==len(b) and all(matches(x,y) for x,y in zip(a,b))
    return isinstance(b,(int,float,np.number)) and math.isclose(a,b,rel_tol=1.e-6,abs_tol=1.e-9)


def expected(row,prev,site):
    """Independent evaporation ledger and expected microphone endpoints."""
    loss=0.
    xyz=np.zeros(3)
    sources={}
    if prev:
        for a,b in zip(row['pieces'],prev['pieces'],strict=True):
            dg=max(0.,a['vapor_g']-b['vapor_g'])
            if dg:
                loss+=dg
                xyz+=np.asarray(a['xyz'])*dg
        if loss:
            sources[VAPOR]=(xyz/loss,min(.048,36.*loss))
    inputs=dict(evaporated_g=loss,vapor_g_s=20.*loss,immersed_speed_m_s=0.)
    supplement(sources,inputs,row,prev,site)
    return inputs,dict(end_sample=round(48000*row['t']),lag_s=0.,
        sources={key:dict(xyz_m=list(p),gain=g) for key,(p,g) in sources.items()})


class Audit:
    def __init__(self,site):
        self.site=site
        self.counts=Counter()
        self.mismatches=0
        self.silent=0
        self.blocks=0

    def observe(self,row,prev):
        inputs,block=expected(row,prev,self.site)
        self.mismatches+=int(not (matches(inputs,row.get('sound_inputs')) and
                                 matches(block,row.get('sound_block'))))
        if prev:
            self.blocks+=1
            self.counts.update(block['sources'].keys())
            self.silent+=int(not block['sources'])

    def report(self):
        return dict(version=VERSION,blocks=self.blocks,mismatches=self.mismatches,
                    no_added_source=self.silent,source_blocks=dict(self.counts))
