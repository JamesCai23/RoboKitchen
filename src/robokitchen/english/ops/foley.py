"""Material signals from measured motion, wet area, impulses and flow.

Commit inside the native 50 ms audio tick, before any frame/trace is emitted.
The quantity proportional to excitation is an uncalibrated gain, never a dB
prediction. Continuous noise is spatialized by the original microphone.
"""
import math
import numpy as np
from .common import hit

from .fresh import foley as fresh_foley
from .appliance import foley as appliance_foley
VERSION='wet-slip-2'
ACTIVE={'09E','02P','02M','08M','06E','08E','01M'} | set(fresh_foley.ACTIVE) | set(appliance_foley.ACTIVE)

def sources(prev,row):
    out={}
    p=row['xyz_m']
    old=prev['xyz_m']
    dt=row['time_s']-prev['time_s']
    if abs(dt-.05)>1.e-6:raise ValueError('unpaired physical sound block')
    def speed(name,xy=False):
        k=2 if xy else 3
        return math.dist(p[name][:k],old[name][:k])/dt
    def emit(tag,pos,gain):
        if gain>1.e-5:out['en_ops_'+tag]=(list(map(float,pos)),min(.052,float(gain)))
    def rub(a,b,scale,tag):
        force=hit(row,a,b)/dt
        if force<=0:return
        d=np.subtract(p[a],old[a])
        if b in p:d-=np.subtract(p[b],old[b])
        v=float(np.linalg.norm(d)/dt)
        # The settled normal load is silent. Gate sub-mm/s solver jitter.
        if v>.002:
            emit(tag,p[a],scale*math.sqrt(force*min(.56,v)))
    if 'SoupLadle' in p:
        from .ladle import L,P,D,R,POT,POT_R,RINSE,Z
        f=row['liquid_ml']
        ladle=p[L]
        v=speed(L)
        immersed=0.
        if math.dist(ladle[:2],POT[:2])<POT_R:immersed=f['level_m'][P]-ladle[2]
        if np.all(abs(ladle[:2]-RINSE[:2])<[.059,.100]):immersed=Z+.073-ladle[2]
        if v>.003 and immersed>0:
            emit('wet_motion',ladle,.11*min(.4,v)*min(1.,immersed/.038))
        if f['pour_ml']>.01:
            emit('pour',f['outlet_m'],.0019*math.sqrt(f['pour_ml']/dt))
        rub(L,R,.048,'rest')
        rub(D,'Worktop0_shape',.024,'cloth')
    m=row.get('metrics',{})
    if m.get('pour_ml_s',0.)>.05 and 'GlassJug' in p:
        vessel=max((k for k in ['GlassJug','Graduate'] if k in p),key=lambda k:1-row['rot'][k][2][2])
        emit('measure',p[vessel],.0020*math.sqrt(m['pour_ml_s']))
    if m.get('brush_N',0.)>.01:
        from .filterset import D,B
        rub(B,D,.065,'brush')
    if 'boards' in row and 'AmberBrush' in p:
        for n in row['boards']:
            rub('AmberBrush',n,.047,'scrub_'+n)
    if 'BasketStrainer' in p:
        # Discharge noise from measured throughflow only. Native input jet
        # remains the only tap sound. No noise from a dry outlet.
        flow=m.get('drain_ml_s',0.)
        if flow>1.5:emit('outlet',(.72,.282,.729),.0021*math.sqrt(flow-1.5))
    if 'DryPad' in p:
        for pair in row['contacts_Ns']:
            a,b=pair.split('/')
            if 'DryPad' in (a,b):
                rub('DryPad',b if a=='DryPad' else a,.026,'worktop')
    if 'LinenPad' in p:
        rub('LinenPad','SlottedBlade',.032,'blade_rub')
        rub('LinenPad','StoneRest',.032,'rest_rub')
    return out

def attach(mic,key):
    if key not in ACTIVE:return mic
    from .sound_clock import TickMicrophone
    return TickMicrophone(mic)

def record(t,row):
    mic=t.k.microphone
    if t.key in ACTIVE:
        extra=sources(t.last,row)
        if t.key in fresh_foley.ACTIVE:extra.update(fresh_foley.sources(t.last,row))
        if t.key in appliance_foley.ACTIVE:extra.update(appliance_foley.sources(t.last,row))
        mic.commit({'t':row['time_s']},extra)
        row['sound_block']=dict(version=VERSION,end_sample=mic.samples,sources=extra)
    pcm=mic.pcm[-1]
    t.rec.pcm.append(pcm)
    t.rec.w.writeframesraw(pcm.tobytes())
