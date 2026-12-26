"""05C5 virtual microwave diagnostic. The remaining mousse operations stay missing."""
import math
from .physical import samples,local,hit
from .salad import _axis


def microwave_rows(path,meta,info,errors):
    vessel,case,spoon='ENMix','miniOven','ENChocolatePaddle'
    chocolate=[i for i,p in enumerate(meta['parts']) if p['group']=='dark_chocolate']
    if len(chocolate)!=15:
        raise ValueError('unknown chocolate batch')
    if any(meta['parts'][i]['input_g']!=10 for i in chocolate):
        raise ValueError('wrong chocolate mass')
    disabled=False
    pulses=[]
    stirring=set()
    old_tip=None
    interval=longest=distance=energy=0.
    stirs=0
    running=False
    faults=set()
    for previous,row,_,_ in samples(path,meta):
        dt=meta['dt_s'] if previous else 0.
        tools=row['tools']
        origin=tools[case]['xyz_m']
        rotation=tools[case]['quat']
        bowl=tools[vessel]
        def axis(n,j):
            return local(_axis(tools[n]['quat'],j),[0,0,0],rotation)
        def relative(n):
            return local(tools[n]['xyz_m'],origin,rotation)
        hinge=axis('ENMicroDoor',0)
        dial=axis('ENMicroPower',2)
        angle=math.degrees(math.atan2(hinge[1],hinge[0]))
        knob=math.degrees(math.atan2(dial[0],dial[2]))
        x,y,z=relative(vessel)
        seated=(hit(row,case,vessel)>1e-9 and math.hypot(x+.035,y)<.032 and abs(z-.038)<.003
                and axis(vessel,2)[2]>.985)
        chunks=[row['pieces'][i] for i in chocolate]
        loaded=[local(p['xyz'],bowl['xyz_m'],bowl['quat']) for p in chunks]
        latch=(seated and abs(angle)<.75 and math.dist(relative('ENMicroDoor'),[-.198,-.176,.131])<.003
               and math.dist(relative('ENMicroPower'),[.169,-.177,.134])<.002
               and all(math.hypot(x,y)<.075 and .002<z<.084 for x,y,z in loaded))
        if knob<=2:
            disabled=False
        elif not latch:
            disabled=True
        watts=680*max(0.,min(1.,(knob-2)/88)) if latch and not disabled else 0.
        energy+=watts*dt
        if abs(watts-row['micro']['power_W'])>.01 or abs(.49*watts*dt-row['heat_J'])>.001:
            faults.add('microwave interlock or energy mismatch')
        tip=local(tools[spoon]['xyz_m'],bowl['xyz_m'],bowl['quat'])
        touches={i for i in chocolate if hit(row,meta['parts'][i]['name'],spoon)>1e-9}
        fixture=row.get('fixture') or {}
        if watts>0:
            if not running:
                pulses.append([row['time_s'],row['time_s']])
            pulses[-1][1]=row['time_s']
            interval+=dt
            longest=max(longest,interval)
            stirring.clear()
            distance=0.
        elif (old_tip and touches and angle< -65 and not seated and fixture.get('body')==spoon
              and fixture['peak_N']>0 and .002<tip[2]<.062 and math.hypot(*tip[:2])<.06):
            delta=math.dist(tip[:2],old_tip[:2])
            if delta<.02:
                distance+=delta
                stirring.update(touches)
                if interval>0 and distance>=.06 and len(stirring)>=3:
                    stirs+=1
                    interval=0.
        running=watts>0
        old_tip=tip
        s=dict(active_power_W=row['power_W']+watts,max_microwave_interval_s=longest,
               chocolate_liquid_frac=sum(p['melt_frac'] for p in chunks)/15,
               chocolate_C=sum(p['core_C'] for p in chunks)/15)
        yield dict(time_s=row['time_s'],signals=s)
    if abs(energy-meta['virtual_source_J'])>.001 or abs(.49*energy-meta['absorbed_J'])>.001:
        faults.add('microwave energy balance')
    if not stirs or len(pulses)<2:
        faults.add('missing measured stir between heating intervals')
    info.update(last_signals=s,source_J=energy,pulses_s=pulses,measured_stirs=stirs,
                fixture_scope='virtual microwave diagnostic')
    errors.extend(sorted(faults))
    errors.append('microwave fixture only')
