"""Supplementary EN microphone excitations from two successive observations.

No action, target, phase, score or frame tags participate. Native impacts,
tap, burner, hood and pot-temperature ambience remain untouched. Gains are
small relative amplitudes, not acoustically calibrated pressure measurements.
"""
from math import dist,isfinite,sqrt

ACTIVE=frozenset(('01E','03M','04M','05M','06M','07M','07E','09M','10E','10M'))
VERSION='appliance-1'


def sources(prev,row):
    dt=row['time_s']-prev['time_s']
    if abs(dt-.05)>1.e-6:
        raise ValueError('appliance audio requires adjacent physical ticks')
    p,q=row['xyz_m'],prev['xyz_m']
    m,old=row.get('metrics',{}),prev.get('metrics',{})
    out={}
    def emit(ch,xyz,amplitude):
        if amplitude<=1.e-5:
            return
        pos=tuple(map(float,xyz))
        if len(pos)!=3 or not all(map(isfinite,(*pos,amplitude))):
            raise ValueError('invalid appliance source')
        out['en_appliance_'+ch]=(pos,min(.044,float(amplitude)))
    def flux(ch,at,rate,coefficient=.00125):
        if rate>.01:
            emit(ch,at,coefficient*sqrt(rate))
    def delta(k):
        return (m[k]-old[k])/dt
    def rub(a,b,ch,amp=.022):
        pair='/'.join(sorted((a,b)))
        force=row['contacts_Ns'].get(pair,0.)/dt
        if force<.002 or pair not in prev['contacts_Ns']:
            return
        # In-plane work on horizontal supports. Omit normal settling and avoid
        # counting the leading impulse already handled by the contact renderer.
        relative=[p[a][i]-q[a][i]-(p[b][i]-q[b][i] if b in p else 0.) for i in (0,1)]
        slip=dist(relative,(0.,0.))/dt
        if slip>.003:
            emit(ch,row.get('contact_m',{}).get(pair,p[a]),amp*sqrt(min(slip,.55)*force))
    if 'FoldingBase' in p:
        for name in ('WestPanel','EastPanel','NorthPanel','SouthPanel'):
            # Relative panel normal in the moving bag frame. A rigid carry
            # produces no crease noise even when its attitude changes.
            def normal(r):
                a,b=r['rot']['FoldingBase'],r['rot'][name]
                return [sum(a[i][j]*b[i][2] for i in range(3)) for j in range(3)]
            rate=dist(normal(row),normal(prev))/dt
            if rate>.035:
                emit('crease_'+name,p[name],.0016*sqrt(rate))
    if 'SoupKettle' in p:
        flux('decant',m['rim_m'],m['flow_ml_s'])
        for dish in ('SidePlateA','SidePlateB','SidePlateC'):
            rub('PlateScraper',dish,'scrape_'+dish,.043)
    if 'SprayArm' in p:
        # Pump spray is independent of the sink feed. Both the cycle and
        # measured angular velocity are required for positive spray flow.
        flux('recirculation',p['SprayArm'],m['spray_ml_s'],.0027)
        if 'SumpScreen' in p:
            flux('screen_runoff',p['SumpScreen'],delta('filter_rinse_ml'),.00069)
        for glass,rate in m.get('glass_exit_ml_s',{}).items():
            flux('glass_'+glass,p[glass],rate)
    if 'HalfShelf' in p:
        flux('shelf_runoff',p['HalfShelf'],delta('drained_ml'),.0008)
        # Aggregate a slow leak into 0.08 g drops at the receiver. A
        # stationary liquid inventory cannot emit repeating drip events.
        grams=.08*(int(m['isolated_g']/.08)-int(old['isolated_g']/.08))
        flux('spill_tray',p['SpillCup'],grams/dt,.0016)
        rub('HalfShelf','Towel','terry',.016)
    if 'DeliveryTote' in p:
        for name in ('Napa','Milk18','Milk20'):
            rub(name,'DeliveryTote','crate_'+name,.012)
        rub('DeliveryTote','Collider1','crate_slide',.018)
        for name in ('ColdStock0','Milk18','Milk20'):
            speed=dist(p[name],q[name])/dt
            if speed>.014:
                emit('carton_'+name,p[name],.006*sqrt(min(speed,.6)))
    if 'oven' in row:
        if 'UpperGrid' in p:
            # Stack flow at the oven opening. Relative velocity follows
            # buoyancy over the measured aperture. A shut or cold oven
            # remains silent, even when its heating element is energised.
            excess=max(0.,row['oven']['air_C']-22.)
            fraction=max(0.,min(1.,(m['door_deg']-1.)/80.))
            if excess>1. and fraction>0.:
                speed=sqrt(2.*9.81*.46*excess/(295.15+excess))
                emit('hot_air',p['Door'],.0031*speed*fraction)
            for side in ('LeftRunner','RightRunner'):
                rub('UpperGrid',side,'grid_'+side,.025)
            for tray,base in (('LowBake','Rack_shape'),('HighBake','UpperGrid')):
                rub(tray,base,'enamel_'+tray,.018)
        if 'Roaster' in p:
            vapor=(row['oven']['vented_g']-prev['oven']['vented_g'])/dt
            if vapor>.001:
                emit('vent',p['Roaster'],.009*sqrt(vapor))
    for n,state in row.get('hob',{}).items():
        # Water motion while a vessel is carried. Gravity wave amplitude is
        # only a proxy. Keep temperature-driven hiss in the native renderer.
        if state['water_g']>0:
            speed=dist(p[n],q[n])/dt
            if speed>.012:
                emit('sloshing_'+n,p[n],.019*sqrt(min(.7,speed)*state['water_g']*.001))
        steam=(state['steam_g']-prev['hob'][n]['steam_g'])/dt
        if steam>.001:
            emit('vapor_'+n,p[n],.011*sqrt(steam))
    return out
