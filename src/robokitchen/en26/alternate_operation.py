"""Private alternative-order checks. No controller names or recorded outcomes."""
import math
from .registry import check
from .physical import missed


def finite(x):
    check(type(x) in (int,float) and math.isfinite(x),'missing physical scalar')
    return x


def packet(row,key):
    steps=row[key]
    check(isinstance(steps,list) and len(steps)==4
          and all(type(s['step']) is int for s in steps)
          and [s['step'] for s in steps]==list(range(4*row['tick']-3,4*row['tick']+1)),
          'incomplete '+key)
    return steps


def rack_pair(row,v,final):
    fields=('jug_slot_mm','funnel_slot_mm')
    limits=[final[k][1] for k in fields]
    original=[finite(v[k]) for k in fields]
    check(min(original)>=0,'negative rack distance')
    if 'rack_steps' not in row:
        # Old distances refer to specific seats, never to nearest seats.
        # A plausible reversal cannot be decided from those two scalars.
        if all(abs(d-351.)<=tol for d,tol in zip(original,limits)):
            return 'unknown'
        return 'original' if all(d<=tol for d,tol in zip(original,limits)) else None
    steps=packet(row,'rack_steps')
    possible={(0,2),(2,0)}
    for s in steps:
        d,loads=s['distance_mm'],s['load_N']
        check(len(d)==2 and all(len(x)==2 for x in d) and len(loads)==3
              and all(len(x)==3 for x in loads),'incomplete saddle channels')
        check(all(finite(x)>=0 for pair in d for x in pair),'invalid saddle distance')
        for row_loads in loads:
            for x in row_loads:finite(x)
        for a,b in tuple(possible):
            if not (d[0][a//2]<=limits[0] and d[1][b//2]<=limits[1]
                    and loads[0][a]>0 and loads[1][b]>0 and loads[2][1]>0):
                possible.discard((a,b))
    check(all(abs(d[i][i]-original[i])<1e-5 for i in (0,1)),'conflicting rack distances')
    check(len(possible)<=1,'ambiguous rack support')
    return ('original' if (0,2) in possible else 'reversed') if possible else None


class Zones:
    """Distinct continuous witnesses for both channels, never summed over gaps."""
    def __init__(self, reset, spec, hz):
        self.spec,self.hz=spec,hz
        self.stages={s['stage']:s for s in spec['ordered']}
        self.previous=reset
        self.native=None
        self.by_zone={'test':{},'power':{}}
        self.since={}
        self.anchor=None

    def step(self,row,spans,violations):
        tick=row['tick']
        dense='zone_steps' in row
        if self.native is None:self.native=dense
        check(self.native==dense,'mixed induction telemetry')
        sub=packet(row,'zone_steps') if dense else [dict(values=row['values'])]
        prior=set(spans)
        off=True
        hz=self.hz*len(sub)
        for index,s in enumerate(sub,1):
            k=(tick-1)*len(sub)+index
            v=s['values']
            for name in missed(v,self.spec['always']):violations.setdefault(name,tick)
            # Original driver uses u<.01. At .01 it still senses the pan.
            isolated=all(0<=finite(v[z+'_dial'])<.01 and finite(v[z+'_W'])==0 for z in 'ab')
            off=off and isolated
            if dense:
                check(len(s['seat'])==len(s['cover'])==2 and len(s['normal_Ns'])==3 and
                      all(type(c) is bool for c in [*s['seat'],s['rack']]),'missing zone contacts')
                xyz=s['bodies']
                check(len(xyz)==3 and all(len(p)==3 and all(math.isfinite(finite(x)) for x in p) for p in xyz),
                      'incomplete vessel pose')
                if isolated:self.anchor=None
                elif self.anchor is None:self.anchor=xyz
                elif any(math.dist(p,q)*1000>self.spec['always']['live_move_mm'][1]
                         for p,q in zip(self.anchor,xyz)):
                    violations.setdefault('live_move_mm',tick)
                normal=list(map(finite,s['normal_Ns']))
                cover=list(map(finite,s['cover']))
                supports=[s['seat'][i] and normal[i+1]>0 and cover[i]>=.88 for i in range(2)]
                seated=all(supports) and s['rack'] and normal[0]>0
            else:
                # Legacy heat() already required all four load steps, glass
                # seating, overlap and watt integration before projection.
                seated=finite(row['support_N'])>0
                supports=[seated,seated]
            tests={}
            for i,z in enumerate('ab'):
                w=finite(v[z+'_W'])
                gain=finite(v[z+'_J'])-finite(self.previous[z+'_J'])
                check(gain>=-1e-7 and w>=0,'invalid induction energy')
                if dense:
                    check(abs(gain-w/hz)<1e-6,'inconsistent delivered joules')
                    if w>0:check(s['seat'][i] and cover[i]>=.88,'unseated power')
                prefix=z+'_'
                for name in ('test','power'):
                    limits={key:b for key,b in self.stages[name]['limits'].items() if key.startswith(prefix)}
                    ok=not missed(v,limits)
                    if name=='power':
                        ok=ok and 'seat' in prior and supports[i] and gain>0 and finite(v[z+'_dial'])>=.01
                    tests[name,z]=ok
            tests['isolate','']='test' in prior and isolated
            tests['seat','']='isolate' in prior and seated and not missed(v,self.stages['seat']['limits'])
            for (name,z),ok in tests.items():
                if name in prior:continue
                key=(name,z)
                if not ok:
                    self.since.pop(key,None)
                    continue
                start=self.since.setdefault(key,k)
                if k-start<math.ceil(self.stages[name]['hold_s']*hz):continue
                span=[(start+len(sub)-1)//len(sub),tick]
                if z:
                    pair=self.by_zone[name]
                    pair.setdefault(z,dict(ticks=span,samples=[start,k],hz=hz))
                    if len(pair)==2:
                        spans.setdefault(name,[min(x['ticks'][0] for x in pair.values()),tick])
                else:spans.setdefault(name,span)
            self.previous=v
        if dense:
            check(row['values']==self.previous,'stale induction endpoint')
            support=min(min(s['normal_Ns']) for s in sub)*hz if all(s['rack'] and all(s['seat']) for s in sub) else 0.
            check(abs(support-finite(row['support_N']))<1.e-6,'inconsistent support packet')
        return off
