"""Read-only checks beyond endpoint inventory and time limits.

No controller stage labels are consulted. Results are observation tests of
the model, not a calibration to measured food behaviour.
"""
import math
from .common import hit

def crumb_support(rows,n):
    for r in rows[-21:]:
        w=r['crumbs']
        p=r['xyz_m'][n]
        if any(x<a or x>b for x,a,b in zip(p,w['min_m'],w['max_m'])) or not hit(r,n,'Catch'):return False
    # The mass must have been moved by the blade into the supported zone.
    return any(hit(r,n,'SlottedBlade') for r in rows) and math.dist(rows[0]['xyz_m'][n],p)>.034

def grease(rows):
    blade='SlottedBlade'
    rest='StoneRest'
    cloth='LinenPad'
    soil=rows[0]['grease_g'].copy()
    pieces=[n for n in soil if n.startswith('Tortilla')]
    seen=set()
    old={}
    for r in rows:
        p=r['xyz_m']
        for n in pieces:
            if hit(r,blade,n)>0 and n not in seen:
                seen.add(n)
                soil[n]-=.016
                soil[blade]+=.016
        for n in [blade,rest]:
            relative=tuple(a-b for a,b in zip(p[n][:2],p[cloth][:2]))
            if hit(r,cloth,n)>.0001:
                slip=min(.012,math.dist(relative,old.get(n,relative)))
                transferred=soil[n]*(-math.expm1(-slip/.020))
                soil[n]-=transferred
                soil[cloth]+=transferred
            old[n]=relative
        if any(abs(v-r['grease_g'][k])>1.e-6 for k,v in soil.items()):return False
        if abs(soil[blade]-r['metrics']['blade_oil_g'])>1e-6 or abs(soil[rest]-r['metrics']['rest_oil_g'])>1e-6:return False
    return len(seen)==6

def soup(rows,expected):
    # Independent reconstruction from the displaced tool and cloth. A passage
    # through the air cannot satisfy immersion or wipe contact.
    swept=wash=0.
    residual=.82
    from .counter import SPOTS,LANE,SIZE,PICKUP_M
    from .skimmer import AREA
    cross_section=AREA if 'hydrostatics' in rows[0] else math.pi*.029**2
    local='counter_spots_ml' in rows[0]
    levels=[v for _,_,v in SPOTS]
    for i,r in enumerate(rows):
        p=r['xyz_m']['SoupLadle'];w=r['xyz_m']['CounterCloth']
        f=r['liquid_ml']
        if i:
            prev=rows[i-1]['xyz_m']
            dx=math.dist(p[:2],prev['SoupLadle'][:2])
            if abs(p[0]+1.251)<.143 and abs(p[1]-.157)<.135 and p[2]<.976:swept+=dx
            if abs(p[0]+1.565)<.054 and abs(p[1]-.11)<.085 and p[2]<.973:
                wash=min(1520.,wash+abs(p[2]-prev['SoupLadle'][2])*cross_section*1.e6)
            if local:
                # Reconstruct the eight inventories independently in pad coordinates.
                R=r['rot']['CounterCloth']
                if w[2]<=.924 and R[2][2]>.97 and hit(r,'CounterCloth','Worktop0_shape')>0.:
                    factor=math.exp(-math.dist(w[:2],prev['CounterCloth'][:2])/PICKUP_M)
                    for j,(x,y,_) in enumerate(SPOTS):
                        delta=(x-w[0],y+LANE-w[1],.915-w[2])
                        if all(abs(sum(delta[k]*R[k][axis] for k in range(3)))<SIZE[axis]/2 for axis in (0,1)):
                            levels[j]*=factor
                residual=sum(levels)
            elif w[2]<.924 and abs(w[1]-.308)<.045 and -.868<w[0]<-.635:
                if any('CounterCloth' in k.split('/') and value>0. for k,value in r['contacts_Ns'].items()):
                    residual*=math.exp(-abs(w[0]-prev['CounterCloth'][0])/.054)
        if local:
            observed=r.get('counter_spots_ml',[])
            if len(observed)!=len(levels) or any(abs(a-b)>1.e-6 for a,b in zip(observed,levels)):return False
        m=r['metrics']
        tests=dict(stir_path_mm=swept*1000,wash_ml=wash,counter_ml=residual+f['spill'],
                   cloth_uptake_ml=.82-residual,ladle_soil_g=f['remaining_soil']*.25)
        if any(k not in m or abs(m[k]-v)>1.e-4 for k,v in tests.items()):return False
        if abs(f['pot']+f['cup']+sum(f['bowls'].values())+f['spill']-expected)>.01:return False
    return swept>=.05 and wash>=10. and residual<.22
