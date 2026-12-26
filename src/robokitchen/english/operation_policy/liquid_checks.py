"""Gravity-limited cup outflow and local water-film removal.

All distances are SI. The fixture measures each liquid balance in mL. Each
calculation starts from the preceding tick, before applying new observations.
"""
from functools import lru_cache
from math import acos, cos, dist, exp, hypot, pi, sqrt

from .contact_witness import project_into_actor
from .observers import impulse, test, xyz
from .scoring import require

SLICES=tuple(-.999+1.998*i/70 for i in range(71))
CHORDS=tuple((x,sqrt(1.-x*x)) for x in SLICES)
AREA_NORMALIZER=pi/sum(y for _,y in CHORDS)


@lru_cache(maxsize=1)
def glass_chords():
    """48-point Gauss-Legendre quadrature without a numerical dependency."""
    points=[]
    for j in range(1,25):
        x=cos(pi*(j-.25)/48.5)
        for _ in range(10):
            p,q=1.,x
            for k in range(2,49):p,q=q,((2*k-1)*x*q-(k-1)*p)/k
            derivative=48*(p-x*q)/(1.-x*x)
            x-=q/derivative
            if abs(q)<1e-14:break
        weight=4./(sqrt(1.-x*x)*derivative**2)
        points.extend(((-x,weight),(x,weight)))
    return tuple(points)


def capacity(vertical,radius,height,glass=False):
    """Integrate a tilted cylinder below the lowest point of its rim."""
    if vertical<=0.:return 0.
    depth=height-.006
    full=pi*radius**2*depth*1.e6
    if vertical>=1.:return full
    tangent=radius*sqrt(1.-vertical*vertical)/vertical
    if not glass and 2.*tangent<=depth:
        return pi*radius**2*(depth-tangent)*1.e6
    chords=glass_chords() if glass else CHORDS
    area=1. if glass else AREA_NORMALIZER
    volume=sum(max(0.,depth-(1.-x)*tangent)*weight for x,weight in chords)
    return min(full,volume*radius**2*1.e6*area)


def drained(row,actor,available,diameter,height,rate,hz,glass=False):
    head=capacity(row["rot"][actor][2][2],diameter*.5,height,glass)
    return min(rate/hz,max(0.,available-head))


SOUP_SPOTS=tuple((x,y+.2675,v) for x,y,v in (
    (-.816,-.004,.165),(-.801,.010,.025),(-.776,.005,.095),(-.745,-.006,.200),
    (-.728,.007,.035),(-.701,.002,.161),(-.681,-.012,.030),(-.653,.005,.109)))
MEASURE_SPOTS=((.280,-1.604,.125),(.292,-1.622,.041),(.332,-1.617,.206),(.352,-1.598,.117),
               (.367,-1.608,.138),(.396,-1.594,.067),(.427,-1.622,.112),(.439,-1.619,.134))


def film(rows,hz,soup):
    """Project each droplet into the moving cloth frame before crediting pickup."""
    if soup:
        actor,spots,floor,half,scale="CounterCloth",SOUP_SPOTS,.915,(.0385,.026),.027
        supports=("Worktop0_shape",)
    else:
        actor,spots,floor,half,scale="DryPad",MEASURE_SPOTS,.914,(.0415,.038),.028
        supports=("Proxy_002","Rinse","Rinse_shape")
    remaining=[v for _,_,v in spots]
    initial=sum(remaining)
    last=xyz(rows[0],actor)
    error=travel=0.
    covered=set()
    touches=0
    for i,r in enumerate(rows):
        p=xyz(r,actor)
        R=r["rot"][actor]
        force=sum(impulse(r,actor,n) for n in supports)*hz
        if soup:
            touching=force>0. and p[2]<=floor+.009 and R[2][2]>.97
        else:
            touching=force>.1 and abs(p[2]-floor-.007)<.0025 and R[2][2]>.965
        if i and touching:
            slip=dist(p[:2],last[:2])
            if not soup:slip=min(.024,slip)
            hit=False
            for j,(x,y,_) in enumerate(spots):
                u,v,_=project_into_actor((x,y,floor),(p,R))
                if abs(u)<half[0] and abs(v)<half[1] and slip>0.:
                    remaining[j]*=exp(-slip/scale)
                    covered.add(j)
                    hit=True
            if hit:
                travel+=slip
                touches+=1
        m=r["metrics"]
        if soup:
            amounts=r["counter_spots_ml"]
            uptake=m["cloth_uptake_ml"]
            level=m["counter_ml"]-m["spill_ml"]
        else:
            details=r["island_wipe"]
            amounts=details["drops_ml"]
            level=m["route_water_ml"]
            uptake=details["cloth_ml"]
            error=max(error,abs(force-details["contact_N"]),abs(force-m["wipe_N"]))
        require(len(amounts)==len(spots),"film:wrong_inventory")
        error=max(error,abs(level-sum(remaining)),abs(initial-uptake-level),
                  max(abs(a-b) for a,b in zip(remaining,amounts)))
        last=p
    return test(error<.0001 and travel>(.05 if soup else .015) and
                sum(remaining)<min(initial,1.) and len(covered)==len(spots),
                initial_ml=initial,remaining_ml=sum(remaining),wicked_ml=initial-sum(remaining),
                touched=len(covered),spots=len(spots),frames=touches,travel_mm=travel*1000.,
                max_error=error)
