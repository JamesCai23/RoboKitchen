"""04C5. Two segregated charges on one dish, with a real knob and a reduced grill.

The high grill is an extension of the measured electric heat budget. It
redirects a fraction of the Galley element toward exposed horizontal faces
at the 74% detent. It is neither a second power supply nor a native broiler.
No solver stage or elapsed time changes the heat transfer law.
"""
from __future__ import annotations
import math
import numpy as np
from ..bodies import Part
from .meter import impulse
from .oven import TRAY, _inside
POT=tuple(f'ENPotatoSlice{i}' for i in range(8))
LEEKS=('ENCreamLeek0','ENCreamLeek1')
FISH=('ENGrillSalmon0','ENGrillSalmon1')
NAMES=POT+LEEKS+FISH
RAW='ENRawFishBoard'
CREAM='ENLeekSaucer'
PAD='ENPastryPad'
VARIANT='staged-traybake-1'
DIAL=.74
TOSS=600.
ROAST=1200.
GRILL=435.
PH=.014
LH=.012
FH=.030
X=(-.044,.044)
# The two equal oil halves are aggregated into the potato and the leek lots.
G=(263.5/8,)*8+(330.5/2,)*2+(150.,)*2
H=(PH,)*8+(LH,)*2+(FH,)*2
# Equivalent projected areas for irregular 3-D heat-transfer faces.
AREA=(.00222,)*8+(.0129,)*2+(.00632,)*2
R=tuple(math.sqrt(a/math.pi) for a in AREA)
BANDS=((0,8),(8,10),(10,12))


def layout():
    food=[]
    points=[]
    for i,name in enumerate(NAMES):
        if i<8:
            group,color='potato_round',(.95,.79,.39)
            pt=[(i%4-1.5)*.044,(i//4-.5)*.086,PH*.5+.0008]
        elif i<10:
            group,color='creamed_leek',(.68,.82,.36)
            pt=[X[i%2],0.,PH+LH*.5+.0008]
        else:
            group,color='grill_salmon',(.96,.42,.26)
            pt=[X[i%2],0.,PH+LH+FH*.5+.0008]
        food.append(Part(name,G[i],R[i],H[i],color,group))
        points.append(pt)
    return food,np.array(points)


def pair(a,b):
    return '/'.join(sorted((a,b)))


def contact_graph(xyz,temp,impulses,dt):
    """Measured upward support and equal-and-opposite interfacial heat.

    The lowest layers can share weight. Divide their exposed face area across
    pressure patches. A high patch cannot provide support to a lower slice.
    """
    links=[0.]*12
    shade=[0.]*12
    support=[None]*12
    for i,n in enumerate(NAMES):
        if impulses.get(pair(TRAY,n),0.)>1.e-9:
            support[i]=TRAY
    for start,end,next_a,next_b in ((0,8,8,10),(8,10,10,12)):
        for i in range(next_a,next_b):
            patches=[]
            for j in range(start,end):
                press=impulses.get(pair(NAMES[i],NAMES[j]),0.)
                if (press>1.e-9 and xyz[i][2]-xyz[j][2]>.003
                        and abs(xyz[i][0]-xyz[j][0])<.063
                        and abs(xyz[i][1]-xyz[j][1])<.129):
                    patches.append((press,j))
            load=sum(x[0] for x in patches)
            if not load:continue
            if not support[i]:
                choices=[p for p in patches if support[p[1]]]
                if choices:support[i]=NAMES[max(choices)[1]]
            force_frac=min(1.,load/max(.00001,G[i]*.00981*dt))
            for press,j in patches:
                a=min(.9*AREA[i]*math.sqrt(force_frac)*press/load,
                      max(0.,.95*AREA[j]-shade[j]))
                q=130.*a*(temp[j]-temp[i])*dt
                links[i]+=q
                links[j]-=q
                shade[j]+=a
    return links,support,shade


def radiant(row,site,electric_J,shade):
    """A selected high-grill detent intercepts at most 18% of measured input.

    Effective lamp footprint is 20 x 20 cm. The dish is smaller than the
    footprint. Grazing surfaces, shelter and off-centre placement reduce
    exposure. Other element energy stays in the native rack and air.
    """
    o=row['oven']
    rack=site['rack_xyz']
    if (electric_J<=0. or o['door']>.04 or not o['tray_seated']
            or abs(o['dial']-DIAL)>.029):
        return [0.]*12
    result=[]
    for p,a,s in zip(row['pieces'],AREA,shade,strict=True):
        pos=p['xyz']
        x,y=pos[0]-rack[0],pos[1]-rack[1]
        alignment=max(0.,1.-8.*(x*x+y*y))*max(0.,min(1.,p['nz']))
        projected=max(0.,a-s)*alignment if _inside(pos,rack) else 0.
        result.append(electric_J*.18*projected/.040)
    scale=min(1.,.18*electric_J/max(1.e-9,sum(result)))
    return [v*scale for v in result]


def load_topology(row,site,support):
    """Count two independent serving paths, not arbitrary contacts in a stack."""
    pieces=row['pieces']
    rack=site['rack_xyz']
    assigned=[set() for _ in LEEKS]
    for i,leek in enumerate(LEEKS):
        for j,pot in enumerate(POT):
            if (support[j]==TRAY and impulse(row,pot,leek)>1.e-9
                and pieces[j]['xyz'][2]<pieces[8+i]['xyz'][2]-.003):
                assigned[i].add(j)
    fillets=sum(support[10+i]==LEEKS[i] and bool(assigned[i])
                and _inside(pieces[10+i]['xyz'],rack) for i in range(2))
    in_oven=sum(_inside(pieces[i]['xyz'],rack) for i in range(12))
    potato_only=(in_oven==8 and all(support[i]==TRAY and _inside(pieces[i]['xyz'],rack)
                for i in range(8)) and all(impulse(row,CREAM,n)>1.e-9 for n in LEEKS)
                and all(impulse(row,RAW,n)>1.e-9 for n in FISH))
    return potato_only,int(fillets),sum(bool(a) for a in assigned)


class Meter:
    """Measured dwell and order. No phase names and no policy intentions."""
    def __init__(self,site):
        self.site=site
        self.roast=self.grill=self.best=0.
        self.stable=self.grilled_s=0.
        self.preheat=False
        self.early=False
        self.total_J=0.
        self.minimum_extra=1.e9
        self.first_fish=None
        self.loaded_since=None
        self.rack_entries=0
        self.last_state=False
        self.far=False
        self.hot_steps=0
        self.last=None

    def update(self,row,support,top_J):
        o=row['oven']
        previous=self.last
        dt=.05 if previous else 0.
        speed=0. if not previous else max(math.dist(p['xyz'],q['xyz'])/dt for p,q in
                                      zip(row['pieces'],previous['pieces'],strict=True))
        power=0. if not previous else max(0.,(o['oven_J']-previous['oven']['oven_J'])/dt)
        top=sum(top_J)/dt if dt else 0.
        potato,above,paths=load_topology(row,self.site,support)
        all_supported=all(support)
        loaded=o['door']<.04 and o['tray_seated']
        if o['door']<.04 and o['air_C']>=195. and not self.rack_entries:
            self.preheat=True
        if not o['tray_seated'] and math.dist(row['oven_xyz'],self.site['rack_xyz'])>.45:
            self.far=True
        if o['tray_seated'] and o['door']>.9 and self.far:
            self.rack_entries+=1
            self.far=False
        if loaded and potato and 185.<=o['air_C']<=215.:
            self.roast+=dt
        if any(_inside(p['xyz'],self.site['rack_xyz']) for p in row['pieces'][10:]):
            if self.first_fish is None:
                self.first_fish=row['t']
                self.minimum_extra=self.roast
            if self.roast<1180.:self.early=True
        if loaded and above==2 and top>=100.:
            self.grill+=dt
            self.grilled_s+=dt
            self.best=max(self.best,self.grill)
        else:self.grill=0.
        self.total_J+=sum(top_J)
        unheld=(not row.get('suction') and not row.get('fixture') and o['tray_peak_N']==0.)
        landed=(impulse(row,'ENDish',TRAY)>1.e-8 and math.dist(row['oven_xyz'],row['plate_xyz'])<.025
                and o['tray_nz']>.975 and all_supported and paths==2 and
                all(support[10+i]==LEEKS[i] for i in range(2)))
        if landed and unheld and speed<=.02 and power<1.e-6 and o['dial']<.01 and o['door']<.04:
            self.stable+=dt
        else:self.stable=0.
        self.last=row
        return dict(oven_effective_C=o['air_C'],active_power_W=power,potato_roast_s=self.roast,
                    slice_count=8.,potato_solo=int(potato),fish_above_leeks_count=above,
                    supported_leek_count=paths,top_heat_W=top,top_heat_s=self.best,
                    support_fraction=sum(bool(s) for s in support)/12.,
                    unheld_fraction=float(unheld),max_speed_m_s=speed,
                    potato_soft_frac=sum(p['set_frac'] for p in row['pieces'][:8])/8.,
                    fish_opaque_count=sum(p['core_C']>=63. and p['set_frac']>=.40 for p in row['pieces'][10:]),
                    fish_core_min_C=min(p['core_C'] for p in row['pieces'][10:]),
                    served_fraction=float(landed))
