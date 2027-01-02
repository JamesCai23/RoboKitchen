"""Metric kitchen layout and 20 Hz operator trajectories. Coordinates are pan-relative."""
import math
from bisect import bisect_right
import numpy as np
ORIGIN = np.array([-1.594, -.736, .929])
R = .148
DT = .05
WELLS = np.array([[-.064,-.061], [.061,-.067], [.065,.061], [-.063,.066]])
PLATES = np.array([[.302,-.126],[.302,.128]])
AMBIENT = 21.
# The film uses two 400 g tins. Piece weights below are simulation allocations.
CUPS = {
    'Oil': (-.197,-.284,.026,.033, [('oil',13.65,32)]),
    'Onion': (-.225,-.171,.065,.064,[('onionA',103.,128),('onionB',112.,136)]),
    'Spice': (-.23,-.057,.037,.043,[('chilli',12.,49),('garlic',5.1,42),('stalk',4.,45)]),
    'CanA': (-.228,.055,.046,.083,[('tomatoA',232.,21),('juiceA',168.,110)]),
    'CanB': (-.224,.167,.046,.083,[('tomatoB',228.,22),('juiceB',172.,110)]),
    'Sugar': (-.225,.258,.027,.027,[('sugar',4.1,32)]),
    'Season': (-.207,.332,.027,.024,[('salt',1.,24),('pepper',.3,23)]),
    **{'Leaves'+str(i):(-.152+.061*(i%2),-.295-.062*(i//2),.025,.030,
                       [('leaf',2.,10-i%2)]) for i in range(4)}}
EGGS = np.array([[.006,-.221], [.071,-.236], [.010,-.295],[.077,-.308]])
BREAD = np.array([[.058,.297],[.140,.300],[.051,.367],[.135,.371]])
BREAD_G = [28.,31.,27.,30.]
WHITE_G = [33.,32.,35.,34.]
YOLK_G = [17.,18.,17.5,16.5]
SHELL_G = [5.8,6.,5.9,5.7]
SPOON = np.array([.172,-.309,.023])
LID = np.array([-.018,.56,.002])
def mix(a,b,t):
    t=np.clip(t,0,1); return np.asarray(a)+(np.asarray(b)-a)*(t*t*(3-2*t))
def route(frac, keys):
    for (a,p),(b,q) in zip(keys,keys[1:]):
        if frac<=b: return mix(p,q,(frac-a)/(b-a))
    return np.asarray(keys[-1][1],float)
def xyz(xy,z): return [*xy,z]
class Plan:
    def __init__(self, near_miss=False, *, full=False):
        self.full=full
        self.near_miss=near_miss
        self.steps=[]; self.ends=[]; self.total=0
        add=self.add
        add('raw',.7)
        add('pour',3.2,'Oil')
        add('heat_oil',18)
        for cup in ['Onion','Spice']:add('pour',3.2,cup)
        add('sweat',10,None,30)
        for cup in ['CanA','CanB','Sugar']:add('pour',3.2,cup)
        add('reduce',20,None,30)
        add('pour',3.2,'Season')
        for i in range(4):add('well',1.65,i)
        for i in range(4):add('open',4.,i)
        add('cover',2.2);add('poach',12,None,30);add('uncover',2.4)
        add('inspect',1.)
        for i in range(4):add('pour',3.2,'Leaves'+str(i))
        add('present',1.)
        for i in range(3):add('serve',5.4,i)
        # Plate the four bread sides before the last scoop. Keep one
        # uninterrupted view from the last load through the diagnostic dip.
        for i in range(4):add('bread',2.6,i)
        add('serve',5.4,3)
        add('dip',2.8);add('release',1.35)
    def add(self,label,seconds,arg=None,clock=1):
        if self.full and label in ('sweat','reduce','poach'):
            seconds*=clock
            clock=1
        self.steps.append((label,seconds,arg,clock))
        self.total+=round(seconds/DT)
        self.ends.append(self.total)
    def phase(self,tick):
        i=min(bisect_right(self.ends,tick),len(self.steps)-1)
        label,seconds,arg,scale=self.steps[i]; start=self.ends[i-1] if i else 0
        return label,arg,(tick-start)/(20*seconds),scale
    def target(self,name,tick,centres,study=None):
        label,arg,u,_=self.phase(tick)
        base=centres[name].copy()
        angle=0.;hold=True
        if name in CUPS and label=='pour' and arg==name:
            dest=[-.035,.003,.14 if name.startswith('Can') else .11]
            if name.startswith('Leaves'):
                i=int(name[-1])
                w=WELLS[i]
                dest=xyz(w+[-.029,np.sign(w[1])*.016],.122)
            path=[(0,base),(.17,base+[0,0,.13]),(.36,dest),(.70,dest),(.82,dest),(.92,base+[0,0,.13]),(1,base)]
            base=route(u,path); angle=float(route(u,[(0,0),(.36,0),(.5,2.18),(.70,2.35),(.82,0),(1,0)]))
        if name.startswith('Shell'):
            i=int(name[5]); side=(-1,1)[int(name[-1])]
            if label=='open' and arg==i:
                well=WELLS[0 if self.near_miss else i]
                at=np.array(xyz(well,.093))
                mid0=xyz(EGGS[i],.025)
                mid=route(u,[(0,mid0),(.18,xyz(EGGS[i],.157)),(.40,at),(.71,at),(.87,xyz(EGGS[i],.157)),(1,mid0)])
                sep=float(route(u,[(0,.01),(.40,.01),(.56,.039),(.73,.039),(.9,.022),(1,.022)]))
                base=mid+[0,side*sep,0]
            if tick>=self.ends[self.steps.index(('open',4.,i,1))]:base[1]+=side*.012
        if name=='Spoon':
            if label in ('sweat','reduce','well','serve'):
                if label in ('sweat','reduce'):
                    v=u*math.pi*2*(2 if label=='sweat' else 4)
                    # Turn the spoon edge down over the pan. Drain inside the rim.
                    goal=np.array([.077*math.sin(v),.078*math.sin(v*.75),.055])
                    base=route(u,[(0,base),(.035,[.12,-.12,.155]),(.075,[.04,0,.13]),(.12,goal),
                                  (.87,goal),(.93,[.04,0,.135]),(.965,[.12,-.12,.155]),(1,base)])
                    angle=float(route(u,[(0,0),(.035,0),(.075,-1.25),(.93,-1.25),(.965,0),(1,0)]))
                elif label=='well':
                    w=WELLS[arg]; a=spoon_heading(label,arg,u)
                    v=np.array([np.cos(a),np.sin(a)])
                    base=route(u,[(0,base),(.19,xyz(w+.044*v,.156)),(.44,xyz(w+.043*v,.046)),
                                  (.65,xyz(w+.040*v,.044)),(.82,xyz(w+.04*v,.165)),(1,base)])
                    angle=float(route(u,[(0,0),(.22,-.82),(.82,-.82),(1,0)]))
                else:
                    # Bring the low open lip from the centre outwards under a well.
                    w=WELLS[arg]; v=-w/np.linalg.norm(w)
                    start=w+.088*v; end=w+.007*v
                    plate=PLATES[arg//2]+[-.032,(-1,1)[arg%2]*.045]
                    drop=plate+[.063,0]
                    base=route(u,[(0,base),(.06,[.12,-.148,.16]),(.17,xyz(start,.138)),
                             (.245,xyz(start,.0064)),(.275,xyz(start,.0064)),(.415,xyz(end,.0064)),
                             (.44,xyz(end,.0064)),(.55,xyz(end,.156)),(.705,xyz(drop,.146)),
                             (.76,xyz(drop,.079)),(.83,xyz(drop,.066)),(.88,xyz(drop,.066)),
                             (.909,xyz(drop,.16)),(.956,xyz(SPOON[:2],.15)),(1,base)])
                    angle=float(route(u,[(0,0),(.19,-.074),(.43,-.074),(.51,.014),
                                         (.72,.014),(.825,-.91),(.89,-.91),(.965,0),(1,0)]))
        if name=='Lid':
            covered=np.array([0.,0.,.0618])
            if label=='cover':base=route(u,[(0,base),(.24,base+[0,0,.17]),(.68,[0,0,.17]),(1,covered)])
            elif label=='poach':base=covered
            elif label=='uncover':base=route(u,[(0,covered),(.27,[0,0,.20]),(.77,base+[0,0,.20]),(1,base)])
        if name.startswith('Bread'):
            i=int(name[-1]); stop=self.ends[self.steps.index(('bread',2.6,i,1))]
            plate=PLATES[i//2]+SIDE[i]; parked=xyz(plate,.0151)
            if label=='bread' and arg==i:
                base=route(u,[(0,base),(.21,base+[0,0,.16]),(.72,xyz(plate,.155)),(.96,parked),(1,parked)])
            elif tick>=stop:base=np.asarray(parked)
            if label=='dip' and i==0:
                spot=PLATES[0]+[-.016,-.045]; z=.077
                if study is not None and study.support[np.flatnonzero(study.yolk)[0]]==1:
                    # Aim at the observed dome after plating. Stop short of
                    # the albumen, allowing 7 mm for membrane and crumb yield.
                    i=np.flatnonzero(study.yolk)[0]
                    spot=study.p[i,:2]+[.0125,0]
                    z=study.p[i,2]-.7*study.thick[i]+study.yolk_radii(i)[2]+.0245
                base=route(u,[(0,parked),(.2,xyz(plate,.115)),(.37,xyz(spot,.108)),
                             (.50,xyz(spot,z)),(.61,xyz(spot,z)),(.77,xyz(spot,.114)),(.88,xyz(plate,.102)),(1,parked)])
                angle=float(route(u,[(0,0),(.18,0),(.39,-.91),(.73,-.91),(.91,0),(1,0)]))
        if label=='release':hold=False
        return base,angle,hold

def spoon_heading(label,arg,u):
    if label not in ('serve','well'): return 0.
    x,y=WELLS[arg]
    a=math.atan2(-y,-x)
    if label=='well':return float(route(u,[(0,0),(.20,a),(.82,a),(1,0)]))
    return float(route(u,[(0,0),(.05,0),(.17,a),(.535,a),(.708,0),(1,0)]))

# Dimensions used by both moving boundaries and visible meshes.
SX,SY=.055,.050
def bowl_height(x,y):
    return .011*(y/SY)**2+.010*(np.maximum(x,0)/SX)**2+.001*(x/SX)**2

# Each 27–31 g torn heel has a taller crumb than the former wide slice.
# All four footprints fit on the level ceramic, before the rise at 104 mm.
SIDE=np.array([[.060,-.032],[.058,.031],[.059,-.032],[.061,.031]])
def crumb_outline(i,a):
    margin=1+.055*np.sin(3*a+i)+.038*np.sin(7*a-i)+.025*np.cos(11*a+i*.6)
    return np.array([margin*.0315*np.sign(np.cos(a))*np.abs(np.cos(a))**.7,
                     margin*.026*np.sign(np.sin(a))*np.abs(np.sin(a))**.8])
def crumb_bottom(x):
    return -.009+.00011*(1+np.sin(x*251))
def dish_z(d):
    return np.interp(d,[.104,.113,.121,.123],[.006,.012,.017,.016])
