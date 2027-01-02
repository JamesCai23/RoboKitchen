"""Metres, kilograms, seconds. Local z=0 is the counter surface."""
import numpy as np

SEED = 604
DT = .05
H = DT / 12
COUNTER = .932
BOARD = np.array([-.43, -1.40, .953])
BASKET = np.array([-.43, -1.70, .945])
HOT = np.array([.64, -1.394, 1.006])
COLD = np.array([.96, -1.36, .940])
MIX = np.array([-.830, -1.404, .958])
PLATE = np.array([.97, -1.70, .940])
GREENS = np.array([-.815, -1.72, .958])
MASSES = np.array([25.8, 23.6, 26.9, 22.4, 24.3, 27.0])
HEIGHT = np.array([.021, .019, .022, .0195, .020, .0225])
RADII = np.sqrt(MASSES / (1.055e6 * np.pi * HEIGHT * .85))
RAW_OFF = np.array([[-.081,-.043],[-.004,-.04],[.078,-.038],
                    [-.077,.042],[.006,.043],[.083,.041]])
SLOT = np.array([[.052*np.cos(i*np.pi/3),.052*np.sin(i*np.pi/3)] for i in range(6)])
DOSES = dict(olive_oil=13.65, vinegar=15.075, soy_sauce=8.7,
             wasabi=1.74999825, salt=.5, black_pepper=.2)
DENSITY = np.array([.91,1.005,1.16,1.05,1.25,.53])  # g/mL, bulk for dry seasonings
DOSE_HOME = [MIX + [x,y,-.003] for x,y in
             [(-.095,.05),(-.044,.10),(.012,.10),(.068,.09),(.105,.045),(.114,-.014)]]
NLEAF = 24
LEAF_MASS = np.random.default_rng(SEED).uniform(.65,1.3,NLEAF)
LEAF_MASS *= 30 / sum(LEAF_MASS)
# Seven loose bites from the same 24-leaf lot. The two west beds have
# equal thickness. 31 mm / 25 mm is the central bearing region of a leaf.
LEAF_HALF = .0012
LEAF_FOOT = (.031,.025,2*LEAF_HALF)
GROUP = np.array([[43,-46],[14,54],[-11,-56],[-2,-1],[-60,29],[-60,-30],[58,9]])*.001
BED_COUNT = (4,4,4,3,3,3,3)
LEAF_HOME = []
for g,count in enumerate(BED_COUNT):
    for j in range(count):
        a = len(LEAF_HOME)*2.39996
        xy = GROUP[g] + np.array([.0026*np.cos(a),.0021*np.sin(a)])
        LEAF_HOME.append(GREENS + [*xy, .00165 + .00248*j])
NAMES = [f'muscle_{i}_{h}' for i in range(6) for h in ('lower','upper')]
LEAVES = [f'leaf_{i:02}' for i in range(NLEAF)]
TOOLS = ['blade','basket','sticks','whisk','spoon','fork']
CUPS = list(DOSES)

# Narrow horizontal paring blade. Edge at local x = 0, ferrule outside the cut.
KNIFE_BACK = .015
ENTRY_X = -.029
EXIT_X = .045
GRIP_OFFSET = [-.0075,.108,.041]

BEDS = np.array([[43,-46],[12,53],[-12,-55],[-2,0],[-56,28.5],[-56,-28.5],[54,10]])*.001
# First course, then four offset portions and a bite across the two west shoulders.
COURSE = np.array([[46,-44],[15,55],[-12,-55],[-4,2],[-56,28.5],[-56,-28.5],[57,8]])*.001
SECOND = [(1,(-7,-4)), (0,(-7,-5)), (7,(-7,5)), (2,(5,-6))]

def moment_factor(n):
    if n in NAMES:
        i=NAMES.index(n)//2
        return [RADII[i]**2*.23+HEIGHT[i]**2/48]*2+[RADII[i]**2*.46]
    if n in LEAVES:return [.000165,.00026,.00042]
    return [dict(basket=.0033,fork=.0031,plate=.0065).get(n,.0006)]*3

from functools import lru_cache
@lru_cache(None)
def blade_profile(i):
    # Central ribs bear the food; free lobes droop outside the loaded area.
    rng=np.random.default_rng(SEED+i)
    g=np.searchsorted(np.cumsum(BED_COUNT),i,side='right')
    angle=np.arctan2(*BEDS[g,::-1])+rng.uniform(-1.23,1.23)
    return angle,rng.uniform(.066,.088),rng.uniform(.032,.047)

def lamina_halfwidth(i,t,width):
    return width*.5*np.sin(np.pi*(.004+.992*t))**(.64 if i%3 else .86)*(1+(.08 if i%3 else .24)*np.sin(9*np.pi*t+.7))

# Dimensions in metres. The dish has a flat 228.8 mm well and an annular foot.
DISH_KG=.545
# Four 1.45 mm tines on the small tasting fork. Include the widest visible root.
TINE_PITCH=.00208
TINE_EDGE=1.5*TINE_PITCH+.00086
NEST_BORE=.080
