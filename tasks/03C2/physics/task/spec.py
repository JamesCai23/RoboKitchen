"""Kitchen 03 dimensions in m. All body origins are centres of mass."""
import numpy as np
from scipy.spatial.transform import Rotation
from pathlib import Path

WORK = Path(__file__).resolve().parents[2]
REF = WORK.parent / "references"
G = 9.81
DT = 0.05
W, L, H = .105, .121, .014
STONE = .910
BOARD = np.array([.843, -.305, .925])
# Keep the entire lower rim of both spread pots and the egg pair in view.
OPEN_TARGET = BOARD + np.array([.022, .070, .022])
OPEN_EYE = np.array([.355, -.612, 1.08])
BOWL = np.array([.862, .054, .915])
PAN = np.array([-1.62, -.38, .9284])
PAPER = np.array([1.255, -.475, .914])
PLATE = np.array([1.234, -.131, .918])
POTS = [np.array([.706, -.585, .928]), np.array([.829, -.585, .928])]
STACK = BOARD.copy()
IDENT = np.zeros(3)
def xyz(dx=0., dy=0., dz=0.):
    return np.array([dx, dy, dz], float)
def rotate(a):
    return Rotation.from_euler('xyz', a).as_matrix()
def cap(a, maximum):
    return a * np.minimum(1., np.asarray(maximum) / np.maximum(1.e-14, np.linalg.norm(a, axis=-1)))[..., None]

FOOD = ['crumb_%d_%d' % (i,j) for i in range(4) for j in range(2)]
TRIM = ['crust_%d' % j for j in range(4)]
SHELL = ['egg_%d_%d' % (i,j) for i in range(2) for j in range(2)]
TOOLS = ['serrated', 'spreader', 'fork', 'turner', 'nozzle']
NAMES = FOOD + TRIM + SHELL + TOOLS
K = {k:i for i,k in enumerate(NAMES)}
MASS = np.array([.0217,.0218,.0221,.0220,.0218,.0219,.0223,.0224,
                 .0060,.0060,.0060,.0060, .0285,.0285,.030,.030, .115,.066,.041,.136,.098])
assert abs(sum(MASS[:12])-.200)<1e-9
EGG = [51.4, 54.1]  # edible g, difference from incoming weights is shell
SHELL_G = [57.-EGG[0],60.-EGG[1]]
LOT = dict(white_loaf=200., egg=sum(EGG)+sum(SHELL_G), red_jam=20., peanut_butter=16.2,
           whole_milk=12.5*1.03, sugar=3.75*.84, cinnamon=.1, vanilla_extract=1.25*.95,
           vegetable_oil=15.*.92, condensed_milk=18.75*1.30, salt=.1)
BATH_LOTS = ['egg','whole_milk','sugar','cinnamon','vanilla_extract','salt']
EGGPLACE = [BOWL+xyz(.112,.099,.024), BOWL+xyz(.171,.096,.024)]
START = []
SIZE = []
for i in range(4):
    for side in [-1,1]:
        START.append(BOARD+xyz(side*W/4,0,(i+.5)*H))
        SIZE.append([W/2,L,H])
for j in range(4):
    vec = [xyz(-W/2-.0025,0,2*H),xyz(W/2+.0025,0,2*H),
           xyz(0,-L/2-.0025,2*H),xyz(0,L/2+.0025,2*H)][j]
    START.append(BOARD+vec)
    SIZE.append([.005,L,4*H] if j<2 else [W+.01,.005,4*H])
for place in EGGPLACE:
    for side in [-1,1]:
        START.append(place+xyz(side*.011))
        SIZE.append([.022,.043,.054])
# Horizontal tool blade/contact centres; handles extend along +y.
for pos,sz in zip([BOARD+xyz(.137,-.004,.010),BOARD+xyz(-.125,-.016,.007),
                   BOWL+xyz(-.131,.010,.009), PAPER+xyz(.133,-.055,.004),
                   PLATE+xyz(.167,.065,.057)],
                  [[.016,.15,.004],[.025,.093,.003],[.025,.059,.003],
                   [.046,.078,.0026],[.038,.038,.106]]):
    START.append(pos);SIZE.append(sz)
START=np.array(START); SIZE=np.array(SIZE)
INERTIA=MASS[:,None]/12*np.stack([SIZE[:,1]**2+SIZE[:,2]**2,SIZE[:,0]**2+SIZE[:,2]**2,SIZE[:,0]**2+SIZE[:,1]**2],axis=1)
PARK=START.copy()

TURN = K['turner']
# The mass is centred at the controlled paddle. Allow for the offset steel shank and grip.
INERTIA[TURN] = [.00065,.0024,.00195]
FLIP = xyz(np.pi,0,0)

# These boundaries are shared by the USD tools and contact laws.
TOOTH = .009
TOOTH_Y = np.linspace(-.077, .075, 89)
WELL = .031
SPATULA_TIP = xyz(0, -.048, -.0013)
PITCH = xyz(1.455)
PASTE = ('red_jam','peanut_butter')
DENSITY = (1.29, 1.08)  # g/mL
def paste_depth(mass_g, j):
    return mass_g * 1e-6 / (DENSITY[j] * np.pi * WELL**2)

# A single local cutting line shared by the USD outline and contact solver.
TIPS = np.column_stack((np.full(44, -TOOTH), TOOTH_Y[1::2], np.zeros(44)))
SPINE = np.array([[.009,.075,0.],[.011,.055,0.],[.011,-.055,0.],[.004,-.077,0.]])
BLADE_HALF = .00072
BOARD_STOP = .000025  # 25 um numerical skin above the flat timber support
TINES = np.array([[(j-1.5)*.006, y, -.001] for j in range(4) for y in (-.038,-.0365,-.035,-.0335,-.032)])
BATH_RADIUS = .089
