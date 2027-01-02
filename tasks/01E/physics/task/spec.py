"""Metres, kilograms and seconds. All positions are in the packet kitchen frame."""
import math
from pathlib import Path

BASE = (.89, -2.43, .754)
DX, DY, BAND = .151, .105, .049
BOWL = (1.095, -2.105, .75)
BIN = (1.335, -2.67, .75)
SLOT = (1.355, -2.35, .75)
TRAY = (-1.50, -2.18, .812)
HINGE = (-1.185, -1.642, .655)
GASKET_X = (-.010,-.794)
GASKET_Y = .0415
GASKET_Z = (-.534,0.,.534)
GASKET_FACE_X = -1.227
GASKET_BULB = .00125
SHELL_EYE = (-1.07,-2.35,1.045)
ROOT = '/World/Unpacking'
EGGS = tuple('egg%d' % i for i in range(6))
TOMATOES = tuple('tomato%d' % i for i in range(4))
FOOD = (*EGGS, *TOMATOES, 'loaf', 'loaf_top')
MASS = {k:.056 for k in EGGS} | {k:.096 for k in TOMATOES} | {'loaf':.203, 'loaf_top':.109, 'base':.019,'base_leaf':.019}
START = {k:(BASE[0]+(i%3-1)*.049-.052,BASE[1]+(i//3)*.048-.06,BASE[2]+.0293) for i,k in enumerate(EGGS)}
START.update({k:(BASE[0]+.052+(i%2)*.064,BASE[1]-.073+(i//2)*.059,BASE[2]+.032) for i,k in enumerate(TOMATOES)})
START['loaf']=(BASE[0]-.021,BASE[1]+.062,BASE[2]+.004)
START['loaf_top']=tuple(START['loaf'][i]+(0,0,.046)[i] for i in range(3))
START['base']=BASE
START['base_leaf']=BASE
SOCKETS = [(TRAY[0]+(i//3-.5)*.062,TRAY[1]+(i%3-1)*.058,TRAY[2]) for i in range(6)]
SEED=10105
SUB=3
STEP=.05/SUB

class CommissionError(RuntimeError):
    """Native cameras could not verify an unadvanced reset."""

def path(k):
    return '/World/fridge' if k=='door' else ROOT+'/'+k

def relative_asset(refs, name):
    return str(Path(refs,'runtime/assets','en_01e_'+name,'model.usdc').resolve())

# Recessed spine, turned 12 mm tapes and stitched hinge tabs. SI, degrees for USD limits.
SPINE = .0145
TAB = .004
INSET = .002
WALL_STOP = 87.3
SIDE_STOP = 89.65
LOOP_STOP = 177.4
SPINE_STOP = 178.
BAG_SUB = 4

# The loaded parcel is carried open. Four CCD rigid solves per 50 ms,
# with gusset mechanics internally substepped at >=120 Hz. The empty bag uses
# the same outer step, retaining its hinge drives and unilateral floor contacts.
LOADED_SUB = 4

# Keep all four fabric and force exchanges per tick during passive release.
# Split each exchange into four CCD advances and audit all native velocities.
RELEASE_CCD = 4
# Mass-normalized kinetic energy, below 15 mm/s for pure translation.
EGG_SLEEP = .00010
