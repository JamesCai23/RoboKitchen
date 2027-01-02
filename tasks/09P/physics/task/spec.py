"""Kitchen 09 geometry in metres and kilograms. Box origins lie on the foot."""
from pathlib import Path
import numpy as np

SEED = 9026
CONTROL_DT = .05
FREE_SUBSTEPS = 2
CONTACT_SUBSTEPS = 3
PRESS_SUBSTEPS = 4
LOW = .756
HIGH = .933
BAY_DECK = .006
BAY_TOP = HIGH+BAY_DECK
AMBIENT = 22.
ROOT = '/World/Orders'
SCALE = (-1.60, -1.72, LOW + .027)
PILLAR = (-1.17, -1.81)
KEYS = [(-.046,.003),(-.027,.032),(-.052,.048)]
BAYS = [(-.93, -1.62), (-.68, -1.62), (-.43, -1.62)]
BOXES = ['Box' + k for k in 'ABC']
LIDS = ['Lid' + k for k in 'ABC']
LID_CLIPS = {lid:['Clip'+lid[-1]+str(j) for j in range(2)] for lid in LIDS}
CLIPS = [k for pair in LID_CLIPS.values() for k in pair]
TAGS = ['Ticket' + k for k in 'ABC']
RICE = [f'Rice{i:02}' for i in range(12)]
RICE_WETNESS = dict(zip(RICE,np.random.default_rng(SEED+3301).uniform(.20,.84,len(RICE))))
FLORETS = [f'Floret{i:02}' for i in range(12)]
CROWNS = ['Crown'+k[-2:] for k in FLORETS]
PORTIONS = RICE + FLORETS
FOOD = PORTIONS + CROWNS
JAWS = ['TongLeft','TongRight']
TOOL = JAWS[0]
NAMES = BOXES + LIDS + TAGS + FOOD + CLIPS + JAWS
MASS = dict(zip(BOXES + LIDS + TAGS, [.095,.115,.136, .022,.025,.028, .0015,.0015,.0015]))
MASS.update(dict.fromkeys(RICE, .030))
MASS.update(dict.fromkeys(FLORETS, .0068))
MASS.update(dict.fromkeys(CROWNS, .0007))
MASS.update(dict.fromkeys(JAWS,.046))
MASS.update(dict.fromkeys(CLIPS,.00075))
for lid in LIDS:MASS[lid]-=sum(MASS[k] for k in LID_CLIPS[lid])
HOME = {}
for i in range(3):
    HOME[BOXES[i]] = (-2.46+.29*i,-2.045,LOW+.00015)
    HOME[LIDS[i]] = (-2.46+.29*i,-1.842,LOW+.01265)
    HOME[TAGS[i]] = (-1.70+.135*i,-2.08,LOW+.001)
rng = np.random.default_rng(SEED)
for items,left,right,clear_x,clear_y in ((RICE,-2.67,-2.36,.062,.045),(FLORETS,-2.29,-2.02,.052,.039)):
    positions=[]
    for k in items:
        for attempt in range(10000):
            x=rng.uniform(left,right);y=rng.uniform(-1.727,-1.517)
            if all(((x-a)/clear_x)**2+((y-b)/clear_y)**2>1 for a,b in positions):
                positions.append((x,y));break
        else:raise RuntimeError('insufficient stock space')
        HOME[k]=(x,y,LOW+(.0161 if k in RICE else .0171))
for i,k in enumerate(JAWS): HOME[k]=(-1.40+(2*i-1)*.031,-1.98,LOW+.013)
NATIVE = {'Box':('en_09p_parcel1','Parcel1'), 'Rice':('en_09p_rice1_5','Rice1_5'),
          'Floret':('en_09p_floret1_1','Floret1_1')}
def path(k): return ROOT+'/'+k
def inputs():
    return Path.cwd().parent/'references'/'runtime'
