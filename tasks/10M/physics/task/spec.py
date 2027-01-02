from pathlib import Path
from math import pi
RACK=(1.44,.30,.51925)
DRY=(.855,.315,.915)
DAMP=(.854,.123,.915)
ASIDE=(.525,.131,.915)
COLD=(2.13,.385,.915)
SERVICE=(2.13,.145,.915)
PARK=((.685,.492,.932),(1.939,.497,.932))
WALL='/World/DropIn'
ROOT='/Residual'
PATH={'hot':ROOT+'/MealPan','cold':ROOT+'/ServingPan','wet':ROOT+'/Wet','dry':ROOT+'/Dry','left':ROOT+'/LeftGrip','right':ROOT+'/RightGrip','door':'/World/Roaster','dial':'/World/Bake'}
for side in ('left','right'):PATH[side+'_face']=ROOT+'/'+side.title()+'PressureFace'
MASS={'left_face':.045,'right_face':.045,'hot':.824,'cold':.172,'wet':.1693,'dry':.180,'left':.14,'right':.14,'door':5.86,'dial':.096}
SUB=3
DT=.05/SUB
ROOM=22.
GRIP_Z=.028
EDGE=.152
COUNTER=.915
RACK_TOP=RACK[2]
SEED=10013
CASES=('positive','door_only','damp','cold_first','heater')
def rack_shape(path):
    if not path.startswith(WALL+'/Round'):return False
    return 14<=int(path.rsplit('Round',1)[1])<=57
