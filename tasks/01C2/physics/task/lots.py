"""Mass in g, measured volumes in ml, coordinates in metres from front burner."""
from pathlib import Path
import json,math,random
import os
BASE=Path(os.environ['EN26_TRIAL_ROOT'])
recipe=json.loads((BASE.parent/'references/recipe.json').read_text())
# Measured spoon volumes use 15/5 mL. Bulk weights are kitchen-scale estimates.
weights=dict(lemongrass=[23],lime_juice=[15.3],green_chilli=[4,4.5,5,4.2,4.8,4.5],
 shallot=[14,17,13,16,15],galangal=[19],coriander_stalk=[9],shrimp_paste=[5.6],
 coconut_milk=[400,400],green_paste=[15.6,15.6],chicken_stock=[101],lime_leaf=[.55,.62,.48,.65],
 lime_wedge=[11,12,10,13],cooked_rice=[400],onion_ice_water=[120],cumin_seed=[1.1],
 vegetable_oil=[27.6],fish_sauce=[26],palm_sugar=[8],coriander_garnish=[5],red_chilli=[9],
 spring_onion=[16],garlic_clove=[4,3,5,4],peppercorn=[2.4],coriander_seed=[1.9],
 coriander_leaf=[3.3],basil=[8])
rng=random.Random(450)
for k,n,g in [('chicken',20,500),('green_bean',20,50),('aubergine',16,100)]:
 a=[rng.uniform(.76,1.23) for i in range(n)]
 weights[k]=[x*g/sum(a) for x in a]
mass={k:sum(v) for k,v in weights.items()}
initial=sum(mass.values())-mass['green_paste']
seeds=['peppercorn','coriander_seed','cumin_seed']
aroma=['lemongrass','lime_juice','shallot','green_chilli','garlic_clove','galangal','shrimp_paste','coriander_stalk','coriander_leaf','vegetable_oil']
solid=['chicken','green_bean','aubergine','lime_leaf','basil']
trim=['coriander_garnish','red_chilli','spring_onion','lime_wedge']
bowls=['b%d'%i for i in range(4)]
# x, y, inner floor, inner radius, wall height. Prep cart is level with the gas hob.
sites=dict(pan=(0,0,.009,.158,.064),toast=(.384,0,.008,.105,.043),
 mill=(.40,-.382,.052,.066,.119),saucer=(.39,-.237,.009,.063,.018),
 jar=(.547,-.368,.009,.046,.058),chicken=(-.166,-.386,.012,.116,.063),
 rice=(-.194,-.672,.013,.108,.075),can0=(.066,-.316,.006,.040,.093),can1=(.167,-.316,.006,.040,.093),
 stock=(.038,-.446,.007,.041,.067),veg=(.168,-.473,.011,.076,.055),onion=(.35,-.649,.01,.058,.04),
 garnish=(.505,-.665,.01,.077,.052),spices=(.552,-.223,.01,.043,.025))
for i,k in enumerate(['soaked','shallot','green_chilli','garlic_clove','galangal','shrimp_paste','coriander','vegetable_oil','fish_sauce','lime_leaf','palm_sugar','basil']):
 x,y=[(.655,-.24),(.661,-.366),(.666,-.49),(.651,-.599),(.658,-.706),(.543,-.509),(.423,-.521),(.301,-.52),(-.01,-.597),(.106,-.63),(.224,-.641),(.002,-.738)][i]
 sites[k]=x,y,.008,.047 if k!='shallot' else .053,.041
for i,k in enumerate(bowls):sites[k]=(-.175+.231*i,-.936+(i%2)*.013,.012,.103,.059)
park=(.263,-.76,.014)
