import json,random
from pathlib import Path
root=Path(__file__).resolve().parents[3]
lots=json.load(open(Path(__file__).resolve().parents[1]/'amounts.json'))['lots']
for d in lots.values(): d['quantity']=d['issued']
masses=[[0]*24,[0]*12,[71,79,74,76],[0]*16,[0]*24,[0]*28,[0]*12,[.39,.44],[4.1,3.6,4.4,3.9],[.525]*12,[606],[2200],[27.6],[64.8],[.5]]
keys='diced_beef chestnut_mushroom red_onion carrot swede potato broccoli bay_leaf garlic_clove thyme vegetable_stock mash_water rapeseed_oil tomato_puree black_pepper'.split()
rng=random.Random(1635)
for name,m in zip(keys,masses):
 d=lots[name]
 if not sum(m):
  for i in range(len(m)): m[i]=rng.uniform(.84,1.16)
  s=sum(m)
  for i in range(len(m)):m[i]=round(m[i]*d['quantity']/s,4)
  m[-1]+=d['quantity']-sum(m)
 lots[name]=dict(unit=d['unit'],issued=d['quantity'],body_masses_g=m,total_g=sum(m),asset='task/surface.py '+name,
   resolution='Net mass in g, inferred size distribution at assigned batch. Count masses are individual estimates. 15 ml/tbsp. Density g/ml, stock 1.01, water 1, oil .92, thyme .21, paste 1.08.')
