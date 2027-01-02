"""Calibrated paired surface observations from a single native render product."""
from .scene import *
import os,time, json,zstandard
from .sound import MIC
W,H=1152,648
VIEWS={
 'grip_a':((1.165,-1.36,1.48),(1.063,-1.402,1.078)),
 'grip_b':((1.210,-.832,1.476),(1.193,-.94,1.075)),
 'bed':((.396,-1.198,1.338),(.714,-1.04,1.013)),
 'table':((.125,-1.52,2.885),(.986,-1.303,.978)),
 'leaves_A':((1.158,-1.756,1.124),(1.333,-1.581,.958)),
 'separate':((1.122,-1.798,1.139),(1.333,-1.581,1.008)),
 'leaves_B':((1.187,-.775,1.175),(1.349,-.938,.96)),
 'sort':((.542,-1.693,1.713),(1.152,-1.237,.987)),
 'wash':((.861,-1.134,1.375),(1.018,-1.040,.979)),
 'wash_side':((.707,-1.141,1.264),(1.02,-1.04,1.005)),
 'engage':((.502,-1.538,1.343),(.714,-1.428,1.043)),
 'fit':((.107,-1.808,1.556),(.786,-1.43,1.033)),
 'spin':((.495,-1.527,1.523),(.714,-1.428,1.006)),
 'seam':((.29,-1.540,1.143),(.714,-1.428,1.006)),
 'lift':((.167,-1.651,1.648),(.714,-1.319,1.03)),
 'reservoir':((.567,-1.462,1.445),(.721,-1.427,.946)),
 'drain':((.502,-1.197,1.008),(.817,-1.428,.894)),
 'serve':((.121,-1.71,1.841),(.846,-1.435,.993)),
 'boxes':((.849,-1.890,1.457),(.849,-1.733,.93)),
 'box_detail':((1.001,-1.908,1.239),(.996,-1.733,.93)),
 'final':((.018,-1.639,2.214),(.867,-1.342,.971))}
# Native clips. The entire acoustic and mechanical history remains continuous.
SPARSE=os.environ.get("SPIN_WINDOWS")=="1"
WINDOWS=[(172,180)] if SPARSE else [(2,676)]
STILLS=[0,169,282,285,324,506,508,606,609,664,676]
def temperature(name,food):
 if name.startswith('/Wash/Leaves/'):
  k=name.split('/')[3]
  if k and k[0]in ('A','B')and k[1:].isdigit():
   i=(0 if k[0]=='A'else 8)+int(k[1:])-1
   return float(food.temperatures[i])
 if name.startswith('/Wash/Colander'):return food.cup_temp
 if name.startswith('/Wash/Fluid/'):
  tag=name.rsplit('/',1)[1]
  if tag in ('Pool','WetEdge','Outlet'):return food.pool_temp
  if tag=='Shed':return float(food.temperatures[food.in_basket].mean())if food.in_basket.any()else food.pool_temp
  return 15.7
 if name.startswith('/World/Well0_'):return food.basin_temp
 if name.startswith('/World/Faucet0'):return 19.6
 if name.startswith('/Wash/Receiver'):return 21.1+(food.pool_temp-21.1)*min(1.,food.pool/70.)
 if name.startswith('/Wash/Crown'):return 19.9
 return 21.4
