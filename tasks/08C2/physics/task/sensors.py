import numpy as np,ctypes,math
from pathlib import Path
from .physics import V,norm,BOARD
from scipy.signal import lfilter
class Sound:
 def __init__(self):
  self.rng=np.random.default_rng(821);self.axis=np.arange(2400)/48000.;self.tail=np.zeros(2400);self.last=0.
  self.filters=[np.zeros(1) for _ in range(3)]
 def render(self,b):
  # Modal response in air and wood, scrape, granular impact, nucleation and escaping steam.
  t=self.axis;hard,wet,ev,flow,drag,fracture,effort=b.noise
  noise=self.rng.normal(size=(3,2400))
  low,self.filters[0]=lfilter([.09],[1,-.91],noise[0],zi=self.filters[0])
  wash,self.filters[1]=lfilter([.39],[1,-.61],noise[1],zi=self.filters[1])
  scratch,self.filters[2]=lfilter([.6],[1,-.40],noise[2],zi=self.filters[2])
  carrier=low*(.07*min(1,wet/6)+.029*min(1,flow/3)+.006*b.hotgas+.006*int(b.burst))
  carrier+=wash*(.115*min(1,drag/.012)+.009*min(1,effort*11)+.045*min(1,ev/.005))
  carrier+=scratch*(.047*min(1,hard/7)+.095*min(1,fracture/.008))
  carrier+=self.tail;self.tail[:]=0.
  for amount,freq,gain,decay in [(hard,1940,.13,96),(ev*420,569,.047,156),(fracture*646,278,.14,80),(wet*.28,178,.043,118)]:
   if amount<.001:continue
   for _ in range(min(8,1+int(amount/2))):
    i=int(self.rng.integers(0,2400))
    a=gain*min(1.,amount*.48)*np.exp(-decay*t)*np.sin((freq*self.rng.uniform(.75,1.4)*6.283)*t*(1+.31*np.exp(-t*130)))
    carrier[i:]+=a[:2400-i];self.tail[:i]+=a[2400-i:]
  x=b.tool.p[0] if b.tool else b.b['fruit'].p[0]
  pan=np.clip(x*.63,-.82,.82)
  signal=np.column_stack([carrier*(1-pan)**.5,carrier*(1+pan)**.5])
  return np.rint(np.clip(signal,-.998,.998)*32767).astype('<i2')
