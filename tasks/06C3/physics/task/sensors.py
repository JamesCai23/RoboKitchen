from .stew import np,vec,addr,lib,pi,C
from scipy.signal import lfilter
cameras={
 # Keep the overview below Gallery/Grout. Width at aim point in metres.
 'room':(.24,-1.625,1.011,2.90,.26),
 'board':(-.457,-1.73,.976,.49,.56),
 'cut':(-.457,-1.73,.97,.32,.79),
 'skillet':(.085,-1.392,1.103,.532,.53),
 'braise':(.085,-1.392,1.070,.574,.50),
 'pan':(.085,-1.392,1.072,.607,.44),
 'pot':(.64,-1.394,1.084,.588,.33),
 'pan_pour':(.062,-1.392,1.115,.677,.61),
 'pot_pour':(.619,-1.394,1.140,.655,.56),
 'dish_pour':(.929,-1.262,1.030,.525,.62),
 'side':(.36,-1.39,1.064,1.08,.52),
 'dish':(.950,-1.262,.985,.47,.55),
 'greens':(1.19,-1.923,.988,.46,.41),
 'plates':(1.072,-1.423,.982,1.075,.4)}
def view(camera):
 x,y,z,w,a=cameras[camera]
 f=32.*(18. if camera=='room' else 35.5) # 1152 pixels / 36 mm aperture
 yaw=pi if camera=='braise' else .86 if camera.endswith('_pour') else 0.
 right=vec(np.cos(yaw),np.sin(yaw),0)
 up=vec(-np.sin(yaw)*np.cos(a),np.cos(yaw)*np.cos(a),np.sin(a))
 fw=np.cross(up,right)
 return vec(x,y,z)-fw*w*f/1152,np.array([right,up,fw]),f
def project(groups,eye,basis,f):
 d=np.full((162,288),np.inf,'f');t=np.zeros_like(d);ix=np.zeros_like(d,'i')
 for v,tri in groups.values():
  q=np.empty((len(v),5),'f')
  lib.rays(addr(v),len(v),addr(eye),addr(basis),C(f),addr(q))
  lib.raster(addr(q),addr(tri),len(tri),addr(d),addr(t),addr(ix))
 return d,t,ix
class Microphone:
 def __init__(self):
  self.rng=np.random.default_rng(1635);self.prev=np.zeros((6,2));self.delay=np.zeros((6,32));self.t=np.arange(2400)/48000.
  self.poles=[(1,-2*np.cos(2*pi*f/48000)*r,r*r) for f,r in [(1542,.998),(810,.89),(2834,.971),(540,.942),(5145,.63),(269,.936)]]
 def capture(self,s):
  imp,scrape,split,flow,sear,boil=s.sound
  power=np.array([min(.9,imp*6),min(.55,scrape*7),split*.45,min(.6,flow*.025),min(.65,sear*.88),min(.58,boil*.48)])
  input=self.rng.normal(size=(6,2400));input[0,:]=0;input[0,s.onset]=1
  input[2]*=np.exp(-self.t*220)
  sig=self.rng.normal(0,.000029,(2400,2)) # receiver self-noise
  x=s.b[s.drive if s.drive is not None else s.target,0]
  for k,b in enumerate(self.poles):
   y,self.prev[k]=lfilter([(.13,.021,.044,.012,.12,.007)[k]],b,input[k]*power[k],zi=self.prev[k])
   pan=np.clip(([x,x,x,x,.085,.64 if s.t.water>0 else .085][k]-.36)*.8,-.84,.84)
   delayed=np.r_[self.delay[k],y]
   for c in range(2):
    side=2*c-1;at=16+int(15*side*pan)
    sig[:,c]+=delayed[at:at+2400]*np.sqrt(1+side*pan)
   self.delay[k]=y[-32:]
  return (np.tanh(sig)*32767).astype('<i2')
