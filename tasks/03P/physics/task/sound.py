"""Two stationary microphones, continuous pressure tails and measured sources."""
from .mechanics import *
RATE=48000
MIC=np.array([[.269,-1.515,1.394],[.269,-1.341,1.394]])
class Sound:
 def __init__(self):
  self.rng=np.random.default_rng(1976)
  self.n=round(RATE*DT);self.t=np.arange(self.n)/RATE
  self.queue=np.zeros((4900,2));self.prior=set();self.oldq=0.
  self.angle=0.;self.events=[]
  self.tail=np.zeros(44)
 def send(self,x,y,k):
  # Propagate separately to each ear, plus the image source in the worktop.
  for mirror in (False,True):
   p=np.asarray(x).copy()
   if mirror:p[2]=1.82-p[2]
   for c,mic in enumerate(MIC):
    r=float(np.linalg.norm(mic-p));n=int(round(r*RATE/343.))
    self.queue[n:n+len(y),c]+=y*((.27 if mirror else 1.)/(.35+r))
  self.events.append([k,np.asarray(x),float(np.max(abs(y)))])
 def noise(self):
  z=np.r_[self.tail,self.rng.normal(0.,1.,self.n)]
  self.tail=z[-44:]
  return z
 def strike(self,p,a,bright,tag):
  t=np.arange(3440)/RATE
  freq=bright*np.array([1.,1.57,2.31,2.97])
  amp=np.array([1.,.47,.25,.115])
  y=(np.sin(2*pi*t[:,None]*freq)*np.exp(-t[:,None]*np.array([66.,83.,124.,198.])))@amp
  self.send(p,y*a,tag)
 def substep(self,rig,food,contacts):
  self.events=[]
  key={(c[0],c[1])for c in contacts}
  for pair in key-self.prior:
   impact=sum(abs(c[6])for c in contacts if tuple(c[:2])==pair)
   body='lid' if 'lid'in pair else'rotor'
   if impact>.004:
    self.strike(rig.xyz[body][0],min(2800.,9800*impact),1012. if body=='lid'else 647.,'seat')
  self.prior=key
  speed=rig.omega;t=self.t;n=self.n
  if food.q>.01:
   z=self.noise();m=np.arange(45)-22
   kernel=np.sinc(.296*m)*np.hanning(45)-.13*np.sinc(.041*m)*np.hanning(45)
   y=np.convolve(z,kernel,'valid')
   p=rig.xyz['rotor'][0]+[0.,0.,.03]
   self.send(p,y*375*sqrt(food.q/148.),'wash')
   spray=self.rng.normal(size=n)
   self.send(NOZZLE,100.*(spray-.52*np.roll(spray,1))*sqrt(food.q/150.),'nozzle')
  if (self.oldq>7.)!=(food.q>7.):
   self.strike(rig.xyz['tap'][0],1250.,1583.,'valve')
  self.oldq=food.q
  if abs(speed)>.45:
   phase=self.angle+speed*t
   step=32.*phase
   # One passing rib pulse per slot. The brush noise carries the
   # measured angular speed and clutch power, with separate bearing modes.
   z=self.noise()
   y=np.convolve(z,np.hanning(20)/6.,'valid')[-n:]
   y=156*y+108*np.sin(step)+35*np.sin(step*2.03)+84*np.sin(phase*5)
   self.send(rig.xyz['rotor'][0],y*(abs(speed)/21.)**1.35,'cage')
   self.angle=turn(self.angle+speed*DT)
  if food.expelled>.4 or food.outflow>.06:
   z=self.noise();flow=food.outflow+.46*food.expelled
   x=np.convolve(z,np.hanning(9)/2.,'valid')[-n:]*145.*min(1.45,sqrt(flow/45))
   self.send(BOWL+[.092,0.,-.01],x,'extraction')
   if self.rng.random()<min(.85,.016*flow):
    self.strike(BOWL+[.102,0.,-.13],min(295.,flow*8),self.rng.uniform(580.,1440.),'drops')
  if food.elastic>0. or food.hits>.0001:
   i=food.grips[0][0]if food.grips else 0
   a=min(750.,13000*sqrt(food.elastic+food.hits))
   z=self.noise();y=np.convolve(z,np.hanning(8)/2.,'valid')[-n:]*np.exp(-self.t*155.)
   self.send(food.root[i],a*y,'rib')
  if food.grips:
   a=50.*min(2.,sum(np.linalg.norm(food.vel[c[0]]) for c in food.grips)*.23)
   if a>0.:self.send(food.grips[0][2],a*self.rng.normal(size=n),'rustle')
  if abs(food.gate_speed)>.02:
   self.send(BOWL,220*abs(food.gate_speed)*self.rng.normal(size=n),'gate')
  data=np.rint(self.queue[:n]).clip(-32767,32767).astype('<i2')
  self.queue[:-n]=self.queue[n:];self.queue[-n:]=0.
  return data
