from .recipe import *
class Sound:
 def __init__(self):
  self.rng=np.random.default_rng(40433)
  self.u=np.arange(2400)/48000.
  self.ring=np.zeros(2400);self.last=0.;self.attack=0.
 def audio(self,s):
  n=self.rng.standard_normal((6,2400));t=self.u
  hi=np.diff(n[0],prepend=0)
  # Wet flash energy, impinging flux, bubbling and friction drive independent modes.
  wet=s.evap*.65+s.wet*.041+s.bubble*.21
  flow=min(1.,s.flow/180)
  # Only the onset of incoming momentum excites a plate. Sustained
  # weight is silent. Liquid impact instead drives the flow spectrum.
  strike=min(1.,max(0.,s.impact-self.last-.0001)*9+s.pulse*.78)
  self.last=s.impact;self.attack=strike
  rub=min(1.,s.contact*3+2.8*s.fork_slip)
  hood=.00057*(s.power>0)+.00053*(s.heating>0)
  tick=s.t+t
  hiss=.015*min(wet,1.8)*hi+.013*flow*n[1]+.018*rub*np.convolve(n[2],np.ones(6)/5,'same')
  # Wet solids meeting a strip produce a damped low-frequency patter.
  if s.food is not None and s.food.impulse>0.:
   patter=np.convolve(n[2],np.ones(25)/5,'same')
   hiss+=.016*min(1.,s.food.impulse*80)*patter*np.exp(-t*98)
  modes=A([843.,1411.,245.])*(1+.018*n[0,:3])
  ring=A([1.,.55,.19])@np.sin(2*pi*modes[:,None]*t)
  hit=self.ring+strike*.094*ring*np.exp(-t*115)
  self.ring=strike*.094*np.exp(-(t+.05)*115)*(A([1.,.55,.19])@np.sin(2*pi*modes[:,None]*(t+.05)))
  bubble=np.maximum(0,n[3]-2.39)*min(s.bubble,1.)*.068
  src=s.fork if s.fork_slip or s.carry>=0 else s.leaf if s.label=="salad" else  s.hand if s.tool else s.driver.p if rub else POT if s.bubble>0 else PAN
  pan=np.clip((src[1]+1.15)*1.6,-.8,.8)
  mix=hiss+hit+bubble
  motor=hood*(np.sin(2*pi*102*tick)+.26*np.sin(2*pi*204*tick))
  pcm=np.stack((mix*sqrt(1+pan),mix*sqrt(1-pan)))+motor+.000053*n[4:]
  return (32767*np.clip(pcm.T,-1,1)).astype('<i2')
