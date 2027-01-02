# World look-at, camera offset, horizontal field width at target in metres.

class Ear:
 # Advance for every control interval, including between retained windows.
 def __init__(self):
  self.rng=np.random.default_rng(5483)
  self.t=np.arange(2400)/48000
  self.tail=np.zeros((4,2))
  self.hiss=0.
 def pcm(self,k):
  b=k.b;m=k.m;rng=self.rng;t=self.t
  z=np.zeros((2400,2))
  def pan(x):return np.sqrt([.5-.34*np.clip(x,-1,1),.5+.34*np.clip(x,-1,1)])
  def position(j):
   return k.sound[2*j+1]/max(1.e-15,k.sound[2*j])
  # Integrated work or impulses from the twelve actual substeps, including
  # receiving-side position and fracture. Decay carries across window edges.
  sources=[(m[6],position(0),582),(m[7],b[T,0],236),
           (m[9]*.00032,position(1),1024),(k.sound[6]*.00014,position(3),1330)]
  for idx,(val,x,freq) in enumerate(sources):
   if val<=0 and not self.tail[idx].any():continue
   amp=min(.22,.64*np.sqrt(max(val,0)))
   phase=2*np.pi*freq*(t+(k.tick-1)/20)
   env=np.exp(-t*60)
   signal=(.43*np.sin(phase)+.19*np.sin(phase*2.018)+.56*rng.standard_normal(2400))*env
   z+=signal[:,None]*amp*pan(x)
   z+=self.tail[idx]*np.cos(phase[:,None])*env[:,None]
   self.tail[idx]=amp*pan(x)*.055
  boil=max(0,b[K,18]-83)*float(b[K,12]>100)
  wet=min(.12,.25*np.sqrt(m[8]/k.integration))
  levels=np.linspace(self.hiss,wet,2400)
  self.hiss=wet
  for level,x in [(levels,b[W,0]),(boil*.0026,b[K,0]),
                  (min(.04,.18*np.sqrt(k.contacts[:,5].sum())),b[D,0]),
                  (min(.047,.49*np.sqrt(k.sound[4])),position(2)),(min(.055,m[9]*.0016),position(1))]:
   if np.any(level):
    noise=rng.standard_normal(2401)
    z+=(level*(noise[1:]-noise[:-1]*.55))[:,None]*pan(x)
  return np.round(np.tanh(z)*32767).astype('<i2')
