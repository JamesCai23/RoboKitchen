"""Native impact, slip and wet-contact sound with continuous modal state."""
import numpy as np
from scipy.signal import lfilter
from scene import SUB, ORIGIN, COMAL, BLADE, SEAT, DISH

def synthesizer(L):
  rng=np.random.default_rng(606)
  # Steel-on-iron, steel-on-ceramic and soft food couple to different modes.
  material_modes=((1260.,.995,.078),(2130.,.997,.063),(385.,.976,.022))
  filters=[np.array([1.,-2*decay*np.cos(2*np.pi*freq/48000),decay**2]) for freq,decay,_ in material_modes]
  ring_state=np.zeros((len(material_modes),2,2));prior={}
  def sound(rows):
   nonlocal prior
   result=np.zeros((2400,2));m=2400//SUB
   for j,r in enumerate(rows):
    contacts={};scrape=np.zeros(2)
    for impulse,x,a,b,speed in r['events']:
     key=tuple(sorted((a,b)))
     total,weighted_x=contacts.get(key,(0.,0.))
     contacts[key]=(total+impulse,weighted_x+impulse*x)
     pan=float(np.clip(.50+x-ORIGIN[0],.10,.90))
     scrape+=impulse*speed*np.array([1.-pan,pan])
    excitation=np.zeros((3,2,m))
    for key,(impulse,weighted_x) in contacts.items():
     onset=max(0.,impulse-prior.get(key,0.)-.00012)
     if not onset:continue
     pan=float(np.clip(.50+weighted_x/impulse-ORIGIN[0],.10,.90))
     mode=(0 if COMAL in key and BLADE in key else
           1 if BLADE in key and any(path==SEAT or path.startswith(tuple(DISH)) for path in key) else 2)
     excitation[mode,:,0]+=min(.32,onset*7)*np.sqrt([1.-pan,pan])
    prior={pair:value[0] for pair,value in contacts.items()}
    sample=result[j*m:(j+1)*m]
    for mode,(_,_,gain) in enumerate(material_modes):
     response,ring_state[mode]=lfilter([gain],filters[mode],excitation[mode],axis=-1,zi=ring_state[mode])
     sample+=response.T
    sample+=rng.normal(size=(m,1))*np.minimum(.09,.62*np.sqrt(scrape))
    if r['rinse_g_s']>0 or r['wipe_work']>0:
     wet_pan=float(np.clip(.50+L.pose[1,0]-ORIGIN[0],.10,.90))
     wet=min(.09,.065*np.sqrt(r['rinse_g_s'])+.6*np.sqrt(r['wipe_work']))
     sample+=rng.normal(size=(m,1))*wet*np.sqrt([1.-wet_pan,wet_pan])
   return (32767*np.tanh(result)).astype('<i2').tobytes()
  return sound
