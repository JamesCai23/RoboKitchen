from model import *
import ctypes as ct,subprocess,wave
from scipy.signal import lfilter,iirpeak
class Calibration:
 def __init__(self):
  from kernel import api
  self.lib=api()
 def project(self,mesh,camera):
  eye,R,f=camera
  eye=np.ascontiguousarray(eye,'d');R=np.ascontiguousarray(R,'d')
  D=np.full((162,288),np.inf,'f');C=np.zeros_like(D);I=np.zeros(D.shape,'i')
  for v,faces,c,t,ids in mesh.values():
   self.lib.cast_world(len(v),len(faces),*[a.ctypes.data for a in (v,faces,t,ids,eye,R)],f,*[a.ctypes.data for a in (D,C,I)])
  return D,C,I
 def sample(self,projected,raw,seg):
  from kernel import addresses
  D,C,I=projected
  labels={int(k):str(v) for k,v in seg['info'].get('idToLabels',{}).items() if str(k).isdigit()}
  ours=[k for k,v in labels.items() if '/World/Task05/' in v]
  planes=(seg['data'],raw,D,C,I)
  if any(a.shape!=(162,288) or not a.flags.c_contiguous or a.dtype!=dt
         for a,dt in zip(planes,('uint32','float32','float32','float32','int32'))):
   raise ValueError('unexpected thermal plane layout')
  paths=np.asarray(ours,'u4')
  ck=np.empty_like(D,dtype='u2');ids=np.empty_like(ck)
  dz=np.empty(D.size,'f');counts=np.zeros(65536,'i');geom=np.empty(1,'i')
  n=self.lib.register_rays(D.size,len(paths),*addresses(paths,*planes,ck,ids,dz,counts,geom))
  if n<0:raise ValueError('invalid visible temperature or part')
  support={int(k):int(counts[k]) for k in np.flatnonzero(counts)}
  return ck,ids,D,dict(ids_native=ours,geometry=int(geom[0]),valid=n,support=support,
                      median_dz=float(np.median(dz[:n],overwrite_input=True)) if n else None)
def camera(w):
 p=w.pan.p
 # length of optical offset sets framing. Inside camera sits in free oven cavity, clear of ceiling
 presets={'wide':(A(-.385,-1.26,.943),A(1.67,.07,1.61),30),
 'rasp':(w.ph.bowl.p+.111*Z,A(.232,-.16,.108),41),
 'shape':(BENCH+A(.036,-.042,.021),A(.145,.064,.20),40),
 'raw':(BOARD,A(.42,.004,.691),35),'cut':(ORIG[0]+.017*Z,A(.159,-.074,.156),38),
 'faces':(ORIG[0]+.019*Z,A(.067,-.049,.197),53),'onion':(ONION+A(.008,0,.031),A(.098,-.138,.163),52),
 'skillet':(p+.032*Z,A(.15,-.075,.33),37),
 # Fixed sight lines include the actual vertical travel of the jaws.
 'thyme':(HOB+A(-.05,.035,.098),A(.167,-.225,.157),34),
 'transfer':((HOB+WASTE)*.5+.1*Z,A(1.36,-.32,.86),28),
 'board':(BENCH+.038*Z,A(.254,.038,.355),37),'mix':(BOWL+.061*Z,A(.235,0,.419),37),
 'over':(p+.049*Z,A(.181,.018,.545),31),'fry':(p+.031*Z,A(.316,.018,.332),36),
 'pour':(p+.109*Z,A(.37,-.33,.284),36),
 'milk':(w.ph.bowl.p+.102*Z,A(.308,-.208,.236),39),
 'lid':(p+.066*Z,A(.44,.08,.502),31),'oven':(A(-.14,-.819,.454),A(1.22,-.31,.219),33),
 'loading':(A(-.16,-.89,.74),A(1.49,-.29,.62),24),
 'inside':(p+.054*Z,A(.200,.001,.226),16),'service':(p+.05*Z,A(.406,.056,.331),30),
 'cutlery':((w.bodies['d1'].p if 'd1' in w.bodies else p)+.024*Z,A(.156,-.024,.105),40),
 'crumb':(w.bodies['d1'].p if 'd1' in w.bodies else p,A(.083,-.041,.18),47),
 'waste':(WASTE+.086*Z,A(.352,.039,.275),32)}
 target,offset,mm=presets[w.cam]
 forward=-offset/norm(offset);right=np.cross(forward,Z);right/=norm(right)
 return target+offset,np.stack([right,np.cross(forward,right),forward]),mm*32
class Noise:
 def __init__(self):
  self.rng=np.random.default_rng(501);self.tail=np.zeros(9600);self.delay=np.zeros(48)
  self.state=np.zeros(2);self.filter=iirpeak(1940,1.45,48000)
 def sound(self,w,cam):
  eye,R,f=cam;v=w.xsound-eye;pan=np.clip(v@R[0]/max(.2,norm(v)),-.95,.95)
  delay=int(abs(pan)*24)
  t=np.arange(len(self.tail))/48000
  hit=min(.39,w.impact*1.4)
  if hit:
   hz=714 if w.track=='lid' else (318 if w.track=='pan' else 1180)
   self.tail+=hit*(np.sin(TAU*hz*t)+.62*np.sin(TAU*hz*2.27*t))*np.exp(-t*(36 if hz<900 else 83))
  if w.fracture:
   self.tail+=min(.24,1.7*w.fracture)*self.rng.standard_normal(len(t))*np.exp(-t*138)
  hiss=min(.074,.016*w.heat.sizzle+.00084*w.flow+.18*w.drag)
  n=self.rng.standard_normal(2400)
  tone,self.state=lfilter(*self.filter,n,zi=self.state)
  dry=self.tail[:2400]+hiss*(tone*2+.22*n)
  self.tail[:-2400]=self.tail[2400:];self.tail[-2400:]=0
  delayed=np.concatenate([self.delay,dry])[48-delay:2448-delay];self.delay=dry[-48:]
  stereo=np.column_stack([delayed,dry] if pan>0 else [dry,delayed])*np.sqrt([1-pan,1+pan])
  # Heat is a distributed source under the pan.
  if w.heat.burn:
   stove=(w.pan.p-eye)@R[0]/max(.25,norm(w.pan.p-eye))
   stereo+=self.rng.standard_normal((2400,1))*.0025*np.sqrt([1-stove,1+stove])
  return np.rint(np.clip(stereo,-.98,.98)*32767).astype('<i2')
TAU=2*pi
