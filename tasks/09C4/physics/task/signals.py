from .anatomy import *
def camera(key,target=None):
 if key=='service_pose':
  aim=target+[-.027,0,.068]
  offset=(.203,-.30,.313)
  width=.261
  return pinhole(aim,offset,width)
 aim,offset,width={
  'prep':((-.203,-.416,.941),(.022,-.27,.771),1.066),
  'raw':((-.38,-.36,.95),(.023,-.184,.488),.545),
  'wide':((.191,-.121,.991),(.072,-.89,.912),1.893),
  'pour':((.218,.202,1.066),(.164,-.374,.352),.414),
  'pot':((.243,.202,1.018),(.055,-.163,.439),.391),
  'ladle':((.267,-.318,1.035),(.09,-.265,.411),.483),
  'drain':((.284,-.318,1.064),(.178,-.297,.217),.369),
  'carry':((.512,-.428,1.055),(.070,-.335,.681),.917),
  'southeast':((.754,-.551,1.021),(.053,-.315,.318),.461),
  'bowl':((.574,-.252,.976),(.04,-.231,.339),.386),
  'detail':((.581,-.302,.947),(.057,-.213,.401),.405),
  'herb':((.537,-.251,.997),(.094,-.171,.385),.366),
  'four':((.673,-.463,.957),(.043,-.347,.734),1.086)
 }[key]
 return pinhole(aim,offset,width)

def pinhole(aim,offset,width):
 eye=np.add(aim,offset);dist=np.linalg.norm(offset)
 f=-np.asarray(offset)/dist;x=np.cross(f,[0,0,1]);x/=np.linalg.norm(x);y=np.cross(x,f)
 return np.concatenate((eye,x,y,f,[1152*dist/width])).astype('d')

def cup_reading(m,tissue):
 # Measure the final published world vertices, independently of C++.
 u=m.b[5];R,H=u[8:10];out=[]
 ends=np.cumsum([len(a) for a in tissue])
 assert ends[-1]==m.food.starts[-1]
 for i in np.flatnonzero(m.q[:,6]==5):
  # Lots are contiguous, so read each carried piece directly in its shard.
  lo,hi=m.food.starts[i:i+2]
  j=ends.searchsorted(lo,side='right')
  assert hi<=ends[j]
  offset=ends[j]-len(tissue[j])
  v=tissue[j][lo-offset:hi-offset,:3]
  x,y,z=transform(v-u[:3],0.,-u[3]).T
  rho=np.hypot(x,y)
  r=rho/(R*np.cos(pi/96))
  floor=np.maximum(0,np.maximum(.001*(r-.88)/.09,.001+.004*(r-.97)/.03))
  out.append(dict(id=int(i),kind=names[m.k[i]],vertices=len(v),
   bore_mm=1000*((R-.00027)*np.cos(pi/64)-rho.max()),
   floor_mm=1000*float((z-floor).min()),bottom_mm=1000*float(z.min()),
   lip_top_mm=1000*(H+.00142),peak_mm=1000*float(z.max())))
 return out

class Thermal:
 def __init__(self,m):
  self.rast=m.lib.raster
  self.rast.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]
  self.rast.restype=None
 def render(self,meshes,cam):
  z=np.zeros((162,288,3),'f')
  for v,f in meshes.values():
   assert v.dtype==np.float32 and v.shape[1]==8 and f.dtype==np.int32 and f.shape[1]==3
   assert v.flags.c_contiguous and f.flags.c_contiguous
   self.rast(v.ctypes.data,f.ctypes.data,len(f),cam.ctypes.data,z.ctypes.data)
  return z
 def pair(self,meshes,cam,depth,z=None):
  if z is None:z=self.render(meshes,cam)
  real=depth[2::4,2::4];err=abs(z[:,:,0]-real)
  ok=(z[:,:,0]>0)&np.isfinite(real)&(err<.002+.002*real)
  ids=np.where(ok,z[:,:,2],0).astype('uint16')
  ck=np.where(ok,np.rint(100*(z[:,:,1].astype(float)+273.15)),0).astype('uint16')
  unique,counts=np.unique(ids,return_counts=True)
  info=dict(valid=int(ok.sum()),projected=int(np.count_nonzero(z[:,:,0])),visible=dict(zip(map(str,unique),counts.tolist())),median_error_m=np.median(err[ok]) if ok.any() else None)
  return ids,ck,info

class Sound:
 def __init__(self):
  self.rng=np.random.default_rng(499)
  self.t=np.arange(2400)/48000
  self.res=np.zeros(4,dtype=complex);self.tail=np.zeros((2,18));self.prev=0
  self.hz=np.array([212,574,1060,1807])
  pole=2j*pi*self.hz-np.array([22,13,23,36])
  self.resp=np.exp(pole[:,None]*self.t);self.carry=np.exp(.05*pole)
  self.lp=np.exp(-np.arange(19)*.21);self.lp/=self.lp.sum()
 def tick(self,m):
  b=m.b;e=m.e;lid=b[17]
  active=int(np.argmax(np.linalg.norm(b[:,4:7],axis=1)+b[:,26]))
  lidlift=min(.08,max(0,lid[6]-self.prev)) if lid[2]<1.078 and abs(lid[0]-.243)<.025 else 0
  self.prev=lid[6]
  impact=min(1.,b[:,26].sum()+e[3]+lidlift)
  scrape=np.sqrt(max(0,e[2]+.0009*b[18,53]))
  heat=.0007*math.sqrt(m.gas)+.00052*m.vapW+.061*m.bubble
  flow=min(1.,np.sqrt(e[1])*2.4+np.sqrt(e[0]))
  rubbing=min(.35,scrape*.94)
  self.res+=impact*np.array([.28,.54,.29,.12])
  tone=(self.res@self.resp).imag;self.res*=self.carry
  # Contact excitation with correlated valve turbulence and a separate froth band.
  n=self.rng.standard_normal((2,2400))
  band=np.concatenate((self.tail,n),axis=1);self.tail=band[:,-18:]
  low,air=[np.convolve(a,self.lp,mode='valid') for a in band]
  dry=math.sqrt(e[9]*1.6+e[10]*4.)
  # Sliding and soft food impacts excite the steel at the measured cup load.
  slide=np.sum(m.contact_Ns.sum(1)*np.minimum(m.q[:,28],.38))
  contact=math.sqrt(e[11]+slide)*.045
  source=tone+flow*(.6*low+.045*n[1])+rubbing*(.5*air+.07*n[0])
  source+=dry*(.22*n[1]+.31*air)+contact*low
  jet=heat*(.31*air+.055*n[1])
  speed=np.linalg.norm(b[active,4:7])
  source+=.007*min(1,speed)*low
  pan=clip((b[active,0]+.58)/1.62)
  stereo=source[:,None]*np.sqrt([1-pan,pan])+jet[:,None]*np.array([.69,.74])
  pcm=np.rint(29000*np.tanh(stereo)).astype('<i2')
  return pcm,[impact,scrape,flow,heat,active,float(np.sqrt(np.mean(stereo**2))),dry,contact]
