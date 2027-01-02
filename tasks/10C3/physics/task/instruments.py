from .batch import *
import ctypes as ct,subprocess
from scipy.signal import lfilter
views={
 'shaft':([1.455,-.105,1.350],[1.251,.241,1.035],42),
 'charge':([1.128,-.041,1.435],[1.251,.241,1.048],39),
 'rice':([.597,-.093,1.314],[.401,.106,.963],46),
 'context':([1.208,-1.29,2.027],[1.218,.22,.981],22),
 'prep':([.61,-.557,1.691],[.58,.245,.967],29),
 'blade':([.895,-.172,1.26],[.824,.103,.972],46),
 'probe':([1.295,.138,1.313],[1.251,.241,1.023],45),
 'pot':([1.325,.071,1.368],[1.251,.241,1.012],34),
 'pour':([1.389,-.133,1.391],[1.227,.241,1.087],33),
 'plate':([2.026,-.174,1.337],[1.963,.143,.999],36),
 'close':([2.036,-.116,1.193],[1.963,.143,.960],45),
 'serve':([2.108,-.329,1.637],[2.085,.259,.95],31)}
def calibration(view):
 eye,target,mm=views[view]
 f=A(target)-eye;f/=norm(f)
 right=np.cross(f,[0,0,1]);right/=norm(right)
 down=np.cross(f,right)
 R=A([right,down,f])
 M=np.column_stack([R,-R@eye])
 M[:2]*=mm*32
 return A(eye),A(target),float(mm),np.ascontiguousarray(M,'f')
class Register:
 def __init__(self):
  root=Path(__file__).resolve().parent
  lib=root/'raster.so'
  if not lib.exists() or lib.stat().st_mtime < (root/'raster.cpp').stat().st_mtime:
   subprocess.run(['c++','-std=c++17','-O3','-fPIC','-shared',str(root/'raster.cpp'),'-o',str(lib)],check=True,timeout=45)
  self.f=ct.CDLL(str(lib)).project
  self.f.argtypes=[ct.c_int]*2+[ct.c_void_p]*6
  self.f.restype=None
  self.mapping={}
  self.buffers=(np.empty((162,288),'f'),np.empty((162,288,3),'i'),np.empty((162,288,3),'f'))
 @staticmethod
 def temperature(T,tri):
  # Evaluate the unchanged finite-element basis on the actual hit nodes.
  if not isinstance(T,tuple):return T[tri]
  if T[0]=='film':return np.full(tri.shape,T[1],'f')
  if T[0]=='pool':
   _,radius,liquid,wall=T
   u=radius[tri]
   return (liquid-(liquid-21)*(.006+.022*u*u)+.05*(wall-liquid)*(1-u)).astype('f')
  _,idx,coeff,surface,delta=T
  j=idx[tri]
  return surface[j]+coeff[tri]*delta[j]
 def project(self,groups,M):
  # Cache only triangle intersections for immutable positions, indices
  # and optical matrix. Re-evaluate all temperatures and occlusion.
  cache={}
  z=np.full((162,288),np.inf,'f');t=np.zeros_like(z);i=np.zeros_like(z,'i')
  owner=np.zeros_like(i)
  paths=['']
  for slot,(p,f,c,T,key) in groups.items():
   old=self.mapping.get(slot)
   if old is None or old[0] is not p or old[1] is not f or old[2] is not M:
    zz,nodes,weights=self.buffers
    zz.fill(np.inf)
    self.f(len(p),len(f),*(a.ctypes.data for a in (p,f,M,zz,nodes,weights)))
    ix=ids(np.isfinite(zz.ravel()))
    old=p,f,M,ix,zz.ravel()[ix],nodes.reshape(-1,3)[ix],weights.reshape(-1,3)[ix]
   cache[slot]=old
   _,_,_,ix,q,tri,w=old
   if not len(ix):continue
   hit=q<z.ravel()[ix]
   if not hit.any():continue
   dest=ix[hit]
   z.ravel()[dest]=q[hit]
   t.ravel()[dest]=np.einsum('ij,ij->i',self.temperature(T,tri[hit]),w[hit])
   i.ravel()[dest]=key[tri[hit,0]]
   owner.ravel()[dest]=len(paths)
   paths.append('/World/Batch/'+'_'.join(slot))
  self.mapping=cache
  return z,t,i,owner,paths
 def register(self,data,raw,instance,native):
  z,t,i,owner,paths=data
  ok=(i!=0)&np.isfinite(raw)&(raw>0)
  err=np.full_like(z,1e4)
  err[ok]=np.abs(z[ok]-raw[ok])
  visible=ok & (err<.0015+raw*.001)
  expected=np.array([native.get(path,-1) for path in paths],dtype=np.int64)
  visible &= instance==expected[owner]
  if not np.isfinite(t[visible]).all() or np.any((t[visible]<-273.14)|(t[visible]>382.20)):raise ValueError('invalid thermal domain')
  labels=np.where(visible,i,0).astype('uint16')
  temp=np.where(visible,np.round((t+273.15)*100),0).astype('uint16')
  tags,cnt=np.unique(labels,return_counts=True)
  hist={str(k):int(c) for k,c in zip(tags,cnt) if k}
  ix=ids(visible.ravel())
  sample=[]
  for idx in ix[::max(1,len(ix)//10)]:
   y,x=divmod(int(idx),288)
   sample.append([x,y,int(i[y,x]),t[y,x],z[y,x],raw[y,x]])
  return temp,labels,np.where(visible,t,np.nan),z,dict(in_view=int((i>0).sum()),native_support_px=hist,valid=int(visible.sum()),
   depth_RMS_m=float(np.sqrt(np.mean(err[visible]**2))) if visible.any() else None,samples_xy_id_C_meshZ_nativeZ=sample)
class Ears:
 def __init__(self):
  self.random=rng(3334)
  self.tail=np.zeros((2,2))
 def block(self,b,eye):
  # measured energy sources drive damped modes and turbulent broadband radiation
  n=2400;u=np.arange(n)/48000
  sound=self.random.standard_normal((n,2))*.000032
  p=b.tools[b.active].p if b.active is not None else pan
  def stereo(x,pos):
   delta=pos-eye
   gain=min(1.2,.59/max(.15,norm(delta)))
   a=delta[0]/max(.05,norm(delta))
   for side in [0,1]:
    lag=round(29*max(0,(1-2*side)*a))
    sound[lag:,side]+=x[:n-lag]*gain*math.sqrt(.57+(side-.5)*a)
  steam=self.random.normal(size=n)
  steam=lfilter([1,-.89],[1,-.28],steam)
  heat=min(.055,b.vap*.28)*steam
  if b.vap>0:
   bubbles=(self.random.random(n)<.008*b.vap)*self.random.normal(size=n)
   heat+=lfilter([.019],[1,-1.921,.931],bubbles)
  stereo(heat,pan)
  excitation=self.random.normal(size=n)
  friction=.067*sqrt(max(0,b.fract*20))+.045*sqrt(b.scrape)+.004*sqrt(b.flow)
  if b.press:friction+=.003*(b.press/36)+.018*abs(b.press-54*b.strain)/36
  impact=max(0,min(1,b.impact*8))
  v=excitation*friction
  v[:6]+=impact*self.random.normal(size=6)
  for j,f in enumerate([427,1617]):
   q=.995 if j==0 else .983
   mode,self.tail[j]=lfilter([.052],[1,-2*q*cos(TAU_AUDIO*f/48000),q*q],v,zi=self.tail[j])
   stereo(mode,p)
  stereo(v*.23,p)
  return (32767*np.tanh(sound)).astype('<i2')
TAU_AUDIO=2*pi
