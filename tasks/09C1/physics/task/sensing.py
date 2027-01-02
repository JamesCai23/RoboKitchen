from .surfaces import *
# Eye, target in island coordinates, scene width at focus.
views={
 'wide':([.142,-.72,1.30],[.128,0,.04],1.55),
 'pot':([.074,-.413,.627],[0,0,.103],.515),
 'ladle':([.077,-.392,.79],[.060,-.026,.115],.555),
 'release':([1.08,.48,.95],[.325,.026,.082],1.04),
 'stock':([.054,-.52,.706],[.028,-.004,.118],.57),
 'detail':([-.089,-.278,.373],[.001,0,.063],.338),
 'scoop':([.635,-.384,.689],[.448,-.154,.133],.410),
 'serve':([.753,-.202,.735],[.45,-.012,.077],.845),
 'well':([.443,-.28,.418],[.219,-.08,.061],.292),
 'bowls':([1.099,-.063,.851],[.445,-.007,.016],.689),
 'close':([.656,-.393,.251],[.442,-.144,.024],.368)}
def camera(name):
 e,w,size=views[name];eye=np.array(e);forward=np.array(w)-eye
 d=np.linalg.norm(forward);forward/=d;rt=np.cross(forward,[0.,0.,1.]);rt/=np.linalg.norm(rt)
 up=np.cross(rt,forward);f=1152.*d/size
 return eye,np.array([rt,up,-forward]),f
@lru_cache(10)
def worktop_rays(coeff,f):
 y,x=np.indices((162,288))
 return np.stack([(x*4+2.5-576)/f,(324-y*4-2.5)/f,-np.ones_like(x)],2)@np.array(coeff).reshape(3,3)
class Radiometer:
 def __init__(self):
  lib=ct.CDLL(str(ROOT/'repair85/bed.so'))
  self.z=lib.raster;self.z.restype=None;self.z.argtypes=[ct.c_int]+[ct.c_void_p]*7
  self.n=lib.normals;self.n.restype=None;self.n.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*3
  self.peak=lib.food_height;self.peak.restype=None;self.peak.argtypes=[ct.c_int]+[ct.c_void_p]*4
 def bowl_heights(self,scene):
  top=np.full(2,-np.inf,'f')
  for pts,tri,_,_,tags in scene.values():
   self.peak(len(tri),pts.ctypes.data,tri.ctypes.data,tags.ctypes.data,top.ctypes.data)
  return top
 def normals(self,p,f):
  n=np.zeros_like(p);self.n(len(p),len(f),p.ctypes.data,f.ctypes.data,n.ctypes.data);return n
 def project(self,scene,camera_data):
  return self.project_groups(list(scene.values()),camera_data)
 def project_groups(self,groups,camera_data):
  eye,basis,focal=camera_data;depth=np.full((162,288),1e4,'f');ts=np.zeros_like(depth);part=np.zeros_like(depth,dtype='i')
  eye=np.ascontiguousarray(eye,'f');basis=np.ascontiguousarray(basis,'f')
  scratch=np.empty((max(len(a[0]) for a in groups),3),'f')
  for p,ix,c,tc,k in groups:
   if type(focal) is float:
    xyz=scratch[:len(p)]
    assert p.dtype==np.float32 and p.flags.c_contiguous and p.shape==xyz.shape
    renderer().project_vertices(len(p),p.ctypes.data,eye.ctypes.data,basis.ctypes.data,focal,xyz.ctypes.data)
   else:
    # Offline analytic cameras can use a double-valued NumPy focal.
    xyz=(p-eye)@basis.T;xyz[:,2]*=-1
    z=np.maximum(xyz[:,2],.0001);xyz[:,0]=(focal*xyz[:,0]/z+576-2.5)*.25
    xyz[:,1]=(-focal*xyz[:,1]/z+324-2.5)*.25
   self.z(len(ix),*[v.ctypes.data for v in (xyz,ix,tc,k,depth,ts,part)])
  return depth,ts,part
 def tile(self,items,lens,heights):
  data=self.project_groups(items,lens)
  top=self.bowl_heights(dict(enumerate(items))) if heights else None
  return *data,top
 def measure(self,scene,lens,pool,heights=True,early=None):
  # Always reduce contiguous spans in the original material order, with
  # strict less-than on ties. A tile is specific to this one exposure.
  spans=[];pending=[];size=0
  for key,group in scene.items():
   if early and key in early:
    if pending:spans.append(pending);pending=[];size=0
    spans.append(early[key][2])
   else:
    pending.append(group);size+=len(group[1])
    if size>=125000:spans.append(pending);pending=[];size=0
  if pending:spans.append(pending)
  live=[i for i,x in enumerate(spans) if type(x) is list]
  for i in live[1:]:spans[i]=pool.submit(self.tile,spans[i],lens,heights)
  first=True
  for span in spans:
   data=self.tile(span,lens,heights) if type(span) is list else span.result()
   if first:depth,ts,tag,peak=data;first=False;continue
   z,t,k,h=data;closer=z<depth
   for out,src in ((depth,z),(ts,t),(tag,k)):np.copyto(out,src,where=closer)
   if heights:np.maximum(peak,h,out=peak)
  return depth,ts,tag,peak
 def read(self,scene,camera_data,native,prior=None):
  depth,ts,tag=self.project(scene,camera_data) if prior is None else prior
  eye,basis,f=camera_data
  ray=worktop_rays(tuple(basis.ravel()),float(f))
  native=np.ascontiguousarray(native,dtype='f')
  eye=np.ascontiguousarray(eye,dtype='d')
  assert native.shape==(648,1152) and eye.shape==(3,) and ray.shape==(162,288,3)
  assert depth.shape==ts.shape==tag.shape==(162,288)
  assert depth.dtype==ts.dtype==np.float32 and tag.dtype==np.int32 and ray.dtype==np.float64
  ck=np.empty_like(depth,dtype='<u2');part=np.empty_like(ck)
  estimated=np.empty_like(depth);errors=np.empty(depth.size,'f')
  counts=np.zeros(256,'i')
  args=native,eye,ray,depth,ts,tag,ck,part,estimated,errors,counts
  assert all(a.flags.c_contiguous for a in args)
  matched=renderer().register_depth(*(a.ctypes.data for a in args))
  if matched<0:raise RuntimeError('unknown part ID')
  ids=np.flatnonzero(counts);food=(part>=60)&(part<90)
  stats=dict(meshN=int(np.count_nonzero(tag)),matchedN=matched,foodN=int(counts[60:90].sum()),
             depth_abs_mm=float(np.median(errors[:matched],overwrite_input=True)*1e3) if matched else None,
             pixels=dict(zip(map(str,ids),counts[ids].tolist())),
             food_cK=[int(ck[food].min()),int(ck[food].max())]if food.any()else [])
  return ck,part,estimated,stats
class Sound:
 def __init__(self):
  self.rng=np.random.default_rng(19001);self.tail=0.
  t=np.arange(2400)/48000.
  self.decay=np.exp(-t*64)
  self.reson=np.sin(2*pi*759*t)+.52*np.sin(2*pi*1807*t)+.19*np.sin(2*pi*3024*t)
 def pcm(self,a):
  # Pressure-driven stochastic excitation of ceramic/metal resonances and wet friction.
  rng=self.rng
  def filtered(n,width):
   q=np.cumsum(n);return (q[width:]-q[:-width])/sqrt(width)
  def noise(w):return filtered(rng.normal(size=2400+w),w)
  def place(m,x):
   az=clamp((x-.165)*1.8,-.82,.82)
   return np.stack([m*sqrt(1-az),np.roll(m,round(az*16))*sqrt(1+az)],1)
  src=np.zeros((2400,2))
  impulse=a.impact+sum(min(.025,u.stand*.0004)*abs(u.v[2]) for u in a.tools.values())
  steam=a.plate[0,3];sizzle=sqrt(max(0,steam))
  energy=clamp(sqrt(max(a.rub,0))*1.9)
  wet=clamp(a.depth/.022)
  flow=sqrt(clamp(a.flow/260))
  drive=clamp(a.scrape/.61)
  pulse=clamp(impulse*55)
  src+=place(.079*(pulse+self.tail)*self.decay*self.reson+.047*flow*noise(9)+.031*pulse*noise(3),a.fx)
  self.tail=(self.tail+pulse)*exp(-.05*64)
  src+=place(.063*energy*(wet*noise(77)+(1-wet)*noise(12)),a.tools['wood'].q[0])
  src+=place(.064*drive*(noise(3)-.45*noise(12)),-.023)
  crack=np.maximum(0,rng.normal(size=2400)-2.24)*rng.normal(size=2400)
  src+=place(.052*sizzle*(.52*noise(2)+.79*noise(21)+3.2*crack),.01)
  # Airflow past the bowl of the moving serving spoon. Projected
  # dynamic pressure scales with speed squared. No motion, no source.
  scoop=a.tools['scoop']
  speed2=float(scoop.v[:3]@scoop.v[:3])
  if speed2>0.:
   src+=place(.002*min(1.,speed2)*noise(37),scoop.q[0])
  # Quiet sensor noise floor, no recorded sound, no padding or repeated track.
  src+=rng.normal(0,.000065,src.shape)
  return (np.tanh(src)*32767).astype('<i2')
