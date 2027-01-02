import ctypes as ct,subprocess,time
from shapes import ROOT,material,rotation,np,json,Path
MODEL=json.load(open(ROOT/'model.json'))
B=MODEL['bodies'];names=list(B)
from scoop import steel
spoon_meshes={i:steel(j) for j,i in enumerate(i for i,(name,_,_) in enumerate(MODEL['info']) if name=='spoon')}
sheet=np.vstack([p[:,:3] for p,f in spoon_meshes.values()])
B['spoon']['box']=[sheet.min(0).tolist(),sheet.max(0).tolist()]
def geometry(source,i):
 return spoon_meshes[i] if i in spoon_meshes else (source[str(i)],source['f'+str(i)])
def reset():
 s=np.zeros((len(B),122),'f')
 for i,(n,b) in enumerate(B.items()):
  s[i,:3]=b['p'];s[i,3:12]=rotation(b['roll'],b.get('yaw',0),b.get('tilt',0)).flatten()
  s[i,12]=21
  if n[0] in 'AB':s[i,20:62]=12;s[i,80:122]=12
  if n in ('oil','sake','soy_sauce','butter'):s[i,15]=1
  if n.startswith('plate'):s[i,19]=-1
 return s
class Lens:
 def __init__(self,path='work',stage=None):
  so=Path(path).absolute()/'lens.so'
  subprocess.run(['g++','-std=c++17','-O3','-fopenmp','-march=native','-shared','-fPIC',str(ROOT/'sensor.cpp'),'-o',str(so)],check=True)
  lib=ct.CDLL(str(so))
  self.render=lib.render;self.render.restype=None
  self.sample=lib.sample_mesh;self.sample.restype=None
  self.sample_points=lib.sample_points;self.sample_points.restype=None
  self.rgb_delta=lib.rgb_residual;self.rgb_delta.restype=None
  self.rgb_delta.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_int]
  self.rgb_sparse=lib.rgb_changed_residual
  self.rgb_sparse.restype=ct.c_int
  self.rgb_sparse.argtypes=self.rgb_delta.argtypes
  self.room=[];self.hide=[]
  a=np.load(ROOT/'surface.npz');perimeter=np.load(ROOT/'perimeter.npz')
  from filaments import coordinates
  rods=coordinates()
  from stem_modes import ids
  labels=ids()
  from tissue import samples
  muscle=samples()
  bounds=[];mesh=[];v=[];f=[];o=[];j=l=0;self.gates={}
  def inputs():
   for i,(key,k,g) in enumerate(MODEL['info']):
    if stage and key in ('hob','counter'):self.hide.append(i)
    yield names.index(key),material[k][0],g,*geometry(a,i)
   if stage:
    from room import extract
    for key,p,q in extract(stage):
     self.room.append(key)
     yield len(names),28,'',p,q
  for i,(ident,kind,g,p,q) in enumerate(inputs()):
   bounds.append([*p[:,:3].min(0),*p[:,:3].max(0)])
   normal=np.zeros_like(p[:,:3]);x,y,z=p[q,:3].transpose(1,0,2)
   t=np.cross(y-x,z-x)
   for h in q.T:np.add.at(normal,h,t)
   normal/=np.linalg.norm(normal,axis=1,keepdims=True)+1e-18
   mesh.append((j,j+len(p),l,l+len(q),ident,kind,{'wing1':1,'wing2':2,'liquid':3,'pool':5 if ident==names.index('bowl') else 4}.get(g,0)))
   depth=a['depth'+str(i)] if kind==2 else np.zeros(len(p),'f')
   if kind==5 and 'stretch'+str(i) in a:depth=a['stretch'+str(i)]
   edge=perimeter['w'+str(i)] if kind==2 else np.zeros(len(p),'f')
   if kind==5:edge=labels[i].astype('f')
   rod=rods[i] if i in rods else np.zeros((len(p),2),'f')
   adipose=np.zeros(len(p),'f')
   if kind==2:
    colour,adipose=muscle[i]
    p=np.column_stack((p[:,:3],colour))
   v.append(np.column_stack([p,normal,depth,edge,rod,adipose]));f.append(q+j);o.append(np.full(len(q),i,'i'))
   if g and not g.startswith('wing') and g!='liquid':self.gates.setdefault(g,[]).append(i)
   j+=len(p);l+=len(q)
  a.close();perimeter.close()
  self.bounds=np.array(bounds,"f")
  self.args=[np.array(mesh,'i'),np.vstack(v),np.vstack(f),np.hstack(o)]
  # A blade pose applies to the entire steak. Most faces, including the
  # neighbouring cut interfaces, do not actually move. Keep physical local
  # coordinates (before undoing parent scale for USD) per loaded mesh.
  self.chuck_meshes=[(m,names.index(n)) for m,(n,k,_) in enumerate(MODEL['info']) if k=='chuck']
  self.blade_inputs={}
  self.loaded={}
  self.revision=np.zeros(len(MODEL['info']),np.int64)
  self.loaded_ptr=np.zeros(len(MODEL['info']),np.uintp)
  self.rgb=np.empty((648,1152,3),'B');self.fields=np.empty((162,288,3),'H');self.depth=np.empty((162,288),'f')
 def update_blade(self,state):
  for m,j in self.chuck_meshes:
   if not state[j,64]:
    if m in self.loaded:
     del self.loaded[m],self.blade_inputs[m]
     self.loaded_ptr[m]=0
     self.revision[m]+=1
    continue
   # deform<false> for chuck reads only shrink and the relative blade.
   key=(state[j,15],state[j,64:77].tobytes())
   if self.blade_inputs.get(m)==key:continue
   p,_=self.surface(m,state,with_colour=False)
   self.blade_inputs[m]=key
   if m not in self.loaded or not np.array_equal(self.loaded[m],p):
    self.loaded[m]=p
    self.loaded_ptr[m]=p.ctypes.data
    self.revision[m]+=1
 def surface(self,i,state,with_colour=True):
  first,last=self.args[0][i,:2];p=np.empty((int(last-first),3),'f')
  args=[ct.c_void_p(a.ctypes.data) for a in (self.args[0],self.args[1],state)]
  if not with_colour:
   self.sample_points(*args,int(i),ct.c_void_p(p.ctypes.data))
   return p,None
  c=np.empty_like(p)
  self.sample(*args,int(i),ct.c_void_p(p.ctypes.data),ct.c_void_p(c.ctypes.data))
  return p,c
 def shoot(self,state,broken,cam):
  if self.room:
   static=np.zeros((1,122),'f');static[0,3:12]=np.eye(3).ravel();static[0,12]=21.
   state=np.vstack([state,static])
  enabled=np.ones(len(self.args[0]),'i')
  for k,v in self.gates.items():
   if k=='parcel':
    for j in v:enabled[j]=state[self.args[0][j,4],15]>0
   elif k=='pool':enabled[v]=state[self.args[0][v,4],20]>1.e-5
   elif k=='flame':enabled[v]=state[self.args[0][v,4],18]>0
   elif k not in broken:enabled[v]=0
  enabled[self.hide]=0
  params=np.array(cam,'f')
  assert state.flags.c_contiguous and state.dtype==np.float32
  self.render(len(enabled),*(ct.c_void_p(x.ctypes.data) for x in [*self.args,state,enabled,self.bounds,params,self.rgb,self.fields,self.depth]))
  return self.rgb,self.fields,self.depth
