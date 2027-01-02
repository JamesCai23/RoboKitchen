"""Vertical contact oracle for release, evaluated on the actual deformed surface."""
from lens import *
import tempfile,os,math
def wilt(v,scale,pin,body,centre,up,rod=None,ripple=None,bend=None):
 # Same transverse deformation law as the native surface sampler.
 if ripple is None:ripple=np.sin(66*(v[:,0]+v[:,1]))
 v[:,2]-=.0025*scale*ripple
 if pin:
  phase=.718*body
  span=v[:,0]-( -.054 if centre[0]<0. else 0.)
  # Axial slip and transverse bending separate small groups after wilt.
  v[:,0]+=scale*(.011*np.sin(79*v[:,2]+63*v[:,1]+phase)+.005*np.sin(rod[:,0]*26+phase))
  dx,dy,dz=(v-centre).T
  angle=scale*(.53*np.sin(43*dx+phase)-.24*np.sin(phase))
  cs,sn=np.cos(angle),np.sin(angle)
  sag=.011*scale*np.minimum(1.,dx*dx*815)
  v[:,1]=centre[1]+(1-.20*scale)*(cs*dy-sn*dz)+.004*scale*(np.sin(60*dx+phase)-np.sin(phase))-sag*up[1]
  v[:,2]=centre[2]+(1-.12*scale)*(sn*dy+cs*dz)+.003*scale*(np.cos(49*dx+phase)-np.cos(phase))-sag*up[2]
  # Integrate the tangent of each softened stem over its original arc length.
  # Caps and torn sections carry the same rod identity as the attached stem.
  half_angle=.5*scale*rod[:,1]*span
  direction=scale*rod[:,0]+half_angle
  length=span*np.sinc(half_angle/np.pi)
  lateral=length*np.sin(direction)/max(1e-8,np.hypot(up[1],up[2]))
  v[:,0]+=length*np.cos(direction)-span
  v[:,1]-=lateral*up[2];v[:,2]+=lateral*up[1]
  packing=.46*scale*((v[:,1]-centre[1])*up[1]+(v[:,2]-centre[2])*up[2])
  v[:,1]-=packing*up[1];v[:,2]-=packing*up[2]
  # First bending mode, clamped at the proximal web, free at the cap.
  if bend is not None:
   u=np.clip((span-(.009 if centre[0]<0. else 0.))/(.045 if centre[0]<0. else .086),0.,1.)
   v[:,1:]+=bend*(.5*u*u*(3.-u))[:,None]
  # Turgor loss in the cut tuft. Two shears in the tangent plane shorten
  # the span while retaining the support height and all cut interfaces.
  tx,tz=-up[2],up[1]
  side=tx*(v[:,1]-centre[1])+tz*(v[:,2]-centre[2])
  rel=v[:,0]-centre[0]
  wilted=scale*scale
  bunch=phase+5.3*rod[:,0]+.061*rod[:,1]
  rel+=wilted*(-.178*rel+.0037*np.sin(148*side+bunch))
  bendwave=.0040*np.sin(92*rel+bunch)+.0024*np.cos(150*rel+2.6*bunch)
  shift=wilted*(-.265*side+bendwave+.00105*np.sin(246*side+50*rel+phase))
  v[:,0]=rel+centre[0]
  v[:,1]+=shift*tx
  v[:,2]+=shift*tz
 else:
  # A thin longitudinal cut cups toward the hotter face. Fibres
  # contract unevenly at the thinner edge and the relaxed cap.
  along=v[:,1]-centre[1]
  side=v[:,2]-centre[2]
  phase=1.91*body
  v[:,0]=v[:,0]*(1-.29*scale)+scale*(.0036*np.sin(phase)*(along/.029)**2
                   +.0018*np.cos(phase+63*along)*side/.024)
  v[:,2]=v[:,2]*(1-.105*scale)+.0025*scale*np.sin(phase+74*along)

class Surface:
 def __init__(self,lib,v,f):
  self.lib=lib;self.bounds=np.empty((2,3));self.lo,self.hi=self.bounds
  self.update_bounds(v)
  self.last_triangles={}
  self.ptr=lib.make_mesh(ct.c_void_p(v.ctypes.data),ct.c_void_p(f.ctypes.data),len(f))
 def __del__(self):
  if getattr(self,'ptr',None):self.lib.free_mesh(ct.c_void_p(self.ptr))
 def update_bounds(self,vertices):
  self.lib.vertex_bounds(vertices.ctypes.data,len(vertices),self.bounds.ctypes.data)
 def against(self,below,minimum=-100.):
  hint=self.last_triangles.get(below.ptr)
  if hint is None:
   hint=(ct.c_int*2)(-1,-1)
   self.last_triangles[below.ptr]=hint
  return self.lib.supported_above(below.ptr,self.ptr,hint,minimum)
class Support:
 def __init__(self,out):
  path=Path(out).resolve()/'support.so'
  subprocess.run(['g++','-std=c++17','-O3','-march=native','-fopenmp','-ffp-contract=off','-shared','-fPIC',str(ROOT/'support.cpp'),'-o',str(path)],check=True)
  self.lib=ct.CDLL(str(path));self.lib.make_mesh.restype=ct.c_void_p;self.lib.height.restype=ct.c_double;self.lib.free_mesh.restype=None
  self.lib.refit_mesh.restype=None
  self.lib.supported_height.argtypes=[ct.c_void_p,ct.c_void_p,ct.POINTER(ct.c_int)]
  self.lib.supported_height.restype=ct.c_double
  self.lib.supported_above.argtypes=[ct.c_void_p,ct.c_void_p,ct.POINTER(ct.c_int),ct.c_double]
  self.lib.supported_above.restype=ct.c_double
  self.lib.vertex_bounds.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p]
  self.lib.vertex_bounds.restype=None
  self.lib.bearing_point.restype=ct.c_double
  self.lib.bearing_point.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_void_p]
  self.lib.vessel_height.restype=ct.c_double
  self.lib.vessel_height.argtypes=[ct.c_void_p,ct.c_int,ct.c_double,ct.c_double,ct.c_int]
  self.lib.trace_film.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_double,ct.c_void_p]
  self.lib.trace_film.restype=ct.c_int
  self.lib.wilt_batch.argtypes=[ct.c_int,ct.c_void_p]
  self.lib.wilt_batch.restype=None
  self.basin={}
  self.bowl_geometry=None
  self.lib.advance_cells.restype=ct.c_double
  self.contact_residual_m=0.
  self.lib.advance_cells.argtypes=([ct.c_int]*3+[ct.c_double]+[ct.c_void_p]*8+
                                  [ct.c_int]+[ct.c_void_p]*4)
  self.mass=np.array([B[n]['mass'] for n in names],dtype=float)
  self.moving_pairs=[]
  self.data={};self.cache={};self.distances={};self.contacts={};pads=[]
  from filaments import coordinates
  rods=coordinates();strands={}
  from stem_modes import ids
  labels=ids();self.strand_ids={}
  with np.load(ROOT/'surface.npz') as a:
   for idx,(key,k,g) in enumerate(MODEL['info']):
    if key[0] not in 'ABKELT' and not key.startswith('plate') and key not in ('bowl','pan','spatula','spoon','tongs','turner','fork'):continue
    if g in ('pool','flame'):continue
    p,f=geometry(a,idx)
    self.data.setdefault(names.index(key),[]).append((p[:,:3].astype(float),f))
    if idx in rods:strands.setdefault(names.index(key),[]).append(np.column_stack((rods[idx],labels[idx])))
    if key=='tongs':
     vertex=self.data[names.index(key)][-1][0]
     pads.append(np.clip((vertex[:,1]+.184)/.142,0,1))
  self.tong_arm=np.concatenate(pads)
  self.rods={i:np.vstack(parts) for i,parts in strands.items()}
  self.assets={};self.ripple={}
  self.centres={i:np.asarray(B[names[i]]['box']).mean(axis=0) for i in self.data}
  for i,parts in self.data.items():
   offsets=np.cumsum([0]+[len(v)for v,f in parts])
   vertices=np.vstack([v for v,f in parts])
   faces=np.vstack([f+n for n,(v,f)in zip(offsets,parts)]).astype('i')
   if names[i][0] in 'KE':
    # A vertex on a cap or cut seam may appear in several authored meshes.
    # Only identical rest positions and stem coordinates share deformation.
    material=np.column_stack((vertices,self.rods[i])) if i in self.rods else vertices
    _,first,remap=np.unique(material,axis=0,return_index=True,return_inverse=True)
    vertices=np.ascontiguousarray(vertices[first]);faces=remap.reshape(-1)[faces].astype('i')
    if i in self.rods:
     self.strand_ids[i]=np.ascontiguousarray(self.rods[i][first,2],dtype=np.int32)
     self.rods[i]=np.ascontiguousarray(self.rods[i][first,:2])
    self.ripple[i]=np.sin(66*(vertices[:,0]+vertices[:,1]))
   self.assets[i]=vertices,faces
 def integrate(self,dt,steps,dyn,indices,g,floors,q,v,applied,J):
  buf=(dyn,indices,g,floors,q,v,applied,J)
  assert dyn.dtype==indices.dtype==np.dtype('int64')
  assert all(a.flags.c_contiguous and a.dtype==np.float64 for a in buf[2:])
  assert g.size==6*indices.size and q.shape==v.shape==applied.shape==J.shape==(len(floors),6)
  count=len(self.moving_pairs)
  if count:
   pairs=np.array([(j,i) for j,i,h,point in self.moving_pairs],dtype=np.int64)
   offsets=np.array([h for j,i,h,point in self.moving_pairs])
   self.reactions=np.zeros((count,3))
   pointers=[a.ctypes.data for a in (pairs,offsets,self.mass,self.reactions)]
  else:pointers=(None,)*4
  self.contact_residual_m=self.lib.advance_cells(len(dyn),len(indices),steps,dt,*(a.ctypes.data for a in buf),count,*pointers)
  if self.contact_residual_m>2e-6:
   raise RuntimeError(f'Moving bearing did not converge: {self.contact_residual_m:.6g} m')
 def prime_fungi(self,w,ordered):
  jobs=[]
  arrays=[]
  def ptr(a):
   if a is None:return 0
   assert a.flags.c_contiguous and a.dtype in (np.dtype('int32'),np.dtype('float64'))
   arrays.append(a)
   return a.ctypes.data
  pending=[]
  for i in ordered:
   n=names[i];old=self.cache.get(i)
   if n[0] not in 'EK' or not old:continue
   q=w.q[i];scale=w.soft[i]
   key=tuple(np.round([*q[:2],*q[3:],scale,1.],7))
   if n[0]=='E':key+=(np.round(w.stems.x[i],7).tobytes(),)
   if old[0]==key:continue
   a=old[1];v,f=self.assets[i]
   pose=np.array([*q[:2],scale]);turn=np.ascontiguousarray(rotation(*q[3:]))
   jobs.append([ptr(v),ptr(f),ptr(a.vertex),a.ptr,ptr(self.centres[i]),ptr(turn),ptr(self.ripple[i]),
                ptr(self.rods.get(i)),ptr(self.strand_ids.get(i)),ptr(w.stems.x[i]),ptr(pose),i,len(v)])
   pending.append((i,key,a))
  if not jobs:return
  buf=np.array(jobs,dtype=np.uintp)
  self.lib.wilt_batch(len(jobs),buf.ctypes.data)
  for i,key,a in pending:
   a.update_bounds(a.vertex)
   self.cache[i]=key,a
 def get(self,i,w):
  n=names[i];q=w.q[i];a=n[0]
  scale=min(1.,w.brown[w.meat.index(i)].mean()) if a in 'AB' else w.soft[i] if a in 'KE' else 0.
  if a in 'AB':
   for group in w.bonded:
    if i in group:
     strains=[min(1.,w.brown[w.meat.index(k)].mean()) for k in group]
     scale=np.average(strains,weights=[B[names[k]]['mass'] for k in group])
     break
  jaw=w.tong if n=='tongs' else 1.
  key=tuple(np.round([*q[:2],*q[3:],scale,jaw],7))
  if a=='E':key+=(np.round(w.stems.x[i],7).tobytes(),)
  old=self.cache.get(i)
  if old and old[0]==key:return old[1]
  origin,faces=self.assets[i];v=origin.copy();turn=rotation(*q[3:])
  if a in 'AB':v*=1-scale*np.array([.05,.07,.06])
  elif n=='tongs':v[:,0]*=1-(1-jaw)*self.tong_arm
  elif a in 'KE':
   wilt(v,scale,a=='E',i,self.centres[i],turn[2],self.rods.get(i),self.ripple[i],w.stems.x[i,self.strand_ids[i]] if a=="E" else None)
  v=v@turn.T
  v[:,:2]+=q[:2]
  v=np.ascontiguousarray(v)
  if old:
   m=old[1]
   self.lib.refit_mesh(ct.c_void_p(m.ptr),ct.c_void_p(v.ctypes.data),ct.c_void_p(faces.ctypes.data))
   m.update_bounds(v)
  else:m=Surface(self.lib,v,faces)
  m.vertex=v
  self.cache[i]=(key,m)
  return self.cache[i][1]
 def higher_support(self,upper,lower,minimum):
  # An existing real bearing supplies a lower bound for this candidate.
  # A rejected search caches only an upper bound, never a fictitious height.
  key=(lower,upper)
  stamps=(self.cache[lower][0],self.cache[upper][0])
  hit=self.distances.get(key)
  if hit and hit[:2]==stamps:
   if hit[3]:return hit[2]
   if hit[2]<=minimum:return -100.
  z=self.cache[upper][1].against(self.cache[lower][1],minimum)
  precise=z>minimum
  self.distances[key]=(*stamps,z,precise)
  return z if precise else -100.
 def vessel(self,w,bed,floors,group):
  base=names.index(group)
  if w.grip.carrier is not None:return
  if group=='bowl' and (np.max(abs(w.q[base,3:]))>.015 or w.q[base,2]>.039):return
  ordered=[i for i in self.assets if names[i][0] in 'KE' and bed.get(i)==group and w.q[i,2]<.257]
  if not ordered:return
  # In the pour, the leading rolled edge lands first. Subsequent pieces
  # descend against that surface. A spoonful can lift off independently.
  def order(i):
   n=names[i];j=int(n[2])
   if group=='bowl':return (int(n[0]=='E'),n[1],(5-j) if n[0]=='K' else j)
   if w.pan_order:return (w.pan_order.get(i,1.),)
   return ((5-j)%2 if n[0]=='K' else 2+j%4, n[1],n[2])
  ordered.sort(key=order)
  # The bowl can remain loaded for a long rest and the subsequent cut.
  # Reuse only geometric support heights, never a force or an integrated
  # state. Exact poses include height (which determines stack membership).
  # Refit, carrier, tool and tilt changes must take the regular path.
  j=names.index('spatula')
  key_bowl=None
  if group=='bowl' and bed.get(j)!=group:
   key_bowl=(tuple(ordered),w.q[base].tobytes(),w.q[ordered].tobytes(),
             w.soft[ordered].tobytes(),w.stems.x[ordered].tobytes())
   prior=self.bowl_geometry
   if prior and prior[0]==key_bowl and all(self.cache.get(i) is item for i,item,_ in prior[1]):
    for i,_,contact in prior[1]:
     owner,best=contact
     w.stack.pop(i,None)
     floors[i]=best+.00001
     if owner!=base:w.stack[i]=owner
     self.contacts[i]=contact
    return
  self.prime_fungi(w,ordered)
  if bed.get(j)==group and w.q[j,2]<.195:ordered.append(j)
  surfaces=[]
  for i in ordered:
   a=self.get(i,w)
   old=self.basin.get(i);key=(self.cache[i][0],group,*w.q[base,:2])
   if old and old[0]==key:best=old[1]
   else:
    best=self.lib.vessel_height(a.vertex.ctypes.data,len(a.vertex),*w.q[base,:2],int(group=='bowl'))
    self.basin[i]=(key,best)
   best+=w.q[base,2];owner=base
   for j,b,z in reversed(surfaces):
    if b.hi[2]+z-a.lo[2]<best or b.hi[0]<a.lo[0] or b.hi[1]<a.lo[1] or b.lo[0]>a.hi[0] or b.lo[1]>a.hi[1]:continue
    h=self.higher_support(i,j,math.nextafter(best-z,-math.inf))
    if h+z>best:best=h+z;owner=j
   w.stack.pop(i,None)
   floors[i]=best+.00001
   if owner!=base:w.stack[i]=owner
   self.contacts[i]=(owner,best)
   if w.q[i,2]<=floors[i]+.002:surfaces.append((i,a,floors[i]))
  if key_bowl is not None:
   self.bowl_geometry=(key_bowl,[(i,self.cache[i],self.contacts[i]) for i in ordered])
 def utensil_bearings(self,w,bed,floors):
  self.presses={}
  for name in ('tongs','turner'):
   tool=names.index(name)
   if tool not in w.goal:continue
   q=w.q[tool]
   if q[2]>.13:continue
   grounded=[i for i in w.meat if bed[i] in ('raw','pan','foil') and
             w.q[i,2]<=floors[i]+.001 and np.max(abs(q[:2]-w.q[i,:2]))<.14]
   if not grounded:continue
   upper=self.get(tool,w)
   best=floors[tool]
   for i in grounded:
    lower=self.get(i,w)
    if np.any(lower.hi[:2]<upper.lo[:2]) or np.any(upper.hi[:2]<lower.lo[:2]):continue
    if w.q[i,2]+lower.hi[2]-upper.lo[2]<best:continue
    where=np.zeros(3)
    lift=self.lib.bearing_point(lower.ptr,upper.ptr,where.ctypes.data)+w.q[i,2]
    if lift<=best:continue
    best=lift;where[2]+=w.q[i,2]
    self.presses[tool]=(i,where,best)
   if tool in self.presses:
    i,_,z=self.presses[tool]
    floors[tool]=z+.000015;w.stack[tool]=i
    self.contacts[tool]=(i,z)
 def constrain(self,w,bed,floors):
  self.contacts={}
  self.moving_pairs=[]
  if any(bed.get(i) in ('pan','bowl') and names[i][0] in 'KE' for i in self.assets):
   self.vessel(w,bed,floors,'pan');self.vessel(w,bed,floors,'bowl')
  for group in ('plate0','plate1'):
   ordered=[i for i in self.assets if bed.get(i)==group and w.q[i,2]<.32 and names[i][0] in 'ABKELT']
   if not ordered:continue
   # Add the hard ceramic first. Keep slices and sides below the fungi.
   ordered.sort(key=lambda i:('ABLTKE'.index(names[i][0]),-i if names[i][0] in 'AB' else i))
   base=names.index(group)
   surfaces=[(base,self.get(base,w),w.q[base,2])]
   moving=[]
   fork=names.index('fork')
   if w.q[fork,2]<.16 and np.max(abs(w.q[fork,:2]-w.q[base,:2]))<.22:
    utensil=self.get(fork,w)
    height=utensil.against(surfaces[0][1])+w.q[base,2]
    if height>floors[fork]:
     floors[fork]=height+.00001;self.contacts[fork]=(base,height)
    moving.append((fork,utensil,w.q[fork,2]))
   for i in ordered:
    a=self.get(i,w);best=-100;owner=None
    for j,b,z in surfaces:
     if b.hi[2]+z-a.lo[2]<best or b.hi[0]<a.lo[0] or b.hi[1]<a.lo[1] or b.lo[0]>a.hi[0] or b.lo[1]>a.hi[1]:continue
     h=self.higher_support(i,j,math.nextafter(best-z,-math.inf))
     if h+z>best:best=h+z;owner=j
    w.stack.pop(i,None)
    if owner is None:continue
    floors[i]=best+2.e-6
    if owner!=base:w.stack[i]=owner
    self.contacts[i]=(owner,best)
    # Approach from underneath. Overhead tools cannot become supports.
    # Following children join the same moving contact solve using their own triangles.
    bearing=None
    for j,b,z in moving:
     if a.hi[0]<b.lo[0] or a.lo[0]>b.hi[0] or a.hi[1]<b.lo[1] or a.lo[1]>b.hi[1]:continue
     point=np.empty(3)
     h=self.lib.bearing_point(b.ptr,a.ptr,point.ctypes.data)
     height=z+h
     if not (best-.003<=height and -.008<=height-w.q[i,2]<=.003):continue
     if bearing is None or height>bearing[0]:
      point[2]+=z;bearing=(height,j,h+.00002,point)
    if bearing is not None:
     height,j,h,point=bearing
     self.moving_pairs.append((j,i,h,point))
     moving.append((i,a,w.q[i,2]))
     continue
    # A free guide above the pile cannot raise the stack from afar.
    if w.q[i,2]<=floors[i]+.0015:surfaces.append((i,a,floors[i]))
  spoon=names.index('spoon')
  if bed.get(spoon)==w.zone and w.q[spoon,2]<.12:
   sheet=self.get(spoon,w).vertex
   lift=self.lib.vessel_height(sheet.ctypes.data,len(sheet),*w.burner,int(w.zone=='bowl'))
   floors[spoon]=w.pos(w.zone)[2]+lift+.00001
  self.utensil_bearings(w,bed,floors)

class PourBed:
 """Snapshot of the same bearing BVHs for the duration of one dose step."""
 def __init__(self,w):
  support=w.surfaces
  self.trace=support.lib.trace_film
  self.sample=support.lib.sample_bed
  self.sample.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]
  self.sample.restype=None
  self.ids=[i for i in support.assets if names[i].startswith('plate') or
            (names[i][0] in 'ABKELT' and w.bed.get(i,'').startswith('plate'))]
  self.mesh=[support.get(i,w) for i in self.ids]
  self.ptr=np.array([m.ptr for m in self.mesh],dtype=np.uintp)
  self.offsets=np.ascontiguousarray(w.q[self.ids,2])
 def rays(self,origins):
  a=np.ascontiguousarray(origins,dtype=np.float64).reshape(-1,3)
  r=np.empty((len(a),5))
  self.sample(len(self.ptr),self.ptr.ctypes.data,self.offsets.ctypes.data,len(a),a.ctypes.data,r.ctypes.data)
  return r
