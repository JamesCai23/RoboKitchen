"""Wet solid contact. The pan and fork solvers share the diced onion lot."""
from .recipe import A, PAN, Z, np, Path, sin, cos
import ctypes as ct

lib=ct.CDLL(str(Path(__file__).with_name('contact73.so')))
lib.seat.argtypes=[ct.c_int]+[ct.c_void_p]*7+[ct.c_double,ct.c_void_p]
lib.seat.restype=None
lib.prepare_pan.argtypes=[]
lib.prepare_pan.restype=None
lib.separate.argtypes=[ct.c_int]+[ct.c_void_p]*7+[ct.c_double,ct.c_int,ct.c_void_p,ct.c_void_p]
lib.separate.restype=ct.c_double

ptr=ct.c_void_p
lib.wet.argtypes=[ct.c_int]+[ptr]*27;lib.wet.restype=None
lib.create_cuts.argtypes=[]
lib.create_cuts.restype=ptr
lib.destroy_cuts.argtypes=[ptr]
lib.destroy_cuts.restype=None
lib.cut_mesh.argtypes=[ptr]*4
lib.cut_mesh.restype=None
lib.ribbon_bed.argtypes=[ptr]*3+[ct.c_int]*2+[ptr]*3
lib.ribbon_bed.restype=None

class CutContact:
 def __init__(self):
  self.handle=lib.create_cuts()
  self.rows=np.zeros((60,7))
  self.rows[:,0]=-1
  self.orientation=None
  self.strips=None
 def __del__(self):
  lib.destroy_cuts(self.handle)
 def update(self,s):
  from .surface import mushroom_points
  pose=np.r_[s.yaw,s.rot,s.m,s.bind]
  if self.orientation is not None and np.array_equal(self.orientation,pose):return
  verts,faces,idx=mushroom_points(s,2)
  if self.orientation is None:
   self.faces=np.ascontiguousarray(faces,dtype='i')
   self.starts=np.searchsorted(idx[faces[:,0]],np.arange(61)).astype('i')
  self.orientation=pose
  self.verts=verts
  lib.cut_mesh(self.handle,self.verts.ctypes.data,self.faces.ctypes.data,self.starts.ctypes.data)
 def bed(self,pts,pred,group):
  from .surface import grid
  # Group both triangles of each quad together for a tight BVH on curls.
  _,n,m,_=pts.shape
  if self.strips is None:
   faces=grid(n,m).reshape(2,-1,3).transpose(1,0,2).reshape(-1,3)
   self.strips=np.ascontiguousarray((faces+np.arange(24)[:,None,None]*m*n).reshape(-1,3),dtype='i')
  vertices=np.ascontiguousarray(pts,dtype='d')
  group=np.ascontiguousarray(group,dtype='i')
  pred=np.ascontiguousarray(pred,dtype='d')
  heights=np.full(60,-1.)
  lib.ribbon_bed(self.handle,vertices.ctypes.data,self.strips.ctypes.data,len(self.strips),24*n*m,
                 pred.ctypes.data,group.ctypes.data,heights.ctypes.data)
  return heights

def solve(p,v,r,g,floor,on,links,h,pan=False,cuts=None):
 args=(p,v,r,g,floor,on,links)
 assert all(a.flags.c_contiguous for a in args)
 return lib.separate(len(p),*(a.ctypes.data for a in args),h,pan,
   cuts.handle if cuts else None,cuts.rows.ctypes.data if cuts else None)

from .geometry import clearance

class PanContact:
 def __init__(self):
  self.x=self.r=self.v=np.empty((0,3))
  self.parent=np.empty(0,int)
  self.grams=np.empty(0)
  self.n=0
  self.records=None
  self.last=None
  self.slices=False
  self.twist=0.
 def arrive(self,s):
  from .seating import dice
  for row in s.debris[self.n:]:
   if row[1]!='onion':continue
   p,r,g,parent=dice(s,'onion',[row])
   # Rounded 6-8 mm dice, approximately 0.96 g/ml before softening.
   r*=np.cbrt(g/(6.95e6*np.prod(r,axis=1)))[:,None]
   p[:,2]=np.maximum(p[:,2],PAN[2]+r[:,2])
   self.x=np.vstack([self.x,p]);self.r=np.vstack([self.r,r])
   self.parent=np.r_[self.parent,parent];self.grams=np.r_[self.grams,g]
   self.v=np.vstack([self.v,np.zeros_like(p)])
  self.n=len(s.debris)
 def masses(self,s):return self.grams*(s.pan['onion']/self.grams.sum())
 def axes(self,s):return self.r*np.cbrt(s.pan['onion']/self.grams.sum())
 def step(self,s,dt=.05):
  self.arrive(s)
  if not len(self.x):return
  g=self.masses(s);r=self.axes(s)
  if self.twist:
   a=self.twist;R=A([[cos(a),sin(a)],[-sin(a),cos(a)]])
   self.x[:,:2]=PAN[:2]+(self.x[:,:2]-PAN[:2])@R
   self.twist=0.
   if self.slices:
    floor=PAN[2]+r[:,2]
    solve(self.x,self.v,r,g,floor,np.ones(len(g),'i'),np.full(len(g),-1,'i'),dt,True)
  if not self.slices:
   # Contact in the oil starts on arrival. Reconcile remaining vertical
   # closures in increasing order, so the top of a pile can take load.
   self.v[:,2]-=9.81*dt
   self.x+=self.v*dt
   self.v[:,:2]*=.45
   floor=PAN[2]+r[:,2]
   self.x[:,2]=np.maximum(self.x[:,2],floor)
   self.v[:,2]=np.maximum(self.v[:,2],0.)
   links=np.full(len(g),-1,'i')
   solve(self.x,self.v,r,g,floor,np.ones(len(g),'i'),links,dt,True)
   return
  from .surface import mushroom_points
  verts,faces,idx=mushroom_points(s,1)
  if not hasattr(self,'offset'):
   self.offset=np.searchsorted(idx[faces[:,0]],np.arange(61)).astype('i')
  # Relative heights preserve the real roll, seam and asymmetry of each cut.
  verts=np.ascontiguousarray(verts,dtype='d')
  x=np.vstack([s.mp,self.x])-PAN
  v=np.vstack([s.mv,self.v])
  v[60:,2]-=9.81*dt
  x[60:,2]+=dt*v[60:,2]
  mass=np.r_[s.m,g];rad=np.vstack([np.zeros((60,3)),r])
  out=np.zeros((len(x),8))
  lib.seat(len(x),*(a.ctypes.data for a in (x,v,mass,rad,verts,faces,self.offset)),dt,out.ctypes.data)
  s.mp[:]=x[:60]+PAN;s.mv[:]=v[:60]
  self.x=x[60:]+PAN;self.v=v[60:].copy()
  self.records=out
  s.impact+=out[:,6].sum()
  self.last=dt
 def report(self,s):
  if self.records is None:return None
  u=self.records[:60];support=u[:,0].astype(int)
  # A supported chain must be acyclic and terminate on the vessel.
  reached=[]
  for i in range(60):
   chain=set()
   while i>=0 and i not in chain:
    chain.add(i);i=int(self.records[i,0])
   reached.append(i==-1)
  return dict(bottom=int((support==-1).sum()),on_dice=int((support>=60).sum()),
    on_slice=int(((support>=0)&(support<60)).sum()),connected_to_pan=sum(reached),
    pan_normal_N=self.records[self.records[:,0]==-1,7].sum()/self.last,
    weight_N=(s.m.sum()+s.pan['onion'])*.00981,
    max_open_mm=1000*u[:,1].max(),**clearance(self.x,self.axes(s)))
 def snapshot(self,s):
  return dict(xyz_m=np.vstack([s.mp,self.x]),yaw=s.yaw,roll=s.rot,moisture=s.m/s.m0,
    mass_g=np.r_[s.m,self.masses(s)],onion_radii_m=self.axes(s),parent=self.parent,
    support_id=self.records[:,0].astype(int),gap_m=self.records[:,1],
    contact_xyz_m=self.records[:,2:5]+PAN,normal_Ns=self.records[:,7],dt=self.last)
