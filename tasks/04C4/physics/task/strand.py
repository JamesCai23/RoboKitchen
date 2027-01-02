"""Driven fork head with 15 gripping tines and 24 discrete rods per portion."""
from .recipe import *
import ctypes as ct
lib=ct.CDLL(str(Path(__file__).with_name('rods73.so')))
ptr=ct.c_void_p
lib.make_pack.argtypes=[ptr,ptr];lib.make_pack.restype=ptr
lib.move_pack.argtypes=[ptr]*7;lib.move_pack.restype=None
lib.free_pack.argtypes=[ptr];lib.free_pack.restype=None
lib.advance_packs.argtypes=[ptr]*8;lib.advance_packs.restype=None
L=33
def raw():
 rng=np.random.default_rng(4044)
 j=np.arange(96)[:,None]
 k=j%24
 ph=rng.uniform(0,2*pi,(6,96,1))
 u=np.linspace(0,1,L)
 # Non-circular rolled strips, staggered seams, open tails and folded ends.
 layer=k//5
 r=.015+.0064*(k%5)
 w=ph[0]+u*(.234/r)**.83*(1+.11*np.sin(ph[3]))
 r=r+.0036*np.sin(2*w+ph[2])+.0021*np.sin(3*w+ph[1])+.0011*np.cos(5*w+ph[4])
 x=r*np.cos(w)+.0035*np.sin(1.26*w+ph[4])+.0021*np.cos(ph[2])
 y=r*np.sin(w)+.0037*np.sin(1.94*w+ph[5])+.0022*np.sin(ph[2])
 z=.005+.0074*layer+.0035*np.sin(1.72*w+ph[1])+.002*np.cos(3*w+ph[3])
 return np.stack([x,y,np.maximum(.004,z)],2).reshape(4,24,L,3)
class Strands:
 def __init__(self,s):
  self.xyz=raw()+s.np[:,None,None,:]
  self.ids=np.full((4,24,L),-1,'i')
  self.obs=np.zeros((4,31))
  self.trace=np.repeat(self.xyz[:,None],8,axis=1)
  self.park=A([[1.38,-.45-.12*i,1.224] for i in range(4)])
  self.obs[:,:3]=self.park
  self.pack=[lib.make_pack(x.ctypes.data,o.ctypes.data) for x,o in zip(self.xyz,self.park)]
  self.loose=np.zeros(4,dtype=int)
  self.home=s.np.copy()
  self.reaction=Z*0
  self.hyd=0.
  self.centroid=self.xyz.mean((1,2))
  self.sag=np.zeros(4);self.temp=np.full(4,21.)
 def __del__(self):
  for p in self.pack:lib.free_pack(p)
 def report(self):
  return dict(initial_dry_links=self.obs[:,26].copy(),dry_links=self.obs[:,27].copy(),
   wet_contacts=self.obs[:,28].copy(),wet_ruptures=self.obs[:,29].copy(),
   supported_load_g=self.obs[:,30].copy(),surface_C=self.temp.copy(),tip_m=self.obs[:,:3].copy(),yaw_rad=self.obs[:,6].copy(),tine_nodes=self.obs[:,14].copy(),
   gripped_strands=self.obs[:,15].copy(),normal_N=self.obs[:,18].copy(),tine_force_N=self.obs[:,8:11].copy(),
   jaw_error_m=self.obs[:,16].copy(),peak_speed=self.obs[:,17].copy(),sag_m=self.sag.copy(),
   zrange_m=np.stack([self.xyz[...,2].min((1,2)),self.xyz[...,2].max((1,2))],1),
   paddle_force_N=self.reaction.copy(),peak_tine_N=self.obs[:,20].copy(),torque_Nm=self.obs[:,21].copy())
 def step(self,s,goals=None,grip=False,yaw=0.,stir=False,basket=False):
  if goals is None:goals={}
  surfaces=np.vstack((TRAY,s.col,PAN,BOWLS))
  hyd=s.absorb/409
  depth=POT[2]+(s.aqua+s.absorb*.82+222)*1e-6/(pi*.131**2) if s.immersed else 0.
  self.reaction=Z*0
  s.fork_N=Z*0;s.fork_slip=0.
  self.temp+=(21-self.temp)*.00052
  use=np.zeros(4,"i");params=np.zeros((4,16))
  for i in range(4):
   o=self.obs[i]
   active=i in goals
   contact=stir and not s.filled[i]
   mass=s.load_g(i)*.001
   settling=s.filled[i] and o[17]>.00012
   if not(active or contact or basket or settling or self.loose[i]>0 or abs(self.hyd-hyd)>.00005 or abs(o[30]-mass*1000)>.002):
    self.trace[i]=self.xyz[i]
    continue
   if active or contact or basket:self.loose[i]=20
   elif self.loose[i]>0:self.loose[i]-=1
   args=A([mass,hyd,*goals.get(i,o[:3]),int(grip) if active else -1,yaw,*s.driver.p,*s.driver.v,depth,float(contact),min(1.,s.cover/510)],dtype=float)
   params[i]=args;use[i]=1
  if s.food is not None and hasattr(s,'contact_pool'):
   assert getattr(s.food,'pending',None) is None
   s.food.pending=s.contact_pool.submit(s.food.prepare_cut,s)
  lib.advance_packs((ptr*4)(*self.pack),*(x.ctypes.data for x in (params,surfaces,self.xyz,self.ids,self.obs,self.trace,use)))
  for i in range(4):
   if not use[i]:continue
   active=i in goals
   o=self.obs[i];p=self.xyz[i];before=self.centroid[i].copy()
   self.centroid[i]=p.mean((0,1))
   s.nv[i]=(self.centroid[i]-before)*20
   s.np[i]=self.centroid[i]
   s.impact+=o[13]
   self.reaction-=o[23:26]
   if active:
    s.fork_N+=o[8:11];s.fork_slip+=o[19]
    s.fork=o[:3].copy();s.fork_v=o[3:6].copy()
    s.push('fork_guide_'+str(i),o[11],o[12])
    s.push('wrist_Nm',o[22],0.)
    if o[14]>0:self.temp[i]+=(s.noodle-self.temp[i])*.008
    s.fork_C=self.temp[i]
   mask=self.ids[i]>=0
   self.sag[i]=p[mask,2].mean()-p[...,2].min() if mask.any() else 0.
   s.flex[i]=p[:,[0,-1]].mean((0,1))-self.centroid[i]
  self.hyd=hyd
  if not goals:s.fork_C+=(21-s.fork_C)*.00052
  if not np.isfinite(self.xyz).all():raise ValueError('strand solver diverged')
