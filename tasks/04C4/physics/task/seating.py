"""Wet solid contact in SI units, under the same gravity as strand.cpp.
The film entrains loose material during stirring. Once it touches a strip,
the load moves to that strip's portion. Its contact point follows the actual
substep trajectory, with settling normal to the bowl and viscous shear.
"""
from .recipe import *
from scipy.spatial import cKDTree
from .contact import solve,clearance,CutContact

solids=('onion','garlic_clove','lemon','black_pepper','parsley')

def dice(s,k,rows):
 # Preserve the impacted parent packet. A stable parcel represents a
 # fragment, or a small cluster of chopped herbs or grains.
 n={'onion':6,'black_pepper':7,'parsley':10}.get(k,1)
 p=np.repeat(A([e[0] for e in rows]),n,axis=0)
 ids=np.repeat([e[2] for e in rows],n)
 g=np.repeat([e[3]/n for e in rows],n)
 rng=np.random.default_rng(int(ids[0])+521)
 if n>1:p[:,:2]+=rng.normal(0,.012,(len(p),2))
 p[:,:2]=PAN[:2]+(p[:,:2]-PAN[:2])*np.minimum(1,.114/np.maximum(.0001,np.linalg.norm(p[:,:2]-PAN[:2],axis=1)))[:,None]
 scale=np.cbrt(g/4.19e6)
 axes={'parsley':[2.05,1.47,.25],'black_pepper':[1.1,1.,.8],
       'lemon':[1.84,.75,.53],'onion':[1.19,.97,.86]}.get(k,[1.2,.86,.92])
 r=scale[:,None]*axes*rng.uniform(.79,1.16,(len(p),3))
 if k=='onion':r*=np.cbrt(s.pan[k]/s.issued[k])*(1-.075*s.onion)
 if k!='parsley':
  p[:,2]=PAN[2]+r[:,2]+rng.uniform(0,.003,len(p))
  if k in ('lemon','black_pepper'):p[:,2]+=min(.026,s.liquid()/51000)+.006*s.mush
 return p,r,g,ids

class Seating:
 def __init__(self,s):
  # A cut cap lies on its cut plane after the tine release.
  half=s.r.repeat(5)*.2*(s.m/s.m0)**.46
  self.r=np.column_stack([half*2.5,half*2.5,half])
  self.x=s.mp.copy()
  self.v=s.mv.copy()
  self.lot=np.zeros(60,int)
  self.parent=np.arange(60)
  self.g=s.m.copy()
  self.site=np.full(60,-1,int)
  self.seen=0
  self.carried=np.zeros(4)
  self.height=np.zeros(60)
  self.gap=np.zeros(60)
  self.touch_tick=np.full(60,-1,int)
  self.impulse=0.
  self.edge=np.full(60,-1,int)
  self.bridge=self.edge.copy()
  self.offset=np.zeros((60,3))
  self.cuts=CutContact()
  self.cap_host=np.full(60,-1,'i')
  self.old=s.rods.xyz.reshape(-1,3).copy()
 def add(self,s):
  new=s.debris[self.seen:]
  self.seen=len(s.debris)
  for k in solids:
   rows=[a for a in new if a[1]==k]
   if not rows:continue
   if k=='onion':
    p,r=s.bed.x,s.bed.axes(s)
    g,parent=s.bed.masses(s),s.bed.parent
   else:p,r,g,parent=dice(s,k,rows)
   n=len(p)
   self.x=np.vstack([self.x,p]);self.r=np.vstack([self.r,r])
   self.g=np.r_[self.g,g];self.parent=np.r_[self.parent,parent]
   self.lot=np.r_[self.lot,np.full(n,120+names.index(k),int)]
   self.v=np.vstack([self.v,np.zeros_like(p)])
   self.site=np.r_[self.site,np.full(n,-1,int)]
   self.touch_tick=np.r_[self.touch_tick,np.full(n,-1,int)]
   self.height=np.r_[self.height,np.zeros(n)]
   self.edge=np.r_[self.edge,np.full(n,-1,int)]
   self.bridge=np.r_[self.bridge,np.full(n,-1,int)]
   self.offset=np.vstack([self.offset,np.zeros_like(p)])
 def exude(self,s,grams):
  if grams<=0:return 0.
  # Cooking liquid released from onion still in the pan. Do not take
  # water from an onion already carried away on a fork or plated.
  group=self.site//(24*33)
  onion=self.lot==122
  free=onion&((group<0)|((group!=s.carry)&~s.filled[group]))
  portion=self.g[free].sum()
  if portion<=0:return 0.
  gram=min(portion,grams*portion/self.g[onion].sum())
  self.g[free]*=1.-gram/portion
  return gram
 def contact_height(self,s,centers):
  # Highest actual cross-section point under each ellipsoidal footprint.
  # The render and this solve share the strip frame, camber and film.
  from .ribbon_surface import strips
  s.contact_strips=strips(s)
  wet=s.contact_strips[0]
  pts=wet[:,::2].reshape(len(centers),-1,3)
  self.sections=pts-centers[:,None]
  from .geometry import support_heights
  h=support_heights(self.sections,self.site,self.r,self.lot,self.x,self.old)
  # Seated slices span multiple turns. Resolve the actual supporting
  # curl in their weighed portion rather than a sphere at one node.
  anchor=self.site[:60]
  pred=self.x[:60]+centers[anchor]-self.old[anchor]
  group=np.where(self.touch_tick[:60]>=0,anchor//792,-1)
  self.bed_z=np.full(60,-1.)
  if (group>=0).any():
   self.bed_z=self.cuts.bed(wet,pred,group)
   valid=self.bed_z>0
   h[:60][valid]=self.bed_z[valid]-centers[anchor[valid],2]
  return h
 def prepare_cut(self,s):
  # The angular increment uses only the *incoming* velocity. Neither the
  # fork nor the rods write the cap pose, mass, hydration or emulsion.
  s.yaw+=.055*s.bind*np.sin(s.yawGoal-s.yaw)*np.minimum(1,np.linalg.norm(self.v[:60],axis=1)*8)
  self.cuts.update(s)
  from .ribbon_surface import profile
  profile(s.absorb/409,min(1,s.cover/510))
 def step(self,s):
  self.add(s)
  dt=.05/8
  C=s.rods.xyz.reshape(-1,3)
  old=self.old
  free=self.site<0
  if free.any():
   # Choose a nearby wet surface in the swept footprint. Loose matter
   # below the surface moves in the sauce only under actual paddle shear.
   # No force is transferred to a candidate until contact.
   high=self.lot[free]==130
   idx=np.flatnonzero(free)
   _,near=cKDTree(old[:,:2]).query(self.x[idx,:2],k=24)
   delta=old[near]-self.x[idx,None]
   score=np.linalg.norm(delta[:,:,:2],axis=2)
   high|=self.lot[free]==0
   score-=np.where(high,.43,.06)[:,None]*delta[:,:,2]
   # The bottom and sides of a wet curl are also accessible to the dice.
   # Use local 3-D proximity and avoid steering to a blocked point.
   dice=self.lot[free]==122
   if dice.any():
    occupied=self.site[(self.site>=0)&(self.lot==122)]
    score[dice]=np.linalg.norm(delta[dice],axis=2)+.009*np.isin(near[dice],occupied)
   self.site[idx]=near[np.arange(len(idx)),score.argmin(1)]
  self.g[:60]=s.m
  onion=self.lot==122
  if onion.any() and self.seen and self.touch_tick[onion].max()<0:
   self.g[onion]=s.pan['onion']/onion.sum()
  # Use the previous substep velocity for the bounded wet turn before
  # contact so neither camera nor payload gets an untested yaw change.
  if getattr(self,'pending',None) is None:self.prepare_cut(s)
  else:
   self.pending.result()
   self.pending=None
  H=self.contact_height(s,C)
  self.height[free]=H[free]
  self.impulse=0.
  # Solve in world space. Relative velocities use the loaded node's
  # measured 160 Hz trajectory, including impacts and fork withdrawal.
  i,j=np.divmod(self.site,24*33)
  q=old[self.site]
  p=self.x;v=self.v
  # Envelope of the entire softened dice. Small garnish clusters have
  # protruding leaves. The cap proxy includes the offset crown and stem.
  radius=self.r.copy()
  radius[:60,:2]=s.r.repeat(5)[:,None]*(s.m/s.m0)[:,None]**.29*1.04
  radius[:60,2]*=1.01
  radius[(self.lot>0)&~onion]*=1.14
  on=onion.astype('i')
  self.pair=np.full(len(p),-1,'i')
  self.pair_impulse=0.
  self.cut_contacts=0
  self.cut_max=0.
  self.cut_impulse=0.
  floor=PAN[2]+self.r[:,2]
  # Once a wet contact forms, retain its actual vertex and contact offset,
  # including lateral faces under a curl. No snap to a shared node centre.
  lateral=self.edge>=0
  guided=np.zeros_like(p)
  guided[lateral]=self.sections[self.site[lateral],self.edge[lateral]]+self.offset[lateral]
  if free.any() and s.bind>.015 and s.carry<0 and not s.filled.any():
   vertices=(self.sections+old[:,None]).reshape(-1,3)
   # Closest exposed surface. Re-query every control interval.
   test=np.flatnonzero(free&onion)
   if len(test):
    from .geometry import nearest
    near=nearest(vertices,p[test])
    self.site[test]=near//13
    i,j=np.divmod(self.site,24*33)
    q=old[self.site]
    rel=p[test]-vertices[near]
    scale=np.max(abs(rel)/self.r[test],axis=1)
    offset=rel/np.maximum(1.e-6,scale)[:,None]
    guided[test]=self.sections[self.site[test],near%13]+offset
    lateral[test]=True
    # Only use a real wet face within the film's local reach.
    hit=test[scale<=1.15]
    self.edge[hit]=near[scale<=1.15]%13
    self.offset[hit]=offset[scale<=1.15]
    free[hit]=False
    self.touch_tick[hit]=s.tick
   # A single wet bridge can also form between opposed, contacting
   # faces. No chains. Record who carries the load and the measured
   # rest offset instead of steering through an already occupied face.
   loose=np.flatnonzero(free&onion)
   anchors=np.flatnonzero((~free)&onion&(self.bridge<0))
   if len(loose) and len(anchors):
    _,nb=cKDTree(p[anchors]).query(p[loose],k=min(6,len(anchors)))
    nb=anchors[nb.reshape(len(loose),-1)]
    diff=abs(p[loose,None]-p[nb])
    extent=self.r[loose,None]+self.r[nb]
    gap=(diff-extent).max(2)
    face=((diff<extent*.82).sum(2)>=2)
    merit=np.where(face,abs(gap),np.inf)
    valid=merit.min(1)<.00032
    host=nb[np.arange(len(loose)),merit.argmin(1)][valid]
    child=loose[valid]
    self.bridge[child]=host
    self.offset[child]=p[child]-p[host]
    self.site[child]=self.site[host]
    self.touch_tick[child]=s.tick
    free[child]=False
    i,j=np.divmod(self.site,24*33)
    q=old[self.site]
  via=np.flatnonzero(self.bridge>=0)
  host=self.bridge[via]
  lateral[via]=True
  from .contact import lib
  params=A([min(1.,s.shear*2.),s.liquid(),s.bind,s.carry,s.tick])
  target=np.empty_like(p);obs=np.zeros(5)
  args=(p,v,radius,self.r,self.g,on,self.pair,self.cuts.rows,
        self.site,self.lot,self.bridge,self.touch_tick,free,lateral,s.filled,guided,
        self.offset,s.rods.trace,q,self.height,H,target,PAN,BOWLS,params,obs)
  assert all(x.flags.c_contiguous for x in args)
  assert all(x.dtype==np.int64 for x in args[8:12]) and self.site.min()>=0 and self.site.max()<3168
  lib.wet(len(p),self.cuts.handle,*(x.ctypes.data for x in args))
  self.impulse,self.pair_impulse,nc,self.cut_max,self.cut_impulse=obs
  self.cut_contacts=int(nc)
  # Wet pickup can occur through a loaded lower cut. A measured
  # face contact is required, and the load must precede weighing.
  if s.bind>.015 and s.carry<0 and not s.filled.any():
   lower=self.cuts.rows[:,0].astype(int)
   hits=np.flatnonzero(free[:60] & (lower>=0) & ~free[lower])
   host=lower[hits]
   self.cap_host[hits]=host
   self.site[hits]=self.site[host]
   self.offset[hits,:2]=p[hits,:2]-C[self.site[hits],:2]
   self.height[hits]=p[hits,2]-C[self.site[hits],2]
   i[hits]=i[host]
   self.touch_tick[hits]=s.tick
   free[hits]=False
  self.impulse+=self.pair_impulse
  self.site[free]=-1
  self.old=C.copy()
  self.gap=p[:,2]-target[:,2]
  self.carried=np.bincount(i[~free],weights=self.g[~free],minlength=4)
  s.group=np.where(free[:60],-1,i[:60])
  s.mp[:]=p[:60];s.mv[:]=v[:60]
 def report(self,s):
  tied=self.site>=0
  onion=tied&(self.lot==122)
  Q=s.rods.xyz.reshape(-1,3)
  d=np.linalg.norm(self.x[onion]-Q[self.site[onion]],axis=1)
  over=self.bridge>=0
  separation=np.linalg.norm(self.x[over]-self.x[self.bridge[over]]-self.offset[over],axis=1)
  contacts=self.cuts.rows
  return dict(cap_carried=int(tied[:60].sum()),cap_substep_contacts=self.cut_contacts,cap_peak_correction_mm=self.cut_max*1000,
    cap_normal_Ns=self.cut_impulse,cap_stacks=[[int(k),int(contacts[k,0])] for k in np.flatnonzero(contacts[:,0]>=0)],
    onion_bridges=int(over.sum()),bridge_error_mm=1000*separation.max(initial=0),onion_n=int(onion.sum()),onion_max_to_support_mm=1000*d.max(initial=0),
    gap_max_mm=1000*self.gap[tied].max(initial=0),free_g=self.g[~tied].sum(),
    carried_g=self.carried.copy(),solid_contact_Ns=self.impulse,
    onion_pair_Ns=self.pair_impulse,**clearance(self.x[self.lot==122],self.r[self.lot==122]))
 def snapshot(self):
  return dict(cap_pickup_host=self.cap_host,cap_contact=self.cuts.rows,cap_ribbon_z_m=self.bed_z,xyz_m=self.x,velocity_m_s=self.v,radii_m=self.r,part=self.lot,parent=self.parent,
   mass_g=self.g,bridge=self.bridge,edge=self.edge,contact_offset_m=self.offset,pair_support=self.pair,node=self.site,touch_tick=self.touch_tick,gap_m=self.gap)
