"""Geometry is sampled in the same material coordinates as loaded nodes."""
import numpy as np
from .recipe import A,Z,pi,sin,cos
from functools import lru_cache
def forks(s,b):
 for g,obs in enumerate(s.rods.obs):
  for key,p,f,c,t,ids in fork(tuple(obs[:3]),obs[6]):
   b.add(key,p,c,s.rods.temp[g] if key=='alloy' else 21.,ids,faces=f)
@lru_cache(1)
def tine_section():
 # The jaw only yaws about Z. Each fluted tine remains vertical and
 # tube() uses the same world-space radial directions on every row.
 from .surface import tube,xyz
 axis=xyz(0.,0.,[0,.0025,.004,.005,.006,.009,.058,.065,.071])
 shape=tube(axis,[.0005,.0021,.00255,.00235,.00185,.002,.00205,.00245,.0026],12)
 lines=xyz(np.arange(-2,3)[None,:,None]*.016,np.arange(-1,2)[:,None,None]*.019,axis[:,2])
 return lines,shape-axis[:,None]

@lru_cache(16)
def fork(origin,a):
 from .surface import Batch
 b=Batch()
 o=A(origin)
 from .surface import steel,tube,xyz
 R=A([[cos(a),sin(a),0],[-sin(a),cos(a),0],[0.,0.,1.]])
 def add(line,r,part=33):
  q=tube(o+line@R,r,12)
  b.add('alloy' if part==33 else 'wood',q,steel if part==33 else [.116,.046,.021],21.,part)
 # Forked jaw, three rows of five fluted spring steel tines. Analytic
 # collision cylinders in strand.cpp use these offsets and the shaft radius.
 lines,rings=tine_section()
 centres=o+lines@R
 for j in range(-1,2):
  b.add('alloy',centres[j+1,:,:,None,:]+rings,steel,21.,33)
  add(xyz([-.035,-.033,-.026,.026,.033,.035],j*.019,.071),[.0004,.0028,.0031,.0031,.0028,.0004])
 add(xyz(0,[-.021,-.019,-.01,.01,.019,.021],[.071,.072,.078,.078,.072,.071]),[.001,.003,.004,.004,.003,.001])
 add(xyz(0,[0,0,.002,.008,.017],[.077,.085,.09,.100,.113]),[.005,.0055,.004,.004,.005])
 add(xyz(0,[.013,.015,.021,.03,.047,.057,.061,.062],[.107,.110,.119,.14,.176,.197,.203,.204]),
     [.004,.008,.0081,.0072,.008,.009,.006,.001],34)
 return list(b.done())
def strips(s,centreline=None):
 from .surface import unit,xyz,colors,blobs
 # Interpolate discrete elastic centrelines. Smooth strip frames by parallel
 # transport so a hanging vertical segment has no world-up singularity.
 if centreline is not None:
  q,tangent=centreline
 else:
  P=s.rods.xyz.reshape(96,-1,3)
  dr=np.gradient(P,axis=1)
  mid=.5*(P[:,:-1]+P[:,1:])+.125*(dr[:,:-1]-dr[:,1:])
  H=2*P.shape[1]-1
  q=np.empty((96,H,3));q[:,::2]=P;q[:,1::2]=mid
  tangent=unit(np.gradient(q,axis=1))
 from .geometry import stripframe
 hyd=s.absorb/409
 coat=min(1,s.cover/510)
 w,ph,wet,pool,a,d,j,i,co,sn,width,film=profile(hyd,coat)
 pts,n,v=stripframe(q,tangent,co,sn,width,film)
 return pts,q,n,v,tangent,w,ph,wet,pool,hyd,coat,a,d,j,i
from functools import lru_cache
@lru_cache(1)
def material_grid():
 # Only the rest coordinates and the per-strand random phases are fixed.
 # Surface, thickness and twist still use the current hydration and film.
 j=np.arange(96)[:,None];i=j//24
 ph=np.random.default_rng(4018).uniform(0,2*pi,(7,96,1))
 w=ph[0]+np.linspace(0,1,65)*(8.+1.24*np.sin(ph[1]))
 a=A([-1.,-.94,-.77,-.27,.39,.8,.965,1,.933,.74,.06,-.72,-.95])
 d=A([0,.62,.93,1.,1.07,.92,.56,0,-.66,-.88,-1,-.96,-.62])
 wet=.77+.16*np.cos(w*2.2+ph[1])+.07*np.sin(w*3+ph[6])
 ridge=np.exp(-((abs(a)-.81)/.18)**2)
 fold=.5-.5*np.sin(2.7*w[:,:,None]+ph[3][:,:,None]+a*2.8)
 pool=wet[:,:,None]*(.44*ridge+.56*fold**3)
 return ((w,ph,wet,pool,a,d,j,i),
  .68+.28*np.sin(2*w+ph[0]),.68*np.sin(1.22*w+ph[1])+.30*np.cos(2.35*w+ph[4])-.26,
  .31*np.sin(.81*w+ph[3])+.13*np.cos(2.63*w+ph[5]),
  1+.037*np.sin(4*w+ph[1])+.059*np.cos(ph[5]),
  .00013*np.sin(8*w+ph[4])[:,:,None]*a**3,
  1+.062*np.cos(w[:,:,None]*3+a*4),np.sin(2*w+ph[0]),
  .00019*np.cos(6*w+ph[0]),np.cos(3.6*w+ph[3]))
@lru_cache(4)
def profile(hyd,coat):
 fixed,dry,swell,relax,shape,margin,scale,bend,ripple,wave=material_grid()
 w,ph,wet,pool,a,d,j,i=fixed
 twist=(dry+hyd*swell)*(1-.26*coat)+coat*relax
 width=(.00359+.00112*hyd+.00047*coat)*shape
 sidewall=width[:,:,None]*a+margin
 thick=.00064+.00038*hyd+.00040*coat
 film=(thick*scale+.00102*coat*pool)*d
 camber=((.00062+.00042*coat)*bend+ripple+.00016*coat*wave)[:,:,None]*a**2
 return (*fixed,np.cos(twist),np.sin(twist),sidewall,film+camber)
@lru_cache(1)
def deposit_grid():
 from .surface import blobs
 rng=np.random.default_rng(4117)
 ids=rng.integers(0,96,705);l=rng.integers(1,64,len(ids))
 edge=rng.choice([2,3,4,5,9,10,11],len(ids))
 scale=rng.uniform(.52,1.38,(len(ids),1))
 base=blobs(np.zeros((len(ids),3)),np.ones((len(ids),3)),8,5)
 order=np.argsort(ids//24,kind='stable')
 spans=np.searchsorted(ids[order]//24,np.arange(5))
 return ((ids*65+l)[order].astype('i'),edge[order].astype('i'),base[order],scale[order],spans)
@lru_cache(1)
def ribbon_ids():
 return tuple(np.repeat(np.arange(96,dtype='i')+2000,65*13).reshape(4,-1))
@lru_cache(8)
def coating_attributes(count):
 from .surface import topology
 return (topology(5,8,True,count),np.tile(np.array([.999,.813,.551],'f'),(count*40,1)),
         np.full(count*40,2202,'i'))
def noodles(s,b):
 from .surface import blobs
 # Reuse this input's actual solved cross-sections only when thermal
 # integration did not change the film and all centres still match.
 solved=getattr(s,'contact_strips',None)
 if solved is None or not np.array_equal(solved[1][:,::2],s.rods.xyz.reshape(96,33,3)):
  solved=strips(s)
 elif solved[9]!=s.absorb/409 or solved[10]!=min(1.,s.cover/510):
  # Only the film/hydration has changed in thermal(). Transport and
  # deposit placement use this same solve's unmodified spine and tangent.
  solved=strips(s,(solved[1],solved[4]))
 pts,q,n,v,tangent,w,ph,wet,pool,hyd,coat,a,d,j,i=solved
 H=q.shape[1]
 c,ivory=display(hyd,coat)
 T=np.where(s.filled[i],s.plateTemps[i],s.noodle)
 T=T+(s.water-T)*.048*s.immersed+(s.sauce-T)*.31*coat*(~s.filled[i])
 z=q[...,2]-q[...,2].min(1,keepdims=True)
 T=T-.44*hyd*np.sin(2*w+ph[3])-hyd*z*48
 from .surface import topology
 # One conversion for the entire set. Slices, colors and part indices
 # remain immutable through USD publication and depth registration.
 pos=pts.astype('f').reshape(4,-1,3)
 heat=np.repeat(T.astype('f'),len(a)).reshape(4,-1)
 rgb=c
 faces=topology(65,13,True,24)
 for g in range(4):
  b.groups['pasta__nest%d'%g]=[(pos[g],faces,rgb[g],heat[g],ribbon_ids()[g])]
 # Local deposits sit in the actual film, sampled at material vertices.
 if coat<=0:return
 from .geometry import deposits
 nodes,edges,shape,scale,spans=deposit_grid()
 size=scale*coat**.333*[.0037,.00190,.00066]
 patch=deposits(nodes,edges,shape,size,pts,tangent,n,v)
 heat=np.repeat(T.ravel()[nodes],40).astype('f')
 for g,(lo,hi) in enumerate(zip(spans,spans[1:])):
  tri,tint,parts=coating_attributes(hi-lo)
  b.groups['film__coating__lot%d'%(g+1)]=[(patch[lo:hi].reshape(-1,3),tri,tint,heat[lo*40:hi*40],parts)]

@lru_cache(1)
def grain():
 w,ph,wet,pool,a,d=material_grid()[0][:6]
 edge=.5+.5*np.cos(5.3*w[:,:,None]+ph[3][:,:,None]+a*2.39)
 tint=.955+.052*np.cos(w*.54+ph[2])+.034*np.sin(w*4+ph[3])
 return tuple(np.ascontiguousarray(x,'d') for x in (
    .71*wet[:,:,None]+1.07*pool+.19*edge**3,edge[...,None]-.52,
    np.cos(w[:,:,None,None]*19.+a[None,None,:,None]),tint,.955+.045*np.abs(d)))
@lru_cache(4)
def appearance(hyd,coat):
 from .geometry import pigment
 wheat=A([.80,.428,.070])+hyd*A([.059,.075,.051])
 return pigment(grain(),wheat,coat),A([.999,.813,.551])

@lru_cache(4)
def display(hyd,coat):
 c,ivory=appearance(hyd,coat)
 return tuple(np.clip(c,.001,.999).reshape(4,-1,3)),ivory
