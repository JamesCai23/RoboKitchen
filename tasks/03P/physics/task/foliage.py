"""Curved romaine blades with an anchored rib, side veins and wetting sites."""
import numpy as np
from .scene import *
from .blade import anatomy, surfaces
def pile(s,path,count,m):
 n=7;j=5
 phi=np.arange(n)*2*pi/n;a=np.linspace(-1.54,1.54,j)[:,None]
 cloud=np.stack([np.cos(a)*np.cos(phi),np.cos(a)*np.sin(phi),np.sin(a)*np.ones_like(phi)],axis=-1).reshape(-1,3)
 faces=grid(j,n)
 faces=(np.arange(count)[:,None,None]*len(cloud)+faces[None,:,:]).reshape(-1,4)
 g=mesh(s,path,np.zeros((count*len(cloud),3)),faces,m,normals=np.broadcast_to(cloud,(count,len(cloud),3)))
 return g,cloud
def particles(pair,xyz,radii):
 g,cloud=pair
 if not len(xyz):
  if g.GetVisibilityAttr().Get()!='invisible':g.GetVisibilityAttr().Set('invisible')
  return
 if g.GetVisibilityAttr().Get()=='invisible':g.GetVisibilityAttr().Set('inherited')
 xyz=np.asarray(xyz);r=np.asarray(radii)
 if r.ndim==1:r=r[:,None]
 update(g,xyz[:,None,:]+cloud[None,:,:]*r[:,None,:])
class Lettuce:
 def __init__(self,s,food,m):
  rng=anatomy(self,food)
  from .bed import swept_limits
  swept_limits(self)
  from .leaf_render import Leaves
  self.field=Leaves(self,Path.cwd()/'leaf.so')
  n=self.rows;q=self.cols
  # Boundary thickness, rounded edges and a curved base match the blade.
  v=np.arange(n*q).reshape(n,q)
  self.rim=np.r_[v[0],v[1:,-1],v[-1,-2::-1],v[-2:0:-1,0]]
  self.faces=grid(n,q,False)[:,::-1];a=self.rim;b=np.roll(a,-1)
  self.faces=np.vstack((self.faces,np.column_stack((a,a+n*q,b+n*q,b)),self.faces[:,::-1]+n*q))
  self.g=[]
  self.grains=[];self.film=[]
  self.terrain=np.zeros((16,n,q,3))
  self.sample_grid=np.stack((rng.integers(8,n-4,(16,15)),rng.integers(4,q-4,(16,15))),axis=2)
  self.soil_grid=np.stack((rng.integers(2,n//3,(16,7)),rng.integers(4,q-4,(16,7))),axis=2)
  self.vari=rng.uniform(.68,1.31,(16,7,3))
  self.factors=rng.uniform(.56,1.23,(16,15,3))
  self.factors[:,:,2]*=.61
  for i in range(16):
   path='/Wash/Leaves/'+('A'if i<8 else 'B')+str(i%8+1)
   p=np.zeros((2*n*q,3))
   self.g.append(mesh(s,path+'/Lamina',p,self.faces,colors=np.ones_like(p),normals=np.ones_like(p)))
   self.grains.append(pile(s,path+'/Soil',7,m['grit']))
   self.film.append(pile(s,path+'/Film',15,m['drop']))
  self.geometry_state=[None]*16
  self.previous_color=np.full(16,np.nan)
  self.sync(food)
  for j,o in enumerate(HEAD):
   # Low pale heart with freshly exposed petiole sockets after picking.
   revolve(s,'/Wash/Crown'+str(j)+'/Core',m['white'],o,
    [(.0001,.0),(.012,.0),(.019,.006),(.015,.011),(.010,.032),(.004,.043),(.0001,.043)])
   kpath='/Wash/Crown'+str(j)
   for k in range(11):
    ang=k*2.399963+.15*j
    R=.009+.006*k/11
    u,v=np.meshgrid(np.linspace(-1.,1.,17),np.linspace(0.,1.,35))
    a=ang+u*(.28+.3*np.sin(v*pi))
    r=R*(.77+.46*v+.33*np.sin(pi*v))+.001*np.sin(28*v+8*u)*u**2
    z=.011+v*(.054+.008*cos(k*3.)-.0035*u*u)
    xyz=np.stack([r*np.cos(a),r*np.sin(a),z],axis=-1)+o
    col=np.stack([.591-.305*v,.673-.18*v,.215-.147*v],axis=-1)*(.92+.08*np.cos(16*v+7*u))[...,None]
    mesh(s,kpath+'/Heart'+str(k),xyz,grid(*u.shape,False),colors=col)
 def sync(self,food):
  surface,under,norm,lower,bounds=self.field.fill(self,food)
  self.terrain=surface
  for i,g in enumerate(self.g):
   n=norm[i];p=surface[i]
   # The authored USD skin is in world coordinates. Invalidate uploads
   # for every physical dependency of both faces, including the fold.
   state=(*food.root[i],food.fold[i],food.angle[i],food.water[i],food.in_basket[i],food.mass[i])
   if self.geometry_state[i]!=state:
    g.GetPointsAttr().Set(vt(np.vstack((p,under[i])).reshape(-1,3)))
    g.GetNormalsAttr().Set(vt(np.vstack((n,lower[i])).reshape(-1,3)))
    g.GetExtentAttr().Set(vt(bounds[i]))
    self.geometry_state[i]=state
   if self.previous_color[i]!=food.wet_edge[i]:
    col=self.dry[i]*(1.-.114*food.wet_edge[i])
    g.GetDisplayColorPrimvar().Set(vt(np.vstack((col,col*.84)).reshape(-1,3)))
    self.previous_color[i]=food.wet_edge[i]
   a,b=self.soil_grid[i].T
   # Volume and mass are proportional for a fixed irregular grain population.
   radius=(max(food.dirt[i],0.)*.001/(2350.*7)*.2387324)**(1./3.)
   grains=self.vari[i]*radius
   particles(self.grains[i],p[a,b]+n[a,b]*grains[:,2,None]*.54,grains)
   a,b=self.sample_grid[i].T
   # Film sites represent a sampled fraction of free moisture. The
   # lamina and trapped base folds contain the rest of the solver mass.
   radius=(max(0.,food.water[i]-.105)*.048*1.e-6/15*.2387324)**(1./3.)
   if radius>.000055:
    beads=self.factors[i]*radius
    particles(self.film[i],p[a,b]+n[a,b]*beads[:,2,None]*.42,beads)
   else:particles(self.film[i],[],[])


 def spacing(self,food,first):
  # Projections of the actual USD vertices including the underside and rim.
  # Positive margins separate the complete triangulated surfaces.
  result=[]
  for j in range(8):
   a,b=first+j,first+(j+1)%8
   d=food.root[b]-food.root[a];distance=np.linalg.norm(d)
   axis=d/distance
   def projection(k):return np.asarray(self.g[k].GetPointsAttr().Get())@axis
   result.append(dict(pair=[a,b],root_mm=distance*1000,axis=axis,
       projected_clearance_mm=(min(projection(b))-max(projection(a)))*1000))
  return result
