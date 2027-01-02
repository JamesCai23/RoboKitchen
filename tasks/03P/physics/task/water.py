"""Live jet, separated droplets, lower annulus and sliding drain."""
from .foliage import *
class Running:
 def __init__(self,s,m):
  self.m=m;self.jet={};self.angs=2*pi*np.arange(28)/28
  for name in ('Nozzle','Outlet'):
   self.jet[name]=mesh(s,'/Wash/Fluid/'+name,np.zeros((31*28,3)),grid(31,28),m['water'],normals=np.zeros((31*28,3)))
  self.spray=pile(s,'/Wash/Fluid/Impinge',48,m['drop'])
  self.spatter=pile(s,'/Wash/Fluid/Runoff',32,m['drop'])
  self.spray_spin=pile(s,'/Wash/Fluid/Shed',48,m['drop'])
  a=2*pi*np.arange(100)/100
  self.ann=np.stack((np.cos(a),np.sin(a)),axis=1)
  self.pool=mesh(s,'/Wash/Fluid/Pool',np.zeros((22*100,3)),grid(22,100),m['pool'],normals=np.zeros((22*100,3)))
  self.edge=mesh(s,'/Wash/Fluid/WetEdge',np.zeros((3*100,3)),grid(3,100),m['water'])
  self.gate=revolve(s,'/Wash/Stopper',m['clutch'],BOWL+[.102,.0,.0],
     [(.00001,.0059),(.0132,.0059),(.0132,-.005),(.007,-.007),(.007,-.031),(.00001,-.031)])
  self.base=np.array(self.gate.GetPointsAttr().Get(),float)
  self.button=revolve(s,'/Wash/DrainLever',m['trimB'],BOWL+[.137,0.,0.],
     [(.0001,0.),(.009,.0),(.009,.012),(.014,.012),(.014,.019),(.012,.021),(.0001,.021)])
  self.stem=np.array(self.button.GetPointsAttr().Get(),float)
  # Body of the valve links its visible button to the sliding gate.
  cube(s,'/Wash/Link',[BOWL[0]+.122,BOWL[1],BOWL[2]-.010],[.053,.019,.008],m['steel'])
  self.rf=np.random.default_rng(342).uniform(0.,1.,(56,5))
 def column(self,key,origin,end,q,t):
  g=self.jet[key]
  if q<.03:g.GetVisibilityAttr().Set('invisible');return
  g.GetVisibilityAttr().Set('inherited')
  drop=max(.005,origin[2]-end)
  z=np.linspace(0.,drop,31)[:,None]
  init=.96 if key=='Nozzle'else max(.07,q*1.e-6/(pi*.0135**2))
  v=np.sqrt(init**2+2*G*z)
  radius=np.sqrt(q*1.e-6/(pi*v))
  a=self.angs[None,:]
  r=radius*(1.+.059*np.sin(a*3.+65*z+21*t)+.036*np.sin(a*5.-157*z+27*t))
  x=origin[0]+r*np.cos(a)+.00027*np.sin(167*z-t*37)
  y=origin[1]+r*np.sin(a)+.00018*np.sin(91*z-t*28)
  pts=np.stack((x,y,np.broadcast_to(origin[2]-z,x.shape)),axis=-1)
  normals=unit(np.cross(np.gradient(pts,axis=0),np.roll(pts,-1,1)-np.roll(pts,1,1)))
  update(g,pts,normals)
 def sync(self,t,food,rig):
  origin=BOWL+np.array([.102,0.,-.014])
  update(self.gate,self.base-[0.,0.,food.gate]);update(self.button,self.stem-[0.,0.,food.gate*.70])
  self.column('Outlet',origin,.733,food.outflow,t)
  near=np.linalg.norm((rig.xyz['rotor'][0]-NOZZLE)[:2])<.087
  impact=rig.xyz['rotor'][0][2]+.032 if near and food.in_basket.any()else .735
  self.column('Nozzle',NOZZLE,impact,food.q,t)
  if near and food.q>2.:
   R=self.rf[:48];a=R[:,0]*6.283
   life=(t*7.86+R[:,1])%1
   reach=.044*(.43+R[:,2])*life
   g=np.stack((NOZZLE[0]+reach*np.cos(a),NOZZLE[1]+reach*np.sin(a),impact+.046*life*(1.-life)+.012*R[:,3]),1)
   rad=.00018+.00083*R[:,4]*(food.q/145.)**.4
   particles(self.spray,g,rad)
   r=self.rf[:32]
   a=r[:,0]*2*pi;radius=.046+r[:,1]*.043
   z=.734+.194*(1.-((t*4.92+r[:,2])%1.)**2)
   center=rig.xyz['rotor'][0]
   pos=np.stack((center[0]+radius*np.cos(a),center[1]+radius*np.sin(a),z),1)
   particles(self.spatter,pos,(.00048+.00053*r[:,3,None])*np.array([1.,1.,2.6]))
  else:
   particles(self.spray,[],[]);particles(self.spatter,[],[])
  if food.expelled>.8 and rig.gaps()[2]<.01:
   r=self.rf[:48];theta=2*pi*r[:,0]+t*rig.omega
   age=(t*15.+r[:,2])%1.
   rho=.109+.012*age
   pos=BOWL+np.stack((rho*np.cos(theta),rho*np.sin(theta),.022+.079*r[:,1]-.015*age**2),1)
   radii=np.clip((food.expelled*.002/48*.2387324*1.e-6)**(1/3),.00031,.0018)
   particles(self.spray_spin,pos,radii*(.55+r[:,3]))
  else:particles(self.spray_spin,[],[])
  if food.pool<.03:
   self.pool.GetVisibilityAttr().Set('invisible');self.edge.GetVisibilityAttr().Set('invisible')
   return
  self.pool.GetVisibilityAttr().Set('inherited');self.edge.GetVisibilityAttr().Set('inherited')
  h=food.pool*1.e-6/(pi*(.121**2-.022**2))
  r=np.linspace(.121,.022,22)[:,None]
  xy=r[:,:,None]*self.ann[None,:,:]
  phase=145.*r-19.*t+.4*np.cos(xy[:,:,1]*117)
  amp=min(1.,food.expelled/7.+food.outflow/4.)
  wave=.14*amp*np.sin(phase)+.064*np.sin(62*xy[:,:,0]+136*xy[:,:,1]+11*t)
  wave-=np.average(wave,weights=np.broadcast_to(r,wave.shape))
  caprise=.00061*(np.exp(-(.121-r)/.002)+np.exp(-(r-.022)/.003))
  caprise*=min(1.,7000*h)
  z=.006035+h*(1.+wave)+caprise-np.average(caprise,weights=r)
  p=np.dstack((xy,z))+BOWL
  n=unit(np.cross(np.roll(p,-1,axis=1)-np.roll(p,1,axis=1),np.gradient(p,axis=0)))
  update(self.pool,p,n)
  line=p[0].copy();low=line.copy();low[:,2]=BOWL[2]+.00604
  update(self.edge,np.array([low,line,line-np.c_[self.ann*.0006,np.full(100,min(.0003,h*.4))]]))
