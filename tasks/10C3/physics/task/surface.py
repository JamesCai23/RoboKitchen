"""Material-coordinate surfaces shared by RTX and visible-surface thermometry."""
from .batch import *
from .coating import contact,depth_field
from .finish import service_surface,peanuts
from .grain import flesh,sauce_fields,emulsion_color
from functools import lru_cache
TAU=2*pi
# linear reflectance, roughness, metallic
mat={
 'porcelain':([.72,.79,.78],.21,0),'trim':([.044,.245,.25],.28,.12),
 'enamel':([.78,.714,.574],.29,.03),'outside':([.09,.305,.32],.25,.21),
 'steel':([.58,.61,.64],.24,.9),'brass':([.55,.27,.074],.29,.77),
 'maple':([.52,.235,.072],.38,0),'walnut':([.193,.057,.024],.42,0),
 'rind':([.292,.063,.043],.58,0),'cortex':([.962,.416,.085],.43,0),
 'heart':([.99,.256,.033],.47,0),'coated':([.978,.211,.018],.47,0),
 'fresh':([.055,.25,.014],.375,0),'cooked':([.015,.065,.008],.168,0),
 'rib':([.188,.36,.038],.336,0),'kernel':([.695,.359,.114],.39,0),
 'rice':([.887,.838,.716],.35,0),'grain':([.678,.514,.313],.41,0),
 'butter':([.54,.214,.038],.32,0),'paste':([.561,.053,.009],.34,0),
 'onion':([.851,.798,.59],.295,0),'milk':([.92,.908,.856],.18,0),
 'broth':([.91,.385,.077],.17,0),'oil':([.893,.58,.141],.093,.12),
 'emulsion':([.883,.318,.059],.244,0),'roux':([.883,.318,.059],.259,0),
 'water':([.59,.744,.777],.103,.37),'pepper':([.052,.023,.009],.45,0),
 'lime':([.151,.36,.017],.39,0),'juice':([.715,.772,.296],.239,0),
 'flourish':([.28,.499,.494],.34,0)}
styles={1:'milk',6:'onion',7:'milk',8:'onion',9:'grain',10:'paste',11:'butter',12:'juice',13:'milk',14:'pepper',5:'water'}
@lru_cache(None)
def grid(m,n,wrap):
 k=np.arange(m*n).reshape(m,n)
 a=k[:-1] if wrap else k[:-1,:-1]
 b=np.roll(k,-1,1)[:-1] if wrap else k[:-1,1:]
 return np.stack([a,b,b+n,a,b+n,a+n],-1).reshape(-1,3).astype('i')
@lru_cache(None)
def unit(n,m):
 a,t=np.meshgrid(np.arange(n)*TAU/n,np.linspace(-pi/2,pi/2,m))
 return np.stack([np.cos(a)*np.cos(t),np.sin(a)*np.cos(t),np.sin(t)],-1)
def ring(a,r,z):
 return np.stack(np.broadcast_arrays(np.cos(a)*r,np.sin(a)*r,z),-1)
def shift(p,o,R=None):
 return (p if R is None else p@R.T)+o
def noise(p):
 x,y,z=np.moveaxis(p,-1,0)
 return (.49*np.sin(x*712+np.sin(231*y)+37*z)+.31*np.sin(1900*y-751*z+69*x)+.2*np.cos(x*1663+1204*y+2732*z))
def tint(style,s):
 return np.asarray(mat[style][0])*np.asarray(s)[...,None]
class Surface:
 def __init__(self,b):
  self.b=b
  self.groups={}
  self.r=rng(103)
  self.owner=None
  self.cup=set()
  if b.active=='ladle':
   self.cup.update(ids((b.loc==-2)|(b.loc==-3)))
   if b.jaw is not None:self.cup.update(b.jaw)
  self.bed={j:[] for j in range(1,5)}
  self.films={j:[] for j in range(1,5)}
 def add(self,key,tag,p,T=21.,color=None,wrap=True,faces=None):
  p=np.asarray(p)
  sh=p.shape[:-1]
  m,n=sh[-2:];l=p.size//3//m//n
  vertices=p.reshape(-1,3)
  if self.owner in self.cup:
   b=self.b
   vertices,(raw,r,gap)=contact(vertices,b.tools['ladle'],mouth(b.aperture),b.kind[self.owner]==2)
   record=b.mesh_contact.setdefault(str(self.owner),dict(kind=int(b.kind[self.owner]),
    raw_max_m=0.,max_radius_m=0.,iris_gap_m=None))
   record['raw_max_m']=max(record['raw_max_m'],raw)
   record['max_radius_m']=max(record['max_radius_m'],r)
   if gap is not None:record['iris_gap_m']=min(record['iris_gap_m'] if record['iris_gap_m'] is not None else 1.,gap)
  v,f,c,t,i,count=self.groups.setdefault(key,([],[],[],[],[],0))
  if self.owner is not None and self.b.loc[self.owner]>0 and key in ('coated','emulsion','cooked'):
   self.bed[self.b.loc[self.owner]].append(vertices)
  v.append(vertices)
  a=grid(m,n,wrap) if faces is None else faces
  if not count and l==1:
   f.append(a)
  else:
   f.append((a[None,:,:]+(count+np.arange(l,dtype='i')*m*n)[:,None,None]).reshape(-1,3))
  c.append(np.broadcast_to(color if color is not None else mat[key][0],p.shape).reshape(-1,3))
  t.append(np.broadcast_to(T,sh).reshape(-1))
  i.append(np.broadcast_to(tag,sh).reshape(-1))
  self.groups[key]=(v,f,c,t,i,count+l*m*n)
 def coating(self,patches,leaf=False,relief=None):
  b=self.b;i=self.owner;j=b.loc[i]
  if not patches or b.skin_g[i]<.0001:return
  p,n,uv,base=[np.stack(items).reshape(-1,3) for items in zip(*patches)]
  m,w=patches[0][0].shape[:2]
  f=(grid(m,w,False)[None]+(np.arange(len(patches))*m*w)[:,None,None]).reshape(-1,3)
  x,y,z=uv.T
  # Vary thickness continuously in material coordinates. Gravity
  # favours the upper face and leaves streaks down the exposed sides.
  fleck=noise(uv)
  signal=(.49*np.sin(211*x+96*z+i+.86*np.sin(175*y))+
          .38*np.cos(207*y-91*x+1.73*i)+.22*np.sin(386*z+81*y+2.9*i)
          +.10*fleck+.22*n[:,2])
  if leaf:signal-=.29*(y/.011)**4
  if relief is not None:
   # The attached volume is known. Let it bridge small recesses and
   # drain off exposed convex margins instead of enforcing a minimum
   # thickness. depth_field solves the common offset on this piece.
   edge,offset=np.stack(relief,axis=1).reshape(2,-1)
   fields=sauce_fields(uv,i)
   shoulder=np.clip(.76+.25*noise(uv*.53+i)+.13*fields[1],.32,1.16)
   signal=.31*signal-.32*edge*shoulder+.054*n[:,2]
   signal+=(fields[0]-.71*offset)/.0024975
  elif j>0:
   signal=signal*(.62 if leaf else .41)+.09*n[:,2]+.045*noise(uv*1.82+i)
  h,grams,wt=depth_field(p,n,f,signal,b.skin_g[i],leaf)
  if j>0:
   if relief is not None:
    # Below a few tens of microns the wash imbibes into the surface.
    # Keep that mass in adjacent wet cells of this same root.
    if h.max()>.000035:
     h[h<.000035]=0.
     h*=grams/(RHO*(wt@h))
   else:
    h=.87*h+.13*grams/(RHO*max(wt.sum(),1.e-14))
   node_g=wt*h*RHO
   grams=node_g.sum()
  b.mesh_film[str(i)]=dict(g=grams,peak_mm=h.max()*1000)
  if relief is not None:
   b.mesh_film[str(i)].update(bare_area_fraction=wt[h==0].sum()/wt.sum(),
    bare_edge_fraction=wt[(h==0)&(edge>.5)].sum()/max(1e-14,wt[edge>.5].sum()))
  f=f[h[f].max(1)>1e-7]
  if not len(f):return
  shell=p+n*h[:,None]
  if j>0:
   self.films[j].append((shell,node_g))
  # Align the winding across the two radial cuts, ends and outer face.
  if not leaf:
   a,d,e=(p[f[:,k]] for k in range(3))
   flip=np.einsum('ij,ij->i',np.cross(d-a,e-a),n[f].mean(1))<0
   f[flip]=f[flip,::-1]
  if relief is not None:
   col=emulsion_color(fields)
  else:
   col=tint('emulsion',.98+.102*fleck+.035*np.sin(450*x+263*y+i))
   col+=np.maximum(0,noise(uv*2.31)-.58)[:,None]*A([.21,.20,.13])
   spice=np.clip((noise(uv*1.63-i)-.57)*3,0,1)
   col*=1-.23*spice[:,None]
  opacity=1-np.exp(-h/(.00087 if leaf else .00052))
  col=base+(col-base)*opacity[:,None]
  temp=b.T[j] if j>=0 else b.cT
  tag=500+j if j>=0 else (25 if j==-2 else 601)
  self.add('emulsion',tag,shell[None],temp,col[None],False,faces=f)
 def lathe(self,key,tag,o,profile,T=21.,R=None,n=84,color=None):
  r,z=A(profile).T
  p=ring(np.arange(n)*TAU/n,r[:,None],z[:,None])
  self.add(key,tag,shift(p,o,R),T,color)
 def bead(self,key,tag,o,size,T=21.,R=None,n=16,m=9,rough=0,color=None):
  p=unit(n,m)*size
  if rough:p=p*(1+rough*noise(p)[...,None])
  self.add(key,tag,shift(p,o,R),T,color)
 def scatter(self,key,tags,o,sizes,angles,T=21.,n=9,m=6,color=None,rough=0.):
  if not len(o):return
  p=unit(n,m)[None]*np.broadcast_to(sizes,(len(o),3))[:,None,None]
  x,y=p[...,0].copy(),p[...,1].copy()
  a=np.broadcast_to(angles,(len(o),))[:,None,None]
  p[...,0]=x*np.cos(a)-y*np.sin(a)
  p[...,1]=x*np.sin(a)+y*np.cos(a)
  if rough:p*=1+rough*noise(p+o[:,None,None])[...,None]
  c=np.broadcast_to(mat[key][0] if color is None else color,(len(o),3))
  self.add(key,np.asarray(tags)[...,None,None],p+o[:,None,None],np.asarray(T)[...,None,None],c[:,None,None])
 def rail(self,key,tag,path,r,T=21.,n=10,color=None):
  path=A(path)
  tang=np.gradient(path,axis=0)
  tang/=np.linalg.norm(tang,axis=1,keepdims=True)+1e-16
  side=np.cross(tang,[0,0,1] if abs(tang[:,2]).max()<.96 else [0,1,0])
  side/=np.linalg.norm(side,axis=1,keepdims=True)+1e-15
  N=np.cross(tang,side)
  a=np.arange(n)*TAU/n
  pts=path[:,None]+np.asarray(r)[...,None,None]*(side[:,None]*np.cos(a)[None,:,None]+N[:,None]*np.sin(a)[None,:,None])
  self.add(key,tag,pts,T,color)
 def finish(self):
  groups={}
  for k,(p,f,c,t,i,_) in self.groups.items():
   groups[k]=tuple(np.ascontiguousarray(a[0] if len(a)==1 else np.concatenate(a),typ) for a,typ in zip((p,f,c,t,i),('f','i','f','f','i')))
  return groups
 def jug_surface(self,k):
  # Intersect the same gravity plane as jug_fill with the inner cylinder.
  g=self.b.tools[k]
  o=g.p;R=ry(g.a);s=sin(g.a);c=cos(g.a)
  radius,h,base,_=JUG[k]
  level,lip,_=jug_fill(k,self.b.issued[k],g.a)
  key=styles[k]
  u,y=np.meshgrid(np.linspace(0,1,51),np.linspace(-1,1,28))
  def patch(x,z):
   v=y*np.sqrt(np.maximum(0,radius**2-x*x))
   p=np.stack(np.broadcast_arrays(x,v,z),-1)
   self.add(key,100+k,shift(p,o,R),color=tint(key,1+.032*noise(p)),wrap=False)
  if abs(c)>.25:
   left,right=-radius,radius
   if abs(s)>.0001:
    lo,hi=sorted(((base*c-level)/s,(h*c-level)/s))
    left,right=max(left,lo),min(right,hi)
   if right>left:
    x=left+u*(right-left)
    patch(x,(level+x*s)/c)
  else:
   lo,hi=base,h
   if abs(c)>.0001:
    a,b=sorted(((level-radius*s)/c,(level+radius*s)/c))
    lo=max(a,lo);hi=min(b,hi)
   if hi>lo:
    z=lo+(hi-lo)*u
    patch((z*c-level)/s,z)
  if s>0 and level>lip:
   x0=max(-radius,(h*c-level)/s)
   # The exposed tongue on the tilted mouth meets the jet at local +X.
   patch(x0+u*(radius-x0),h)

 def ladle(self):
  b=self.b;g=b.tools['ladle'];R=ry(g.a);o=g.p
  aperture=mouth(b.aperture)
  self.lathe('steel',24,o,[(MOUTH,floor_at(MOUTH)),(CUP,.036),(CUP,LIP-.001),
        (CUP+.0006,LIP),(CUP,LIP+.0006),(CUP-.001,LIP),
        (CUP-.001,.036),(MOUTH-.0006,floor_at(MOUTH))],R=R)
  # Nesting leaves on a curved guide, with a sharpened inner edge.
  a,t=np.meshgrid(np.arange(84)*TAU/84,np.linspace(0.,1.,22))
  rad=aperture+(MOUTH-aperture)*t
  z=floor_at(rad)+.00012*np.sin(12*(a+t*.24))*t
  p=ring(a,rad,z)
  self.add('steel',24,shift(p,o,R),color=tint('steel',.93+.055*np.sin(12*(a+t*.24))))
  if aperture>.00025:
   self.lathe('steel',24,o,[(aperture,floor_at(aperture)-.0005),
      (aperture,floor_at(aperture)+.0003)],R=R)
  path=shift(A([[0,-.046,.04],[0,-.046,.06],[0,-.047,.103],[0,-.062,.133],[0,-.112,.199]]),o,R)
  self.rail('steel',24,path,A([.005,.004,.0046,.005,.006]),n=16)
  self.rail('walnut',24,shift(A([[0,-.062,.133],[0,-.085,.166],[0,-.112,.199],[0,-.114,.20]]),o,R),A([.007,.009,.008,.002]),n=16)
  if b.carry.sum()>.001:
   # Surface height includes the submerged share of each solid. Intersect
   # each radial ray with the bowl wall in the tilted frame. A small raised
   # meniscus turns down into a central funnel while the shutter is open.
   h=b.cup_charge()
   a,t=np.meshgrid(np.arange(88)*TAU/88,np.linspace(0,1,24))
   lo=0.;hi=CUP-.001
   slope=np.cos(a)*math.tan(g.a)
   for _ in range(14):
    mid=(lo+hi)*.5
    wet=floor_at(mid)<h+slope*mid
    lo,hi=np.where(wet,mid,lo),np.where(wet,hi,mid)
   r=t*lo
   drain=min(1.,aperture/.012)
   ripple=.00065*np.sin(252*r+4*a+b.phase)*t*(1-t)
   z=h+r*slope+.00085*t**16+ripple
   z-=drain*h*np.exp(-((r/.009)**2))
   p=ring(a,r,z)
   fleck=noise(p)
   p[...,2]+=.00019*fleck*t
   self.add('broth',25,shift(p,o,R),b.cT,tint('broth',.92+.115*fleck+.047*np.cos(a*5+r*341)))
   for j in (3,11,16):
    ij=(j,(j*23)%88)
    self.bead('oil',25,shift(p[ij],o,R),[.002,.0027,.00038],b.cT,R=R,n=10,m=5)

 def vessels(self):
  b=self.b
  for j,origin in enumerate(stations):
   o=origin.copy();o[2]=b.z[j];T=b.heat[j]
   if not j:
    self.lathe('outside',10,o,[(0,0),(.092,0),(.098,.001),(.106,.006),(.11,.014),(.112,.029),(.113,.089),(.114,.093),(.113,.095)],T)
    self.lathe('enamel',10,o,[(.113,.095),(.109,.095),(.107,.092),(.106,.033),(.105,.022),(.101,.014),(.096,.010),(.088,.009),(0,.009)],T)
    self.lathe('steel',10,o,[(.113,.094),(.1135,.095),(.112,.096),(.11,.096),(.109,.094)],T)
    for s in [-1,1]:
     a=np.linspace(-1.5,1.5,25)
     self.rail('outside',10,o+np.c_[s*(.108+.048*np.cos(a)**.57),.042*np.sin(a),.074+.007*np.cos(a)],.0085,T,n=16)
   else:
    self.lathe('porcelain',10+j,o,[(0,.002),(.043,.002),(.044,0),(.05,0),(.051,.003),(.06,.005),(.066,.01),(.079,.027),(.091,.049),(.094,.055),(.094,.058),(.091,.059),(.089,.057),(.083,.044),(.073,.028),(.063,.014),(.058,.009),(.053,.008),(0,.008)],T)
    self.lathe('trim',10+j,o,[(.0941,.056),(.0942,.058),(.092,.0595),(.091,.0595),(.089,.058)],T)
    a=np.linspace(0,TAU,241)
    self.rail('flourish',10+j,o+ring(a,.088+.001*np.sin(a*23),.055+.0019*np.sin(a*23)),.00068,T,n=6)
    self.lathe('brass',10+j,o,[(.0942,.055),(.0943,.0558)],T)
 def cups(self,only=None):
  b=self.b
  for k,(x,y,r,h) in supply.items():
   if only is not None and k!=only:continue
   # Keep the granules of each unmoved lot fixed when another is poured.
   for prior in supply:
    if prior==k:break
    if prior not in (1,5,7):self.r.random(360 if prior==6 else 88)
   g=b.tools[k];R=ry(g.a);o=g.p;tag=30+k
   if k in JUG:
    ri=JUG[k][0]
    self.lathe('steel',tag,o,[(0,0),(ri-.001,0),(r,.004),(r,h-.001),
      (r-.0008,h),(ri,h),(ri,.005),(0,.005)],R=R)
   else:
    self.lathe('porcelain' if k not in (1,5) else 'steel',tag,o,[(0,0),(.77*r,0),(.92*r,.003),(r,h-.001),(r-.001,h),(.96*r,h),(.91*r,.008),(.84*r,.005),(0,.005)],R=R,n=40)
   self.lathe('trim',tag,o,[(r,h-.003),(r+.0002,h),(r-.001,h+.0005)],R=R,n=40)
   if k in (1,5):
    a=np.linspace(-pi/2,pi/2,19)
    self.rail('steel',tag,shift(np.c_[-r*(.91+.71*np.cos(a)),a*0,h*(.54+.32*np.sin(a))],o,R),.0065)
   amount=b.issued[k]/issue[k]
   if amount<=1e-6:continue
   if k in JUG:
    self.jug_surface(k)
    continue
   key=styles[k]
   height=.005+amount*min(h-.006,issue[k]*1e-6/(pi*(r*.86)**2)* (1.8 if k in [6,8,9] else 1.))
   a,d=np.meshgrid(np.arange(40)*TAU/40,np.linspace(0,r*.905,12))
   z=height+.001*np.sin(4*a)*d/r
   p=ring(a,d,z)
   if k in (10,11,7):
    p[:,:,2]+=(1-d*d/r**2)*min(.022,height)*(.69+.19*np.sin(a*3+d*140)+.12*noise(p))
   self.add(key,100+k,shift(p,o,R),color=tint(key,1+noise(p)*.12))
   if k not in (1,5,7):
    num=int(amount*(180 if k==6 else 44))
    xy=disc(num,r*.82,k)
    size=np.array([.0052,.0038,.0032])*(1 if k==6 else .52 if k in [8,9,10,11] else .18)
    self.scatter(key,100+k,shift(np.c_[xy,height+self.r.uniform(0,size[2]*1.25,num)],o,R),size,self.r.uniform(-pi,pi,num),rough=.16)
  if only is not None and only!='source':return
  for k,o in src.items():
   r={2:.134,3:.122,4:.064}[k];h={2:.084,3:.055,4:.031}[k]
   if k==3:
    self.lathe('porcelain',33,o,[(0,-.007),(.110,-.007),(.119,-.005),(r,.005),(r,h),
      (r-.002,h+.001),(r-.004,h),(r-.004,.004),(.113,0),(0,0)])
   else:
    self.lathe('trim' if k!=3 else 'porcelain',30+k,o,[(0,-.007),(.68*r,-.007),(.81*r,.002),(r,h-.003),(r,h),(.96*r,h+.001),(.78*r,.005),(.69*r,0),(0,0)])
   self.lathe('brass',30+k,o,[(r,h-.002),(r,h+.0003),(.972*r,h+.0008)])
 def tools(self):
  b=self.b
  # continuous rounded edge board, narrow strips show changing face grain
  x=np.linspace(-.184,.184,239)
  y=np.linspace(-.132,.132,117)
  X,Y=np.meshgrid(x,y)
  P=np.stack([X,Y,X*0],-1)
  c=1+.064*np.sin(420*Y+2.5*np.sin(25*X+42*Y))+.034*np.cos(917*Y+43*X)+.134*np.sin(np.floor(Y/.027)*2.2)+.032*noise(P)
  self.add('maple',20,board+P,color=tint('maple',c),wrap=False)
  p=np.array([[-.184,-.132,0],[.184,-.132,0],[.184,.132,0],[-.184,.132,0]])
  self.add('maple',20,board+p[None]+np.array([[[0,0,-.022]],[[0,0,0]]]))
  for idx,o in enumerate(axles):
   for s in [-1,1]:
    self.lathe('steel',21,o+[s*.091,0,-.035],[(.008,0),(.007,.033),(.006,.038),(0,.038)],n=18)
    self.lathe('brass',21,o,[(.001,s*.068),(.006,s*.088),(.005,s*.092)],R=ry(pi/2),n=18)
   # slotted cradle tines below the quarter sections
   for x in (b.seams[idx][1:]+b.seams[idx][:-1])/2:
    rad=profile(idx,x,pi*1.5)
    a=np.linspace(-1.18,1.18,15)
    self.rail('steel',21,o+np.c_[a*0+x,(rad+.0012)*np.sin(a),arc(idx,x)-(rad+.0012)*np.cos(a)],.0014,n=6)
  # rests for parked utensils
  for key in ['knife','spoon','ladle']:
   o=rack[key].copy()
   h=o[2]-.915
   self.lathe('trim',28,[o[0],o[1],.915],[(.024,0),(.025,.002),(.017,h-.004),(.015,h-.003 if key=='spoon' else h),(0,h-.003 if key=='spoon' else h)],n=28)
 def hand(self):
  b=self.b
  g=b.tools['knife']
  R=rz(b.yaw)
  # edge along x in tool frame. Thin ground bevel and taper. Handle raised clear
  u=np.linspace(-.087,.087,75)
  z=np.zeros_like(u)
  if b.cut and b.cut[0]=='peel':
   n=b.blade
   z=np.maximum(0,g.p[2]-axles[n][2]-(profile(n,u,pi/2-b.spin[n])+arc(n,u)*cos(b.spin[n])))
   z=-z*np.clip((1-abs(u)/L[n])*11,0,1)
  blade=np.stack([np.broadcast_to(u,(7,len(u))),np.broadcast_to(A([-.00005,-.0009,-.0013,-.0014,.0014,.0013,.0009])[:,None],(7,len(u))),np.array([z,z*.84+.004,z*.14+.029,z*0+.039,z*0+.039,z*.14+.029,z*.84+.004])],-1)
  self.add('steel',22,shift(blade,g.p,R),wrap=False)
  self.rail('walnut',22,shift([[.084,0,.028],[.09,0,.052],[.102,0,.079],[.138,0,.084],[.184,0,.087],[.19,0,.085]],g.p,R),A([.006,.011,.012,.010,.013,.002]),n=16)
  for x in [.112,.169]:self.bead('brass',22,shift(A([x,-.010,.084]),g.p,R),[.003,.0015,.003],R=R)
  g=b.tools['spoon']
  R=rx(.069)@rz(.45)
  self.bead('maple',23,g.p,[.018,.032,.0038],R=R,n=26,m=14,rough=.022)
  self.rail('maple',23,SHAFT+g.p,SHAFT_R,n=18)
  self.ladle()
 def root(self,I=None):
  b=self.b
  for i,(idx,j,q,a,c,center) in enumerate(b.roots):
   if I is not None and i not in I:continue
   self.owner=i
   patches=[]
   # Polar wedges share the parameterization even at the paired radial and end faces
   cut=b.loc[i]!=-1
   R=rx(b.spin[idx]) if not cut else rz(b.angles[i])@ry(.42*sin(i*6.8)+b.orient[i])@rx((q+.5)*-pi/2+.14*sin(4*i))
   detail=b.loc[i]>0 and not getattr(self,"original_nodes",False)
   relief=[]
   s=np.linspace(0.,1.,61 if detail else 17)
   grid1=.5-.5*np.cos(pi*s)
   if detail:grid1=.59*s+.41*grid1
   u,h=np.meshgrid(grid1,grid1)
   def point(x,phi,rho):
    r=profile(idx,x,phi)*rho
    return np.stack(np.broadcast_arrays(x,r*np.cos(phi),arc(idx,x)+r*np.sin(phi)),axis=-1)-center
   key='coated' if b.wet[i]>.18 else 'heart'
   layer=profile(idx,center[0],q*pi/2)
   def face(x,phi,rho,style,tag):
    p=point(x,phi,rho)
    raw=p+center
    damp=b.wet[i]
    N=noise(raw)
    if cut:
     # Round edges of each real cut cell in its local quarter section.
     # Erode both cut planes, the cortex and the ends, then roll back to
     # the softened boundary. The mapping is shared by all five faces.
     soft=b.done[i]
     radius=profile(idx,x,phi)*.977
     bevel=np.minimum(.245*radius,(.00016+.0049*soft)*(.94+.09*sin(4.38*i)))
     coord=np.stack(np.broadcast_arrays(x,profile(idx,x,phi)*rho*np.cos(phi-q*pi/2),
          profile(idx,x,phi)*rho*np.sin(phi-q*pi/2)),axis=-1)
     inner=coord.copy()
     inner[...,0]=np.clip(x,a+bevel,c-bevel)
     yz=np.maximum(coord[...,1:],bevel[...,None])
     yz*=np.minimum(1,(radius-bevel)/(np.linalg.norm(yz,axis=-1)+1.e-10))[...,None]
     inner[...,1:]=yz
     dr=coord-inner
     D=np.linalg.norm(dr,axis=-1)
     normal=dr/np.maximum(D[...,None],1.e-8)
     waviness=.00052*np.sin(286*raw[...,0]+i+136*raw[...,2])+.00024*N
     local=(inner-coord)+normal*(bevel+soft*waviness)[...,None]
     p+=local@rx(q*pi/2).T
     p[...,2]-=.00057*soft
    flecks=.032*np.sin(590*raw[...,0]+17*raw[...,1]+N)+.075*N+.024*np.sin(rho*74+2*N)
    base=tint(style,1+flecks+.029*cos(idx+i))
    if style!='cortex':
     band=np.exp(-((rho-.80)/.065)**2)*.16
     base+=np.asarray(band)[...,None]*A([.07,.27,.067])
    if cut:
     # Wet flesh below the free film retains the root gradient.
     base*=1-.065*damp
     if detail:
      # D equals the rolling radius on a plane and exceeds it on the
      # rounded margins. Use this same coordinate on all five patches.
      edge=np.clip((D/bevel-1)*3.85,0,1)
      offset,base=flesh(raw,idx,edge,soft,base)
      p+=(normal@rx(q*pi/2).T)*offset[...,None]
      relief.append((edge,offset))
    world=shift(p,b.p[i],R)
    if cut and b.loc[i]>=0:
     floor=b.bottom(b.loc[i]);world[...,2]=np.maximum(world[...,2],floor+.0001)
    faces=None
    if cut and style=='coated':
     faces=grid(*world.shape[:2],False).copy()
     aa,dd,ee=(p.reshape(-1,3)[faces[:,k]] for k in range(3))
     face_normal=(normal@rx(q*pi/2).T).reshape(-1,3)[faces].mean(1)
     flip=np.einsum('ij,ij->i',np.cross(dd-aa,ee-aa),face_normal)<0
     faces[flip]=faces[flip,::-1]
    self.add(style,tag,world,b.surface[i]-(1-rho)*.18*(b.surface[i]-b.core[i]),base,False,faces=faces)
    if cut and b.skin_g[i]>0:
     patches.append((world,normal@rx(q*pi/2).T@R.T,raw,base))
   x=a+u*(c-a);phi=(q+h)*pi/2
   face(x,phi,.977,'cortex' if not cut else key,1000+i)
   for w in [0,1]:
    face(x,(q+w)*pi/2,h*.977,key,1100+i)
    face(a+w*(c-a),(q+u)*pi/2,h*.977,key,1100+i)
   if relief:self.coating(patches,relief=relief)
   else:self.coating(patches)
  self.owner=None
 def peels(self):
  b=self.b
  for idx,o in enumerate(axles):
   for j,d in enumerate(b.peel[idx]):
    # skin wraps the cortex until the local contact line reaches it
    a,u=np.meshgrid(np.linspace(-1,1,84),np.linspace(0,1,10))
    x=a*L[idx]
    phi=pi/2-(j+u)*TAU/10
    radius=profile(idx,x,phi)
    r=radius+.00017*noise(np.stack([x,phi*.02,x*0],-1))
    p=np.stack([x,r*np.cos(phi),arc(idx,x)+r*np.sin(phi)],-1)
    N=noise(p)
    col=tint('rind',1+.235*N+.063*np.sin(phi*22+54*x)+.11*np.sin(x*86+phi*3))
    col+=np.maximum(0,N-.63)[...,None]*A([.54,.27,.096])
    P=shift(p,o,rx(b.spin[idx]))
    if d>0:
     fall=np.clip((d-u)*1.65,0,1)
     y=o[1]+.035+.002*j+.0028*np.sin(63*x+j)+.014*u
     z=.938+.00056*j+.0014*(1+np.sin(144*x+.75*j))+.003*u*u
     Q=np.stack([o[0]+x+.003*sin(j),y,z],-1)
     fall=np.where(u<=d,np.maximum(fall,.01),0.)
     if d==1:fall=np.maximum(fall,min(1,max(0,(b.spin[idx]*10/TAU-j-1)*2))) if j!=9 else fall
     if d==1 and (b.spin[idx]>=TAU-1e-6):fall[:]=1
     P=P*(1-fall[...,None])+fall[...,None]*Q
    self.add('rind',1200+idx*10+j,P,21,col,False)
 def greens(self):
  b=self.b
  # At the same midrib coordinates, thermal loss of turgor buckles the blades and folds their margins
  for i in ids(b.kind==2):
   self.owner=i
   o=b.p[i];T=b.surface[i]
   wilt=b.done[i];wet=b.wet[i]
   key='fresh' if wilt<.54 else 'cooked'
   R=rz(b.angles[i])@ry(.32*cos(i*6.51)*(1-wilt)+.25*sin(i*2.7)*wilt)
   length=(.037+.008*sin(i*74.5))*(1-(.49+.065*sin(i*5.3))*wilt)
   width=(.021+.004*sin(i*7.1))*(1-(.47+.055*cos(i*3.2))*wilt)
   x,y=np.meshgrid(np.linspace(-1,1,23),np.linspace(-1,1,15))
   def blade(x,y):
    w=width*np.maximum(.0001,1-x*x)**.61*(.96-.26*x)*(1+.12*np.sin(6*x+i)+.07*np.sin(y*8+x*11+i))
    r=x*length+.003*np.cos(2*y)*np.exp(-36*(x+.81)**2)
    h=w*y+.003*np.sin(x*2+i)
    z=.004*(1-x*x)+w*.21*y*y+.0014*y*np.sin(x*14+i)
    # Turgor loss curls the margins inwards, then the midrib sags.
    fold=wilt*(1.1+.38*sin(i))*(.74+.26*np.sin(x*5+i))
    h=h*(1-.31*fold*y*y)+.0019*wilt*np.sin(7*x+i)
    r+=.0025*wilt*y*np.sin(y*4+x*6+i)
    z-=wilt*(.0053*x*x+.0034+fold*w*y*y*.41)
    z+=wilt*(.0024*np.sin((7+sin(i))*x+i)+.0023*np.cos(6*y+i)*np.cos(9*x)+.0012*np.sin(x*13+y*4+i))
    p=shift(np.stack([r,h,z],-1),o,R)
    floor=b.bottom(b.loc[i]) if b.loc[i]>=0 else src[2][2] if b.loc[i]==-1 else .915
    if b.loc[i]>=0 and b.liq[b.loc[i]].sum():
     # Keep a partially submerged margin, curling around the exposed chunks.
     floor=max(floor,floor+b.heights[b.loc[i]]-.004)
    p[...,2]=np.maximum(floor+.001,p[...,2]);return p
   p=blade(x,y)
   base=A(mat['fresh'][0])*(1-wilt)+A(mat['cooked'][0])*wilt
   c=base*(1+.24*noise(p)+.21*sin(3.5*i)+.19*np.cos(x*6-y*4))[:,:,None]
   self.add(key,2000+i,p,T+(.6*x-abs(y))*.04*(T-21),c,False)
   if b.skin_g[i]>0:
    uv=np.stack([length*x,width*y,(p[...,2]-o[2])],-1)
    self.coating([(p,np.broadcast_to([0.,0.,1.],p.shape),uv,c)],True)
   v=np.linspace(-1,1,18)
   line=blade(v,v*0)+[0,0,.00045]
   line[0]=line[1]+R@A([-.012*(1-wilt*.65),0,.0005])
   self.rail('rib' if wilt<.66 else 'cooked',2100+i,line,.00015+.00064*(1-v)*.5,T,n=5)
   for side in [-1,1]:
    for xi in [-.54,-.06,.34]:
     t=np.linspace(0,1,5)
     line=blade(xi+.32*t,side*t*.89)+[0,0,.00041]
     self.rail(key,2100+i,line,.00028-.00014*wilt,T,n=4,color=base*(1.7-.48*wilt))
  self.owner=None
 def grain(self,cache=None):
  b=self.b
  count=49
  I=np.repeat(ids(b.kind==3),count)
  if cache is not None and 'pilaf_shape' in cache:
   offsets,shape,faces,color,tag=cache['pilaf_shape']
   p=b.p[I]+offsets
   p[:,2]=np.maximum(p[:,2],.9245)
   for j in self.bed:
    if np.any(b.loc[I]==j):self.bed[j].append(p[b.loc[I]==j]+[0,0,.00123])
   nodes=(p[:,None]+shape).reshape(-1,3)
   self.groups['rice']=([nodes],[faces],[color],[np.repeat(b.surface[I],35)],[tag],len(nodes))
   return
  d=rng(870)
  offsets=d.normal(0,1,(len(I),3));offsets/=np.linalg.norm(offsets,axis=1)[:,None]
  offsets*=d.uniform(.46,1,(len(I),1))
  p=b.p[I]+offsets*[.0115,.0105,.0063]
  p[:,2]=np.maximum(p[:,2],.9245)
  # distinct, slightly curved, tapered grains around each cohesive parcel
  s=d.uniform(.86,1.12,(len(I),1))*[.0037,.00126,.00123]
  c=tint('rice',d.uniform(.81,1.07,len(I)))
  for j in self.bed:
   if np.any(b.loc[I]==j):self.bed[j].append(p[b.loc[I]==j]+[0,0,.00123])
  self.scatter('rice',3000+I,p,s,d.uniform(-pi,pi,len(I)),b.surface[I],n=7,m=5,color=c,rough=.071)
  if cache is not None:
   # Keep the roughness on each grain in its own coordinates during travel.
   pos,f,col,_,tag=self.finish()['rice']
   cache['pilaf_shape']=(offsets*[.0115,.0105,.0063],pos.reshape(len(p),35,3)-p[:,None],f,col,tag)

 def citrus(self):
  b=self.b
  o=b.tools['citrus'].p
  for s in [1,-1]:
   a,t=np.meshgrid(np.arange(44)*TAU/44,np.linspace(0,pi/2,20))
   r=.029*np.cos(t)*(1-.03*np.cos(6*t))*(1-b.strain*.31)
   x=s*(.031*np.sin(t)*(1-b.strain*.64)+.001*b.bisect)
   y,z=r*np.cos(a),r*np.sin(a)
   p=np.stack([x,y,z],-1)
   R=ry(-s*b.bisect*(1.09+.25*b.strain))
   d=A([s*.022*b.bisect,0,0])
   self.add('lime',80+s,o+d+p@R.T,color=tint('lime',1+.24*noise(p)))
   a,t=np.meshgrid(np.arange(80)*TAU/80,np.linspace(0,1,18))
   r=.0283*t*(1-b.strain*.31)
   p=ring(a,r,0)[:,:,[2,0,1]]
   c=tint('juice',.79+.19*np.maximum(0,np.cos(10*a))**12+.18*noise(p)+.18*(t>.88))
   self.add('juice',90+s,o+d+p@R.T,color=c)
 def liquid(self,skip_service=False):
  b=self.b
  for j,o in enumerate(stations):
   if skip_service and j and np.any((b.loc==j)&(b.skin_g>.0001)):continue
   mass=b.liq[j].sum()
   free=b.pool(j)
   if free<.0001:continue
   if j and self.films[j]:
    service_surface(self,j)
    continue
   oil=b.liq[j,7]
   frac=(b.liq[j,10]+b.liq[j,11])/max(1,mass)
   key='oil' if oil>mass*.9 else ('onion' if not frac else 'broth')
   r=(b.pool_radius*.963 if j==0 else .061)
   if key=='oil':r=.024+.062*b.melt
   # The attached component is already on the food. Only the
   # unbound emulsion and submerged solids support this free surface.
   area=pi*(.068 if j else b.pool_radius)**2
   z=b.bottom(j)+b.heights[j]-(mass-free)/(area*RHO)
   if j:r=min(.063,.035+.028*(free/150)**.36)
   a,t=np.meshgrid(np.arange(96)*TAU/96,np.linspace(0,1,31))
   q=a-b.phase*.53
   X=t*np.cos(a);Y=t*np.sin(a)
   movement=(b.film[j]+min(.009,b.boil*.024)*(j==0))
   if j==0 and b.stir:movement+=.002
   h=z+(.0016*t**17)+np.minimum(.003,movement)*(.65*np.cos(11*t-2*q)+.39*np.sin(8*q+22*t))
   p=ring(a,r*t,h)+A([o[0],o[1],0])
   fleck=noise(p)
   h+=.00034*fleck
   p[:,:,2]=h
   if key=='broth':
    cream=(1-b.wet_skin)*min(1,b.liq[j,1]/89)
    swirl=np.clip(cream*(1+np.sin(Y*6+X*9+5*t+fleck)),0,1)
    col=tint(key,.92+.104*fleck+.08*np.cos(3*a+31*t))
    col=col*(1-swirl[...,None])+tint('milk',swirl)
    if not j and b.liq[0,1]>0:
     # Increasing solids, starch and emulsification break up the moving
     # reflection. Local bubbles rise with measured vapor production.
     rich=b.mix*b.wet_skin*min(1.,b.ev.sum()/100.+.28*b.done[:56].mean())
     field=sauce_fields(p-o,883)
     col+=rich*.83*(emulsion_color(field)-col)
     p[...,2]+=field[0]*rich
    if not b.liq[j,1]:
     col=col*(.62+.21*b.mix)+tint('paste',.28+.1*fleck)
   elif key=='onion':col=tint(key,.86+.14*fleck-.17*b.soft)
   else:col=tint(key,.89+.1*fleck)
   T=b.T[j]-(b.T[j]-21)*(.006+.022*t*t)+.05*(b.heat[j]-b.T[j])*(1-t)
   self.add(key,500+j,p,T,col)
   d=rng(711+j)
   if j==0:
    for k,tag,x,y in [(10,'paste',.024,.023),(11,'butter',-.029,.018)]:
     v=b.liq[j,k]*(1-b.mix)
     if v>.2:
      sz=(v*1e-6)**(1/3)*.85
      self.bead(tag,100+k,o+[x,y,z-o[2]+.002],[sz,sz*.88,.56*sz],b.T[j],n=32,m=21,rough=.17)
    if b.liq[j,6] and not b.liq[j,1]:
     n=207
     xy=disc(n,.086,b.phase*.029)
     size=d.uniform(.67,1.29,(n,1))*[.005,.003,.0022]
     self.scatter('onion' if not frac else 'broth',106,np.c_[xy+o[:2],z+d.uniform(-.001,.001,n)],size,d.uniform(0,6,n),b.T[j],rough=.18)
    n=min(105,round(b.vap*400)+int(b.film[0]*400))
    if n:
     xy=disc(n,.087,2.04)
     s=.001+.0028*(.5+.5*np.sin(np.arange(n)*3.75+7*b.phase))
     p=np.c_[xy+o[:2],z-.0001+s*.11]
     self.scatter(key,510,p,s[:,None]*[1,1,.83],s,b.T[j],color=tint(key,d.uniform(.79,1.22,n)))
   if frac:
    n=141 if not j else 45
    xy=disc(n,r*.91,10+j)
    s=d.uniform(.00044,.0024,(n,1))
    self.scatter('oil',520+j,np.c_[xy+o[:2],z+d.uniform(0,.00073,n)],s*[1,.87,.27],d.uniform(0,6,n),b.T[j])
  for k in range(15):
   drops=[(p,v,c.sum(),temp) for p,v,c,temp in b.pour if c.argmax()==k]
   if not drops:continue
   p,v,a,T=map(np.array,zip(*drops))
   r=(a*1e-6*.18)**(1/3)
   if k in JUG and len(p)>2:
    key='broth' if b.active=='ladle' else styles[k]
    # Conservative jet section from mass and spacing of ballistic samples.
    ds=np.linalg.norm(np.gradient(p,axis=0),axis=1)
    radius=np.sqrt(a*1e-6/(pi*np.maximum(.002,ds)))
    if key!='broth' and b.active==k and b.issued[k]>0:
     lip=b.jug_state()['lip']
     if norm(lip-p[-1])<.025:
      p=np.vstack((p,lip))
      T=np.r_[T,T[-1]]
      radius=np.r_[radius,radius[-1]]
    self.rail(key,600+k,p,radius,T[:,None],n=15)
   else:
    self.scatter(styles.get(k,'broth') if not b.drop else 'broth',600+k,p,r[:,None]*[.91,.91,1.54],r,T,n=12,m=8,rough=.08)
 def make(self):
  self.b.mesh_contact={};self.b.mesh_pool={};self.b.mesh_film={}
  self.vessels();self.cups();self.tools();self.hand();self.root();self.peels();self.greens();self.grain();peanuts(self);self.citrus();self.liquid()
  return self.finish()

def make(b):
 return Surface(b).make()
def check(b,name,view):
 groups=make(b)
 for k,(p,f,c,t,i) in groups.items():
  assert len(p)==len(c)==len(t)==len(i) and f.min()>=0 and f.max()<len(p)
  assert np.isfinite(p).all() and np.isfinite(t).all()
  if k in ('heart','cortex','rind','fresh','cooked','kernel','rice','coated'):
   assert p[:,2].min()>.9149,(name,k,p[:,2].min())
