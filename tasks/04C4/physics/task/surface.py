"""Material coordinates shared between native USD triangles and thermal sampling."""
from .recipe import *
from functools import lru_cache
tau=2*pi
steel=[.45,.462,.475]; charcoal=[.031,.029,.029]; porcelain=[.79,.78,.70]
oak=[.37,.16,.047]
colors=dict(olive_oil=[.34,.24,.033],butter=[.91,.70,.28],onion=[.86,.795,.568],
 salt=[.94,.92,.86],dry_white_wine=[.71,.526,.193],double_cream=[.96,.9,.72],
 garlic_clove=[.79,.62,.3],lemon=[.93,.55,.008],parmesan=[.86,.691,.355],
 parsley=[.043,.22,.011],black_pepper=[.019,.011,.007],reserve=[.37,.335,.24],tap=[.23,.24,.19])
def xyz(x,y,z):return np.stack(np.broadcast_arrays(x,y,z),-1)
def unit(v):return v/np.maximum(1e-12,np.linalg.norm(v,axis=-1,keepdims=True))
@lru_cache(None)
def grid(n,m,closed=True):
 i=np.arange((n-1)*m);j=i//m*m+(i+1)%m
 if not closed:i,j=i[i<j],j[i<j]
 return np.vstack([xyz(i,j,i+m),xyz(j,j+m,i+m)]).astype('i')
def mesh(q,closed=True):
 n,m=q.shape[-3:-1]
 p=q.reshape(-1,3)
 return p,topology(n,m,closed,len(p)//(n*m))
@lru_cache(512)
def topology(n,m,closed,count):
 return (grid(n,m,closed)[None]+np.arange(count,dtype='i')[:,None,None]*(m*n)).reshape(-1,3)
def turn(o,profile,n=80):
 r,z=A(profile).T[:, :,None]
 a=np.arange(n)*tau/n
 return xyz(r*np.cos(a),r*np.sin(a),z)+o
def tube(line,r,n=10):
 c=A(line);w=unit(np.gradient(c,axis=0));u=np.cross(w,A([0,1.,0]))
 if np.linalg.norm(u,axis=1).min()<.02:u=np.cross(w,Z)
 u=unit(u);v=np.cross(w,u);a=tau*np.arange(n)[:,None]/n
 return c[:,None,:]+np.broadcast_to(r,len(c))[:,None,None]*(np.cos(a)*u[:,None]+np.sin(a)*v[:,None])
def blobs(p,r,n=9,b=6,seed=0):
 p=A(p).reshape(-1,3)
 u=np.linspace(-1.565,1.565,b)[:,None];a=tau*np.arange(n)/n
 d=xyz(np.cos(u)*np.cos(a),np.cos(u)*np.sin(a),np.sin(u))
 t=np.arange(len(p))[:,None,None]+seed
 w=1+.09*np.sin(a*3+t*3)*np.cos(u*2+t)+.045*np.cos(5*a+t+u*4)
 return p[:,None,None]+d*w[:,:,:,None]*np.broadcast_to(r,p.shape)[:,None,None]
from threading import local
from types import SimpleNamespace
_face_cache=local()
def joined_faces(key,p,f):
 # A strong reference to each input prevents address reuse. In-place
 # topology edits are forbidden. One entry per material on this lane.
 cache=vars(_face_cache)
 sizes=tuple(map(len,p))
 old=cache.get(key)
 if old and old[0]==sizes and all(x is y for x,y in zip(f,old[1])):
  return old[2]
 tri=np.concatenate([a+int(b) for a,b in zip(f,np.cumsum((0,)+sizes[:-1]))])
 cache[key]=(sizes,f,tri)
 return tri

@lru_cache(64)
def split_owner(raw):
 # Stable lot membership across the three onion panels and subsequent
 # exposures. Do not retain positions, contacts or surface temperatures.
 owner=np.frombuffer(raw,dtype=np.int64)
 return tuple((str(g+1),at) for g in range(-1,4) if len(at:=np.flatnonzero(owner==g)))

@lru_cache(128)
def solid_ids(n,code):
 return np.full(n,code,'i')

class Batch:
 def __init__(self):self.groups={}
 def add(self,name,q,c,temp,id,closed=True,faces=None):
  p,f=mesh(q,closed) if faces is None else (q,faces)
  if len(p)==0:return
  cb=np.broadcast_to(np.asarray(c).reshape(-1,3),p.shape)
  t=np.broadcast_to(np.asarray(temp).reshape(-1),len(p))
  ids=np.broadcast_to(np.asarray(id).reshape(-1),len(p))
  self.groups.setdefault(name,[]).append((p,f,cb,t,ids))
 def carried(self,key,q,c,temp,ids,owner):
  # Each moving portion gets its own ray-tracing geometry. Preserve every
  # vertex and all material coordinates, including the free pan residue.
  if owner is None:return self.add(key,q,c,temp,ids)
  n=len(q)
  assert owner.dtype==np.int64 and q.shape==c.shape and temp.size==q.size//3
  heat=temp.reshape(n,-1)
  for suffix,which in split_owner(owner.tobytes()):
   points,faces=mesh(q[which])
   row=(points,faces,c[which].reshape(-1,3),heat[which].reshape(-1),solid_ids(len(points),ids))
   self.groups.setdefault(key+'__lot'+suffix,[]).append(row)
 def done(self):
  for key,rows in self.groups.items():
   if len(rows)==1 and key.startswith(('chestnut__','leaves','film__coating__','pasta__')):
    yield (key,*rows[0])
    continue
   p,f,c,t,i=zip(*rows)
   if len(p)==1:
    tri=f[0]
   else:
    tri=joined_faces(key,p,f)
   def join(arr,dtype):
    if len(arr)==1:return np.ascontiguousarray(arr[0],dtype)
    return np.ascontiguousarray(np.concatenate(arr,dtype=dtype,casting='unsafe'))
   tint=join(c,'f')
   # Never alter the source vertex primvar or a previous exposure.
   if len(rows)>1: np.clip(tint,.001,.999,out=tint)
   elif not key.startswith('pasta__'): tint=np.clip(tint,.001,.999)
   yield key,join(p,'f'),np.ascontiguousarray(tri,'i'),tint,join(t,'f'),join(i,'i')
 def use(self,rows):
  for name,p,f,c,t,i in rows:self.groups.setdefault(name,[]).append((p,f,c,t,i))
def crock(b,o,r,h,c,id,metal=False,base=.008):
 # Surface contacts run from outer foot through rim to inner base.
 d=.002 if metal else .0045
 b.add('alloy' if metal else 'glaze',turn(o,[(.0001,-base),(r*.68,-base),(r*.74,-base+.001),
   (r*.82,-base+.004),(r*.91,.006),(r*.97,h*.55),(r,h-.002),(r,h),(r-.001,h+.001),
   (r-d,h+.0006),(r-d-.0008,h-.002),(r*.96-d,h*.55),(r*.9-d,.009),
   (r*.84-d,.002),(r*.76-d,0),(.0001,0)],84),c,21.,id)
def fixed(s,b):
 for i,bo in enumerate(BOWLS):
  crock(b,bo,.125,.043,A([.045,.049,.052])*(.85+.08*i),20+i,base=.012)
  b.add('glaze',turn(bo,[(.124,.042),(.1246,.0434),(.122,.0441)],100),[.148,.136,.11],21.,20+i)
 crock(b,SIDE,.123,.020,porcelain,24,base=.0104)
 crock(b,LEAVES,.142,.052,[.25,.36,.27],25,base=.011)
 for i,(o,r,d) in enumerate(((BOARD,.127,.018),(TRAY,.111,.014))):
  x,y=r,.107
  p=[]
  for u in range(4):
   a=(np.arange(9)/8+u)*pi/2
   p.extend(xyz((x-.012)*np.sign(cos(u*pi/2+.78))+.012*np.cos(a),
        (y-.012)*np.sign(sin(u*pi/2+.78))+.012*np.sin(a),0))
  q=A([A(p)*[k,k,1]+h*Z for k,h in ((.001,-d),(.99,-d),(1,-d+.003),(1,-.003),(.987,0),(.001,0))])
  b.add('wood',q+o,oak if i==0 else [.53,.42,.26],21.,26+i)
 # Measuring jug on grate and valve tube
 pos=s.sources['reserve']
 crock(b,pos,.053,.024,charcoal,28,True,base=.0165)
 l=[POT+A([-.087,.030,.013]),POT+A([-.087,.030,.17]),POT+A([-.088,.045,.178]),pos+A([.0,-.07,.17]),pos+A([0.,0.,.137]),pos+A([0.,0.,.113])]
 b.add('alloy',tube(l,.004),steel,21.,29)
@lru_cache(1)
def paddle_shell():
 # carved wood scoop, edge lamination and handle
 u=np.linspace(0,1,40)[:,None];a=np.arange(22)*tau/22
 v=.001+.023*np.sin(pi*u)**.65*(1-u*.19)
 q=xyz((u-.5)*.084,v*np.cos(a),.004*np.sin(a)*np.sin(u*pi)**.4+.006*(np.cos(a)**2+u))
 col=A([.52,.24,.076])*(1+.07*np.sin(a*6+u*15)+.039*np.sin(28*a+2*u))[:,:,None]
 return q,col
def paddle(b,p,t):
 q,col=paddle_shell()
 b.add('wood',p+q,col,t,31)
 b.add('wood',tube(p+A([[-.030,0,.003],[-.049,0,.018],[-.088,.004,.085],[-.16,.012,.20],[-.17,.012,.214],[-.17,.012,.215]]),[.010,.009,.007,.011,.009,.001],20),oak,21.,32)
from .ribbon_surface import forks as serving_fork, noodles as ribbons
def cap_section(s):
 # Each fruit is cut on four y planes. The dome, annular gill field and
 # fibrous shaft are clipped at the same coordinates on both sides.
 b=Batch()
 for i in range(60):
  k=i//5;r=s.r[k];lo,hi=(i%5)*.4-1,(i%5+1)*.4-1
  # Stable parent-specific maturity, veil, and count of full lamellae.
  maturity=.5+.5*sin(1.86*k+.73)
  count=38+(k*17)%29
  def gills(y,x):
   a=np.arctan2(x,y);rho=np.hypot(x,y)
   phase=count*a+1.4*np.sin(5*a+k)+rho*(.7+1.5*maturity)+k
   return np.sin(phase)*.73+.27*np.sin(2*phase+.8*k)
  def add(q,col,part,closed=False):
   u=q.copy()
   u[...,1]-=(hi+lo)/2
   u[...,0]*=(1+.044*np.sin(3*q[...,1]+k))*(1+.075*cos(k*2.31))
   u[...,2]+=q[...,0]*.037*np.cos(k)+.018*np.sin(q[...,0]*4+k)*np.cos(q[...,1]*4)
   u[...,2]*=.93+.059*cos(k*1.7)
   u*=r
   u[...,2]+=r*.88*(.93+.059*cos(k*1.7))-.020
   b.add('mushroom',u,col,21.,1000+i*10+part,closed)
  def section(y,x):
   a=np.sqrt(np.maximum(0,1-x*x-y*y))
   rho=np.hypot(x,y)
   return (.058+(.795+.133*maturity)*a**(.80+.17*maturity),
           .047-(.12+.115*maturity)*a-(.049+.017*sin(k))*np.cos(16*rho+.35*sin(k)))
  y=np.linspace(lo,hi,9)[:,None];x=np.sqrt(np.maximum(0,1-y*y))*np.sin(np.linspace(-pi/2,pi/2,29))
  top,under=section(y,x)
  mottled=.82+.14*np.cos(7*x+11*y+k)*np.sin(4*x-2*y)+.1*np.sin(39*x+7*k)*np.cos(38*y)+.065*np.sin(95*x-52*y)
  add(xyz(x,y,top),mottled[...,None]*A([.32,.127,.052]),0)
  # Ribbed underside. Sample the same radial fields along the exposed
  # section below, with shorter secondary lamellae near the margin.
  gy=np.linspace(lo,hi,17)[:,None]
  gx=np.sqrt(np.maximum(0,1-gy**2))*np.sin(np.linspace(-pi/2,pi/2,57))
  lam=gills(gy,gx)
  depth=.014+.021*maturity
  add(xyz(gx,gy,section(gy,gx)[1]+depth*lam),
      (.94-.31*maturity+.37*lam)[...,None]*A([.30,.126,.084]),2)
  for e in [-1,1]:
   edge=xyz(x[:,0 if e<0 else -1],y[:,0],under[:,0 if e<0 else -1])
   add(np.stack([edge,edge+[0,0,.065]],1),[.36,.14,.06],0)
  for edge in (lo,hi):
   if abs(edge)>.999:continue
   xx=np.sqrt(1-edge**2)*np.linspace(-1,1,27)
   to,bot=section(edge,xx)
   u=np.linspace(0,1,10)[:,None]
   zz=bot+(to-bot)*u
   grain=.96+.08*np.sin(39*xx+k)*np.cos(37*zz)+.03*np.cos(81*xx+zz*19)
   pores=np.maximum(0,np.cos(26*xx+edge*9)*np.cos(32*zz+k)-.51)
   flesh=A([.83,.683,.495])*(grain-.65*pores)[...,None]
   flesh[0]*=[.33,.25,.23];flesh[-1]*=[.58,.38,.27]
   add(xyz(xx,edge+.006*pores,zz),flesh,1)
   # individual dark gill openings running into the stem shoulder
   xx=np.sqrt(1-edge**2)*np.linspace(-1,1,99)
   bot=section(edge,xx)[1];rib=gills(edge,xx)
   length=(.032+.061*maturity)*(1-abs(xx)**6)*(.93+.21*rib)
   lam_z=bot+.015-length*np.linspace(0,1,5)[:,None]
   band=(.98-.37*maturity+.33*rib)*np.linspace(.83,1.07,5)[:,None]
   add(xyz(xx,edge,lam_z),band[...,None]*A([.268,.108,.052]),2)
  if hi>-.39 and lo<.39:
   z=np.linspace(-.88,-.054,14)[:,None]
   radius=.298+.037*sin(k*2.4)+.048*np.cos(z*6+k*.22)+.11*np.exp(-((z+.106)*13)**2)
   yl=np.clip(lo,-radius,radius);yr=np.clip(hi,-radius,radius)
   a=np.arcsin(yl/radius);d=np.arcsin(yr/radius)
   j=np.linspace(0,1,15)
   ang=np.concatenate([a+(d-a)*j,pi-d+(d-a)*j],1)
   x=radius*np.cos(ang)+.047*(z+.1)*sin(k);y=radius*np.sin(ang)
   grain=1+.16*np.sin(ang*15+z*2+k)+.055*np.cos(ang*37-z*3)
   color=A([.71,.54,.376])*grain[...,None];color[-3:]*=.69
   add(xyz(x,y,z),color,3,True)
   for j in [0,14]:
    add(xyz(np.linspace(x[:,j],x[:,29-j],8).T,y[:,j:j+1],z),[.85,.73,.51],4)
   p=xyz(x[0],y[0],-.88)
   add(np.stack([p,p.mean(0)+.01*(p-p.mean(0))]),[.49,.32,.18],4,True)
 return next(b.done())[1:]
from .geometry import points as mushroom_points,color as mushroom_color

def mushrooms(s,b):
 # Only the ordered mesh lane accesses this cache. The solver uses
 # its own float64 cut vertices and never consumes the display arrays.
 if not hasattr(s,'visual_cache'):s.visual_cache={}
 cache=s.visual_cache
 knife=s.knife if s.label=='cut' and not s.split else None
 pose=(s.mp.tobytes(),s.yaw.tobytes(),s.rot.tobytes(),s.m.tobytes(),s.bind,knife)
 if cache.get('pose')!=pose:
  p,_,_=mushroom_points(s,display=knife is None)
  if knife is not None:
   p[:,2]-=np.minimum(.001,np.maximum(0.,p[:,2]-BOARD[2]-knife)*.16)
  cache.update(pose=pose,positions=p.astype('f',copy=False))
 p=cache['positions']
 _,f,_,_,ids=s.geo
 state=(s.m.tobytes(),s.brown.tobytes(),s.soft.tobytes(),s.group.tobytes(),
        s.filled.tobytes(),s.plateTemps.tobytes(),s.ts.tobytes(),s.tc.tobytes(),
        s.bind,min(1.,s.cover/510),s.metal)
 if cache.get('state')!=state:cache.update(state=state,pigments=mushroom_color(s))
 color,temp=cache['pigments']
 # Each independent cut remains a single attached cap/gills/stem mesh.
 # Local triangle indices never depend on slicing, rotation or cooking.
 if not hasattr(s,'panels'):
  spans=s.basis[1]
  breaks=np.searchsorted(f[:,0],spans)
  s.panels=tuple((int(lo),int(hi),np.ascontiguousarray(f[a:d]-int(lo),'i'))
                 for lo,hi,a,d in zip(spans,spans[1:],breaks,breaks[1:]))
  assert sum(len(face) for _,_,face in s.panels)==len(f)
  assert all(face.min()>=0 and face.max()<hi-lo for lo,hi,face in s.panels)
 # Keep one set of immutable slice views until its backing field changes.
 def slices(name,values):
  old=cache.get(name)
  if old is None or old[0] is not values:
   old=cache[name]=(values,tuple(values[lo:hi] for lo,hi,_ in s.panels))
  return old[1]
 positions=slices('xyz_views',p);pigments=slices('rgb_views',color)
 heat=slices('thermal_views',temp);parts=slices('id_views',ids)
 for j,(_,_,face) in enumerate(s.panels):
  b.groups['chestnut__slice%02d'%j]=[(positions[j],face,pigments[j],heat[j],parts[j])]
 if s.slide<=.01:
  for p,f in blades(s.r.tobytes(),s.parents.tobytes()):
   b.add('alloy',p+[s.slide,0,s.knife],steel,21.,30,faces=f)
@lru_cache(1)
def blades(r,parents):
 r=np.frombuffer(r);parents=np.frombuffer(parents).reshape(12,3)
 q=xyz(np.linspace(-.024,.024,2)[:,None],A([-.00048,0,.00048,.00048,-.00048]),A([.003,0,.003,.012,.012]))
 centres=[parents[j]+[0,l*r[j],0] for row in range(3) for l in (-.6,-.2,.2,.6) for j in range(4*row,4*row+4)]
 p=A(centres)[:,None,None,:]+q
 return [(p.reshape(-1,3),(grid(2,5)[None]+10*np.arange(48,dtype='i')[:,None,None]).reshape(-1,3))]
@lru_cache(1)
def leaf_mesh():
 # Store laminae in the grip frame. All leaves share the same measured
 # translation. Keep the original world-space precision until USD packing.
 b=Batch()
 salad(b)
 key,_,f,c,t,i=next(b.done())
 return key,np.concatenate([r[0] for r in b.groups[key]]),f,c,t,i
@lru_cache(2)
def leaves(position):
 key,p,f,c,t,i=leaf_mesh()
 return [(key,(p+position).astype('f'),f,c,t,i)]
def salad(b):
 # Mixed baby leaves, 40 individual laminae in the 100 g grasp.
 # The folds, ribs and margin shape are anchored to the leaf midrib.
 rng=np.random.default_rng(18)
 u=np.linspace(0.,1.,37)[:,None]
 v=np.linspace(-1,1,23)
 for j in range(40):
  kind=j%5
  burg=kind==0
  wide=kind in (0,2,4)
  length=rng.uniform(.066,.103)
  w=rng.uniform(.021,.035) if wide else rng.uniform(.014,.023)
  az=2.39996*j+rng.uniform(-.17,.17)
  dist=rng.uniform(.044,.065)*(1.-j/46.)**.40
  off=A([dist*cos(az),dist*sin(az),.001+.00091*j])
  az+=rng.uniform(-1.05,1.05)
  phase=rng.uniform(0,tau)
  arch=np.maximum(0,np.sin(pi*u))**(.57 if wide else .86)
  blade=arch*(.62+.54*u)
  wavy=np.sin((31 if wide else 20)*u+phase+2.5*v)
  frill=.17 if burg else .11 if wide else .038
  y=w*blade*v*(1+frill*wavy+.5*frill*np.sin(u*67+v*3+phase))
  x=length*(u-.52)+.004*np.sin(pi*u+phase)+.0016*np.sin(v*4+u*6)
  rib=np.exp(-(v/.094)**2)
  branch=np.exp(-50*np.sin(17*u-3.4*abs(v)+.1*phase)**2)*(1-abs(v)**2)
  fine=np.cos(75*u+21*v+phase)*np.cos(31*v+16*u)
  tilt=rng.uniform(.005,.023)
  z=tilt*u+arch*(.004+.007*np.sin(5*u+phase))
  z=z+blade*(.014*v*v+.004*v*np.sin(11*u+phase)+.028*frill*v**2*wavy+
              .0011*rib+.00045*branch+.00026*fine)
  z-=min(0,z.min())
  leaf=xyz(x*cos(az)-y*sin(az),x*sin(az)+y*cos(az),z)+off
  base=A([[.121,.008,.025],[.032,.157,.009],[.309,.509,.066],
          [.056,.247,.014],[.155,.395,.025]])[kind]*rng.uniform(.78,1.12)
  body=(.93+.11*np.sin(12*u+v*4+phase)+.19*wavy+.08*fine+.17*v**4)
  vein=(.54*rib+.29*branch)*(.9-.6*u)
  col=base*body[:,:,None]+vein[:,:,None]*([.32,.085,.08] if burg else [.52,.55,.155])
  b.add('leaves',leaf,col,21.,3000+j,False)
  b.add('leaves',tube(leaf[:12,11,:],np.linspace(.00138,.00038,12),7),
        [.26,.059,.062] if burg else [.42,.57,.165],21.,3000+j)
@lru_cache(2)
def basket(position):
 from types import SimpleNamespace
 s=SimpleNamespace(col=A(position),water=21.)
 b=Batch()
 # Open mesh colander
 for h in [0,.008,.048,.091,.116]:
  b.add('alloy',turn(s.col,[(.123,h),(.125,h+.001),(.125,h+.003),(.122,h+.003)]),steel,s.water,5)
 for j in range(0,45):
  a=j*pi/45
  b.add('alloy',tube(s.col+xyz(np.cos(a)*A([-.124,-.123,-.115,.115,.123,.124]),np.sin(a)*A([-.124,-.123,-.115,.115,.123,.124]),[.117,.008,0,0,.008,.117]),.00084,6),steel,s.water,5)
 return list(b.done())
@lru_cache(1)
def cookware():
 o=PAN
 pan=turn(o,[(.0001,-.0085),(.115,-.0085),(.124,-.006),(.133,.005),(.151,.057),(.151,.064),(.15,.065),(.148,.065),(.147,.062),(.143,.049),(.135,.021),(.125,.006),(.113,0),(.001,0)],112)
 rad=np.linalg.norm(pan[:,:,:2]-o[:2],axis=2)
 factor=.18*(rad/.15)**2+.42*np.maximum(0,pan[:,:,2]-o[2])/.07
 rim=turn(o,[(.150,.064),(.150,.0652),(.148,.0652)])
 handle=tube(o+A([[-.147,0,.042],[-.167,0,.050],[-.204,0,.064],[-.307,0,.082],[-.336,0,.087],[-.346,0,.087]]),[.009,.012,.012,.016,.014,.002],19)
 pot=turn(POT,[(.001,-.0095),(.128,-.0095),(.136,.0),(.136,.139),(.139,.141),(.139,.144),(.133,.144),(.132,.141),(.132,.006),(.124,0),(.001,0)],110)
 ears=[tube(POT+xyz(k*A([.134,.161,.168,.168,.161,.134]),[-.038,-.038,-.028,.028,.038,.038],.108),.006) for k in (-1,1)]
 return pan,factor,rim,handle,pot,ears
@lru_cache(1)
def polar():
 rt=np.linspace(.002,1,29)[:,None]
 a=tau*np.arange(100)/100
 return rt,np.cos(a),np.sin(a),a*5+rt*7,17*a+rt*17,rt**30,rt**3
def pools(s,b):
 P=s.pan
 pan,factor,rim,handle,pot,ears=cookware()
 b.add('iron',pan,[.024,.021,.02],s.metal-(s.metal-21)*factor,2)
 b.add('alloy',rim,steel,s.metal*.65+7.35,2)
 b.add('iron',handle,charcoal,26.,3)
 b.add('alloy',pot,steel,s.water,4)
 for ear in ears:b.add('alloy',ear,steel,21+.31*(s.water-21),4)
 for key,p,f,c,t,i in basket(tuple(s.col)):
  b.add(key,p,c,s.water,i,faces=f)
 # Cooking surface integrated by volume, moisture and flow.
 for pot in (False,True):
  amt=(s.aqua+s.absorb*.82*s.immersed+222*s.immersed) if pot else s.liquid()-s.cover
  if amt<.15:continue
  c=s.water if pot else s.sauce
  o=POT if pot else PAN
  r=.131 if pot else min(.125,.027+.015*sqrt(amt))
  h=amt*1e-6/(pi*r*r)
  if pot:h+=.0002
  rt,ca,sa,w1,w2,h30,h3=polar()
  ripple=.68*np.cos(w1+s.t*11)+.45*np.sin(w2+s.t*15)
  boil=min(1.,s.bubble*5) if pot else min(1.,s.evap*5+s.wet*.14+s.flow*.004)
  r0=rt*r*(1+(.0006 if pot else .026)*ripple)
  z=h+.0013*h30+min(.002,h*.31)*ripple*(.17+boil+s.shear*.45)*rt
  T=c-(c-21)*(.033*h3+.008*ripple*rt)
  white=min(1.,P['double_cream']/145)
  oil=min(1.,(P['dry_white_wine']+s.juice)/47)
  col=A([.26,.245,.20]) if pot else ((1-oil)*A([.27,.164,.034])+oil*A([.28,.081,.021]))*(1-white)+white*A([.778,.567,.323])
  b.add('water' if pot else 'film',o+xyz(r0*ca,r0*sa,z),col*(1+.057*ripple)[:,:,None],T,6 if pot else 7)
  rng=np.random.default_rng((211 if pot else 609))
  a=rng.uniform(0,tau,185);d=rng.uniform(0,r*.96,185)
  rad=(.00034+.0033*boil*rng.random(185))*(.67+.33*np.sin(a*6+s.t*25))
  if boil>0:
   pos=o+xyz(d*np.cos(a),d*np.sin(a),h)
   b.add('foam',blobs(pos,rad[:,None]*[1,1,.82],6,4),col*1.29,c-.3,8 if pot else 9)
 if s.label in ('draw100','lift_colander'):
  if s.label=='draw100' and s.flow>0:
   o=s.sources['reserve']
   z=np.linspace(.113,s.fill_level,19)
   radius=np.sqrt(s.flow*1e-6/(pi*np.sqrt(.95**2+19.62*(.113-z))))
   b.add('water',tube(o+xyz(0,0,z),radius,14),[.47,.436,.31],s.water,10)
  if s.label=='lift_colander' and s.flow>0 and s.col[2]>POT[2]+.045:
   rng=np.random.default_rng(93)
   b.add('water',blobs(xyz(*rng.uniform(-.073,.073,(2,210)),rng.uniform(POT[2]+.034,s.col[2],210)-POT[2])+POT,[.001,.001,.006],6,4),[.47,.436,.31],s.water,10)
@lru_cache(48)
def container(k,j,position,t,angle,stock,issued,density):
  # Only the source vessel and its remaining contents. A changed pose,
  # level, temperature or tilt builds a new set of material coordinates.
  from .vessels import sizes,pitcher
  b=Batch()
  o=np.asarray(position)
  s=SimpleNamespace(stock={k:stock},issued={k:issued},density={k:density},tool=k,tilt=angle)
  if k in sizes:
   pitcher(s,b,k,j,o,t)
   return b.groups
  r=dict(parmesan=.051,onion=.047,lemon=.046).get(k,.028)
  h=dict(parmesan=.075,onion=.051,lemon=.035).get(k,.039)
  z=s.stock[k]/(1e6*pi*(r-.005)**2*s.density.get(k,1.))
  crock(b,o,r,h,[.58,.534,.456],40+j,base=.006)
  if k in ('garlic_clove','parmesan','lemon'):
   q=o+xyz(np.linspace(-r,.067,11)[:,None],[-.010,.010,.009,-.009],[-.006,-.006,-.003,-.003])
   b.add('alloy',q,steel,t,60+j)
   if k=='garlic_clove':
    b.add('alloy',turn(o,[(.017,h*s.stock[k]/5+.01),(.017,.064),(.014,.067)]),steel,21.,61)
   else:
    b.add('alloy',blobs(o+xyz(np.tile(np.arange(5)*.006- .012,4),np.repeat(np.arange(4)*.004-.006,5),-.006),[.0017,.001,.0009],6,4),[.31,.30,.28],t,60+j)
  if s.stock[k]<1e-6:return b.groups
  if k in ('lemon','garlic_clove','butter'):
   rad={'lemon':[.038,.031,.031],'garlic_clove':[.012,.009,.009],'butter':[.018,.014,.013]}[k]
   r0=A(rad)*(s.stock[k]/s.issued[k])**(1/3)
   fruit=blobs(o+Z*r0[2],r0,38,20)
   v=(fruit-o-Z*r0[2])/r0
   if k=='lemon':
    fruit[...,0]+=.004*v[...,0]**7
    stipple=.93+.09*np.cos(v[...,0]*61)*np.sin(v[...,1]*77)
    b.add('doses',fruit,stipple[...,None]*colors[k],t,80+j)
    b.add('herbs',blobs(o+Z*r0[2]-[r0[0]+.002,0,0],[.003,.004,.004]),[.24,.28,.049],t,80+j)
   elif k=='butter':
    b.add('doses',o+Z*r0[2]+np.sign(v)*np.abs(v)**.32*r0,colors[k],t,80+j)
   else:
    fruit[...,1]+=.005*v[...,0]**2
    fruit[...,2]+=.004*v[...,0]
    b.add('doses',fruit,colors[k],t,80+j)
  else:
   b.add('water' if k in ['olive_oil','dry_white_wine','reserve'] else 'doses',turn(o,[(.0001,0),(r-.008,0),(r-.004,z),(.0001,z)]),colors[k],t,80+j)
   if k in ('onion','parmesan','parsley'):
    rng=np.random.default_rng(j+18);a=rng.uniform(0,tau,125);d=(r-.006)*np.sqrt(rng.random(125))
    rad={'parsley':[.004,.002,.001],'parmesan':[.006,.001,.001],'onion':[.0037,.0035,.0033]}[k]
    q=blobs(o+xyz(d*np.cos(a),d*np.sin(a),z+.0015*np.cos(14*a)),rad*rng.uniform(.62,1.28,(125,3)),7,5,j)
    if k=='onion':
     base=q.mean(axis=(1,2),keepdims=True)
     q=base+np.sign(q-base)*np.abs((q-base)/rad)**.48*rad
    b.add('doses',q,A(colors[k])*rng.uniform(.74,1.12,(125,1,1,1))*np.ones_like(q),t,80+j)
  return b.groups
@lru_cache(3)
def onion_shape(count,bind,code):
    rng=np.random.default_rng(521+code)
    tint=rng.uniform(.77,1.13,(count,1,1,1))
    grain=None
    corner=np.array([[1,.72],[.72,1],[-.72,1],[-1,.72],[-1,-.72],[-.72,-1],[.72,-1],[1,-.72]])
    w=A([.84,.96,1.,1.,.96,.84])[:,None,None]
    xy=w*corner*rng.uniform(.935,1,(count,1,8,2))
    z=np.broadcast_to(np.asarray([-1.,-.92,-.64,.64,.92,1.])[None,:,None,None],xy.shape[:-1]+(1,))
    if bind>0:
     # Different radial cuts slump and twist in the warm film. Keep
     # opposed faces and all eight margins within the solved dice.
     ang=rng.uniform(-1.16,1.16,(count,1,1))+z[...,0]*rng.uniform(-.19,.19,(count,1,1))
     phase=rng.uniform(-pi,pi,(count,1,1))
     ax,ay=xy.transpose(3,0,1,2)
     bevel=(1-.12*abs(z[...,0])**3)*rng.uniform(.82,1.04,(count,1,8))
     bend=xyz(ax*np.cos(ang)-ay*np.sin(ang),ax*np.sin(ang)+ay*np.cos(ang),z[...,0])[...,:2]
     bend=bevel[...,None]*bend
     bend/=np.max(abs(bend),axis=(1,2),keepdims=True)
     xy+=(bend-xy)*bind
     grain=.5+.5*np.sin(4.3*ax+2.7*ay+phase)
     z=z*(1-bind*.18*grain[...,None]*abs(z)**2)
     tint=tint*(1+bind*(.19*np.cos(phase)+.086*np.sin(phase*4.1))[...,None])
    return np.concatenate((xy,z),-1),grain,tint
def doses(s,b):
 from .vessels import jets,sizes
 jets(s,b)
 for j,k in enumerate(names+['reserve']+(['tap'] if s.tool=='tap' else [])):
  o=s.hand if k==s.tool else s.sources[k]
  t=s.cold.get(k,s.jug if k=='reserve' else 21.)
  parts=container(k,j,tuple(o),t,s.tilt if k==s.tool else 0.,
                  s.stock[k],s.issued.get(k),s.density.get(k,1.))
  for key,rows in parts.items():b.groups.setdefault(key,[]).extend(rows)
 for k,g,t,p,v,j in s.air:
  if k in sizes:continue
  r=(g/4.18e6)**(1/3)
  b.add('flux',blobs(p,r*A([.73,.79,1.53]),8,5,j),colors[k],t,4000+j)
 # Solid inclusions keep the same geometry, identity and parent packet
 # across impact, shear pickup, transport and release.
 from .seating import solids,dice
 for k in solids:
  code=120+names.index(k);which=None
  if s.food is None and k=='onion' and len(s.bed.x):
   p=s.bed.x;rad=s.bed.axes(s)
   temp=np.full(len(p),s.sauce)
  elif s.food is None:
   rows=[r for r in s.debris if r[1]==k]
   if not rows:continue
   p,rad,_,_=dice(s,k,rows)
   temp=np.full(len(p),s.sauce)
  else:
   mask=s.food.lot==code
   if not mask.any():continue
   p=s.food.x[mask];rad=s.food.r[mask]
   which=s.food.site[mask]//(24*33)
   temp=np.where((which>=0)&s.filled[which],s.plateTemps[which],s.sauce)
  if k!='onion':
   rng=np.random.default_rng(521+code)
   tint=rng.uniform(.77,1.13,(len(p),1,1,1))
  if k=='parsley':
   a=tau*np.arange(14)/14
   phase=rng.uniform(0,tau,(len(p),1))
   r=(1.+.21*np.cos(5*a+phase)+.07*np.cos(8*a-phase))
   x=r*rad[:,0:1]*np.cos(a);y=r*rad[:,1:2]*np.sin(a)
   edge=xyz(x*np.cos(phase)-y*np.sin(phase),y*np.cos(phase)+x*np.sin(phase),
            .52*rad[:,2:3]*np.cos(a*3+phase))
   piece=p[:,None,None]+np.stack([.02*edge-rad[:,None,2:3]*Z,edge,
                                      .02*edge+rad[:,None,2:3]*Z],1)
   c=tint*A([.032,.181,.007])*(1+.19*np.cos(phase+a))[:,None,:,None]
   b.carried('herbs',piece,np.broadcast_to(c,piece.shape),np.repeat(temp,42),code,which)
  else:
   col=A(colors[k])
   if k=='onion':
    col=col*(1-.68*s.onion)+A([.14,.074,.021])*s.onion
    col=col*(1-.52*s.bind)+A([.95,.698,.391])*.52*s.bind
   if k!='onion':q=blobs(p,rad,8,6)
   if k=='onion':
    # Bevelled cut faces strictly inside the contact bounds. Opposed
    # flat tops and bottoms carry the normal load, rounded edges vary.
    from .geometry import bevels
    offsets,grain,tint=onion_shape(len(p),s.bind,code)
    for plate,face_col in bevels(p,rad,offsets,tint*col,grain):
     b.carried('film' if s.inpan else 'doses',plate,face_col,np.repeat(temp,plate.shape[1]*8),code,which)
    continue
   b.carried('film' if s.inpan else 'doses',q,np.broadcast_to(tint*col,q.shape),np.repeat(temp,48),code,which)
 # Dissolved ingredients are included in the liquid and adhered film.
 for k,frac in [('butter',1-s.butter),('parmesan',1-s.cheese)]:
  a=[e for e in s.debris if e[1]==k]
  if not a or frac<.015:continue
  p=A([e[0] for e in a]);rng=np.random.default_rng(521)
  g=sum(e[3] for e in a)*frac
  scale=(g/len(p)/3.8e6)**(1/3)
  rad=rng.uniform(.74,1.18,(len(p),3))*scale*A([1.25,.94,.86])
  p[:,2]=PAN[2]+rad[:,2]+rng.uniform(0,.004,len(p))
  if k=='parmesan':p[:,2]+=min(.026,s.liquid()/51000)+.006*s.mush
  b.add('doses',blobs(p,rad,6,5),colors[k],s.sauce,120+names.index(k))
def batch_of(fn,s):
 b=Batch()
 fn(s,b)
 return b
def frame(s,static=False,workers=None):
 b=Batch()
 if static:
  fixed(s,b);return list(b.done())
 if workers:
  caps=workers.submit(batch_of,mushrooms,s)
  pasta=workers.submit(batch_of,ribbons,s)
 paddle(b,s.driver.p,21.+.34*(s.sauce-21))
 serving_fork(s,b)
 pools(s,b)
 if workers:
  # Stable merge order is independent of thread completion order.
  remainder=batch_of(doses,s)
  for piece in [caps.result(),pasta.result()]:
   for name,rows in piece.groups.items():b.groups.setdefault(name,[]).extend(rows)
  b.use(leaves(tuple(s.leaf)))
  for name,rows in remainder.groups.items():b.groups.setdefault(name,[]).extend(rows)
 else:
  mushrooms(s,b);ribbons(s,b);b.use(leaves(tuple(s.leaf)));doses(s,b)
 return list(b.done())
