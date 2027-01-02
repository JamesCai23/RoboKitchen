"""Render and radiometer geometry share one vertex stream. Lengths in metres."""
from .model import *
from .film import field,renderer,grains,kernel_topology,wet_faces,dish_depth,dish_mesh
from functools import lru_cache
from collections import defaultdict
from threading import local as thread_local
PALETTE=np.array([[.68,.37,.027],[.91,.84,.57],[.99,.94,.79],[.89,.72,.33],[.88,.74,.51],[.62,.026,.008],[.69,.384,.068],[.97,.8,.45],[.95,.89,.69],[.063,.26,.01],[.042,.017,.008]])
clay=[.84,.765,.63]; steel=[.47,.48,.50];charcoal=[.052,.052,.058];blue=[.032,.109,.165]
enum={'iron':(.31,.51),'chrome':(.23,.87),'glaze':(.24,.07),'ceramic':(.31,.015),'wood':(.42,0.),'grain':(.185,0.),'sauce':(.137,.01),'green':(.31,0.),'fruit':(.149,0.),'dry':(.48,0.),'wet':(.13,.04)}
enum.update(reduction=(.155,0.),pearl=(.188,0.),stoneware=(.29,.01))
# Keep the high-density surfaces disjoint. Moving a grain in the pan
# must not reindex both served bowls or rebuild their topology.
separate={k+'_'+str(j):k for j in (1,2) for k in ('pearl','reduction')}
labels={1:'induction',2:'panel',3:'hob controls',4:'saucepan',5:'rim',6:'handles',7:'bowlA',8:'bowlB',9:'graduated well',10:'stock',11:'worktop'}
for k,n in enumerate(('oil','onion','salt','garlic','rice','tomato','jug','wood','rasp','cream','basil','pepper','ladle','scoop')):
 labels[20+k]=n+' carrier';labels[40+k]=n+' contents'
for j,n in enumerate(('pan','A','B')):
 for l,kind in enumerate(('film','grain','onion','skin','flesh','seed','basil','cheese','seasoning','bubbles')):
  labels[60+10*j+l]=n+' '+kind
for i,n in enumerate(names+['risotto']):labels[100+i]=n+' falling'
@lru_cache(None)
def strip(m,n):
 i=np.arange((m-1)*n);k=(i//n)*n+(i+1)%n
 return np.concatenate([np.stack([i,k,i+n],1),np.stack([i+n,k,k+n],1)]).astype('i')
def rings(pr,n=72):
 p=np.asarray(pr);u=np.arange(n)*2*pi/n;x=p[:,0,None]*np.cos(u);y=p[:,0,None]*np.sin(u)
 return np.stack([x,y,np.broadcast_to(p[:,1,None],x.shape)],-1)
class Scene:
 def __init__(self,vessel=0):
  self.groups=defaultdict(list);self.reset();self.grains=grains[vessel]
  self.surface=None
 def reset(self):self.o=np.zeros(3);self.r=np.eye(3)
 def add(self,mat,tag,points,f,c,t):
  xyz=points.reshape(-1,3)
  col=np.broadcast_to(np.asarray(c).reshape(-1,3),xyz.shape)
  th=np.broadcast_to(np.asarray(t).reshape(-1),len(xyz))
  # Compact only unused grid vertices. Every live triangle, even at
  # a barely wetted edge, stays in its original order and resolution.
  if mat=='reduction' and len(xyz)>5000 and len(f)<1.35*len(xyz):
   used=np.zeros(len(xyz),bool);used[f]=True
   reindex=np.cumsum(used,dtype=np.int32)-1
   f=reindex[f];ix=np.flatnonzero(used)
   xyz=xyz[ix];col=col[ix];th=th[ix]
  a=xyz@self.r.T+self.o
  self.groups[mat].append((a,f,col,th,np.full(len(a),tag,'i')))
 def lathe(self,mat,tag,profile,c,t,n=72,warp=None):
  v=rings(profile,n)
  if warp is not None:warp(v)
  self.add(mat,tag,v,strip(len(profile),n),c,t)
 def tube(self,mat,tag,p,width,c,t,n=12,flat=1):
  p=np.array(p);axis=np.gradient(p,axis=0);axis/=np.maximum(1e-9,np.linalg.norm(axis,axis=1,keepdims=True))
  side=np.cross(axis,[1,0,0] if np.abs(axis[:,0]).max()<.98 else [0,1,0])
  side/=np.maximum(1e-9,np.linalg.norm(side,axis=1,keepdims=True)); up=np.cross(axis,side)
  u=np.arange(n)*2*pi/n
  v=p[:,None,:]+np.asarray(width).reshape(-1,1,1)*(side[:,None]*np.cos(u)[None,:,None]+up[:,None]*flat*np.sin(u)[None,:,None])
  self.add(mat,tag,v,strip(len(p),n),c,t)
 def merge(self,packed=()):
  out={}
  for m,v in self.groups.items():
   if len(v)==1:
    p,f,c,t,tags=v[0]
    # No concatenation or offsetting when a material is already packed.
    rgb=np.ascontiguousarray(c,'f')
    # These two arrays are newly allocated for each vessel. Tool meshes
    # can be shared by several snapshots and must never be clipped in-place.
    if m in packed:pass
    elif m.split('_')[0] in ('pearl','reduction') and tags[0] in (60,61,70,71,80,81):
     np.clip(rgb,.001,1,out=rgb)
    else:rgb=np.clip(rgb,.001,1)
    out[m]=(np.ascontiguousarray(p,'f'),np.ascontiguousarray(f,'i'),
            rgb,np.ascontiguousarray(t,'f'),tags)
    continue
   p,f,c,t,tags=zip(*v);offset=np.cumsum([0]+[len(k) for k in p[:-1]])
   rgb=np.concatenate(c,dtype='f');np.clip(rgb,.001,1,out=rgb)
   faces=np.empty((sum(map(len,f)),3),'i');start=0
   for part,off in zip(f,offset):
    dst=faces[start:start+len(part)]
    if off:np.add(part,int(off),out=dst,casting='unsafe')
    else:dst[:]=part
    start+=len(part)
   out[m]=(np.concatenate(p,dtype='f'),np.ascontiguousarray(faces,'i'),rgb,np.concatenate(t,dtype='f'),np.concatenate(tags))
  return out
@lru_cache(None)
def template(n,m):
 # Pearled irregular kernels and produce use a closed latitude surface.
 v=np.linspace(-pi/2+.005,pi/2-.005,m)
 p=rings(np.stack([np.cos(v),np.sin(v)],1),n).reshape(-1,3)
 return p,strip(m,n)
@lru_cache(32)
def lamina(phases):
  phase=np.frombuffer(phases,'d')[:,None]
  q=template(32,31)[0]
  a=np.broadcast_to(q,(len(phase),len(q),3))[:,:,[2,1,0]].copy()
  a[:,:,2]*=-1
  x,y,z=a.transpose(2,0,1)
  # Lamina from the heel at -x to a pointed tip. The midrib, curved
  # veins and corrugated margin share the leaf's bend and twist.
  y*=(.91-.31*x-.21*x*x+.046*np.sin(phase+x*27))*(1+.105*np.sin(phase*4))
  rib=np.exp(-280*y*y)
  vein=np.exp(-8*np.sin(12*(x-.39*np.abs(y)-.12*y*y))**2)*(1-y*y)
  bend=(.54+.37*np.sin(phase))*(x+.09)**2
  z[:]=(.15*z+.21*rib+.085*vein+.69*y*y+.49*y*np.sin(phase+3*x)+
        bend+.36*np.sin(phase+3*x)+.14*np.sin(8*y+x*5))
  y+=.21*np.cos(phase)*(1.-x*x)
  shade=.89+.37*rib+.18*vein+.13*np.sin(phase+5*x)+.082*np.cos(3*phase+4*y)
  return a,shade

def pieces(s,mat,tag,p,size,angle,col,t,form='rice',seed=0,ids=None,split=None,slope=None,frame=None,bed=None,phases=None):
 p=np.reshape(p,(-1,3));l=len(p)
 if not l:return
 n,m={'tom':(36,21),'rice':(9,7),'leaf':(10,9),'cream':(18,11),'onion':(8,6),'jet':(10,8),'flesh':(15,9)}.get(form,(7,6))
 if mat=='pearl':n,m=12,9
 if form=='leaf':n,m=32,31
 q,f=template(n,m)
 if form=='rice' and mat in s.grains and ids is not None and frame is None and bed is None:
  # Tilt the material in the real vessel frame before converting to float.
  pts,shade=s.grains[mat].pack(ids,q,p,size,col,angle,s.o,None if mat=='pearl' else slope,None if np.array_equal(s.r,np.eye(3)) else s.r)
  topology=kernel_topology(l,len(q),f.tobytes())
  tc=np.repeat(np.broadcast_to(t,l).astype('f'),len(q))
  s.groups[mat].append((pts,topology,shade,tc,np.full(len(pts),tag,'i')))
  return
 if ids is not None and form in ('onion','tom','flesh','cream') and 60<=tag<90:
  # Solver tracers in vessel coordinates, with no external rotation.
  assert frame is None and slope is None and bed is None
  mode=('onion','tom','flesh','cream').index(form)
  xf=np.ascontiguousarray(np.column_stack([p,np.broadcast_to(size,(l,3)),np.cos(angle),np.sin(angle),
       np.broadcast_to(col,(l,3)),np.mod(ids*.61803398875,1.),split if split is not None else np.zeros(l),t]),'d')
  assert xf.shape==(l,14) and q.flags.c_contiguous and q.dtype==np.float64
  pts=np.empty((l*len(q),3),'f');rgb=np.empty_like(pts);tc=np.empty(len(pts),'f')
  renderer().produce(mode,l,len(q),*(v.ctypes.data for v in (q,s.o,xf,pts,rgb,tc)))
  s.groups[mat].append((pts,kernel_topology(l,len(q),f.tobytes()),rgb,tc,np.full(len(pts),tag,'i')))
  return
 if phases is not None:u=phases
 elif ids is None:u=np.random.default_rng(seed+int(tag)).random((l,1))
 else:u=np.mod(ids[:,None]*.61803398875,1.)
 phase=u*6.28
 if form=='leaf':
  shape,shade=lamina(phase.tobytes())
  a=shape.copy()
  x,y,z=a.transpose(2,0,1)
 else:
  a=np.broadcast_to(q,(l,len(q),3)).copy()
  x,y,z=a.transpose(2,0,1)
  shade=1+.08*z+.07*np.sin(phase+x*4+y*3)
 if form=='rice' and mat=='pearl':
  # Swollen, rounded endosperm. A soft, eccentric seam and translucent
  # starch mantle follow each tracer, with more sauce around the heel.
  bend=.14+.14*np.sin(phase)
  seam=np.exp(-18*(y-.14*np.sin(phase+x*2.6))**2)
  z-=.079*seam*np.maximum(z,0.)
  y*=1+.17*x*x-.072*x+.048*np.cos(phase+x*4.7)
  y+=bend*(x*x-.2)
  z=z*(1+.15*x*x-.078*x)+.13*np.cos(phase)*x-.09*x*x
  x+=.055*y*y+.041*np.sin(phase+z*3)
  mantle=np.clip(.105+.57*(1-z)+.21*x*x+.19*seam
                 +.11*np.sin(phase*3+x*4)+.09*np.cos(phase-4*y),0,1)
  shade=1+.072*np.sin(phase+4*x+y*3)+.071*np.cos(phase+3*z)
 elif form=='rice':
  # Taper, ventral cleft, cuticle and more opaque centre
  x+=.07*y*y-.055*z*z;y*=1-.19*x;z*=1-.12*x;z-=.12*(x*x-.34)
  z-=.12*np.exp(-y*y*28)*(z>.2);x+=.059*np.sin(phase+4*z)
  shade+=.10*np.exp(-4*x*x-3*y*y)-.085*np.abs(x)
  if mat=='grain':
   z*=.94+.08*np.cos(phase)
   shade*=.94+.12*z
 elif form in ('tom','flesh','cream'):
  theta=np.arctan2(y,x)
  z-=.23*np.exp(-10*(x*x+y*y))*(z>0)
  z+=.072*np.sin(3*theta+phase)*(1-z*z)+.077*x
  w=1+.06*np.cos(4*theta+phase)+.056*np.sin(phase+4*z)+.034*np.sin(7*x+3*y+phase)
  if form=='flesh':w+=.12*np.sin(6*theta+phase)
  if form=='tom' and split is not None:
   # A single softening pericarp with a creased vent and collapsed flank.
   cut=split[:,None]
   groove=np.exp(-32*(x+.15*np.sin(3*y+phase))**2-1.1*y*y)*np.maximum(z,0)
   z-=cut*(.48*groove+.14*x+.12*np.cos(phase+2*y))
   w+=cut*(.057*np.sin(theta*5+3*z+phase)+.09*np.sin(phase+y*4))
   x+=.18*cut*z*y
   shade-=.31*cut*groove
  x*=w;y*=w
  shade+=.13*np.sin(phase+9*x+4*z)+.045*np.sin(19*y-11*z)
 elif form=='onion':
  y+=.20*x*x;x+=.14*z;z+=.22*np.sin(phase+x*2)
  shade+=.105*np.cos(y*8+u)
 elif form=='jet':
  x*=1+.15*np.sin(phase+z*5);y*=1+.08*z;x+=.14*z*z
 a*=np.asarray(size).reshape(-1,1,3)
 ca=np.cos(angle).reshape(-1,1);sa=np.sin(angle).reshape(-1,1)
 x[:],y[:]=x*ca-y*sa,x*sa+y*ca
 if slope is not None:
  z+=x*slope[:,0,None]+y*slope[:,1,None]
 if frame is not None:a=a@frame
 a+=p[:,None,:]
 if bed is not None:
  z+=.78*(bed(x,y)-bed(p[:,0],p[:,1])[:,None])
 colors=shade[:,:,None]*np.asarray(col).reshape(-1,1,3)
 if form=='rice' and mat=='pearl':
  colors=colors*(1-mantle[:,:,None])+np.array([.677,.097,.015])*mantle[:,:,None]
 s.add(mat,tag,a,(f[None]+np.arange(l)[:,None,None]*len(q)).reshape(-1,3),colors,np.repeat(np.broadcast_to(t,l),len(q)))
def rounded(s,mat,tag,x,y,rx,ry,z,h,c,t,rad=.015):
 v=rounded_shape(rx,ry,rad).copy()
 v[:,:,0]+=x;v[:,:,1]+=y;v[:,:,2]=z+h*v[:,:,2]
 s.add(mat,tag,v,strip(len(v),36),c,t)

@lru_cache(8)
def rounded_shape(rx,ry,rad):
 x=y=z=0.;h=1.
 v=[]
 for k,d in ((.87,0),(.99,0),(1,.13),(1,.87),(.992,.99),(.95,1),(.001,1)):
  a=[]
  for i in range(4):
   u=i*pi/2+np.arange(9)*pi/16
   a.extend(zip(x+k*((rx-rad)*(1 if i in(0,3) else -1)+rad*np.cos(u)),y+k*((ry-rad)*(1 if i<2 else -1)+rad*np.sin(u)),[z+h*d]*9))
  v.append(a)
 return np.array(v)
@lru_cache(None)
def bowl_mesh(j):
 # Stitch each flat base through successively smaller rings to one
 # central vertex. No slivers, open centres or coincident cap planes.
 profile=[(.058,.003),(.06,.0002),(.065,0),(.068,.001),(.068,.004),
          (.085,.005),(.096,.008),(.109,.015),(.119,.025),(.127,.039),
          (.128,.042),(.127,.044),(.125,.044),(.123,.043),(.117,.033),
          (.106,.021),(.095,.012),(.087,.009)]
 n=192
 p=rings(profile,n).reshape(-1,3).tolist()
 triangles=strip(len(profile),n).tolist()
 for first,(r,z),reverse in [(0,profile[0],True),((len(profile)-1)*n,profile[-1],False)]:
  outer=first;count=n;steps=24 if reverse else 32
  for t in range(steps-1,-1,-1):
   inner=len(p);m=max(1,n*t//steps)
   p.extend(rings([(r*t/steps,z)],m)[0].tolist())
   u=w=0
   while u<count or (m>1 and w<m):
    v0=outer+u%count;v1=inner+w%m
    if m==1 or (u+1)*m<=(w+1)*count:
     u+=1;face=[v0,outer+u%count,v1]
    else:
     w+=1;face=[v0,inner+w%m,v1]
    triangles.append(face[::-1] if reverse else face)
   outer=inner;count=m
 v=np.array(p);theta=np.arctan2(v[:,1],v[:,0])
 v[:,2]+=.00043*np.sin(4*theta+j)*np.clip((v[:,2]-.012)/.032,0,1)**2
 rng=np.random.default_rng(508+j)
 c=np.array([.86,.788,.681])*rng.uniform(.965,1.025,(len(p),1))
 c[10*n:13*n]*=[.56,.35,.22];c[11*n:12*n]*=rng.uniform(.62,1.38,(n,1))
 return v,np.array(triangles,'i'),c
def vessels(s,a):
 s.reset();hot=a.plate[0,0]
 rounded(s,'iron',1,0,0,.155,.173,0,.032,[.104,.112,.12],22+.17*(hot-22))
 rounded(s,'glaze',2,0,0,.153,.171,.032,.004,[.018,.021,.025],22+.55*(hot-22))
 for x in (-.094,.094):
  s.o=np.array([x,-.152,.036]);s.lathe('chrome',3,[(.009,0),(.009,.003),(.008,.004),(.0001,.004)],steel,26)
 s.o=a.support[0]
 pr=[(.0001,0),(.112,0),(.118,.001),(.124,.005),(.127,.011),(.129,.02),(.133,.055),(.135,.072),(.134,.074),(.13,.074),(.129,.071),(.125,.026),(.123,.019),(.118,.012),(.112,.009),(.0001,.009)]
 s.lathe('iron',4,pr,[.087,.080,.074],np.repeat([hot-(z/.075)**2*.31*(hot-22) for r,z in pr],128),128)
 s.lathe('chrome',5,[(.134,.071),(.136,.073),(.136,.0745),(.135,.0755),(.129,.075),(.129,.073)],steel,22+.7*(hot-22),128)
 for sign in [-1,1]:
  t=np.linspace(0,pi,25);v=np.stack([.044*np.cos(t),sign*(.121+.041*np.sin(t)**.58),.05+.016*np.sin(t)],1)
  s.tube('chrome',6,v,.006,steel,22+.35*(hot-22))
 for j in [1,2]:
  s.o=a.support[j];id=6+j
  v,f,colors=bowl_mesh(j)
  s.add('stoneware',id,v,f,colors,22+(a.plate[j,0]-22)*(1.0-.64*v[:,2]/.044))
 reserve=a.tools.get('reserve')
 well=Well(a)
 if reserve is None:
  s.o=a.support[3]
  b,r,h=well.outer
 else:
  # The well itself has been lifted. Rotate its foot around its wet
  # floor, keeping the rim and the outflow solver's lip coincident.
  s.r=rotate(reserve.q[3]);s.o=reserve.q[:3]-s.r[:,2]*.005
  b,r,h=reserve.b,reserve.r,reserve.h
 lining=[(r,.007+h),(b,.007)] if reserve is None else []
 s.lathe('chrome',9,[(.001,0),(.047,0),(.049,.004),(.049,.083),(.048,.085),(r,.085),*lining,(b,.005),(.001,.005)],steel,68)
 for h in [.029,.044,.059]:
  s.tube('ceramic',9,[[-.010,-.048,h],[0,-.049,h],[.010,-.048,h]],.00073,clay,68)
 if reserve is not None:
  s.o=reserve.q[:3]
  contents_in_tool(s,reserve,10)
 elif well.stock>1.e-7:
  depth=well.depth();outer=section(depth,*well.outer)
  inner=.0001
  if well.aligned and well.bottom<depth<=well.lip:
   inner=section(depth-well.bottom,*well.shell)
  s.lathe('wet',10,[(r,.005+depth) for r in np.linspace(outer,inner,12)],PALETTE[V],temp(a.well))
 s.reset()
@lru_cache(1)
def rasp_parts(tag):
 s=Scene()
 # Multiple raised microplane teeth and slots, four support feet
 for x in (-.054,.054):s.tube('chrome',tag,[[x,-.032,-.004],[x,-.032,.006],[x,.032,.006],[x,.032,-.004]],.002,steel,22)
 for y in [-.026,.026]:s.tube('chrome',tag,[[-.055,y,.004],[.055,y,.004]],.002,steel,22)
 for x in np.arange(-.051,.052,.006):
  s.tube('chrome',tag,[[x,-.026,.004],[x,.026,.004]],.00135,steel,22,8,1.73)
 xx,yy=np.meshgrid(np.arange(-.049,.05,.007),np.arange(-.022,.023,.008))
 p=np.stack([xx.ravel(),yy.ravel(),np.full(xx.size,.006)],1)
 pieces(s,'chrome',tag,p,[.002,.002,.0016],np.zeros(len(p)),steel,22,'onion')
 return s.groups['chrome']

def tool(s,u,k):
 tag=20+k;z=u.h;r=u.r;b=u.b;T0=temp(u.a) if grams(u.a)>.00001 else 22.
 s.o=u.q[:3];s.r=rotate(u.q[3]);name=u.key
 if name=='wood':
  pr=[(.0003,-.001),(.010,.0004),(.016,.006),(.019,.018),(.018,.033),(.014,.044),(.009,.053),(.006,.071),(.006,.101),(.007,.17),(.009,.236),(.008,.242),(.006,.245),(.0001,.246)]
  v=rings(pr,48);x,y,zv=v.transpose(2,0,1);y*=.38+.52*np.minimum(zv/.08,1)
  y+=.004*np.cos(x*78)*np.exp(-((zv-.021)/.024)**2)+.204*zv
  w=.92+.14*np.sin(1600*x+np.sin(780*x+zv*18)+np.cos(zv*69))+.045*np.sin(3140*x+zv*38)
  s.add('wood',tag,v,strip(len(pr),48),np.array([.42,.173,.059])*w[:,:,None],22+np.exp(-zv/.057)*(getattr(u,'tip',22)-22))
  return
 if name=='rasp':
  for xyz,faces,col,heat,tags in rasp_parts(tag):
   s.groups['chrome'].append((xyz@s.r.T+s.o,faces,col,heat,tags))
  if grams(u.a)>.0001:
   dz=u.a[P]/1100*.001/.00083
   rounded(s,'dry',40+k,u.travel,0,.014,.015,.007,dz,PALETTE[P],T0,.004)
  return
 metal=name in ('scoop','ladle')
 h0=.002 if metal else .004
 col=steel if metal else [[.78,.64,.427],[.385,.53,.476],clay,[.175,.273,.32]][k%4]
 pr=[(.0001,-h0),(b,-h0),(b+.0015,0),(r+.0015,z-.002),(r+.0016,z), (r+.001,z+.001),(r,z+.001),(r,z),(b,0),(.0001,0)]
 if name=='ladle':
  pr=[(.0001,-seat_h),(b+.001,-seat_h),(b+.001,0),(r+.001,z),(r,z),(b,0),(.0001,0)]
 s.lathe('chrome' if metal else 'glaze',tag,pr,col,22+.53*(T0-22))
 if metal:
  v=[[0,r-.001,z],[0,r-.004,z+.012],[0,r-.004,.082],[0,r+.002,.1],[0,r+.045,.115],[0,r+.108,.136],[0,r+.116,.138]]
  if name=='ladle':
   v[0][1]=r-.0008
   s.tube('chrome',tag,v,[.00195,.0025,.0027,.003,.004,.005,.0002],steel,22,12,1.8)
  else:s.tube('chrome',tag,v,[.004,.003,.003,.003,.004,.005,.0002],steel,22,12,1.8)
 elif name=='jug':
  s.tube('glaze',tag,[[-.04,0,.055],[-.062,0,.062],[-.072,0,.048],[-.067,0,.019],[-.039,0,.01]],.005,col,42)
  for level in (.019,.038,.056):
   d=b+(r-b)*level/z+.0017
   s.tube('iron',tag,[[-.006,-d,level],[0,-d,level],[.006,-d,level]],.00067,blue,41)
 contents_in_tool(s,u,40+k)
def contents_in_tool(s,u,tag):
 m=grams(u.a)
 if m<=.00001:return
 name=u.key;r=u.r;b=u.b;z=u.h;T0=temp(u.a)
 i=u.i if u.i is not None else (V if name=='ladle' else 11)
 if i==11:
  scoop_surface(s,u,tag,T0)
  return
 color=PALETTE[i]
 # Free-surface clipping in the actual tapered cavity. Solve plane from retained volume.
 f=min(1.,m/(u.rho*u.cap)); a=u.q[3]
 xx=rings([(b+(r-b)*h,z*h) for h in np.linspace(.001,.999,38)],60)
 if a<.01:
  ht=z*((b**3+f*(r**3-b**3))**(1/3)-b)/(r-b)
  rr=b+(r-b)*ht/z
  s.lathe('wet' if i in (V,O,T,11) else 'dry',tag,[(rr,ht),(.87*rr,ht-.0003),(.0001,ht)],color,T0)
 else:
  pts=xx.copy();xx[:,:,0:2]*=np.linspace(.14,1,38)[:,None,None]**.5
  ang=min(a,1.52);level=np.quantile(xx[:,:,2]*cos(ang)-xx[:,:,0]*sin(ang),f)
  h=np.clip((level+b*np.cos(np.arange(60)*2*pi/60)*sin(ang))/np.maximum(.001,cos(ang)-(r-b)/z*np.cos(np.arange(60)*2*pi/60)*sin(ang)),0,z)
  v=rings([(b,0)]*18,60);v[:,:,2]=h[None,:]*np.linspace(0,1,18)[:,None];v[:,:,:2]*=1+(r/b-1)*v[:,:,2:]/z
  # Top across chords of the clipped footprint, clipped at the low rim.
  roof=v[-1].copy();low=roof[np.argmax(roof[:,0])].copy()
  cap=np.stack([roof,roof*.5+.5*low,np.broadcast_to(low,roof.shape)])
  s.add('wet' if i in (O,T,V,11) else 'dry',tag,np.concatenate([v,cap]),strip(21,60),color,T0)
  return
 if i in (V,O):return
 rng=np.random.default_rng(460+tag)
 count={I:186,R:437,T:12,B:26,M:8,G:52,11:196}.get(i,46)
 count=max(1,round(count*min(1.,f*6.)))
 angle=rng.uniform(0,2*pi,count);half={I:.0036,R:.0027,G:.0017,B:.006,T:.0102,M:.0065,11:.0038}.get(i,.001)
 rad=(rr-half)*np.sqrt(rng.random(count))
 if i==T:angle=np.arange(count)*2.4;rad=(rr-half)*np.sqrt((np.arange(count)+.5)/count)
 p=np.stack([rad*np.cos(angle),rad*np.sin(angle),ht+half*rng.uniform(-.33,.42,count)],1)
 sz=np.array([half,half*(.48 if i in (R,B,11) else .86),half*(.14 if i==B else .54 if i in (I,R,11) else .92)])*rng.uniform(.73,1.19,(count,3))
 p[:,2]=np.maximum(p[:,2],sz[:,2]+.0002)
 pieces(s,'fruit' if i==T else 'dry' if i!=11 else 'grain',tag,p,sz,rng.uniform(0,6.28,count),color,T0,{T:'tom',M:'cream',R:'rice',B:'leaf',11:'rice'}.get(i,'onion'))
def falling(s,a):
 s.reset();rng=np.random.default_rng(333)
 stock=defaultdict(list);supper=[]
 # Each shaving keeps the random offsets and temperature from its own
 # contact. Batch only pure rasp discharges, in original emission order.
 shavings=[] if a.air and all(a.source[id(q)][0]=='rasp' for _,_,q,_ in a.air) else None
 for p,v,q,seed in a.air:
  m=grams(q)
  if a.source[id(q)][0]=='scoop' and q[R]>0 and q[T]>0:
   supper.append((a.source[id(q)][1],p,v,q))
   continue
  i=int(np.argmax(q[:11]))
  if m<.0001:continue
  col=PALETTE[i]
  if i==V:
   key,step=a.source[id(q)]
   stock[key].append((step,p,v,q))
  elif i in (R,I,G,S,B,P,X):
   half={I:.003,R:.0026,P:.0031,B:.007,G:.0017}.get(i,.00052)
   n=min(64,1+round(m/(half**3*1.e6*1.1)))
   jitter=rng.normal(size=(n,3))*np.array([.003,.006,.002])
   if shavings is not None:
    shavings.append((p+jitter,rng.uniform(0,6.28,n),np.full(n,temp(q))))
    continue
   pieces(s,'dry',100+i,p+jitter,[half,half*(.23 if i==P else .53),half*.42],rng.uniform(0,6.28,n),col,temp(q),'leaf' if i==B else 'rice' if i==R else 'onion')
  else:
   thick=(m*1e-6/5.9)**(1/3)
   pieces(s,'sauce' if i==T else 'wet',100+i,p,[thick,thick*.93,thick*1.49],np.array([seed]),col,temp(q),'jet')
 if shavings:
  # The unbatched piece generator restarts this per-lot shape seed.
  phase=np.random.default_rng(100+P).random((max(len(v[0]) for v in shavings),1))
  phases=np.concatenate([phase[:len(v[0])] for v in shavings])
  xyz,angles,heat=map(np.concatenate,zip(*shavings))
  pieces(s,'dry',100+P,xyz,[half,half*.23,half*.42],angles,PALETTE[P],heat,'onion',phases=phases)
 # A lapse in discharge ends a strand even when another one is nearby.
 supper.reverse();start=0
 for j in range(1,len(supper)+1):
  if j==len(supper) or supper[j-1][0]-supper[j][0]!=1:
   reduction(s,a,supper[start:j]);start=j
 for key,packets in stock.items():
  # No bridge across a missed emission or two distinct lips.
  packets.reverse();head=0
  for i in range(1,len(packets)+1):
   if i==len(packets) or packets[i-1][0]-packets[i][0]!=1:
    stock_jet(s,a,key,packets[head:i])
    head=i
def food_mesh(a,j,workers=None,ready=None):
 batch=Scene(j)
 try:contents(batch,a,j,workers,ready)
 finally:
  # Join before the bed thread can reuse its pan_depth scratch grid.
  if batch.surface is not None:
   group,job=batch.surface
   group.insert(0,job.result())
   batch.surface=None
 return batch

def make_scene(a,lens=None,tools=None,parallel=None,workers=None,ready=None):
 # Cull the pan only if its whole column lies beyond the supporting
 # plane u + 3v = 0 of the camera frustum. The pan state still evolves.
 first=0
 if lens is not None:
  eye,basis,f=lens
  normal=f*(basis[0]-3*basis[1])-(576+3*324)*basis[2]
  first=int(normal[2]<0 and (a.support[0]-eye)@normal+.150*np.linalg.norm(normal[:2])<0)
 # The surface worker consumes the same frozen input as the tool builder.
 # Food and utensils have separate transforms and use one frozen state.
 occupied=[j for j in range(first,3) if a.g[j,:,:11].sum()>=.001]
 food=[parallel.submit(food_mesh,a,j,workers,ready) for j in occupied] if parallel is not None else None
 s=Scene();vessels(s,a)
 for k,u in enumerate(list(a.tools.values())[:14]):
  # Keep only the last mesh per utensil, qualified by every tool() input.
  # Empty parked vessels and untouched ingredients are often unchanged.
  if tools is None:
   tool(s,u,k);continue
  key=(u.key,u.i,u.r,u.b,u.h,u.cap,u.q.tobytes(),u.a.tobytes(),u.travel,getattr(u,'tip',22.))
  if k not in tools or tools[k][0]!=key:
   part=Scene();tool(part,u,k);tools[k]=(key,part.groups)
  for kind,pieces_ in tools[k][1].items():s.groups[kind].extend(pieces_)
 drops=Scene()
 falling(drops,a)
 # Collect in vessel order regardless of completion order.
 beds=[f.result() for f in food] if food is not None else [food_mesh(a,j) for j in occupied]
 # Match the unsplit material and triangle order even for ties in
 # float32 camera depth. Only the USD buffers are separated by bowl.
 order=dict.fromkeys(s.groups)
 for j,group in zip([*occupied,0],[*beds,drops]):
  for kind,pieces_ in group.groups.items():
   order[kind]=None
   key=kind+'_'+str(j) if j and kind in ('pearl','reduction') else kind
   s.groups[key].extend(pieces_)
 merged=s.merge(ready.jobs if ready is not None else ())
 return {name:data for kind in order for name,data in merged.items()
         if separate.get(name,name)==kind}
def check(scene,label):
 for key,(p,f,c,t,i) in scene.items():
  assert len(p)==len(c)==len(t)==len(i) and p.shape[1]==3 and f.shape[1]==3
  assert not len(f) or (f.min()>=0 and f.max()<len(p))
  assert np.isfinite(p).all() and np.isfinite(c).all() and np.isfinite(t).all()
  assert p[:,2].min()>-.0015,(label,key,p[:,2].min(),i[p[:,2].argmin()])

def unit(ids,channel):
 # Stable material-coordinate variation even if other tracers leave the view.
 return np.mod(np.sin((ids+17.13)*127.137+channel*71.43)*45839.37,1.)

@lru_cache(maxsize=5)
def film_grid(radius,n):
 # Fixed spatial resolution near the rim as well as near the centre.
 u=np.linspace(-radius,radius,n)
 x,y=np.meshgrid(u,u)
 v=np.stack([x,y,np.zeros_like(x)],axis=2)
 i=np.arange(n*n).reshape(n,n)[:-1,:-1].ravel()
 f=np.vstack([np.stack([i,i+1,i+n],1),np.stack([i+1,i+n+1,i+n],1)]).astype('i')
 return v,f

def menisci(v,xx,yy,angle,ids):
 """Capillary rise around the long axes of the actual surface tracers.
 Use the union of overlapping wet footprints. The volume solve includes
 this displaced surface in both the scoop and the bowl.
 """
 n=len(v);step=v[0,1,0]-v[0,0,0]
 out=np.zeros((n,n))
 if not len(xx):return out
 reach=int(np.ceil(.006/step))
 coords=np.ascontiguousarray(np.column_stack([xx,yy,np.cos(angle),np.sin(angle),.00385+.00087*unit(ids,2),.00201+.0007*unit(ids,3),.00104-.00075*unit(ids,6)]),np.float64)
 assert coords.shape==(len(xx),7)
 renderer().wet_union(out.ctypes.data,n,step,coords.ctypes.data,len(xx),reach)
 return out

def folds(x,y,phase):
 # Soft patches of thicker and thinner reduction between groups of grains.
 return (.55*np.sin(108*x+phase+.91*np.cos(176*y))*np.cos(139*y-33*x)
         +.31*np.cos(262*y+159*x+1.64*np.sin(83*x+phase))
         +.22*np.sin(303*x+phase-199*y+.78*np.cos(344*y)))

@lru_cache(1)
def cavity_grid(r,b,z):
 # Immutable local cavity and capillary basis, not a free surface.
 ids=np.arange(426)+R*5000
 theta=ids*2.39996+.29*unit(ids,1)
 radius=(r-.00465)*np.sqrt((np.arange(len(ids))+unit(ids,2))/len(ids))
 rx=radius*np.cos(theta);ry=radius*np.sin(theta)
 rice_angle=unit(ids,5)*2*pi
 v,f=film_grid(r,169);v=v.copy()
 x,y=v[:,:,0],v[:,:,1]
 rad=np.hypot(x,y)
 floor=z*np.clip((rad-b)/(r-b),0,1)
 weight=(rad<r)*(2*r/(len(v)-1))**2
 caps=menisci(v,rx,ry,rice_angle,ids)
 w0=.00055*np.sin(x*310+np.cos(598*y))*np.cos(453*y+x*105)+.00034*np.cos(753*x-300*y)
 w1=folds(x,y,1.8)
 spec0=1+.11*np.sin(x*253+np.sin(y*410))*np.cos(156*y)+.138*w1
 return v,f,np.ascontiguousarray(x),floor,weight,caps,w0,w1,spec0

def scoop_surface(s,u,tag,tc):
 """Truncated sloping free surface of the actual pickup, in cavity coordinates."""
 r,b,z=u.r,u.b,u.h
 mass=grams(u.a)
 volume=mass/(1.e6*u.rho)
 # Integrate the retained material above the conical inner wall. The
 # repose angle agrees with Tool.retained for a starch-rich mixture.
 tangent=np.tan(np.clip(u.q[3]-.48,0,1.51))
 rich=clamp((22*u.a[D]+11*u.a[E])/mass)
 v,f,x,floor,weight,caps,w0,w1,spec=cavity_grid(r,b,z)
 v=v.copy();y=v[:,:,1];caps=rich*caps
 def ripple(xx,yy):
  if xx is x:return w0+.00148*rich*w1
  return (.00055*np.sin(xx*310+np.cos(598*yy))*np.cos(453*yy+xx*105)
          +.00034*np.cos(753*xx-300*yy)+.00148*rich*folds(xx,yy,1.8))
 texture=ripple(x,y)+caps
 plane=renderer().level(x.size,*[u0.ctypes.data for u0 in (x,floor,texture,weight)],r,z,tangent,volume)
 mound=max(0,volume-u.cap*1e-6)*2/(pi*r*r)
 def sample(x,y,rise=0.):
  rad=np.hypot(x,y)
  bottom=z*np.clip((rad-b)/(r-b),0,1)
  top=np.minimum(plane+tangent*x,z)+mound*np.maximum(0,1-(rad/r)**2)
  return np.maximum(bottom,top+(ripple(x,y)+rise)*np.clip((top-bottom)/.002,0,1)),bottom
 h,floor=sample(x,y,caps);v[:,:,2]=h
 f=wet_faces(f,h-floor,1.e-6)
 tone=np.array([.675,.079,.012])+rich*np.array([.047,.036,.009])
 if len(f):s.add('reduction',tag,v,f,tone*spec[:,:,None]+caps[:,:,None]*[130.,86.,17.],tc)
 # Persistent points on the clipped free surface, including while pouring.
 # A scrape exposes only what the swept lot actually contained.
 for k,count,half,kind,mat,base in [
   (R,426,[.00415,.00218,.00186],'rice','pearl',[.91,.289,.072]),
   (B,4,[.0075,.0039,.00085],'leaf','green',[.051,.238,.009]),
   (T,3,[.0095,.0081,.0046],'tom','fruit',[.55,.014,.006])]:
  if u.a[k]<.0001:continue
  ids=np.arange(count)+k*5000
  angle=ids*2.39996+.82*unit(ids,1)
  radius=(r-half[0]*1.12)*np.sqrt((np.arange(count)+unit(ids,2))/count)
  xx=radius*np.cos(angle);yy=radius*np.sin(angle)
  hh,base_h=sample(xx,yy)
  keep=(hh-base_h>half[2]*1.3)&(unit(ids,3)<u.a[k]/mass*{R:6.6,B:86,T:2.7}[k])
  ids=ids[keep];xx=xx[keep];yy=yy[keep]
  size=(.77+.45*unit(ids,4))[:,None]*half
  size[:,1]*=.81+.36*unit(ids,8)
  pos=np.column_stack([xx,yy,hh[keep]-size[:,2]*(unit(ids,6)*.85-.12)])
  if k==R:pos[:,2]-=size[:,2]*(.11+.46*folds(xx,yy,1.8))
  slope=np.clip((sample(xx+.0008,yy)[0]-sample(xx-.0008,yy)[0])/.0016,-.75,.75)
  pieces(s,mat,tag,pos,size,unit(ids,5)*2*pi,(.88+.23*unit(ids,7))[:,None]*base,tc,kind,
         ids=ids,split=np.full(len(ids),u.a[L]/max(.001,u.a[T])),slope=np.column_stack([slope,np.zeros_like(slope)]))

@lru_cache(4)
def ring_grid(radius,n):
 v=rings([(r,0.) for r in np.linspace(radius,.000001,89)],n)
 weight=2*pi*np.hypot(v[:,:,0],v[:,:,1])*radius/(n*(len(v)-1))
 return v,strip(len(v),n),weight

@lru_cache(6)
def vessel_grid(radius,n,dx,j,thick):
 # Only the vessel and phase-independent trigonometric factors are
 # reusable. Neither the depth nor the thermal field is cached.
 v=film_grid(radius,n)[0] if thick else ring_grid(radius,n)[0]
 x,y=v[:,:,0],v[:,:,1]
 r=np.hypot(x,y);rad=dx*10
 factor=np.minimum(1.,((.949 if j else .904)*rad)/np.maximum(r,1.e-8))
 ex=x*factor;ey=y*factor
 den=np.maximum(.1,field(inside.astype(float),ex,ey,dx))
 if j:
  def base(r):return np.interp(r,[.087,.095,.106,.117,.123],[0,.003,.012,.024,.034])
  phase=j
  osc=(.81*np.sin(295*x+1.4*np.sin(162*y)+phase)*np.sin(417*y-61*x)
      +.54*np.sin(776*y+405*x+.74*np.cos(342*x))*np.sin(394*x-228*y+phase)
      +.63*np.cos(99*x-156*y+1.7*np.sin(117*x)+phase))
  spec=1+.082*np.sin(229*x+np.sin(197*y)+phase)*np.cos(193*y)+.048*np.sin(593*y-399*x)
  patches=folds(x,y,phase)
  reflect=.121*patches+.056*np.cos(591*x+370*y+np.sin(586*y))
  return np.stack([r,base(r),ex,ey,den,base(np.hypot(ex,ey)),osc,patches,spec,reflect],2),None
 bottom=np.interp(r,[.112,.118,.123,.125],[0,.003,.010,.017])
 template=np.zeros((*x.shape,10))
 template[:,:,:5]=np.stack([r,bottom,ex,ey,den],2)
 a=295*x+1.4*np.sin(162*y);b=394*x-228*y;c=99*x-156*y+1.7*np.sin(117*x)
 wa=.81*np.sin(417*y-61*x);wb=.54*np.sin(776*y+405*x+.74*np.cos(342*x))
 d=108*x+.91*np.cos(176*y);e=303*x-199*y+.78*np.cos(344*y)
 wd=.55*np.cos(139*y-33*x)
 s=229*x+np.sin(197*y);ws=.082*np.cos(193*y)
 edge=.905*rad
 t=np.clip((r-edge)/max(.001,.122-edge),0,1)
 fixed=np.stack([wa*np.sin(a)+wb*np.sin(b)+.63*np.cos(c),
                 wa*np.cos(a)+wb*np.cos(b)-.63*np.sin(c),
                 wd*np.sin(d)+.22*np.sin(e),wd*np.cos(d)+.22*np.cos(e),
                 262*y+159*x,np.sin(83*x),np.cos(83*x),
                 1+.048*np.sin(593*y-399*x),ws*np.sin(s),ws*np.cos(s),
                 .056*np.cos(591*x+370*y+np.sin(586*y)),1-t*t*(3-2*t)],2)
 return template,fixed

def dish_basis(j):
 return vessel_grid(.111,313,widths[j],j,True)[0]

@lru_cache(40)
def noise_block(block):
 # Material coordinates only. No solver state, movement or temperatures.
 return unit((block*1024+np.arange(1024,dtype='d'))[:,None],np.arange(12))
@lru_cache(8)
def variation(ids):
 serial=np.frombuffer(ids,'d')
 index=serial.astype(np.int64)
 if np.ptp(index)>10240 or not np.array_equal(index,serial):return unit(serial[:,None],np.arange(12))
 blocks=index//1024
 result=np.empty((len(index),12),'d')
 for number in np.unique(blocks):
  selected=blocks==number
  result[selected]=noise_block(int(number))[index[selected]%1024]
 return result
_pan_workspace=thread_local()
def contents(s,a,j,workers=None,ready=None):
 g=a.g[j];rho=g[:,:11].sum(1);dx=widths[j];rad=dx*10
 if rho.sum()<.001:return
 s.o=a.support[j].copy();s.o[2]+=floors[j]
 tag=60+10*j
 markers=a.tracers[j,2:].reshape(-1,6)[:int(a.tracers[j,0])]
 rich=clamp((22*g[:,D].sum()+11*g[:,E].sum())/rho.sum())
 z0=(rho+.09*g[:,O]+.24*g[:,R]-.12*g[:,W]+1.2*g[:,B])/(1e6*dx*dx)
 # Transported sensible energy and capacity, using only occupied neighbours.
 capacity=g[:,:11]@cp
 tc=np.divide(g[:,Q],capacity,out=np.full(441,22.),where=capacity>1.e-10)
 phase=a.angle if j==0 else j
 # Smooth, continuous volumetric surface. Match integrated depth to the
 # existing column volumes, including the toe supported by the curved dish.
 n=220 if j else 244
 radius=.111 if j else .1223
 caps_job=None
 if rich>.03:
  v,f=film_grid(radius,313 if j else 355)
  rr=markers[markers[:,3]==R]
  cap_args=v,rr[:,0]*dx,rr[:,1]*dx,rr[:,2],rr[:,4]
  if j==0 and workers is not None:
   caps_job=workers.submit(menisci,*cap_args)
  elif workers is not None and len(rr)>900:
   # The upper envelope distributes over the two disjoint tracer sets.
   half=len(rr)//2
   head=workers.submit(menisci,v,*(x[:half] for x in cap_args[1:]))
   caps=menisci(v,*(x[half:] for x in cap_args[1:]))
   np.maximum(caps,head.result(),out=caps)
   caps*=rich
  else:caps=rich*menisci(*cap_args)
  weight=(2*radius/(len(v)-1))**2
 else:
  v,f,weight=ring_grid(radius,n)
  caps=np.zeros(v.shape[:2])
 basis,fixed=vessel_grid(radius,v.shape[1],dx,j,rich>.03)
 if j:
  raw=dish_depth(dx,rich,basis,z0,caps)
 else:
  # The vessel grid is fixed. pan_depth overwrites every entry of
  # columns 7..9 before use. Retain only the scratch allocation on this
  # thread, never any output vertices, depths or temperature samples.
  if not hasattr(_pan_workspace,'grids'):_pan_workspace.grids={}
  grids=_pan_workspace.grids
  if basis.shape not in grids:grids[basis.shape]=basis.copy()
  basis=grids[basis.shape]
  raw=np.empty(v.shape[:2],np.float64)
  tip=a.tools['wood'].q[:2]-s.o[:2]
  arrays=(v,fixed,basis,z0,raw)
  assert all(b.dtype==np.float64 and b.flags.c_contiguous for b in arrays)
  def pressure(lo,hi):
   ptr=v[lo:].ctypes.data,fixed[lo:].ctypes.data,basis[lo:].ctypes.data,z0.ctypes.data,raw[lo:].ctypes.data
   renderer().pan_depth((hi-lo)*v.shape[1],dx,rich,phase,*tip,a.shear,*ptr)
  if workers is not None and len(v)>100 and not a.g[1:,:,:11].any():
   third=len(v)//3
   jobs=[workers.submit(pressure,i,i+third) for i in (0,third)]
   pressure(2*third,len(v))
   for job in jobs:job.result()
  else:pressure(0,len(v))
  if caps_job is not None:caps=rich*caps_job.result()
  renderer().add_caps(raw.size,raw.ctypes.data,caps.ctypes.data)
 scale=np.clip(z0.sum()*dx*dx/max(1.e-12,np.sum(weight*raw)),.78,1.35)
 wet_cells=inside.astype(float)
 def height(x,y):
  x=np.ascontiguousarray(x,dtype='d');y=np.ascontiguousarray(y,dtype='d')
  out=np.empty_like(x)
  args=(a.tools['wood'].q,s.o,wet_cells,z0,x,y,out)
  assert x.shape==y.shape and all(v.flags.c_contiguous and v.dtype==np.float64 for v in args)
  renderer().marker_height(x.size,j,dx,rich,phase,a.shear,scale,*(v.ctypes.data for v in args))
  return out
 # The last facets meet the plate, including the sloping lip. The former
 # cut-off on minimum triangle depth left floating, scalloped boundaries.
 f=wet_faces(f,raw,.000002)
 if len(f):
  # Per-column colour from local coating, split pulp and emulsion.
  norm=np.maximum(rho,.000001)
  oil=np.clip(g[:,O]/norm,0,1)
  tomato=np.clip(3.5*g[:,T]/norm,0,1)
  cut=np.clip(g[:,L]/np.maximum(g[:,T],1e-7),0,1)
  milk=np.clip(16.2*g[:,E]/norm,0,1)
  orange=np.stack([.483+.093*cut+.115*milk,.028+.061*cut+.069*milk,.006+.008*cut+.021*milk],1)
  stock=np.array([.62,.401,.128])*(1-oil[:,None])+PALETTE[O]*oil[:,None]
  rgb=stock*(1-tomato[:,None])+orange*tomato[:,None]
  # Tracers and film depend only on the current solved column heights.
  # Reserve the original group order for equal-depth thermal ties.
  group=s.groups['reduction' if rich>.03 else 'sauce']
  args=tag,s.o,v,basis,raw,caps,f,rho,rgb,g[:,Q],capacity,dx,rich,scale
  if workers is None:group.append(dish_mesh(*args))
  else:
   def film_job(*args):
    result=dish_mesh(*args)
    if rich>.03 and ready is not None:ready('reduction',j,result)
    return result
   s.surface=group,workers.submit(film_job,*args)
 # All live tracers share the same wet profile, temperature and cell field.
 # Reuse only the intrinsic, ID-dependent variation when the order is unchanged.
 if len(markers):
  noise=variation(markers[:,4].tobytes())
  props=np.empty((len(markers),15),'d')
  args=a.tools['wood'].q,s.o,wet_cells,z0,markers,noise,g,a.d[j],rho,tc,props
  assert g.shape==(441,23) and a.d[j].shape==(441,6)
  assert all(x.dtype==np.float64 and x.flags.c_contiguous for x in args)
  renderer().marker_rows(len(markers),j,dx,rich,phase,a.shear,scale,*(v.ctypes.data for v in args))
  def emit(batch,rows,material,part,form='rice',**kw):
   pieces(batch,material,tag+part,rows[:,1:4],rows[:,4:7],rows[:,7],rows[:,8:11],
          rows[:,11],form,ids=rows[:,12],**kw)
  def foliage(rows):
   # Work directly on the immutable local leaf template and the fresh
   # wet bed. Keep the original double arithmetic until the final cast.
   shape,shade=lamina((np.mod(rows[:,12]*.61803398875,1.)*6.28).tobytes())
   nv=shape.shape[1]
   points=np.empty((len(rows)*nv,3),'f')
   rgb=np.empty_like(points);temps=np.empty(len(points),'f')
   args=(a.tools['wood'].q,s.o,wet_cells,z0,rows,shape,shade,points,rgb,temps)
   assert all(x.flags.c_contiguous for x in args) and shape.dtype==shade.dtype==np.float64
   renderer().leaf_surface(len(rows),nv,j,dx,rich,phase,a.shear,scale,*(x.ctypes.data for x in args))
   faces=kernel_topology(len(rows),nv,template(32,31)[1].tobytes())
   return [(points,faces,rgb,temps,np.full(len(points),tag+6,'i'))]
  leaves=props[props[:,0]==B]
  leaf=workers.submit(foliage,leaves) if workers is not None and len(leaves) else None
  for k in (R,I,G,T,P,M,B,X):
   if k==B:
    if len(leaves):s.groups['green']=leaf.result() if leaf is not None else foliage(leaves)
    continue
   rows=props[props[:,0]==k]
   if not len(rows):continue
   if k==R:
    for wet in (0,1):
     subset=rows[rows[:,13]==wet]
     if not len(subset):continue
     mat=('pearl' if rich>.03 else 'grain') if wet else 'dry'
     sl=None
     if mat!='pearl':
      xx,yy,ids=subset[:,1],subset[:,2],subset[:,12]
      sl=np.clip(np.column_stack([height(xx+.001,yy)-height(xx-.001,yy),
                                  height(xx,yy+.001)-height(xx,yy-.001)])/.002,-.52,.52)
      sl+=.235*rich*np.column_stack([unit(ids,8)-.5,unit(ids,9)-.5])
     emit(s,subset,mat,1,slope=sl)
     if mat=='pearl' and ready is not None:ready(mat,j,s.groups[mat][-1])
   elif k in (I,G):emit(s,rows,'grain',2,'onion')
   elif k==T:
    split=rows[:,13]
    emit(s,rows,'fruit',3,'tom',split=split)
    vent=rows[:,1:4].copy();size=rows[:,4:7];ang=rows[:,7];ids=rows[:,12];cc=rows[:,11]
    vent[:,2]+=size[:,2]*(-.17+.69*split)
    pieces(s,'sauce',tag+4,vent,size*[.235,.57,.25],ang,[.75,.061,.009],cc,'flesh',ids=ids)
    for q in (-1,1):
     loc=vent.copy();d=size[:,1]*(.19*q+.07*unit(ids,5))
     loc[:,0]-=np.sin(ang)*d;loc[:,1]+=np.cos(ang)*d;loc[:,2]+=size[:,2]*.208
     pieces(s,'grain',tag+5,loc,[.00115,.00067,.00034],ang+q*unit(ids,7),[.85,.43,.095],cc,ids=ids)
   elif k in (P,M):emit(s,rows,'grain',7,'onion' if k==P else 'cream')
   elif k==X:emit(s,rows,'dry',8)
 if a.plate[j,3]>1.e-5:
  ix=np.where((z0>.002)&(tc>98.)&(a.d[j,:,5]>.001))[0]
  if len(ix):
   ix=ix[np.argsort(unit(ix,8))[:int(min(138,410*a.plate[j,3]))]]
   xx,yy=(XY[ix]+np.column_stack([unit(ix,1)-.5,unit(ix,2)-.5])*.81).T*dx
   p=np.column_stack([xx,yy,height(xx,yy)])
   sz=(.52+.46*np.sin(ix*1.632+a.therm*16))[:,None]*[.0028,.0026,.0021]
   pieces(s,'wet',tag+9,p,sz,unit(ix,5)*2*pi,rgb[ix]*1.11,tc[ix],'jet',ids=ix)

def stock_jet(s,a,key,packets):
 """Tube through the actual ballistic parcel centres. Area follows local
 dV/ds, shrinking as gravity accelerates the stock toward the food."""
 step,points,velocity,fields=zip(*packets)
 n=len(step);p=np.array(points);vel=np.array(velocity)
 u=a.tools[key]
 if n==1:
  r=(3.e-6*fields[0][V]/(4*pi))**(1/3)
  pieces(s,'wet',100+V,p,[r,r,1.1*r],np.array([0.]),PALETTE[V],temp(fields[0]),'jet')
  return
 if step[0]==a.serial:
  p[0]=u.lip()
 # Conservative parcel cross sections between successive mass midpoints.
 # The open lip and the impact end carry only a half time step.
 span=np.linalg.norm(np.gradient(p,axis=0),axis=1)
 area=np.array([f[V] for f in fields])*1.e-6/np.maximum(span,.0001)
 width=np.sqrt(area/pi)
 tc=np.array([temp(f) for f in fields])
 # Use the actual next half parcel at the tail and terminate it when wet.
 last=p[-1]+vel[-1]/480
 for j in range(3):
  x,y=last[:2]-a.support[j,:2]
  if x*x+y*y>widths[j]**2*100:continue
  k=220+round(x/widths[j])+21*round(y/widths[j])
  h=a.floor(j)+a.d[j,k,0]
  if p[-1,2]-h<=-vel[-1,2]/240+.0005:last[2]=h
 head=p[0]-vel[0]/480 if step[0]!=a.serial else p[0]-vel[0]/np.linalg.norm(vel[0])*.00045
 p=np.vstack([head,p,last])
 width=np.r_[.03*width[0],width,.03*width[-1]]
 tc=np.pad(tc,1,mode='edge')
 axis=np.gradient(p,axis=0);axis/=np.maximum(1e-10,np.linalg.norm(axis,axis=1,keepdims=True))
 side=np.cross(axis,[0,1,0]);side/=np.maximum(1.e-10,np.linalg.norm(side,axis=1,keepdims=True))
 lateral=np.cross(axis,side)
 theta=np.arange(26)*2*pi/26
 stretch=(1+.76*np.exp(-np.abs(u.lip()[2]-p[:,2])/.031))[:,None,None]
 mode=np.sin(3*theta[None,:,None]+p[:,None,2:3]*122+step[0]*.03)
 wall=width[:,None,None]*(1+.044*mode)
 rings3=p[:,None,:]+wall*(side[:,None,:]*np.cos(theta)[None,:,None]/stretch+
                           lateral[:,None,:]*np.sin(theta)[None,:,None]*stretch)
 s.add('wet',100+V,rings3,strip(len(p),len(theta)),(1+.067*mode)*PALETTE[V],np.repeat(tc,len(theta)))

def reduction(s,a,run):
 """Reconstruct the free skin of one uninterrupted ladle discharge.
 Samples at 240 Hz are quadrature points of the moving mixture. Smooth
 transverse sampling scatter over a viscous neighbourhood, keeping the
 true lip, trajectory, mass, enthalpy and order of arrival. No mass or
 forces are applied by this interface reconstruction.
 """
 serial,xyz,vel,f=map(np.asarray,zip(*run))
 count=len(f);u=a.tools['scoop']
 vol=f[:,:11].sum(1)*1.e-6/.99
 energy=f[:,Q];capacity=f[:,:11]@cp
 if count==1:
  r=(vol[0]*3/(4*pi))**(1/3)
  pieces(s,'reduction',111,xyz,[r,r,1.12*r],serial,[.726,.116,.021],energy/capacity,'jet',ids=serial)
  return
 live=serial[0]==a.serial
 # Cohesion is strongest in the starch/cheese phase. Gravity stretches
 # the same number of emission samples over an increasing distance.
 rich=np.clip((f[:,E]+2*f[:,D])/(vol*1.e6*.088),0,1)
 i=np.arange(count)
 kernel=np.exp(-.5*((i[None,:]-i[:,None])/(1.35+1.56*rich[:,None]))**2)
 w=kernel*vol[None,:];w/=w.sum(1,keepdims=True)
 center=w@xyz
 center[:,2]=xyz[:,2]
 if live:
  lip=u.lip()
  alpha=np.exp(-i/3.4)[:,None]
  center[:,:2]+=alpha*(lip[:2]-center[:,:2])
  center[0]=lip
 # Most recent and last half-parcels. Continue into the wetted footprint
 # only when the next substep would cross it.
 head=center[0]-vel[0]/480
 if live:head=u.lip()+rotate(u.q[3])@[-.00125,0.,.0004]
 tail=center[-1]+vel[-1]/480
 for j in (1,2):
  x,y=tail[:2]-a.support[j,:2];dx=widths[j]
  if x*x+y*y>(10*dx)**2:continue
  h=a.floor(j)+float(field(a.d[j,:,0],np.array(x),np.array(y),dx))
  if center[-1,2]-h<=-vel[-1,2]/240+.0005:tail[2]=h-.0001
 spine=np.vstack([head,center,tail])
 lengths=np.linalg.norm(np.diff(spine,axis=0),axis=1)
 ds=.5*(lengths[1:]+lengths[:-1])
 ds[[0,-1]]+=.5*lengths[[0,-1]]
 area=(kernel@vol)/np.maximum(kernel@ds,1.e-9)
 # Interpolated sections at sub-grain scale. Shape disturbances are
 # functions of material coordinates so they advect with the discharge.
 t=np.linspace(-1,count,3*(count+1)+1)
 pos=np.stack([np.interp(t,np.arange(-1,count+1),c) for c in spine.T],1)
 def norm(q):return q/np.maximum(1e-12,np.linalg.norm(q,axis=1,keepdims=True))
 axis=norm(np.gradient(pos,axis=0))
 side=norm(np.cross([0,1,0],axis));across=np.cross(axis,side)
 d=np.linalg.norm(pos-u.lip(),axis=1)
 stretch=1+np.interp(t,i,rich)*(.21+1.04*np.exp(-d/.027))
 phase=(serial[0]-t)*.67
 rad=np.sqrt(np.interp(t,i,area)/pi)
 rad*=1+.064*np.sin(phase)+.048*np.sin(.79*phase+1.4)
 rad[0]*=.86 if live else .02
 rad[-1]*=.02
 # Correct the cross section integral after rounding the meniscus.
 dist=np.linalg.norm(np.diff(pos,axis=0),axis=1)
 rad*=np.sqrt(vol.sum()/max(1.e-15,pi*np.sum(dist*(rad[1:]**2+rad[:-1]**2)*.5)))
 stretch=np.minimum(stretch,np.maximum(1.,.53*u.r/np.maximum(1e-9,rad)))
 long=side*(rad/stretch)[:,None];wide=across*(rad*stretch)[:,None]
 theta=2*pi*np.arange(36)/36
 def shape(th,ph):
  return 1+.086*np.cos(3*th+ph)+.048*np.sin(5*th-.71*ph)+.036*np.sin(2*th+.35*ph)
 ridge=shape(theta[None,:],phase[:,None])
 ridge/=np.sqrt(np.mean(ridge**2,axis=1,keepdims=True))
 skin=pos[:,None]+ridge[:,:,None]*(long[:,None]*np.cos(theta)[None,:,None]+wide[:,None]*np.sin(theta)[None,:,None])
 col=np.array([.734,.114,.018])*(1+.106*np.cos(phase[:,None]*.57+theta[None,:]*3)+.091*(ridge-1))[:,:,None]
 tc=np.interp(t,i,energy/capacity)
 s.add('reduction',111,skin,strip(len(t),len(theta)),col,np.repeat(tc,len(theta)))
 # Expose only a fraction of the grains that this section carries.
 # Grain poles turn down the local flow. Their outer mantle protrudes
 # through the reduction and the remainder is part of the same volume.
 slots=np.repeat(i,3);ids=serial[slots]*3+np.tile(np.arange(3),count)
 visible=(np.tile(np.arange(3),count)+unit(ids,13)<f[slots,R]/.026*.53)
 visible&=(slots>0)&(slots<count-1)
 slots=slots[visible];ids=ids[visible]
 if not len(ids):return
 k=3+3*slots+(unit(ids,4)*3).astype(int)-1
 th=ids*2.39996+unit(ids,1)*1.34
 tang=np.cos(th)[:,None]*long[k]+np.sin(th)[:,None]*wide[k]
 normal=norm(np.cos(th)[:,None]*side[k]*stretch[k,None]+np.sin(th)[:,None]*across[k]/stretch[k,None])
 thick=np.minimum(.00196,.52*rad[k])*(.81+.32*unit(ids,8))
 p=pos[k]+tang*shape(th,phase[k])[:,None]-normal*(thick*(.28+.55*unit(ids,9)))[:,None]
 frame=np.stack([axis[k],np.cross(normal,axis[k]),normal],axis=1)
 size=np.column_stack([.0036+.00087*unit(ids,2),thick*1.12,thick])
 pieces(s,'pearl',111,p,size,(unit(ids,7)-.5)*1.41,[.91,.285,.063],tc[k],ids=ids,frame=frame)
