"""Station frame in metres. Tissue coordinates survive all cuts."""
import numpy as np
from functools import lru_cache
from numpy import pi,sin,cos,exp,sqrt,abs,stack,linspace
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
rng=np.random.default_rng(504)
layer={};meshes=[]; bodies={}; material={}
# sRGB, roughness, metallic
for i,(name,color,r,m) in enumerate([
 ('quartz','d5c7b7',.44,0),('walnut','af7042',.47,0),('chuck','902839',.32,0),('oyster','f7ebd6',.53,0),('pileus','967056',.48,0),('pin','ffefd2',.4,0),('mat','caba96',.78,0),('foil','dde1e7',.21,.96),('steel','b5bcc4',.24,.86),('ceramic','faf7f1',.16,0),('enamel','202128',.46,.21),('silicone','253551',.55,0),('leaf','9ac639',.42,0),('pericarp','e23119',.23,0),('butter','ffe496',.35,0),('handle','4b2b20',.34,0),('oil','eab448',.1,0),('soy','743415',.14,0),('sake','dfdec7',.1,0),('seed','ffe48a',.28,0),('glass','9ab6bf',.12,.25),('pepper','30221c',.72,0),('salt','fffffa',.52,0),('jus','a35628',.11,0),('pulp','ff7250',.26,0),('gas','399efb',.28,0),('gill','ebd4b7',.62,0),('cobalt','143467',.21,0)]):
 material[name]=(i,np.array(list(bytes.fromhex(color)))/255,r,m)
def body(n,pos,mass,lot='',roll=0):
 bodies[n]=dict(p=list(pos),mass=mass,lot=lot,roll=roll)
def mesh(n,k,v,f,gate='',color=None):
 v=np.asarray(v).reshape(-1,3);f=np.array(f).reshape(-1,3).astype('i')
 c=material[k][1] if color is None else color
 meshes.append((n,k,v,f,gate,np.broadcast_to(np.reshape(c,(-1,3)),v.shape).copy()))
def grid(n,k,v,gate='',color=None,reverse=False):
 i=np.arange(v.shape[0]*v.shape[1]).reshape(v.shape[:2]);a=i[:-1,:-1].ravel();b=a+i.shape[1]
 f=np.vstack([stack((a,b,b+1),1),stack((a,b+1,a+1),1)])
 mesh(n,k,v,f[:,::-1] if reverse else f,gate,color)
def xyz(x,y,z):return stack(np.broadcast_arrays(x,y,z),-1)
def uv(a,b):return np.meshgrid(linspace(-1,1,a),linspace(-1,1,b),indexing='ij')
def tint(k,q):return material[k][1]*np.asarray(q)[...,None]
def lathe(n,k,profile,pos=(0,0,0),axis=2,N=64,scale=(1,1,1),gate=''):
 t=linspace(0,2*pi,N+1)[None,:];r,h=np.array(profile).T[:,:,None]*.001
 v=xyz(r*cos(t),r*sin(t),h)
 grid(n,k,np.roll(v,axis-2,axis=-1)*scale+pos,gate,reverse=True)
def shaft(n,k,path,w=1,N=18,gate=''):
 # centre line and elliptical axes in mm
 p=np.asarray(path,float);t=linspace(0,2*pi,N+1)[None,:]
 v=np.repeat(p[:,None,:3],N+1,axis=1)
 v[:,:,(w+1)%3]+=p[:,3,None]*cos(t)
 v[:,:,(w+2)%3]+=p[:,-1,None]*sin(t)
 grid(n,k,v*.001,gate,reverse=True)
def block(n,k,L,W,H,z=0,off=(0,0),e=.15,R=2):
 t=linspace(0,2*pi,97)[None,:]
 def bend(a):return np.where(abs(a)<1e-10,0,np.sign(a)*abs(a)**e)
 u=linspace(-pi/2,pi/2,19)[:,None]
 grid(n,k,xyz(.5*L*bend(cos(u))*bend(cos(t))+off[0],.5*W*bend(cos(u))*bend(sin(t))+off[1],z+.5*H*bend(sin(u)))*.001,reverse=True)
def vessel(n,r,z=0,deep=0,k='ceramic'):
 # rolled rim and recessed foot
 d=deep;h=9+d
 ring=.67 if n=='bowl' else .44
 lathe(n,k,[(0,2),(r*(ring-.02),2),(r*ring,0),(r*(ring+.05),0),(r*(ring+.06),2),(r*.78,3),(r*.89,h*.66),(r-3,h+4),(r,h+6),(r,h+7),(r-1,h+8),(r-3,h+8),(r-6,h+6),(r*.88,h*.6+4),(r*.79,6),(r*.74,5),(0,5)],(0,0,z),N=120)
def workstation():
 for n,pos,l,w,h,k in [('counter',(0,0,-.019),1232,748,38,'quartz'),('board',(-.378,-.145,.013),461,302,26,'walnut'),('hob',(1.034,.01,-.015),780,680,30,'steel')]:
  body(n,pos,4);block(n,k,l,w,h,e=.049)
 for i,x in enumerate([1.213,.849]):
  for j,y in enumerate([-.164,.172]):
   lathe('hob','enamel',[(0,16),(70,16),(74,20),(67,23),(46,25),(46,34),(43,38),(0,38)],(x-1.034,y-.01,0))
   for dx,dy in [(0,1),(0,-1),(1,0),(-1,0)]:
    block('hob','enamel',8+69*abs(dx),8+69*abs(dy),35,32.5,((x-1.034)*1000+dx*84,(y-.01)*1000+dy*84))
 body('pan',(1.213,-.164,.035002),.83)
 lathe('pan','enamel',[(0,0),(106,0),(114,1),(121,6),(131,22),(143,53),(141,55),(137,53),(125,23),(118,12),(112,7.5),(104,7),(0,7)],N=144)
 lathe('pan','steel',[(142,51),(143,54),(142,55),(140,55.5),(138,54),(137,52)],N=144)
 shaft('pan','steel',[(130,-0,31,14,7),(148,0,37,13,7),(175,0,48,11,6)],0)
 shaft('pan','handle',[(160,0,43,0,0),(164,0,44,14,11),(172,0,46,16,12),(224,0,63,13,10),(294,0,77,18,13),(312,0,79,15,10),(321,0,80,0,0)],0)
 for y in [-18,18]:lathe('pan','steel',[(4,-3),(5,0),(3,2),(0,2.4)],(.129,y*.001,.032),0)
 for n,x,y,r in [('raw',.004,-.148,143),('plate0',.019,.19,154),('plate1',.358,.19,155),('salad',.363,-.137,145),('bowl',.849,-.164,112)]:
  body(n,(x,y,.035002 if n=="bowl" else 0),.39);vessel(n,r,deep=76 if n=='bowl' else 0,k='glass' if n=='bowl' else 'ceramic')
  if n.startswith('plate'):
   lathe(n,'cobalt',[(r-2,17.05),(r-.7,16.82)],N=160)
 body('foil',(-.377,.18,0),.006)
 for j,(x0,x1) in enumerate([(-.099,.099),(-.228,-.099),(.099,.228)]):
  x,y=np.meshgrid(linspace(x0,x1,72),linspace(-.104,.104,98),indexing='ij')
  z=.00064+.00013*(sin(240*x+310*y)+sin(170*x-116*y)+sin(66*y+58*x))+rng.uniform(-.00018,.00018,x.shape)
  grid('foil','foil',xyz(x,y,z),'wing'+str(j))
def cuts():
 for h,n in enumerate('AB'):
  # material lattice, thickness and lobes inferred from shot 22
  def point(u,v,d):
   a=u/72
   w=np.interp(a,[-1,-.91,-.74,-.41,-.14,.06,.31,.58,.82,.95,1],
       [5,22,32,38,34,32,37,36,25,16,5] if not h else [8,24,36,38,39,36,34,30,24,15,6])
   mid=4*sin(4*a+.7+h)+2*sin(9*a+2*h)+h*5*a
   b=1-.085*abs(d)**6
   x=u+(1.03*d*10)*(1-abs(a)**9)+1.45*sin(6*v+1.4*h)+.44*sin(13*v+6*a)
   y=mid+v*w*b+.75*sin(12*a+3*v+h)+.52*sin(.67*u+v)
   z=d*(10.35-.48*h-.8*abs(a)**5-.75*abs(v)**7+.27*sin(5*v+u*.23+h)+.2*cos(u*.33-3*v)+.09*sin(32*v+u*1.2))
   return xyz(x,y,z)*.001
  edges=np.array([-72,-53,-31,-11,10,31,52,72])+h*np.array([0,-1,2,1,3,-1,1,0])
  for j,(l,r) in enumerate(zip(edges,edges[1:])):
   name=n+str(j);body(name,(.004,-.148+(.045 if h else -.045),.016-h*.0005),0,'chuck_steak')
   for axis in range(3):
    for side in [-1,1]:
     s,t=uv([67,20,20][axis],[21,21,67][axis])
     q=[side,s,t] if axis==0 else [s,side,t] if axis==1 else [s,t,side]
     v=point((l+r)/2+q[0]*(r-l)/2,q[1],q[2]);gate=''
     if axis==0 and 0<j+(side>0)<7:gate=n+str(j+(side>0))
     x,y,z=np.moveaxis(v*1000,-1,0)
     # Material-space curved septa, smaller fat lamellae and oblique muscle grain
     u=x+.32*z+2*sin(y*.25+x*.09);w=y-.17*z+2*sin(x*.18)
     line=abs(w+16-.14*u+3*sin(.077*u)) if not h else abs(u-13-.36*w+3*sin(.11*w))
     b=w*.7+u*.45+4*sin(.17*u+.06*w+h)
     f=exp(-(line/(.67+1.26*cos(u*.117+.6*sin(w))**2))**2)+.31*exp(-12*sin(b*.36)**2)*(.6+.4*cos(w*.4))
     c=tint('chuck',.94+.12*sin(.26*b)+.08*sin(u*.56-1.4*w)+rng.normal(0,.057,b.shape))
     layer[len(meshes)]=np.broadcast_to((q[2]+1)*.5,v.shape[:2]).flatten().astype('f')
     grid(name,'chuck',v,gate,c+(np.array([.99,.79,.71])-c)*np.minimum(1,f)[...,None],reverse=(side<0)^(axis==1))
def fungi():
 # One continuous solid sectioned in orthogonal material coordinates. y along stem.
 for half in range(2):
  def pt(a,b,c):
   y=(b-1+2*half)*29
   r=np.interp(y,[-58,-56,-45,-29,-7,17,33,39,41,43,47,50,53,56,58],[11,17,20,19.5,17.8,15,14,15,19,26,29,28,24,17,5])
   r*=1+.02*sin(y*.32+2*a)+.027*cos(y*.13+1.8*c)
   # Relief tapers into the neck and lives on both sides of each interface.
   gill=np.exp(-((y-43)/3.3)**2)*(a*a+c*c)*.5
   r*=1+.026*gill*np.cos(37*np.arctan2(c,a)+.32*np.sin(4*y))
   return xyz(a*r*sqrt(1-.5*c*c)+1.7*sin(y*.082),y,c*r*sqrt(1-.5*a*a)-5*cos(y*.046)+1.7*sin(2*a))*.001
  for j in range(6):
   n=f'K{half}{j}';body(n,(-.464,-.166,.055),0,'king_oyster')
   for axis in range(3):
    for d in (-1,1):
     s,t=uv([61,9,9][axis],[21,21,61][axis])
     a,b,c=([d,s,t] if axis==0 else [s,d,t] if axis==1 else [s,t,d])
     v=pt((j+(a+1)*.5)/3-1,b,c)
     gate=''
     if axis==1 and half+(d>0)==1:gate='cross'
     if axis==0 and 0<j+(d>0)<6:gate='k'+str(half)+str(j+(d>0))
     x,y,z=np.moveaxis(v*1000,-1,0)
     col=tint('oyster',.97+.04*sin(x*4+z*2+.18*y)+.021*sin(x*1.5-z*3))
     if not gate:
      cap=y>47+sin(.6*x);gill=(y>39)&~cap
      col[cap]=tint('pileus',1+.1*sin(x[cap]*.5+z[cap]*.41))
      col[gill]=tint('gill',.91+.09*cos(66*np.arctan2(z[gill],x[gill])))
     grid(n,'oyster',v,gate,col,reverse=(d<0)^(axis==1))
 # enoki, rooted at negative x, staggered fibre positions, caps and ragged bases
 body('root',(-.245,-.159,.048),.014,'enoki')
 u,v=uv(40,73)
 t=v*pi
 rr=1+.036*cos(29*t+.4*sin(u*8))+.018*sin(46*t+3*u)+.011*sin(42*u+7*t)
 def mound(r,x):
  return xyz(x,32*r*np.sign(cos(t))*abs(cos(t))**.55,23*r*np.sign(sin(t))*abs(sin(t))**.55)*.001
 grid('root','mat',mound(rr,-65+11*u),color=tint('mat',.92+.05*rr+.1*sin(33*t+u)+rng.normal(0,.06,t.shape)))
 for d in [-1,1]:
  grid('root','mat',mound((1+u)/2,-65+11*d),color=tint('mat',.98+rng.normal(0,.12,t.shape)))

 # Nonperiodic packing around the common torn base. Relax the random
 # fibre centres until their physical diameters clear at the narrow end.
 scatter=np.random.default_rng(50404)
 centres=scatter.uniform([-28,-16],[28,16],(112,2))
 for _ in range(130):
  delta=centres[:,None,:]-centres[None,:,:]
  D=np.linalg.norm(delta,axis=-1)+np.eye(len(centres))
  centres+=.38*(delta*np.maximum(0,3.84/D-1)[:,:,None]).sum(1)
  centres=np.clip(centres,[-28,-16],[28,16])
 centres=centres[np.argsort(centres[:,0])]
 for i in range(8):
  for j in range(2):
   n=f'E{j}{i}';body(n,(-.245,-.159,.048),.086/16,'enoki')
  for l in range(14):
   y=(i-3.5)*7.24+(l%2-.5)*3.62+rng.uniform(-.13,.13)
   z=(l//2-3)*5.08+rng.uniform(-.43,.43)
   y,z=centres[i*14+l]
   length=rng.uniform(53,85);rad=rng.uniform(1.04,1.37);bend=3.45*sin(y*.1+z*.14)+rng.uniform(-.28,.28);ph=.118*y+.07*z
   for j in range(2):
    n=f'E{j}{i}'
    u=linspace(-54,0,7) if not j else linspace(0,length,9)
    def path(u):
     q=(u+54)/135
     return (u,y*(1+.79*q)+bend*q+1.65*sin(q*5+ph),z*(1+.51*q)+.5*bend*q*q+1.85*cos(6*q+ph))
    tube=[(*path(x),rad*(1-.001*x),rad) for x in u]
    shaft(n,'pin',tube,0,7)
    for end,gate in [(0,'trim' if not j else 'half'),(-1,'half' if not j else '')]:
     if gate:shaft(n,'pin',[tube[end],(*tube[end][:3],0,0)],0,7,gate)
    if j:
     r=rad*rng.uniform(1.45,1.69)
     lathe(n,'pin',[(0,0),(.86*r,-.3),(r,.3),(.93*r,1.17),(.6*r,2.12),(0,2.55)],np.array(path(length))*.001,0,N=10,scale=(1,1,.91))
def garnish():
 for j in range(2):
  n='L'+str(j);body(n,(.332,-.137+(.047 if j else -.047),.005),.019+j*.002,'lettuce')
  for i in range(5):
   u,v=uv(45,39);p=(u+1)*.5;phase=rng.random()*6
   w=(1-.74*abs(u)**3)*rng.uniform(26,36)
   a=(i-2)*.24
   x=46*u+1.4*sin(12*v+phase);y=w*v*(1+.097*cos(23*u+phase))
   z=4+5*i+5*v*v+5*sin(3*p+phase)+2.9*cos(8*v+4*p)+abs(v)**3*(2.1*sin(29*u+phase)+1.8*cos(22*v+14*p))
   z-=min(z.min(),0) if i else z.min()
   c=tint('leaf',.92+.12*sin(6*u+phase)+.065*cos(v*16)+rng.normal(0,.027,u.shape))
   vein=np.maximum(exp(-90*v*v),.52*exp(-33*sin(10*u-3*abs(v))**2))
   c+=(np.array([1,.99,.69])-c)*np.clip(vein+.27-.27*u,0,1)[...,None]
   grid(n,'leaf',xyz(x*cos(a)-y*sin(a),y*cos(a)+x*sin(a),z)*.001,color=c)
  n='T'+str(j);body(n,(.413,-.137+(.036 if j else -.036),.005),.029+.002*j,'tomato')
  for i in range(3):
   u,v=uv(33,25);a=(1.33+.019*j)*u;t=(v+1)*.5;R=31+i+j+1.1*sin(a*4+j)
   offset=(i-1)*15.7+.52*sin(i*7+j)
   lean=.045*sin(i*3.84+j*.64)
   def point(t,b):
    return xyz(offset+t*R*cos(a)*sin(b+lean)+.72*sin(a+i+j),R*sin(a)+(i-1)*1.1,t*R*cos(a)*cos(b+lean))*.001
   grid(n,'pericarp',point(1,.22*v))
   for d in [-1,1]:
    gel=exp(-((t-.6)**2*23+(.84*sin(a*3))**2))
    c=tint('pulp',.97+.057*cos(7*a)+.08*t)+(np.array([.16,.26,.04])*gel[...,None])
    c[t>.91]=material['pericarp'][1]
    grid(n,'pulp',point(t,d*.22),color=c,reverse=d==1)
   for h in range(7):
    b=rng.uniform(-1,1);f=rng.uniform(15,24)*cos(b)
    lathe(n,'seed',[(0,-.4),(1,0),(0,.5)],np.array([offset+f*sin(.22+lean)+.72*sin(b+i+j),(31+i+j+1.1*sin(b*4+j))*sin(b)+(i-1)*1.1,f*cos(.22+lean)])*.001,0,8,(1,1.4,.81))
 body('butter',(.182,-.104,0),.01,'salted_butter');block('butter','butter',25,25,17.6,8.8,e=.21)
def tools():
 body("rail",(.86,.224,.055),.66);block("rail","walnut",429,260,18,e=.09)
 for x in [-185,185]:block("rail","walnut",28,207,40.99,-29.495,(x,0))
 body('knife',(-.355,-.347,.002),.188,roll=0)
 # edge along +y, origin midway along straight edge
 t=linspace(-1,1,64);y=110*t
 low=17*np.maximum(0,(t-.44)/.56)**2.1
 high=47-4*(t+1)-22*np.maximum(0,(t-.44)/.56)**2
 b=.99-.54*t
 for d in [-1,1]:
  v=stack([xyz(0,y,low),xyz(d*b*.42,y,low+.08*(high-low)),xyz(d*b,y,high)],0)
  grid('knife','steel',v*.001,reverse=d==1)
 grid('knife','steel',stack([xyz(-b,y,high),xyz(b,y,high)])*.001)
 shaft('knife','steel',[(0,-128,35,9,6),(0,-116,35,13,8),(0,-109,35,12,2)])
 shaft('knife','handle',[(0,-240,31,0,0),(0,-238,31,13,9),(0,-218,33,14,10),(0,-176,34,11,9),(0,-129,35,12,9),(0,-126,35,11,8)])
 for y in [-217,-177,-144]:lathe('knife','steel',[(0,-10),(3,-10),(3,10),(0,10)],(0,y*.001,.034),0)
 for i,n in enumerate(['oil','sake','soy_sauce']):
  body(n,(.185,-.31+i*.075,0),.048,n)
  lathe(n,'glass',[(0,0),(19,0),(22,1),(30,35),(29,36),(27,35),(20,5),(0,4)])
  lathe(n,'soy' if i==2 else n,[(0,4),(19,4),(20,10+5*(i>0)),(0,10+5*(i>0))],gate='liquid')
 body('mill',(.182,-.05,0),.155)
 lathe('mill','steel',[(0,0),(22,0),(23,12),(22,20),(18,23),(17,79),(21,81),(22,94),(18,97),(0,99)])
 lathe('mill','handle',[(19,21),(21,25),(19,35),(19,64),(20,74),(19,80)])
 lathe('mill','enamel',[(20,82),(23,84),(24,108),(22,112),(16,118),(0,119)])
 for i in range(90):
  t=i*2.4
  lathe('mill','pepper' if i%3 else 'salt',[(0,-1),(1.9,0),(0,1.4)],(.019*cos(t),.019*sin(t),.029+i*.00054),N=7)
 body('tongs',(.563,-.142,.018),.135)
 for d in [-1,1]:
  shaft('tongs','steel',[(d*27,-30,20,5,2),(d*32,-63,46,7,3),(d*27,-125,75,9,3),(d*9,-199,100,10,4),(0,-208,100,10,4)])
  shaft('tongs','silicone',[(d*(30+2*sin(t*.42)),t,5-.26*t,8+5*cos(t*.071),4) for t in linspace(-42,21,27)])
 lathe('tongs','steel',[(0,-13),(9,-13),(10,12),(0,12)],(0,-.2,.1),0)
 for i,n in enumerate(('fork','spoon','spatula','turner')):
  body(n,(.75+i*.109,.28,.004),.052+i*.028)
  shaft(n,'steel' if i<2 else 'handle',[(0,-178,39,0,0),(0,-175,39,3,10),(0,-144,38,3,9),(0,-103,34,2,6),(0,-55,20,3,5),(0,-24,6,3,7)])
  if i==0:
   shaft(n,'steel',[(0,-32,10,3,6),(0,-23,6,2,11),(0,-12,2,1.4,12)])
   for x in [-9,-3,3,9]: shaft(n,'steel',[(x,-13,2,1.5,2.4),(x,0,1,1,1.5),(x,27,3,.55,.9),(x,32,4,.15,.2)])
  if i==1:
   lathe(n,'steel',[(0,0),(17,1),(30,4),(40,12),(43,19),(42,20),(40,17),(29,6),(15,3),(0,2)],scale=(1,1.22,1))
  if i==2:
   shaft(n,'silicone',[(0,-45,13,4,8),(0,-37,9,6,24),(1,-21,5,5,30),(3,33,3,3,30),(2,42,1,1,27)],N=40)
  if i==3:
   block(n,'enamel',66,28,5,3,(0,-23))
   for x in range(-27,28,13):block(n,'enamel',9,63,4,2,(x,19))
   block(n,'enamel',61,9,3,1.5,(0,53))
def streams():
 for j in range(24):
  n='drop'+str(j);body(n,(0,0,0),0.)
  lathe(n,'jus',[(0,-9),(2.5,-7),(3.3,0),(2.8,8),(0,10)],N=9,gate='parcel')
 for i in range(32):
  t=i*2*pi/32
  lathe('pan','gas',[(3,-26),(4,-21),(2,-13),(0,-5)],(.068*cos(t),.068*sin(t),0),N=6,gate='flame')
def surface_fluid():
 # A resolved, tapered free surface with a raised meniscus. Radius and
 # film thickness vary with measured available reservoir volume.
 u,t=uv(33,121);r=(u+1)*.5
 theta=pi*t
 grid('pan','oil',xyz(.103*r*cos(theta),.103*r*sin(theta),.007+.001*r**8),'pool')
 # A second liquid domain for the wrong-vessel intervention only.
 # Its surface and gas ports remain invisible when the basin is cold and empty.
 grid('bowl','oil',xyz(.080*r*cos(theta),.080*r*sin(theta),.005+.001*r**8),'pool')
 for i in range(32):
  angle=2*pi*i/32
  lathe('bowl','gas',[(2.5,-25),(3.5,-20),(2,-12),(0,-4)],(.062*cos(angle),.062*sin(angle),0),N=6,gate='flame')
def consolidate():
 # One contiguous GPU draw per body, surface class and break condition.
 # Concatenation, no decimation. Keep individual seam keys and local fibres.
 groups={};ordered=[]
 for i,(n,k,v,f,g,c) in enumerate(meshes):
  key=(n,k,g) if (k in ('pin','oyster','gas','leaf','pulp','pericarp','seed','pepper','salt','chuck') and n!='knife') else (i,)
  if key not in groups:groups[key]=[];ordered.append(key)
  groups[key].append(i)
 packed=[];depth={}
 for key in ordered:
  parts=groups[key];n,k,_,_,g,_=meshes[parts[0]]
  offset=0;faces=[]
  for i in parts:
   faces.append(meshes[i][3]+offset);offset+=len(meshes[i][2])
  if k=='chuck':depth[len(packed)]=np.concatenate([layer[i]for i in parts])
  packed.append((n,k,np.vstack([meshes[i][2]for i in parts]),np.vstack(faces),g,np.vstack([meshes[i][5]for i in parts])))
 layer.clear();layer.update(depth);meshes[:]=packed

@lru_cache(maxsize=512)
def rotation(r,y=0,t=0):
 cr,sr,cy,sy,ct,st=cos(r),sin(r),cos(y),sin(y),cos(t),sin(t)
 matrix=np.array([[cy*ct,cy*st*sr-sy*cr,cy*st*cr+sy*sr],[sy*ct,sy*st*sr+cy*cr,sy*st*cr-cy*sr],[-st,ct*sr,ct*cr]])
 matrix.flags.writeable=False
 return matrix
def usd():
 from pxr import Usd,UsdGeom,UsdShade,UsdPhysics,Sdf,Gf,Vt
 s=Usd.Stage.CreateNew(str(ROOT/'kitchen.usdc'));UsdGeom.SetStageMetersPerUnit(s,1);UsdGeom.SetStageUpAxis(s,'Z')
 s.SetDefaultPrim(UsdGeom.Xform.Define(s,'/Station').GetPrim())
 mats={}
 for k,(i,c,r,m) in material.items():
  mat=UsdShade.Material.Define(s,'/Station/Looks/'+k);shader=UsdShade.Shader.Define(s,mat.GetPath().AppendChild('Surface'));shader.CreateIdAttr('UsdPreviewSurface')
  reader=UsdShade.Shader.Define(s,mat.GetPath().AppendChild('Tint'));reader.CreateIdAttr('UsdPrimvarReader_float3');reader.CreateInput('varname',Sdf.ValueTypeNames.String).Set('displayColor')
  shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(reader.ConnectableAPI(),'result')
  shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(r);shader.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(m)
  if k=='glass':
   shader.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(1.47)
   shader.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(.29)
  if k=='gas':
   shader.CreateInput('emissiveColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.14,.44,1.6))
  mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface');mats[k]=mat
 for n,b in bodies.items():
  x=UsdGeom.Xform.Define(s,'/Station/'+n)
  x.AddTranslateOp().Set(Gf.Vec3d(*b['p']))
  x.AddRotateXYZOp().Set(Gf.Vec3f(*np.degrees([b['roll'],b.get('tilt',0),b.get('yaw',0)]).tolist()))
  if n not in ('counter','hob') and not n.startswith('drop'):
   UsdPhysics.RigidBodyAPI.Apply(x.GetPrim()).CreateKinematicEnabledAttr(True)
   UsdPhysics.MassAPI.Apply(x.GetPrim()).CreateMassAttr(b['mass'])
  x.GetPrim().SetCustomDataByKey('lot',b['lot'])
 for i,(n,k,v,f,g,c) in enumerate(meshes):
  a=UsdGeom.Mesh.Define(s,f'/Station/{n}/{k}_{i}')
  a.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v.astype('f')));a.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f),3,'i')));a.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.flatten()))
  a.CreateSubdivisionSchemeAttr('none');a.CreateDoubleSidedAttr(True)
  if k=='chuck':
   UsdGeom.PrimvarsAPI(a).CreatePrimvar('throughThickness',Sdf.ValueTypeNames.FloatArray,'vertex').Set(Vt.FloatArray.FromNumpy(layer[i]))
  a.CreateDisplayColorPrimvar('vertex').Set(Vt.Vec3fArray.FromNumpy((np.clip(c,0,1)**2.2).astype('f')))
  UsdShade.MaterialBindingAPI.Apply(a.GetPrim()).Bind(mats[k])
  if g:
   a.GetPrim().SetCustomDataByKey('interface',g)
   if not g.startswith('wing') and g!='liquid':a.CreateVisibilityAttr('invisible')
 s.GetRootLayer().Save()
