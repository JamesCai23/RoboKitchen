"""Quasistatic free surface of a circular straight-walled pitcher.
Rotated about local y. Surface elevation measured from the inner floor centre.
"""
from .recipe import *
sizes={'olive_oil':(.023,.039),'dry_white_wine':(.030,.054),'double_cream':(.036,.063),
 'reserve':(.033,.049),'tap':(.033,.049)}
def rotate(p,theta):
 x,y,z=np.moveaxis(p,-1,0)
 return np.stack((x*cos(theta)+z*sin(theta),y,z*cos(theta)-x*sin(theta)),axis=-1)
u=np.linspace(-1.,1.,161)
area=np.sqrt(np.maximum(0,1-u*u))
area*=pi/area.sum()
def volume(r,h,a,level):
 return 1e6*r*r*float(area@np.clip((level+sin(a)*r*u)/max(1e-8,cos(a)),0.,h))
def surface(r,h,a,ml):
 if a<1e-7:return ml*1e-6/(pi*r*r)
 lo=-r*sin(a);hi=h*cos(a)+r*sin(a)
 for _ in range(24):
  mid=(lo+hi)*.5
  if volume(r,h,a,mid)<ml:lo=mid
  else:hi=mid
 return (hi+lo)*.5
def pitcher(s,b,k,j,o,t):
 from .surface import turn,tube,xyz,colors,steel
 r,h=sizes[k]
 angle=s.tilt if k==s.tool else 0.
 wall=.0029
 porcelain=[.788,.741,.634] if k!='reserve' else [.251,.396,.345]
 profile=[(.0001,-.006),(r-.003,-.006),(r+.001,-.004),(r+wall,.002),(r+wall,h-.002),
          (r+.002,h),(r+.001,h+.00025),(r,h),(r,.0004),(.0001,.0004)]
 b.add('glaze',o+rotate(turn(0,profile),angle),porcelain,21+.43*(t-21),40+j)
 if k!='olive_oil':
  line=xyz(-r-A([0,.006,.014,.018,.018,.015,.008,0]),0,h*A([.82,.84,.8,.73,.41,.29,.20,.19]))
  b.add('glaze',tube(o+rotate(line,angle),.0037,14),porcelain,21.,40+j)
 if k=='reserve':
  for ml in [25,50,75,100,125]:
   z=ml*1e-6/(pi*r*r)
   b.add('alloy',o+rotate(turn(0,[(r+.003,z),(r+.003,z+.00064)]),angle),steel,21+.43*(t-21),40+j)
 if s.stock[k]<.0001:return
 level=surface(r,h,angle,s.stock[k]/s.density.get(k,1.))
 # Intersect a horizontal plane with the inclined inner wall and base.
 sn=sin(angle);cs=cos(angle)
 a=max(-r,-level/max(sn,1.e-8));c=min(r,(h*cs-level)/max(sn,1.e-8))
 if a>=c:return
 x=np.linspace(a,c,65)[:,None];f=np.linspace(-1,1,29)
 y=f*np.sqrt(np.maximum(0,r*r-x*x))
 z=(level+x*sn)/cs
 pos=o+rotate(xyz(x,y,z),angle)
 pos[:,:,2]+=np.minimum(.00067,h-z)*np.power((x*x+y*y)/(r*r),16)
 b.add('film' if k=='double_cream' else 'water',pos,colors[k],t,80+j,False)
def jets(s,b):
 from .surface import tube,colors
 for k in sizes:
  air=[e for e in s.air if e[0]==k]
  if not air:continue
  pos=A([e[3] for e in air])
  lengths=np.linalg.norm(A([e[4] for e in air]),axis=1)*.00625
  # Discrete packets integrated over the 160 Hz pour substeps.
  radius=np.sqrt(A([e[1] for e in air])*1e-6/(s.density.get(k,1.)*pi*np.maximum(.001,lengths)))
  if s.tool==k and s.stock[k]>0 and np.linalg.norm(pos[-1]-s.outlet)<.01:
   pos=np.vstack([pos,s.outlet]);radius=np.r_[radius,radius[-1]]
  if len(pos)<2:
   from .surface import blobs
   b.add('flux',blobs(pos,radius[0]),colors[k],air[0][2],4000+air[0][5])
  else:
   b.add('flux',tube(pos,radius,14),colors[k],air[0][2],4000+air[0][5])
