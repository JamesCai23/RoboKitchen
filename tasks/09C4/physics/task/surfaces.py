from .anatomy import *
from .fast import film as emulsion_fast,disturbance,lenses
from .flow import powder,jets,waves,emulsion,bowl_surface,bowl_grid

class Gallery:
 def __init__(self,m):
  self.food=m.food;self.parts=[];self.rng=np.random.default_rng(9814)
  self.build(m)
 def build(self,m):
  rng=self.rng
  porcelain=[.78,.73,.646];steel=[.53,.555,.57];walnut=[.38,.16,.056];blue=[.056,.174,.196]
  def part(i,material,geo,c,offset=0,key=None):
   v,f=geo;self.parts.append((i,material,pack(v+offset,f,c,21,i+1 if key is None else key)))
  for i,b in enumerate(m.b):
   R,H=b[8:10];r=.003 if i==5 else .005
   if i<=15 or i==19 or 20<=i<=23:
    z=[.007]*5+[.003]+[.005]*18
    a=R+r
    steelpot=i==0 or i==5
    mat='metal' if steelpot else 'glaze'
    profile=[(.0001,-z[i]),(.78*R,-z[i]),(R-.003,-z[i]+.0004),(R+.001,-.002),(a,.003),(a,H-.003),(a-.0003,H-.0006),(R+r*.5,H+.0004),(R+.0006,H),(R,H-.001),(R,.005),(.97*R,.001),(.88*R,0),(.0001,0)]
    v,f=lathe(profile,96 if i<6 else 64)
    c=color(v,steel if steelpot else porcelain)
    if 1<=i<=4:
     c[(v[:,2]>.032)&(v[:,2]<.037)]*=np.array([.23,.44,.45])
     c*=rng.uniform(.96,1.02,(len(c),1))
    part(i,mat,(v,f),c)
    part(i,mat,ring(R+r*.45,H-.0002,r*.54),steel if steelpot else porcelain)
    if i==0:
     for s in (-1,1):
      t=np.linspace(0,pi,32)
      part(i,mat,tube(xyz(s*(R+.004+.045*np.sin(t)**.63),.042*np.cos(t),.077+.008*np.sin(t)),.0054),steel)
      for d in (-1,1):
       v,f=oval(9,12)
       part(i,mat,(v*[.004,.005,.005],f),steel,[s*R,d*.042,.077])
     part(i,mat,ring(R+.005,.011,.0013),[.31,.31,.31])
    if i in (10,13,15):
     t=np.linspace(0,pi,21)
     part(i,mat,tube(xyz(-R-.002-.026*np.sin(t),0,H*(.5+.36*np.cos(t))),.0052),porcelain)
     for j in range(1,5):
      part(i,mat,tube([[R*.1,-a,j*H/6],[R*.47,-a+.004,j*H/6]],.0008),blue)
    if i==5:
     # Keep the handle pivot on the outside of the bore through the pour.
     v,f=oval(12,20)
     part(i,mat,(v*[.004,.006,.005],f),steel,[-R-.005,0,H-.002])
     part(i,mat,tube([[-R-.006,0,H],[-R-.007,0,.127],[-R-.023,0,.205],[-R-.025,0,.221]],[.004,.004,.005,.003]),steel)
     part(i,'wood',tube([[-R-.015,0,.17],[-R-.022,0,.192],[-R-.026,0,.225],[-R-.027,0,.239]],[.005,.008,.008,.0025]),[.118,.046,.016])
   if i==17:
    part(i,'metal',lathe([(.0001,.011),(.072,.008),(.098,0),(.104,0),(.104,.003),(.099,.004),(.078,.013),(.042,.02),(.0001,.021)],92),steel)
    t=np.linspace(0,pi,24);part(i,'metal',tube(xyz(.029*np.cos(t),0,.019+.018*np.sin(t)**.58),.004),steel)
   if i==16:
    v,f=oval(26,24);x,y,z=v.T
    v=xyz(x*.019*(1-.24*z),y*.004+.004*x*x,(z+1)*.034)
    part(i,'wood',(v,f),combine([.317,.097,.025],[.68,.347,.114],.51+.22*np.cos(x*33+5*z)))
    part(i,'wood',tube([[0,0,.045],[0,0,.07],[.011,0,.19],[.021,0,.267],[.021,0,.274]],[.008,.005,.006,.008,.002]),walnut)
   if i==18:
    v,f=oval(12,24,.43,.46)
    part(i,'metal',(v*[.0013,.021,.036],f),steel,[0,0,.036])
    part(i,'wood',tube([[0,0,.059],[0,0,.066],[.006,0,.132],[.006,0,.142]],[.005,.009,.008,.002]),[.072,.035,.017])
   if i>=24:
    # Crust, porous crumb and blistered oven spring on both faces
    ph=rng.uniform(-pi,pi)
    theta=2*pi*np.arange(135)/135
    r=np.r_[np.linspace(.001,.93,44),.969,.987,1.,1.,.984,.948,.911,np.linspace(.87,.001,14)][:,None]
    height=np.r_[np.ones(44),.978,.871,.61,-.67,-.922,-.979,-.995,-np.ones(14)][:,None]
    x=sp(np.cos(theta),.84)*r;y=sp(np.sin(theta),.84)*r
    pit=np.zeros_like(x)
    for _ in range(156):
     a,b=rng.uniform(-1,1,2);size=rng.uniform(.011,.053)
     pit+=np.exp(-((x-a+.24*(y-b))**2+.53*(y-b)**2)/size**2)
    crust=clip((r-.865+.032*np.sin(9*theta+ph)+.014*np.sin(19*theta))*16)
    pit=clip(pit)*(1-crust)
    blister=.24*np.sin(15*theta+ph+2*y)+.22*np.sin(35*theta+ph)+rng.normal(0,.18,x.shape)
    notch=clip((np.cos(19*x+3*y+ph)-.72)*4)*clip(5*y)
    skin=1+.034*np.sin(3*theta+ph)+.042*np.cos(5*theta-ph)+crust*(.036*blister-.063*notch)
    toast=clip(.46+blister+.29*notch)
    crumb=combine([.465,.232,.093],[1,.83,.52],clip(.68+rng.normal(0,.154,x.shape)))
    c=combine(crumb,combine([.099,.022,.005],[.695,.29,.047],toast),crust)
    h=.013*height*(1-.42*pit+crust*(.12*blister-.17*notch)+rng.normal(0,.026,x.shape))
    v=xyz(.049*x*skin,.033*(y*skin+.055*np.sin(4*x+ph)),np.maximum(-.013,h))
    part(i,'crumb',(v,grid(len(r),len(theta))),clip(c*(1-.66*pit[:,:,None])).reshape(-1,3))
  # Work cart and boards use rounded wood edges and a shallow stoneware trivet
  def board(x,y,z,sx,sy,h,c,key):
   v,f=oval(17,72,.111,.13)
   p=v*[sx*.5,sy*.5,h/2]+[x,y,z-h/2]
   grain=1+.09*np.sin(255*p[:,1]+2.4*np.sin(p[:,0]*27))+.04*np.sin(781*p[:,1])
   part(-1,'wood',(p,f),np.asarray(c)*grain[:,None],key=key)
  board(.151,-.438,.916,1.49,.648,.041,[.392,.218,.104],400)
  for x in (-.54,.84):
   for y in (-.17,-.69):
    part(-1,'metal',lathe([(.026,.0),(.026,.88)]),steel,[x,y,0],401)
  board(.042,-.579,.928,.235,.188,.012,walnut,402)
  for j in range(4):
   x,y=m.b[1+j,:2]
   board(x+.006,y-.133,.930,.151,.085,.014,[.433,.195,.062],410+j)
  part(-1,'glaze',lathe([(.0001,0),(.106,0),(.109,.016),(.106,.023),(.0001,.023)]),blue,[.267,-.318,.916],420)
  for i in [5,16,18]:
   x,y=m.b[i,:2];r=[.058,.027,.028][[5,16,18].index(i)]
   part(-1,'metal',lathe([(r,0),(r,.038),(r-.002,.038),(r-.002,0)]),steel,[x,y,.916],421+i)
 def bodies(self,m,cache=None):
  res={}
  # The rigid part list is fixed. Retain immutable spans only while the
  # complete pose and all inputs of the wall-temperature law agree.
  keys=[]
  for i,b in enumerate(m.b):
   key=b[:4].tobytes()
   if i==0:key=(key,m.panT)
   elif 1<=i<=4:key=(key,m.bowlT[i],b[13],b[50]>.0001)
   elif i in (16,5,17):key=(key,b[13],b[8],b[9])
   keys.append(key)
  for j,(i,mat,(a,f)) in enumerate(self.parts):
   if i==-1:res.setdefault(mat,[]).append((a,f));continue
   if cache is not None and j in cache and cache[j][0]==keys[i]:
    res.setdefault(mat,[]).append((cache[j][1],f))
    continue
   b=m.b[i];v=a.copy()
   v[:,:3]=transform(a[:,:3],b[:3],b[3])
   if i==5 and np.max(a[:,2])>.12:
    pivot=np.array([[-b[8]-.006,0,b[9]]]);v[:,:3]=a[:,:3]-pivot+transform(pivot,b[:3],b[3])
   if i==0:
    v[:,6]=m.panT-(m.panT-21)*clip(a[:,2]*2.4+np.maximum(abs(a[:,0])-.1,0)*11)
   elif 1<=i<=4:v[:,6]=m.bowlT[i]+(m.b[i,13]-m.bowlT[i])*.23*clip(1-a[:,2]/.05)*(b[50]>.0001)
   elif i in (16,5,17):v[:,6]=b[13]-(b[13]-21)*clip(a[:,2]*3.7)
   else:v[:,6]=21.
   if cache is not None:cache[j]=(keys[i],v)
   res.setdefault(mat,[]).append((v,f))
  return {k:joined(v) for k,v in res.items()}
 def liquid(self,m,selection=None):
  film=[];drops=[];b=m.b
  for i in (range(20) if selection is None else selection):
   u=b[i]
   if u[50]<1.e-7:continue
   R,H=u[8:10];T=u[13]
   if R<.001:continue
   col=np.array([.628,.295,.067])
   if i==6 or (i==0 and u[34]<.002):col=np.array([.467,.286,.059])
   dairy=clip((u[36]+u[38]*2.3)/u[50]*2.69)
   col=combine(col,[.917,.764,.543] if i<6 else [.96,.896,.748],dairy)
   # plane clipped at tilted rim. Integrate cross section to find the fill.
   n,l=(96,252) if i<6 else (28,78)
   if i<6:rr,x,y=bowl_grid(R)
   else:
    rr=np.linspace(.0002,.999,n)[:,None];theta=2*pi*np.arange(l)/l
    x=(R-.0002)*rr*np.cos(theta);y=(R-.0002)*rr*np.sin(theta)
   tilt=u[3];h=u[28];u0=x/R
   foam=np.zeros_like(x)
   if 1<=i<=4:
    dz,foam=disturbance(m,i,x,y,u)
    wave=.000035*np.sin(97*x+41*y+8*m.seconds)*np.cos(101*y-5*m.seconds)
    z=np.clip(u[28]+wave+dz,.00012,H);tint=col
    if dairy>0:
     tint,relief=emulsion_fast(m,i,x,y,u,rr,col,dairy)
     z=np.clip(z+relief*clip(np.minimum(z,H-z)/.001),0,H)
    valid=z>0
   elif abs(tilt)>.02:
    c=cos(tilt);s=sin(tilt)
    lo,hi=-R-H,H+R;target=min(H,h)
    for _ in range(13):
     middle=(lo+hi)/2
     z0=np.clip((middle+s*x)/max(.001,abs(c)),0,H)
     if (z0*rr).mean()*2>target:hi=middle
     else:lo=middle
    z=z0 if c>=0 else H-z0
    valid=z0>.00001
   else:
    dz,foam=disturbance(m,i,x,y,u) if i<6 else (0.,0.)
    wave=(.000035+.0008*m.bubble*(i==0)+min(.0013,abs(u[30])*.0003))*np.sin(97*x+41*y+8*m.seconds)*np.cos(101*y-5*m.seconds)
    z=h+wave+dz
    z=np.clip(z,.00012,H);valid=z>0
   if not 1<=i<=4:tint=col
   if i in (0,5) and dairy>0:
    tint,relief=emulsion_fast(m,i,x,y,u,rr,col,dairy)
    z=np.clip(z+relief*clip(np.minimum(z,H-z)/.001),0,H)
   f=grid(n,l)
   f=f[:,::-1].copy() if valid.all() else f[valid.ravel()[f].all(1)][:,::-1].copy()
   diffuse=(.975+.026*np.cos(89*x+np.sin(156*y)+m.seconds*.85)*np.sin(115*y-1.4*m.seconds))
   # convection, cooling at wall, incoming plume from actual drops
   temp=T+(1-rr**2)*0.27*np.tanh((T-21)/46)*np.sin(56*x+45*y+2*m.seconds)
   if i<5:temp=temp+np.clip(m.temp_delta[i],-12,12)*.15*rr**7
   if i==0:
    incoming=m.d[(m.d[:,6]>0)&np.isin(m.d[:,8],[6,10,13,15])]
    if len(incoming):
     h0=incoming[incoming[:,2].argmin()]
     w=np.exp(-((x-h0[0]+u[0])**2+(y-h0[1]+u[1])**2)/.00031)
     temp+=.17*(h0[7]-T)*w;diffuse+=w*.136
   if 1<=i<=4 and dairy>0:
    from .relief627 import kernels as exact
    from .fast import addr
    pts=np.empty((x.size,8),'f')
    assert temp.shape==x.shape and tint.shape==(*x.shape,3)
    exact().bowl_vertices(x.size,i,*addr(x,y,z,u,tint,diffuse,foam,temp),np.cos(tilt),np.sin(tilt),pts.ctypes.data)
    liquid=pts,f
   else:
    v=xyz(x,y,z)
    albedo=diffuse[:,:,None]*tint
    if i<6 and u[36]>.00001:
     albedo=combine(albedo,[.982,.908,.761],.76*foam)
    liquid=pack(transform(v,u[:3],tilt),f,albedo.reshape(-1,3),temp.ravel(),500+i)
   film.append(liquid)
   if i<6 and abs(tilt)<.02:
    # Meniscus, dispersed oil lenses, small steam bubbles. Each follows the local flow.
    film.append(lenses(m,i,col,dairy,liquid))
  return joined(film+jets(m)) if selection is None else film
 def snapshot(self,m):
  out=self.bodies(m)
  out['tissue']=self.food.snapshot(m)
  out['liquid']=self.liquid(m)
  out['powder']=powder(m)
  return out
