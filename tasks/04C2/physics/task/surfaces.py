"""Metric procedural surfaces. Shape, optical parameters and heat share vertices."""
from .model import *
from functools import lru_cache
from math import tau
import zlib
lin=np.linspace
def coords(x,y,z):
    return np.stack(np.broadcast_arrays(x,y,z),axis=-1)
def wave(x,y,seed=0):
    return (.42*np.sin(3.18*x+1.4*y+seed+np.cos(y*5.8))+.33*np.cos(4.49*y-1.95*x+.5*seed)+.25*np.cos(6*x+3.8*y+seed))
def grain(x,y,a=0):
    return sum(wave(x*k,y*k,a+k)/k**.73 for k in (1,2.8,6.7,14.3))
def tone(rgb,var):
    return np.array(rgb)*np.asarray(var)[...,None]
@lru_cache(None)
def grid(n,m):
    q=np.arange(n*m,dtype='i4').reshape(n,m)[:-1,:-1].ravel()
    return q[:,None]+np.array([0,1,m,1,m+1,m],np.int32)
@dataclass
class Surface:
    a:np.ndarray
    faces:np.ndarray
    optical_source:object=None
    placement:object=None
    def move(self,p,M=None,T=None):
        a=self.a.copy()
        if M is not None:a[:,:3]=a[:,:3]@M.T
        a[:,:3]+=p
        if T is not None:a[:,6]=T
        placement=(self,np.array(p,copy=True),None if M is None else np.array(M,copy=True))
        return Surface(a,self.faces,self if self.optical_source is None else self.optical_source,placement)

class PlacedSurface:
    """Freeze one solved local mesh and the transform also consumed by USD."""
    def __init__(self,shape,p,matrix,temperature_delta):
        shape.a.flags.writeable=False
        shape.faces.flags.writeable=False
        self.a,self.faces=shape.a,shape.faces
        self.optical_source=shape
        p,matrix=p.copy(),matrix.copy()
        p.flags.writeable=matrix.flags.writeable=False
        self.placement=shape,p,matrix
        self.temperature_delta=temperature_delta

    def material_mesh(self):
        # Use the same rounding order as Surface.move. No access to the live
        # kitchen is necessary after the native render has been requested.
        shape,p,matrix=self.placement
        mesh=shape.move(p,matrix)
        if self.temperature_delta is not None:mesh.a[:,6]+=self.temperature_delta
        mesh.a.flags.writeable=False
        return mesh

class Patch:
    def __init__(self):
        self.v=[]
        self.f=[]
        self.base=0
    def add(self,pos,color,T=21.,rough=.42,metal=0.,opacity=1.,reverse=False):
        n,m,_=pos.shape
        a=np.empty((n,m,10),np.float32)
        a[:,:,:3]=pos
        a[:,:,3:6]=color
        a[:,:,6]=T
        a[:,:,7]=rough
        a[:,:,8]=metal
        a[:,:,9]=opacity
        f=grid(n,m).reshape(-1,3)
        self.v.append(a.reshape(-1,10))
        self.f.append((f[:,::-1] if reverse else f)+self.base)
        self.base+=n*m
    def finish(self):return Surface(np.concatenate(self.v),np.concatenate(self.f))
    def lathe(self,rz,col,*args,n=72,at=(0,0,0),flutes=0,**kw):
        r,z=np.asarray(rz).T[:,:,None]
        u=lin(0,tau,n+1)[None,:]
        if flutes:r=r+.00032*np.cos(u*flutes)
        self.add(coords(r*np.cos(u),r*np.sin(u),z)+at,col,*args,**kw)
    def tube(self,path,r,col,*args,n=8,**kw):
        path=np.asarray(path)
        tangent=np.gradient(path,axis=0)
        def unit(v):return v/(np.linalg.norm(v,axis=1)[:,None]+1.e-12)
        tangent=unit(tangent)
        normal=unit(np.cross(tangent,np.eye(3)[np.argmin(abs(tangent).max(axis=0))]))
        u=lin(0,tau,n+1)[None,:,None]
        v=normal[:,None,:]*np.cos(u)+np.cross(tangent,normal)[:,None,:]*np.sin(u)
        self.add(path[:,None,:]+np.asarray(r).reshape(-1,1,1)*v,col,*args,**kw)
    def handle(self,path,radii,col,rough=.34,metal=0,n=20):
        self.tube(path,radii,col,21,rough,metal,n=n)
steel=(.77,.787,.80)
sand=(.75,.59,.41)
orange=(.96,.387,.102)
ebony=(.185,.176,.181)
def fittings():
    d={}
    a=Patch()
    u=lin(0,tau,241)[None,:]
    R=lin(.0001,1.,96)[:,None]
    x=.162*np.sign(np.cos(u))*np.abs(np.cos(u))**.19
    y=.112*np.sign(np.sin(u))*np.abs(np.sin(u))**.19
    X=x*R
    Y=y*R
    g=.994+.052*grain(X*12,Y*165)+.021*np.sin(3300*Y+4*wave(X*6,Y*14))+.04*np.sin(17*X+105*Y)
    a.add(coords(X,Y,.016),tone((.89,.73,.52),g),rough=.53,reverse=True)
    r=np.array([.001,.989,1,1.007,1.007,1])[...,None]
    z=np.array([0,0,.001,.003,.013,.016])[:,None]
    a.add(coords(r*x,r*y,z),sand,rough=.51)
    d['Board']=a.finish().move((-.15,.004,0))
    a=Patch()
    # Ground on a narrow glass foot. The base above the foot has an air
    # interface and does not share an entire plane with the countertop.
    a.lathe([(0.,.0024),(.035,.0023),(.040,.0019),(.0425,.0003),(.0432,0),
             (.045,0),(.0462,.00065),(.048,.0017),(.057,.0024),(.07,.005),
             (.083,.014),(.096,.03),(.106,.052),(.112,.078),(.114,.083),
             (.114,.085),(.112,.087),(.108,.086),(.107,.084),(.105,.065),
             (.097,.041),(.085,.022),(.066,.006),(0,.006)],(.96,.99,.98),21,.035,0,.165,n=112)
    d['Bowl']=a.finish().move(xyz(BOWL,0))
    a=Patch()
    a.lathe([(0,.005),(.078,.004),(.079,.001),(.081,0),(.084,.001),(.085,.003),(.108,.005),(.125,.009),(.14,.016),(.151,.02),(.153,.022),(.153,.024),(.151,.025),(.147,.024),(.128,.016),(.111,.010),(.104,.009),(0,.009)],(.985,.774,.789),21,.19,n=168)
    a.lathe([(.145,.0235),(.1454,.0242),(.1459,.0246),(.1467,.024),(.147,.0238)],(.96,.68,.68),21,.21,n=168)
    d['Plate']=a.finish().move(xyz(PLATE,0))
    a=Patch()
    a.lathe([(0,0),(.092,0),(.108,.002),(.12,.009),(.13,.022),(.136,.039),(.138,.049),(.137,.052),(.134,.052),(.133,.048)],(.29,.30,.32),21,.23,.76,n=136)
    # Graphite coating, with independent mineral flecks in the inner cooking field.
    r,z=np.array([(.134,.049),(.13,.033),(.125,.021),(.119,.014),(.112,.009),(.106,.0071),
                  *[(v,.0071) for v in lin(.105,0,78)]]).T[:,:,None]
    a0=lin(0,tau,273)[None,:]
    x,y=r*np.cos(a0),r*np.sin(a0)
    g=grain(x*80,y*80,.52)
    v=wave(x*731,y*763,2.8)
    coating=np.clip(.265+.021*g+.104*np.maximum(v-.60,0.)/.4,.195,.389)
    a.add(coords(x,y,z),tone((.956,.985,1.),coating),21,.342-.046*g,.058)
    a.lathe([(.133,.051),(.134,.0522),(.137,.0523),(.138,.051)],steel,21,.226,.85,n=136)
    for sign in (-1,1):
        a.handle([(sign*.014,-.13,.032),(sign*.012,-.144,.042),(sign*.009,-.165,.056),(sign*.005,-.188,.061)],[.005,.005,.005,.006],steel,.19,.92)
    a.handle([(0,-y,z) for y,z in [(.166,.057),(.174,.06),(.19,.064),(.24,.07),(.305,.076),(.327,.078),(.333,.078),(.334,.078)]],[.008,.013,.015,.014,.016,.013,.006,0],ebony)
    d['Pan']=a.finish().move(xyz(PAN,FLOOR-.0071))
    return d

@lru_cache(1)
def tools():
    out={}
    a=Patch()
    yy=lin(-.049,.050,38)[None,:]
    dz=.007*((yy+.018)/.068)**5
    x=np.array([0,.00045,.0011,.0013,.0012,-.0012,-.0013,-.0011,-.00045,0])[:,None]
    z=np.array([0,.002,.012,.027,.033,.033,.027,.012,.002,0])[:,None]
    a.add(coords(x,yy,dz+z*(1-.31*((yy+.049)/.099)**8)),steel,21,.204,.97)
    a.handle([(0,t,z) for t,z in [(-.044,.022),(-.052,.03),(-.063,.045),(-.067,.052)]],[.006,.008,.007,.008],steel,.17,.92)
    a.handle([(0,-.067,.047),(0,-.07,.051),(0,-.08,.077),(0,-.11,.151),(0,-.112,.16),(0,-.112,.162)],[.007,.011,.010,.012,.008,0],(.34,.175,.089))
    for z in (.072,.133):a.tube([[-.011,-.078-.4*(z-.072),z],[.011,-.078-.4*(z-.072),z]],.0018,steel,21,.16,.9)
    out['Knife']=a.finish()
    a=Patch()
    for x in (-.009,-.003,.003,.009):
        a.handle([(x,.003,0),(x,.003,.002),(x,.001,.013),(x,-.004,.027),(.90*x,-.007,.034)],[.00015,.00084,.0011,.00135,.00175],steel,.17,.93,10)
    a.handle([(0,-.007,.031),(0,-.009,.035),(0,-.012,.042),(0,-.018,.053),(0,-.035,.095),(0,-.056,.156),(0,-.059,.168),(0,-.059,.17)],[.008,.0105,.0075,.003,.0039,.007,.005,0],steel,.18,.94)
    out['Fork']=a.finish()
    a=Patch()
    u=lin(0,tau,58)
    for ang in lin(0,pi,9,endpoint=False):
        r=.026*np.sin(u)*(1-.34*np.cos(u))
        a.tube(coords(r*np.cos(ang),r*np.sin(ang),.045*(1+np.cos(u))+.0009),.00076,steel,21,.17,.95)
    a.lathe([(.003,.085),(.008,.089),(.009,.094),(.009,.109),(.008,.11)],steel,21,.18,.89)
    a.lathe([(.008,.107),(.012,.11),(.013,.119),(.011,.177),(.013,.208),(.012,.213),(.008,.216),(0,.217)],ebony,21,.39,n=48,flutes=18)
    out['Whisk']=a.finish()
    a=Patch()
    a.lathe([(0,0),(.017,0),(.021,.001),(.023,.003),(.024,.028),(.023,.031),(.0215,.031),(.020,.029),(.019,.004),(0,.004)],(.89,.977,.985),21,.075,0,.26)
    out['Cup']=a.finish()
    a=Patch()
    a.lathe([(0,0),(.014,.0004),(.024,.003),(.031,.011),(.035,.022),(.035,.027),(.033,.028),(.031,.026),(.031,.019),(.028,.012),(.022,.006),(.013,.003),(0,.0025)],(.235,.233,.245),21,.26)
    a.handle([(0,-.032,.018),(0,-.042,.032),(0,-.051,.051),(0,-.082,.134),(0,-.107,.2),(0,-.108,.205),(0,-.108,.207)],[.005,.005,.004,.007,.011,.008,0],ebony)
    a.handle([(0,-.078,.123),(0,-.081,.132)],[.008,.008],(.68,.08,.05))
    out['Ladle']=a.finish()
    a=Patch()
    y=lin(-.039,.039,41)[None,:]
    width=.036-.008*(y/.039)**10
    x=lin(-1,1,24)[:,None]
    z=.0004+.0003*x**4+.0003*(y/.039)**4
    v=coords(width*x,y,z)
    a.add(v,orange)
    v2=v.copy()
    v2[:,:,2]+=.0012-.0007*y/.039
    a.add(v2,orange,reverse=True)
    for f in (lambda t:t[0],lambda t:t[-1],lambda t:t[:,0],lambda t:t[:,-1]):a.add(np.stack((f(v),f(v2))),orange)
    for x in (-.011,.011):
        a.handle([(x,-.026,.002),(x,-.044,.005),(x,-.063,.041),(x,-.083,.07),(0,-.095,.082)],[.0019]*5,steel,.22,.94)
    a.handle([(0,-.089,.079),(0,-.098,.085),(0,-.137,.115),(0,-.185,.151),(0,-.188,.154)],[.004,.011,.01,.012,0],ebony)
    out['Turner']=a.finish()
    a=Patch()
    a.lathe([(.028,.005),(.04,.026),(.04,.029),(.038,.03),(.037,.027),(.027,.005)],steel,21,.25,.85)
    for i in lin(-.028,.028,31):
        v=sqrt(.028**2-i**2)
        if v<1e-5:continue
        a.tube([[i,-v,.005],[i,0,.0004],[i,v,.005]],.0002,steel,21,.28,.93,n=4)
        a.tube([[-v,i,.005],[0,i,.0008],[v,i,.005]],.0002,steel,21,.28,.93,n=4)
    a.handle([(0,-.039,.023),(0,-.051,.046),(0,-.067,.121),(0,-.071,.131),(0,-.071,.132)],[.004,.006,.0075,.007,0],steel,.25,.78)
    out['Sieve']=a.finish()
    a=Patch()
    a.tube([(0,-.015,0),(0,0,.002),(0,.01,.004)],.00074,(.32,.55,.14))
    for j,theta in enumerate((-.38,1.27,2.80,4.17)):
        t=lin(0,1,38)[:,None]
        l=lin(-1,1,15)[None,:]
        w=.008*np.sin(pi*t)**.76*(1+.077*np.sin(68*t))
        x=(.024-.0014*j)*t
        y=w*l
        z=.002+.006*t+.0011*l*l+.002*np.sin(t*5+.35*j)+.00033*np.sin(33*t-3*abs(l))
        a.add(coords(x*cos(theta)-y*sin(theta),x*sin(theta)+y*cos(theta),z),tone((.243,.448,.132),1+.22*grain(x*95,y*215,j)+.31*(abs(l)<.1)),21,.454)
        a.tube(coords(x[:,0]*cos(theta),x[:,0]*sin(theta),z[:,7]+.0001),.00019,(.54,.68,.17))
    out['Mint']=a.finish()
    for mesh in out.values():
        mesh.a[:,2]-=mesh.a[:,2].min()
    return out

@lru_cache(8)
def peel_stock(i,k):
    t=lin(-.103,1,83)[:,None]
    u=lin(k*pi/2,(k+1)*pi/2,17)[None,:]
    q=t.clip(0,1)
    x,y=axis(i,t)
    cx,cy=axis(i,.5)
    rd=np.where(t<0,.0046-.014*t,profile(i,q))
    thick=.0039-.0027*(t<0)
    mid=(k+.5)*pi/2
    x=x-cx-.011*(t<0)*np.sin(t*18)
    y=y-cy
    z=.011*(t<0)*np.sin(-t*13)
    def layer(r):
        return coords(x,y+r*np.cos(u),z+r*np.sin(u))
    out=layer((rd+thick)*(1+.017*np.cos(4*u+.42*t)+.004*wave(5*t,4*u)))
    inn=layer(rd*(1+.026*np.cos(3*u+.42*t)))
    # A released sector retains transverse cupping, longitudinal curl and
    # asymmetric curvature from its own position on the fruit.
    across=(u-mid)*rd
    bend=.013*np.cos(mid)*(2*q-1)**2+.011*np.sin(4.7*t+i+.66*k)
    end=.0095*(.65+.35*np.cos(mid))*np.maximum(0.,(q-.67)/.33)**2
    target=coords((.202-.007*i)*(t-.5),bend+across,
                  .0016*(1+np.cos(7*t+k))+.005*(u-mid)**2+end+.014*np.maximum(-t,0.))
    target[:,:,2]-=target[:,:,2].min()
    inner_target=target.copy()
    inner_target[:,:,2]+=thick
    hue=grain(t*7,u*1.7,3*i)
    mott=wave(t*38,u*6,3*i)+.52*wave(t*59,u*8,6)
    v=(1+.043*hue-.36*(mott>1.07)-.32*(mott>1.23)-.29*(t<0)-.32*(t>.981)-.34*(t<-.09))
    color=tone((1.,.849,.14),v)
    color[:,:,0]-=.1*(t<.06)
    # Fine longitudinal ribs, ripening gradients and dark clustered lenticels.
    ridge=np.cos(5*u+.41*q+i*.39)
    blush=np.exp(-((q-.115)/.17)**2)+.71*np.exp(-((q-.96)/.10)**2)
    color[:,:,0]*=(1-.14*blush+.021*ridge)
    color[:,:,1]*=(.995-.068*blush+.026*ridge)
    color[:,:,2]*=(.95+.24*blush)
    speckle=np.maximum(mott-.52,0)**2
    color*=np.clip(1-.63*speckle,.38,1.)[:,:,None]
    return t,out,inn,target,inner_target,color,.44+.05*hue+.07*speckle,tone((.98,.899,.624),.98+.055*hue)

def peel(i,k,f,relaxed=0.):
    a=Patch()
    t,outer,inner,outer_target,inner_target,color,rough,inner_color=peel_stock(i,k)
    lift=np.maximum(0.,f-t)
    swing=1.47*(1.-np.exp(-lift*6.3))*min(1.,f*9.)
    mid=(k+.5)*pi/2
    offset=coords(.029*lift*(1-np.cos(swing)),(.045 if k<2 else .057)*np.sin(swing)*np.cos(mid),
                  (.033 if k<2 else .0)*np.sin(swing)+.022*lift*np.sin(swing))
    out=outer+offset
    inn=inner+offset
    correction=np.maximum(0.,-seat(i)-.004-np.minimum(out[:,:,2],inn[:,:,2]))
    out[:,:,2]+=correction
    inn[:,:,2]+=correction
    if relaxed:
        out+=relaxed*(outer_target-out)
        inn+=relaxed*(inner_target-inn)
    a.add(out,color,22,rough)
    a.add(inn,inner_color,22,.56,reverse=True)
    for idx,brown in ((-1,(.30,.183,.085)),(0,(.58,.407,.16))):
        a.add(np.stack((inn[idx],out[idx])),brown,22,.63)
    for j in (0,-1):
        a.add(np.stack((inn[:,j],out[:,j])),(.89,.705,.292),22)
    for j in (3,9,13):
        p=inn[8:,j].copy()
        p[:,2]+=.00055*sin(j)*np.sin(14*t[8:,0])*f
        a.tube(p,.00032,(.96,.853,.612),22)
    return a.finish()
@lru_cache(128)
def flesh(i,j):
    a=Patch()
    u=lin(0,tau,43)[None,:]
    t=lin(j/N,(j+1)/N,8)[:,None]
    cx,cy=axis(i,(j+.5)/N)
    def position(t,r):
        x,y=axis(i,t)
        r=r*profile(i,t)*(1+.026*np.cos(3*u+.42*t))
        return coords(x-cx,y-cy+r*np.cos(u),seat(i)+r*np.sin(u))
    a.add(position(t,1),tone((.998,.89,.643),.98+.038*grain(t*16,u*3)),22,.381)
    for v in (t[0,0],t[-1,0]):
        r=lin(0,1,19)[:,None]
        radial=abs(np.sin(1.5*u+.31*v))
        pits=((radial<.17)&(r<.46)&(r>.21))*(.85+.15*np.sin(56*r))
        fleck=grain(r*np.cos(u)*3,r*np.sin(u)*3,v)
        a.add(position(v,r),tone((1,.913,.705),.99-.24*pits-.06*(radial<.28)*(1-r)+.022*fleck),22,.287,reverse=v==t[0,0])
    return a.finish()
@lru_cache(8)
def shell(i,sign):
    a=Patch()
    u=lin(0,tau,89)[None,:]
    v=lin(0,1,25)[:,None]
    crack=.068*wave(u*3.8,u*.5,i)+.029*np.sin(u*37)
    w=(1-v)*crack+sign*v*pi/2
    r=(.022-.0004*i)*np.cos(w)*(1-.097*np.sin(w))
    def skin(d):return coords((.0295-.0007*i-d)*np.sin(w),(r-d*np.cos(w))*np.cos(u),(r-d*np.cos(w))*np.sin(u))
    a.add(skin(0),tone((.974,.936,.865),.99+.018*grain(u*6,v*17,i)),12+i,.535,reverse=sign<0)
    a.add(skin(.00039),(.995,.95,.901),12+i,.27,reverse=sign>0)
    a.add(np.stack([skin(0)[0],skin(.00039)[0]]),(.896,.83,.724),12+i)
    m=a.finish()
    # Both halves share one fracture profile and a single centre.
    return m
@lru_cache(2)
def albumen(i):
    # A continuous ovoid with the same polarity as the inner shell.
    patch=Patch()
    u=lin(0,tau,65)[None,:]
    v=lin(-pi/2,pi/2,45)[:,None]
    r=(.0211-.0004*i)*np.cos(v)*(1-.097*np.sin(v))
    patch.add(coords((.0286-.0007*i)*np.sin(v),r*np.cos(u),r*np.sin(u)),(.98,.942,.727),12+i,.146,0,.42)
    return patch.finish()
def blob(xyz,r,color,temp,rough=.23,alpha=1.,j=0,n=18):
    a=Patch()
    u=lin(0,tau,2*n)[None,:]
    v=lin(-pi/2,pi/2,n)[:,None]
    radius=np.cos(v)*(1+.024*wave(u,v,j))
    a.add(np.array(xyz)+coords(radius*np.cos(u),radius*np.sin(u),np.sin(v))*r,color,temp,rough,0,alpha)
    return a.finish()
@lru_cache(2)
def cavity(key):
    # Interior cross sections from the glass and ladle wall profiles, in metres.
    # Integrate annular columns up to the local lip and keep material clear of the wall.
    if key=='Ladle':
        radius=.03087
        sections=[(0,.00255),(.013,.00305),(.022,.00605),(.028,.01205),(.03087,.01905)]
        rim=.026
    else:
        radius=.01895
        sections=[(0,.004),(.01895,.004)]
        rim=.029
    u=lin(0,tau,77)[None,:]
    r=radius*lin(0.,1.,45)[:,None]
    x,y=r*np.cos(u),r*np.sin(u)
    floor=np.interp(r,*zip(*sections))
    # Integrate piecewise-linear depth on each actual triangle, including rim facets.
    delta=np.diff(r,axis=0)*sin(tau/76)/6
    weights=np.zeros_like(x)
    A=delta*r[:-1]
    B=delta*r[1:]
    weights[:-1,:-1]+=A
    weights[:-1,1:]+=A+B
    weights[1:,:-1]+=A+B
    weights[1:,1:]+=B
    return x,y,floor,rim,weights

def contained(key,m,T,b,col,alpha):
    x,y,floor,rim,weights=cavity(key)
    volume=m/(1030. if key=='Ladle' else 920.)
    # Finite volume within the bowl. A steep pour leaves a draining layer against
    # the low side rather than projecting a horizontal disk through the metal.
    slope=sin(b.angle)/max(.14,cos(b.angle))
    slope*=.46 if key=='Ladle' else 1.
    relief=slope*x+.00021*(np.hypot(x,y)/x[-1,0])**17
    lo=floor.min()-relief.max()
    hi=rim-relief.min()
    for _ in range(25):
        level=(hi+lo)/2.
        thickness=np.maximum(0,np.minimum(rim,level+relief)-floor)
        amount=np.sum(thickness*weights)
        if amount>volume:hi=level
        else:lo=level
    a=Patch()
    wet=thickness>1.e-8
    spec=.197 if key=='Ladle' else .115
    def layer(points,show,reverse=False):
        a.add(points,col,T,spec,0,alpha,reverse)
        idx=a.f[-1]
        a.f[-1]=idx[show.ravel()[idx-(a.base-points.shape[0]*points.shape[1])].any(axis=1)]
    top=floor+thickness
    layer(coords(x,y,top),wet,True)
    layer(coords(x,y,floor),wet)
    layer(coords(x[-1:],y[-1:],np.stack([np.full_like(x[-1],floor[-1,0]),top[-1]])),np.repeat(wet[-1:],2,axis=0))
    return a.finish().move(b.p,rot(b.angle))

def pool(p,R,h,col,T,amp,phase,alpha=1.):
    a=Patch()
    t=lin(0,1,31)[:,None]
    u=lin(0,tau,92)[None,:]
    x=t*np.cos(u)
    y=t*np.sin(u)
    v=grain(3*x,3*y,phase)+.44*wave(19*x,17*y,phase)+.26*wave(28*x,31*y,phase)
    r=R*(1+(.023 if R>.04 else .003)*wave(x,y,1))
    if amp:
        # Small rough fibres break up the wet surface without a polar seam.
        v+=.46*grain(x*7.3,y*9.8,phase+2.1)+.31*wave(26*x,31*y,phase+3.4)
        v=np.tanh(.86*v)
    z=h*(.93+.07*t**8)+amp*v

    a.add(coords(x*r,y*r,z),tone(col,1.+(.082 if amp else .02)*v),T,.21+.025*v,0,alpha,True)
    a.add(coords(x[-1:]*r[-1:],y[-1:]*r[-1:],np.array([z[-1],z[-1]*0])),col,T,.24,0,alpha,True)
    return a.finish().move(p)

@lru_cache(1)
def oil_template():
    m=pool((0.,0.,0.),1.,1.,(.80,.690,.272),21.,0.,.02,.32)
    xyz=m.a[:,:3].astype(float)
    q=xyz[m.faces]
    volume=abs(np.einsum('ij,ij->',q[:,0],np.cross(q[:,1],q[:,2])))/6.
    m.a[:,2]/=volume
    m.a.flags.writeable=False
    return m

@lru_cache(1)
def bowl_grid():
    u=lin(0,tau,113)[None,:]
    radius=lin(0,1,54)[:,None]
    x,y=radius*np.cos(u),radius*np.sin(u)
    faces=grid(*x.shape).reshape(-1,3)
    q=np.stack((x,y),axis=-1).reshape(-1,2)[faces]
    a,b=q[:,1]-q[:,0],q[:,2]-q[:,0]
    area=np.abs(a[:,0]*b[:,1]-a[:,1]*b[:,0])*.5
    weights=np.bincount(faces.ravel(),np.repeat(area/3,3),minlength=x.size).reshape(x.shape)
    return x,y,radius,weights

def bowl_contents(s):
    top,_,_,_,retained=s.pulp_profile()
    radius=np.interp(top,[p[1] for p in BOWL_WALL],[p[0] for p in BOWL_WALL])
    x,y,r,weights=bowl_grid()
    x=x*radius
    y=y*radius
    pulp=np.tanh(grain(x*71,y*74,.3)+.28*grain((x-y)*172,(x+y)*161,1.1))
    amplitude=min(.004,(top-.006)*.35)*(1-.91*s.dispersion)
    relief=amplitude*pulp
    piles=s.pulp_height(x+BOWL[0],y+BOWL[1]) if retained>0 else 0.
    if retained>0:
        piles*=retained/(1030.*radius**2*np.sum(weights*piles))
    # Shear breaks each original yolk into a diminishing coherent pocket
    # and dispersed droplets. Both contribute to its material pigment.
    coherent=(1.-s.dispersion)**3
    yolk_fraction=float(s.bowl_yolk.sum())*(1.-coherent)/max(1.e-12,float(s.mix.sum()))
    tint=1.-np.exp(-3.2*yolk_fraction)
    banana=(1.-tint)*np.array([.968,.88,.677])+tint*np.array([.988,.724,.22])
    fibre=np.minimum(1.,piles/.007)
    color=tone(banana,.985+(.051+.063*fibre)*pulp)
    # Dispersed egg white wets the continuous surface. Pulp ridges above
    # the liquid retain the rougher banana response.
    dispersed_white=max(0.,float(s.mix[2:].sum()-s.bowl_yolk.sum()))*s.dispersion
    wet_fraction=min(1.,dispersed_white/max(1.e-12,.20*float(s.mix.sum())))
    coating=wet_fraction*(1.-.55*fibre)
    dry_roughness=.266+.078*fibre+.034*pulp
    roughness=dry_roughness*(1.-coating)+.145*coating
    for i,centre in enumerate(s.egg_centres):
        white=(s.mix[2+i]-s.bowl_yolk[i])*(1-s.dispersion)
        if white>1.e-9:
            white_radius=.050*(white/(interior(i)-yolk_mass(i)))**(1./3)
            distance=np.hypot(x-s.white_centres[i,0]+BOWL[0],y-s.white_centres[i,1]+BOWL[1])
            film=np.clip(3.*(1.-distance/white_radius),0.,1.)
            color=color*(1-.20*film[:,:,None])+np.array([.977,.944,.758])*.20*film[:,:,None]
            roughness=roughness*(1.-film)+.104*film
            relief+=.0007*film
        available=s.bowl_yolk[i]*coherent
        if available<=1.e-9:
            continue
        yolk_radius=(3*available/(4*pi*1030.))**(1./3)*1.16
        dx=x-(centre[0]-BOWL[0])
        dy=y-(centre[1]-BOWL[1])
        distance=np.hypot(dx,dy*(1.+.09*i))
        footprint=distance/yolk_radius
        albumen=.37*np.clip(2.2-footprint,0.,1.)
        dome=np.sqrt(np.maximum(0.,1.-footprint**2))
        yolk=np.clip(12*dome,0.,1.)
        relief+=.74*yolk_radius*dome
        color=color*(1-albumen[:,:,None])+np.array([.982,.924,.676])*albumen[:,:,None]
        color=color*(1-yolk[:,:,None])+tone((.995,.486,.068),1+.027*pulp)*yolk[:,:,None]
        roughness=roughness*(1-albumen)*(1-yolk)+.128*(1-(1-albumen)*(1-yolk))
    # Integrate the surface's linear triangles. Raised yolk and pulp displace
    # the mixture beneath; their volume is already in the transferred lots.
    envelope=1.-r**4
    relief=(relief-np.sum(weights*envelope*relief)/np.sum(weights*envelope))*envelope
    floor=np.interp(np.hypot(x,y),[p[0] for p in BOWL_WALL],[p[1] for p in BOWL_WALL])
    neg=relief<0
    if np.any(neg):
        relief*=min(1.,float(np.min((top-floor[neg])/(-relief[neg]))))
    surface_T=s.batterT
    if s.flour>0:
        dx=x-(s.flour_centre[0]-BOWL[0])
        dy=y-(s.flour_centre[1]-BOWL[1])
        bed=np.maximum(0.,s.flour_radius()-np.hypot(dx,dy))*FLOUR_SLOPE
        bed*=s.flour/(FLOUR_DENSITY*radius**2*np.sum(weights*bed))
        covered=np.minimum(1.,bed/.00034)
        flour_color=tone((.966,.948,.894),1.+.028*grain(dx*175,dy*175))
        color=color*(1.-covered[:,:,None])+flour_color*covered[:,:,None]
        roughness=roughness*(1.-covered)+.82*covered
        surface_T=s.batterT+covered*(s.flour_temp-s.batterT)
        relief+=bed
    a=Patch()
    a.add(coords(x,y,top+relief+piles),color,surface_T,roughness,reverse=True)
    wall=[(0.,.006),*(p for p in BOWL_WALL if p[1]<top),(radius,top)]
    a.lathe(wall,banana,s.batterT,.252,n=112)
    return a.finish().move(xyz(BOWL,0.))

@lru_cache(24)
def domain(j,side,reverse=False):
    # A chord at 0.38R separates a segment whose radial fibres match the parent.
    lo,hi=((-pi/2,pi/2),(-pi/2,np.arcsin(.38)),(np.arcsin(.38),pi/2))[side]
    if reverse:lo,hi=-lo,-hi
    s=lin(lo,hi,70 if side!=2 else 34)[:,None]
    t=lin(-pi/2,pi/2,69)[None,:]
    x,y=np.broadcast_arrays(np.sin(s),np.cos(s)*np.sin(t))
    r=np.hypot(x,y)
    angle=j*2.399
    U=x*cos(angle)-y*sin(angle)+j*.47
    V=y*cos(angle)+x*sin(angle)-j*.19
    # Low-frequency edge variation and nonperiodic thermal contact texture.
    U,V=U+.059*wave(U*2.2,V*2.9,2*j),V+.086*grain(U*1.1,V*.96,3*j)
    a=wave(U*1.22,V*.92,j*5)
    b=grain(3.7*U,3.7*V,2.71*j)
    c=wave(13*U,V*12,3*j)
    d=grain(U*10,V*9,j*4)
    b=.65*b+.36*grain(U*1.68,V*2.27,7+j)
    c=.61*c+.33*wave(U*5.6,V*7.9,j+.83)
    d=.67*d+.33*wave(U*16.5,V*12.5,j*7.)
    R=1+.059*a+.016*b+.005*c
    return x*R,y*R,r,b,c,d
def skin_contact(x,y,b,c,d,pore,index,face):
    # Local thermal contact gain for a rough porous film. The fixed material
    # coordinates modulate the integrated centre/rim exposure on this face.
    broad=wave(1.24*x+.64*face,1.7*y,2.39*index+.8*face)
    return np.clip(.94+.93*broad+1.22*b+(.49 if face else -.41)*c+.76*d-.27*pore,.04,2.68)

def crumb_relief(w,t,q,index,cut):
    # Shared positive and negative relief on complementary torn surfaces.
    # Taper to zero at both skins so their material coordinates remain fixed.
    fleck=grain((t+w)*7,q*2.5,3*index)
    pulse=np.sin(np.pi*q)
    cell=np.clip((fleck-.42)*2.6,0.,1.)*pulse
    vein=grain(4.3*w+2.6*t,q*.74,1.93*index)
    if cut:
        bulge=pulse*(.00008+.00053*fleck+.00020*vein)-.00032*cell
    else:
        bulge=pulse*np.clip(.00086+.00052*vein+.00039*fleck-.00022*cell,.00018,.00168)
    shade=.987+.065*fleck+.041*vein-.28*(fleck<-.70)-.23*cell
    rough=.52+.084*fleck+.066*vein+.085*cell
    return bulge,shade,rough

def available_water(r):
    return np.clip((r.water/max(1.e-10,r.m)-.49)/.25,0.,1.)

def crust_pigment(gel,browning,gain,pore):
    wet=np.array([.951,.826,.492])
    set_colour=np.array([.979,.841,.493])
    skin=wet+(set_colour-wet)*gel[...,None]
    skin=skin*(1.-browning[...,None])+np.array([.623,.341,.125])*browning[...,None]
    return skin*np.clip(gain-.26*pore*gel,.46,1.13)[...,None]

def cake(r,side=0):
    a=Patch()
    x,y,u,b,c,d=domain(r.id,side,r.face)
    X=x*r.radius
    Y=y*r.radius
    h=r.thickness
    pore=np.clip((-d-.47)*2.9,0.,1.)
    z=h*(1.105-.33*u**4-.17*u**20+.046*b+.03*d-.081*pore*r.set[0,1])
    bend=r.bend*(np.maximum(y,0)**2+.5*x*x)
    low=bend
    high=z+bend
    # Indices refer to fixed material layers even after roll. The original underside
    # rises to the top and the skin with index 2 contacts the pan.
    if r.face:low,high=z+bend,bend
    def field(T,U):return T[0]+(T[1]-T[0])*np.clip((U-.73)*4.2,0,1)
    for j,Z in enumerate((low,high)):
        g=field(r.set[:,2*j],u)
        dry=field(r.brown[:,j],u)
        T=field(r.temp[:,2*j],u)
        # local rough contact and pulp porosity create islands of greater dry exposure
        contact=skin_contact(x,y,b,c,d,pore,r.id,j)
        browning=np.clip((dry*contact-.096)*1.46,0,1)
        col=crust_pigment(g,browning,1+.058*b+.05*c+.06*d,pore)
        oil_fraction=min(1.,r.oil/max(1.e-10,.035*r.m))
        rough=.288+.307*g+.065*c-.099*oil_fraction-.134*available_water(r)*np.clip((u-.73)*4.2,0,1)+.069*browning
        a.add(coords(X,Y,Z),col,T,rough,reverse=bool(j))
    def seam(ix,cut):
        q=lin(0,1,15)[:,None]
        w=x[ix]
        t=y[ix]
        bulge,shade,rough=crumb_relief(w,t,q,r.id,cut)
        Z=low[ix]+q*(high[ix]-low[ix])
        P=coords(X[ix]+bulge*(1 if cut else w),Y[ix]+bulge*(0 if cut else t),Z)
        dark=np.maximum(1-6*q,0)*field(r.brown[:,0],u[ix])+np.maximum(6*q-5,0)*field(r.brown[:,1],u[ix])
        color=tone((.964,.858,.648),shade-.25*dark)
        core=field(r.temp[:,1],u[ix])
        T=core+np.maximum(0,1-2*q)*(field(r.temp[:,0],u[ix])-core)+np.maximum(0,2*q-1)*(field(r.temp[:,2],u[ix])-core)
        a.add(P,color,T,np.clip(rough-.241*available_water(r)+.089*dark,.16,.68))
    for j in (0,-1):seam((slice(None),j),False)
    if side:seam((-1 if side==1 else 0,slice(None)),True)
    return a.finish()

class Gallery:
    def __init__(self,library=None):
        self.defer_placement=False
        self.native_cake=None
        self.crystals=None
        self.coating=None
        if library is not None:
            from .cake_fields import NativeCake
            self.native_cake=NativeCake(library)
            from .sugar import CrystalMesh
            self.crystals=CrystalMesh(library)
            self.library=library
            from .coating import Coating
            self.coating=Coating(self.crystals.library)
        self.tools=tools()
        self.fixed=fittings()
        self.cache={}
        self.last={}
    def powder_receivers(self,s):
        from .sugar import AREA,DENSITY
        bed=s.sugar_layer
        n=bed.count
        points=bed.points[:n].copy()
        base=np.full((n,3),(.985,.774,.789))
        base[self.grain_sites==-2]=(.79,.78,.75)
        split=np.zeros(n,dtype='u1')
        displacement=np.zeros(3)
        for r in s.rounds:
            member=self.grain_sites==r.id
            if not member.any():continue
            shape,pore,bend,edge,chord,gain,contact=self.grain_material[member].T
            points[member,:2]+=r.p[:2]
            points[member,2]=r.p[2]+r.thickness*(shape-.081*pore*r.set[0,1])+r.bend*bend
            face=1-r.face
            centre,rim=r.set[:,2*face]
            gel=centre+(rim-centre)*edge
            centre,rim=r.brown[:,face]
            brown=np.clip(((centre+(rim-centre)*edge)*contact-.096)*1.46,0.,1.)
            base[member]=crust_pigment(gel,brown,gain,pore)
            if s.bite and s.bite.parent is r:
                split[member]=chord>.38
                displacement=s.bite.p-r.p
        # Unresolved crystals scatter more light as the actual layer deepens.
        # The coat lies on the measured receiving triangle and has its own
        # temperature. Reflected light from thin deposits includes that substrate.
        transmission=np.exp(-bed.mass[:n]/(DENSITY*AREA*.00027))
        sugar=np.array([.978,.969,.944])**2.2
        colour=np.ascontiguousarray((sugar+(np.clip(base,0,1)**2.2-sugar)*transmission[:,None])**(1/2.2),'f4')
        return points,colour,split,displacement
    def powder(self,s):
        from .sugar import crystal_template,topology,vertices_reference
        bed=s.sugar_layer
        n=bed.count
        self.grain_sites=bed.sites[:n]
        self.grain_material=bed.fields[:n]
        receivers=self.crystals.receivers if self.crystals is not None else self.powder_receivers
        points,colour,split,displacement=receivers(s)
        signature=(n,s.bite.parent.id if s.bite else None)
        if self.last.get('powder topology')!=signature:
            self.crystal=crystal_template()
            self.grain_faces=topology(bed.neighbours[:n],split)
            self.last['powder topology']=signature
        pack=self.crystals.vertices if self.crystals is not None else vertices_reference
        vertices=pack(self.crystal,points,bed,colour,split,displacement)
        if s.pickup and self.coating:
            self.coating.apply(s.pickup,vertices,split,s.bite,s.landing)
            return Surface(vertices,self.grain_faces)
        if s.pickup:s.pickup.icing(vertices,split,s.bite)
        if s.landing and s.landing.slope.any():
            moving=np.repeat(split.astype(bool),len(self.crystal))
            xy=vertices[moving,:2]-s.bite.p[:2]-s.landing.com
            vertices[moving,2]+=xy@s.landing.slope
        return Surface(vertices,self.grain_faces)
    def dynamic(self,s):
        d=self.fixed.copy()
        d['Pan'].a[:,6]=s.pan
        d['Plate'].a[:,6]=s.plate
        for k,m in self.tools.items():
            b=s.b[k]
            flex=max([r.bend for r in s.rounds if r.carrier]+[0]) if k=='Turner' else 0.
            tilt=s.tilts.get(k)
            sig=(tuple(b.p),b.angle,b.temp,flex,tilt.angle if tilt else None)
            if self.last.get(k)==sig:
                d[k]=self.cache[k]
                continue
            matrix=rot(b.angle)
            if tilt:matrix=matrix@tilt.matrix()
            mesh=m.move(b.p,matrix,b.temp)
            self.cache[k]=mesh
            self.last[k]=sig
            if k=='Turner':
                mesh.a[:,2]+=flex*(np.clip(m.a[:,1]/.039,0,1)**2)
            d[k]=mesh
        for i in range(2):
            for k in range(4):
                key=f'B{i}p{k}'
                f=s.front[i,k]
                b=s.b[key]
                material=(f,s.relax[i,k])
                if self.last.get(key)!=material:
                    self.last[key]=material
                    self.cache[key]=peel(i,k,*material)
                cache_key=(key,tuple(b.p),material)
                if self.last.get(key+'pose')!=cache_key:
                    self.cache[key+'placed']=self.cache[key].move(b.p)
                    self.last[key+'pose']=cache_key
                d[key]=self.cache[key+'placed']
            for j in range(N):
                key=f'B{i}c{j}'
                damage=s.damage[i,j]
                if damage>=1:continue
                b=s.b[key]
                sig=(tuple(b.p),damage,b.angle,b.yaw)
                if self.last.get(key)!=sig:
                    from .chip import pose
                    origin,rotation=pose(b,i,damage)
                    shape=flesh(i,j)
                    self.cache[key]=(PlacedSurface(shape,origin,rotation,None) if self.defer_placement
                                     else shape.move(origin,rotation))
                    self.last[key]=sig
                d[key]=self.cache[key]
            key=f'E{i}'
            b=s.b[key]
            sig=(tuple(b.p),s.gaps[i],s.eggs[i],b.temp)
            if self.last.get(key)==sig:
                d.update(self.cache[key])
                continue
            self.last[key]=sig
            for sign,label in [(-1,'Left'),(1,'Right')]:
                d[key+label]=shell(i,sign).move(b.p+[sign*s.gaps[i]/2,0,0],rot(sign*s.gaps[i]*-7))
            frac=(s.eggs[i]/interior(i))**(1/3)
            if s.whites[i]>0:
                d[key+'White']=albumen(i).move(b.p,np.eye(3)*frac)
            if s.yolks[i]>0:
                d[key+'Yolk']=blob(b.p,.0152-.00035*i,(1.,.616,.078),b.temp,j=i)
            self.cache[key]={n:v for n,v in d.items() if n.startswith(key)}
        m=sum(s.mix)
        if m>1e-8:
            # A warming charge retains its exact shape until material moves.
            signature=(s.mix.tobytes(),s.pulp.tobytes(),s.dispersion,s.bowl_yolk.tobytes(),
                       s.egg_centres.tobytes(),s.white_centres.tobytes(),s.flour,s.flour_temp if s.flour else None)
            if self.last.get('Mash material')!=signature:
                self.cache['Mash material']=bowl_contents(s)
                self.last['Mash material']=signature
                self.last.pop('Mash temperature',None)
            if self.last.get('Mash temperature')!=s.batterT:
                template=self.cache['Mash material']
                if s.flour:
                    self.cache['Mash']=bowl_contents(s)
                elif np.all(template.a[:,6]==np.float32(s.batterT)):
                    self.cache['Mash']=template
                else:
                    values=template.a.copy()
                    values[:,6]=s.batterT
                    self.cache['Mash']=Surface(values,template.faces,template)
                self.last['Mash temperature']=s.batterT
            d['Mash']=self.cache['Mash']
        for key,m,r,z,col,alpha in [('Cup',s.cup,.0184,.004,(.96,.805,.305),.67),('Ladle',sum(s.scoop),.030,.004,(.955,.788,.387),1.),('Sieve',s.powder,.024,.0053,(1,.995,.984),1.)]:
            if m>1e-7:
                b=s.b[key]
                sig=(tuple(b.p),b.angle,m,s.scoopT if key=='Ladle' else 21.)
                if self.last.get(key+'Fill')==sig:
                    d[key+'Fill']=self.cache[key+'Fill']
                    continue
                self.last[key+'Fill']=sig
                if key in ('Ladle','Cup'):
                    self.cache[key+'Fill']=d[key+'Fill']=contained(key,m,s.scoopT if key=='Ladle' else 21.,b,col,alpha)
                    continue
                height=m/(pi*r*r*540)
                self.cache[key+'Fill']=d[key+'Fill']=pool((0,0,z),r,height,col,21,min(height*.12,.00097),0,alpha).move(b.p,rot(b.angle))
        if s.film:
            r=s.wetted
            m=oil_template()
            d['Oil']=m.move(xyz(s.oil_centre,FLOOR+.00002),np.diag([r,r,s.film/(920*r*r)]),s.pan)
        for j,(kind,p,v,m,T,src) in enumerate(s.fall):
            col={'batter':(.97,.83,.356),'oil':(.91,.78,.35),'sugar':(1,1,1),'white':(.989,.963,.842),'yolk':(.998,.61,.067),'flour':(.962,.948,.89)}[kind]
            if kind in ('white','yolk'):
                radius=(3*m/(4*pi*1030.))**(1./3)
                stretch=(1.18 if kind=='yolk' else 1.65)+min(.45,abs(v)*.24)
                radii=(radius/sqrt(stretch),radius/sqrt(stretch),radius*stretch)
                d[f'Egg{kind.title()}Stream{j}']=blob(p,radii,col,T,.13,.38 if kind=='white' else 1.,j,12)
                continue
            if kind=='flour':
                rad=(3*m/(4*pi*FLOUR_DENSITY))**(1/3)
                d[f'FlourGrains{j}']=blob(p,(rad*.86,rad*.91,rad*1.28),col,T,.81,1,j,8)
                continue
            rad=(m*.0001)**(1/3)
            key=f'OilDrop{j}' if kind=='oil' else f'Stream{j}'
            d[key]=blob(p,(rad,rad,rad*2.3),col,T,.25,1,j,6)
        for r in s.rounds:
            cut=s.bite is not None and s.bite.parent is r
            for side in ([1,2] if cut else [0]):
                key=f'Cake{r.id}_{side}'
                # topology is independent of exposure. Reuse a surface only while its material state is identical.
                sig=(r.radius,r.thickness,r.bend,r.face,r.oil,r.temp.tobytes(),r.set.tobytes(),r.dose.tobytes())
                if sig!=self.last.get(key):
                    self.cache[key]=self.native_cake.surface(r,side) if self.native_cake else cake(r,side)
                    self.last[key]=sig
                angle=r.theta-pi*r.face
                p=s.bite.p if side==2 else r.p
                matrix=rot(angle)
                if r.face:matrix[:,0]*=-1
                offset=p+[0,0,r.thickness*.5]-rot(angle)[:,2]*r.thickness*.5
                if side==2 and s.landing:
                    matrix[2]+=s.landing.slope@matrix[:2]
                    offset[2]-=s.landing.slope@s.landing.com
                shape=self.cache[key]
                if s.pickup:shape=s.pickup.deform(shape,r,side,self.coating)
                delta=s.bite.temp-r.temp[0,1] if side==2 else None
                if self.defer_placement:
                    d[key]=PlacedSurface(shape,offset,matrix,delta)
                else:
                    d[key]=shape.move(offset,matrix)
                    if delta is not None:d[key].a[:,6]+=delta
        if s.dust and s.pickup and self.coating:
            from .deposited import Serving
            bed=getattr(self,'serving',None)
            if bed is None or not bed.matches(s):
                self.serving=bed=Serving(s,self.library)
            bed.emit(s,self.coating,d)
        elif s.dust:d['Powder']=self.powder(s)
        for name,mesh in d.items():
            if name not in ('Pan','Plate') and not hasattr(mesh,'cell_C'):
                mesh.a.flags.writeable=False
        return d
