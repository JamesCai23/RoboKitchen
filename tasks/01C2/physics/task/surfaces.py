"""Material-coordinate surfaces shared by USD and temperature projection."""
from .curry import *
from .interfaces import bowl_inner
from .basin import PROFILE, Z, radius
from .detail import fibre_field,draped_film
from functools import lru_cache
from numpy import sin,cos,pi,sqrt
I=np.eye(3)
def rz(a):return A([[cos(a),-sin(a),0],[sin(a),cos(a),0],[0,0,1]])
def rx(a):return A([[1,0,0],[0,cos(a),-sin(a)],[0,sin(a),cos(a)]])
def world(p):return np.stack([-1.421-p[...,1],-1.007+p[...,0],.976+p[...,2]],axis=-1)
def local(p):return A([p[1]+1.007,-p[0]-1.421,p[2]-.976])
@lru_cache(None)
def patch(n,m,wrap):
 a=np.arange((n-1)*m)
 if not wrap:a=a[a%m!=m-1]
 b=np.where(a%m==m-1,a-m+1,a+1)
 return np.concatenate((np.column_stack([a,b,a+m]),np.column_stack([b,b+m,a+m]))).astype('i')
def vec(x,y,z):return np.stack(np.broadcast_arrays(x,y,z),axis=-1)
def tint(c,w):return A(c)*np.asarray(w)[...,None]
def blend(c,b,a):return A(c)+(A(b)-A(c))*np.asarray(a)[...,None]
@lru_cache(None)
def grid(n,m):return np.linspace(-1,1,n)[:,None],np.arange(m)[None,:]*(2*pi/m)
def rings(profile,n=64):
 a=np.arange(n)*2*pi/n
 r,z=A(profile).T[:,:,None]
 return vec(r*cos(a),r*sin(a),z)
def ell(d,n=12):
 u,a=grid(n//2+1,n)
 return vec(sin(a)*(-cos(u*pi/2)),cos(a)*cos(u*pi/2),sin(u*pi/2))*A(d)
def axis(d):
 x=d/normal(d);y=np.cross([1,0,0] if abs(x[0])<.82 else [0,1,0],x)
 y/=normal(y)
 return np.column_stack([y,np.cross(x,y),x])
def noise(x,y,f=1):return (sin(x*11+cos(y*9+f)*1.3+f)+sin(y*16+cos(x*17+f))+sin(53*x+7*y+f)*.6)*.35

PALE=[.73,.61,.36];GREEN=[.066,.215,.025];HERB=[.071,.242,.024];SPICE=[.265,.147,.048]
STEEL=[.57,.54,.49];PORCELAIN=[.745,.77,.74];WOOD=[.43,.169,.039]
color=dict(peppercorn=[.037,.023,.013],coriander_seed=[.51,.315,.12],cumin_seed=[.3,.167,.052],
 lemongrass=[.71,.76,.35],shallot=[.661,.196,.226],garlic_clove=[.89,.77,.53],galangal=[.77,.49,.23],lime_juice=[.63,.7,.26],
 shrimp_paste=[.17,.041,.019],fish_sauce=[.28,.07,.014],palm_sugar=[.55,.235,.075],cream=[.94,.868,.702],serum=[.812,.775,.644],
 chicken_stock=[.68,.343,.074],chicken=[.768,.29,.246],onion_ice_water=[.627,.733,.714],cooked_rice=[.91,.87,.739],vegetable_oil=[.76,.57,.17],
 red_chilli=[.65,.018,.006],spring_onion=[.501,.676,.224],green_chilli=GREEN,green_bean=GREEN,
 aubergine=[.123,.025,.11],lime_wedge=[.336,.45,.018])
def shade(k):return color.get(k,HERB)
@lru_cache(None)
def bead_samples(k,n,m,count=246,z=None):
    rng=np.random.default_rng(990+sum(map(ord,k)))
    a=[]
    for j in range(count):
        i=rng.integers(5,n-1);l=rng.integers(m)
        if z is not None and z[i,l]<.0001:continue
        a.append((j,i,l,rng.uniform(.00056,.0046)))
    return A(a)

@lru_cache(None)
def seed_forms():
    forms=[]
    for j,d in enumerate([(.002,.0021,.002),(.0022,.00168,.0018),(.003,.00095,.0009)]):
        idx=np.arange(j,148,3)
        seed=ell(d,8)
        seed[...,2]+=d[2]
        forms.append((idx,np.array([seed@rz(i*2.4).T for i in idx])))
    return forms

@lru_cache(None)
def chopped(d,j):
    xyz=ell(d,18)
    xyz*=1+.06*sin(xyz[...,0:1]*800+j)+.11*sin(xyz[...,2:3]*125)
    return xyz

class Scene:
 def __init__(self,b):
    self.b=b;self.P=np.zeros(3);self.R=I;self.T=21.
    self.groups=defaultdict(list);self.key='';self.idmap={}
    self.mats=dict(glaze=(.21,.04),alloy=(.255,.86),carbon=(.39,.42),wood=(.46,0.),food=(.354,0.),moist=(.229,0.),muscle=(.255,0.),wet_cut=(.142,0.),film=(.098,0.),leaf=(.279,0.),glass=(.042,0.))
 def add(self,x,c,mat='food',t=None,key='',wrap=True):
    name=self.key+'/'+key
    id=self.idmap.setdefault(name,len(self.idmap)+1)
    p=x.reshape(-1,3)@self.R.T+self.P
    tri=patch(*x.shape[:2],wrap)
    C=np.broadcast_to(c,x.shape).reshape(-1,3)
    T=np.broadcast_to(self.T if t is None else t,x.shape[:2]).ravel()
    self.groups[mat].append((p,tri,C,T,id))
 def meshes(self):
    for mat,g in self.groups.items():
        if not g:continue
        p,tri,c,t,ids=zip(*g)
        sizes=list(map(len,p));indices=np.concatenate([v+i for v,i in zip(tri,np.cumsum([0]+sizes))])
        if any(isinstance(item,np.ndarray) for item in ids):
            parts=np.concatenate([np.broadcast_to(code,(n,)) for code,n in zip(ids,sizes)]).astype('i')
        else:parts=np.repeat(ids,sizes).astype('i')
        yield mat,(world(np.concatenate(p)).astype('f'),indices.astype('i'),np.clip(np.concatenate(c),.002,1).astype('f'),np.concatenate(t).astype('f'),parts)
 def lathe(self,profile,c,mat='glaze',key='shell',n=72,origin=0.,R=I):
    x=rings(profile,n)@R.T+origin
    self.add(x,c,mat,key=key)
 def rod(self,p,q,r,c,mat,key='handle',r2=None):
    p=A(p);d=A(q)-p;h=normal(d)
    if h<1e-6:return
    if r2 is None:r2=r
    self.lathe([(0,0),(.88*r,0),(r,.0007),(r2,h-.0007),(.86*r2,h),(0,h)],c,mat,key,18,p,axis(d))
 def vessel(self,k):
    b=self.b;r,h=sites[k][3:]
    if k in ('pan','toast'):
        self.T=b.panHeat if k=='pan' else b.toastHeat
        self.lathe([(0,-sites[k][2]),(.73*r,-sites[k][2]),(.82*r,-.002),(.89*r,.006),(r+.004,h-.003),(r+.004,h),(r,h+.001),(r-.002,h),(.879*r,.013),(.84*r,.005),(.805*r,.001),(.785*r,0),(0,0)],[.046,.04,.036],'carbon','anodised',112)
        self.lathe([(r-.001,h),(r,h+.001),(r+.004,h+.0001),(r+.004,h-.002)],STEEL,'alloy','lip',112)
        side=-1 if k=='pan' else 1
        a=A([side*.92*r,.08*r,.65*h]);d=A([side*.16,.061,.046])
        self.rod(a,a+d*.34,.014,STEEL,'alloy')
        self.rod(a+d*.29,a+d,.016,[.067,.055,.042],'carbon',r2=.012)
        for u in [-1,1]:self.add(ell([.004,.005,.005])+a+[0,u*.012,0],STEEL,'alloy',key='rivet')
    elif k.startswith('can') or k in ('mill','jar'):
        if k=='mill':
            self.lathe([(0,-.052),(r,-.052),(r+.006,-.047),(r+.003,-.01),(r,-.004),(.001,0)],STEEL,'alloy','motor')
            self.lathe([(0,-.003),(r,-.003),(r+.002,.008),(r+.002,h),(r,h),(r,0),(0,0)],[.65,.81,.84],'glass','jug')
            self.rod([0,0,0],[0,0,.097],.010,PORCELAIN,'glaze','hub')
            for u in (0,pi):
                R=rz(u+b.phase)
                v=np.linspace(0,1,19)[:,None]
                w=np.linspace(-1,1,5)[None,:]
                x=vec(.009+.047*v,.012*v**2+w*.008*(1-v*.65),.005+.004*v+.001*w)
                self.add(x@R.T,STEEL,'alloy',key='edge',wrap=False)
        else:
            self.lathe([(0,-.006),(r+.002,-.006),(r+.002,h),(r,h),(r,0),(0,0)],STEEL if k!='jar' else [.315,.479,.41],'alloy' if k!='jar' else 'glass')
            if k!='jar':
                self.lathe([(r+.0021,.005),(r+.0021,h-.006)],[.54,.60,.34],'food','paper')
                for v in [.01,.016,.079]:self.lathe([(r+.0022,v),(r+.0022,v+.003)],[.044,.185,.128],'glaze','stripe')
        self.lathe([(r,h-.002),(r+.003,h-.002),(r+.003,h+.001),(r,h+.001)],STEEL,'alloy','rim')
    else:
        bowl=k in bowls
        rb=r*(.655 if bowl else .78)
        col=PORCELAIN if bowl else [.53,.656,.644]
        base=-sites[k][2]
        inside=PROFILE if bowl else bowl_inner(r,h) if k=='chicken' else [(r,h-.001),(.959*r,.65*h),(.87*r,h*.247),(rb,.001),(rb*.90,0),(0,0)]
        self.lathe([(0,base+.002),(rb*.69,base+.002),(.71*rb,base),(.78*rb,base),(.80*rb,base+.003),(rb,-.005),(.88*r,h*.18),(.966*r,h*.62),(r+.004,h-.002),(r+.004,h),(r+.002,h+.001)]+inside,col,'glaze',n=88 if bowl else 48)
        if bowl:
            self.lathe([(r+.001,h+.001),(r+.004,h),(r+.004,h-.002)],[.035,.188,.157],'glaze','celadon')
            self.lathe([(r+.004,h-.002),(.965*r,.56*h),(.88*r,.18*h)],[.092,.245,.237],'glaze','glaze')
    if k in b.lids:
        t=b.lids[k]
        R=rx((t-1)*pi/2)
        o=[0,r,h+.002]+R@A([0,-r,0])
        self.lathe([(0,0),(r,0),(r+.001,.002),(r,.005),(0,.005)],STEEL if k.startswith('can') else [.265,.344,.316],'glass' if k=='mill' else 'alloy','lid',64,o,R)
 def chicken(self,j,p,a):
    b=self.b
    # The perimeter and both torn ends share material coordinates. A few
    # broad, offset bundles replace radial fluting. The smaller fascicles
    # affect scattering, not the section radius.
    u,v=grid(55,108)
    seed=1.73*j+.92
    sc=(b.origin[j]/25)**(1/3)
    lost=b.juice[j]/b.origin[j]
    length=.032*sc*(1+.131*cos(7*seed))*(1-.57*lost)
    bend=.0047*sin(2.25*u+seed)+.0028*u*u*sin(3*seed)
    lift=.0018*cos(3.4*u+3*j)+.0016*u*sin(seed)
    theta=v+.34*u*cos(seed)+.09*sin(3.2*u+seed)
    phase=theta+.18*sin(2.4*u+2*seed)+.12*sin(4*v+2*u+seed)
    split=np.exp(-15*(1-cos(phase-.92-seed)))*np.exp(-3*(u-.42*sin(j))**2)
    grain=sin(11*phase+.73*sin(9*v+u+seed))+.46*sin(23*phase+seed+1.4*u)
    marbling=sin(3*theta+seed+2.8*u)+.68*cos(5*theta-3*u+.7*j)+.34*sin(8*theta+u-j)
    # Offset tapered lobes, one trimmed shoulder and one narrower tear.
    radius=(1+.12*sin(3.45*u+j)+.056*cos(6.2*u+seed)+.18*u*cos(seed)
             +.044*marbling-.13*split+.0065*sin(14*phase+3*u))
    radius*=1-(.33+.18*sin(seed)*u)*abs(u)**(4+j%4)
    cooked=b.set[j]
    fibril,fine,cleft,ridge=fibre_field(u,v,j)
    # Moisture loss opens uneven longitudinal clefts and lifts fibres.
    radius*=1+cooked*(.019*fibril+.012*fine+.060*ridge-.148*cleft
                     -.14*split+.045*marbling-.077*abs(u)**4*(1+sin(6*v+j)))
    power=.78+.15*cos(3*seed+u)
    y=.013*sc*(1+.12*sin(seed))*radius*np.sign(cos(theta))*abs(cos(theta))**power
    z=.011*sc*(1-.11*sin(seed))*radius*np.sign(sin(theta))*abs(sin(theta))**power
    z=np.maximum(z,-.010*sc*(1+.085*sin(3*u+j)))+.13*y*sin(u*2+seed)
    area=(y*np.roll(z,-1,axis=1)-z*np.roll(y,-1,axis=1)).sum(axis=1)*.5
    f=sqrt((b.origin[j]-b.juice[j])*1.e-6/(1.055*(area[1:]+area[:-1]).mean()*length))
    y*=f;z*=f
    tear=(.0014*sin(4*phase+j)+.00082*cos(9*v-3*u+seed)+.00048*grain)
    x=length*u+y*.23*sin(j+1.4*u)+z*.21*cos(seed)+abs(u)**7*tear
    x+=cooked*(abs(u)**6)*(.0017*fibril+.0009*fine-.0036*cleft*np.sign(u))
    xyz=vec(x,y+bend,z+lift-(z+lift).min())
    tissue=np.clip(.52+.53*sin(theta),0,1)
    temp=b.bottom[j]+(b.skin[j]-b.bottom[j])*tissue+.46*noise(u,v,j)*unit(b.set[j]+b.brown[j])
    opaque=np.maximum(cooked,np.clip((temp-43)/27,0,1))
    c=blend([.719,.267,.205],[.783,.586,.365],opaque)
    # Discontinuous branching fascia with feathered borders in the wet surface.
    seam=theta-(1.25+.86*sin(j))-.52*u*sin(seed)-.23*sin(3*u+j)
    width=.036+.19*np.exp(-10*(u+.34*cos(j))**2)
    veil=np.exp(-2*(1-cos(seam))/width**2-3.7*(u-.15*sin(j))**2)
    fork=np.exp(-380*(1-cos(seam+.75*(u+.15)))-15*(u-.06)**2)
    fascia=np.clip((veil+.66*fork)*(.54+.19*marbling)*(.72+.27*sin(seed)),0,.83)
    c=blend(c,[.973,.773,.63],fascia)
    c=tint(c,1+.031*grain+.047*marbling-.14*split+.027*noise(u,v,j))
    c=blend(c,[.46,.284,.096],np.clip(b.coat[j]*(.46+.28*noise(u,v,j))*(1-.66*b.set[j]),0,1))
    c=blend(c,[.32,.11,.033],b.brown[j]*np.clip(-sin(theta)+.36*noise(u,v,j),0,1))
    wet=b.glaze[j]
    c=tint(c,1+cooked*(.088*fibril+.062*fine+.108*ridge-.40*cleft-.09*split+.043*noise(3*u,v,j)))
    film=wet*np.clip(.16+.24*noise(u,v,j)+.24*split+.17*cleft+.41*(1-tissue),0,.93)
    c=blend(c,[.824,.675,.401],film)
    # The adhered emulsion thickens in seams and along drainage margins.
    xyz[...,1]+=.00048*film*cos(theta)
    xyz[...,2]+=.00048*film*np.maximum(0,sin(theta))
    points=xyz@rz(a).T+p
    mat='wet_cut' if wet>.01 else 'muscle'
    draped_film(self,j,xyz,temp,a,p,wet)
    self.add(points,c,mat,temp,'breast_%02d'%j)
    for side in [0,-1]:
        edge=xyz[side:side+1] if side==0 else xyz[-1:]
        centre=edge.mean(axis=1,keepdims=True)
        t=np.linspace(0,1,24)[:,None]
        q=centre+t[...,None]*(edge-centre)
        gy,gz=q[...,1]*590,q[...,2]*610
        bundles=sin(gy+cos(gz)+j)*cos(.74*gz+.37*sin(gy*1.3))
        q[...,0]+=t*(1-t)*(.0039*bundles+.0013*grain[side])
        fibres=sin(2.14*gy+cos(2*gz+j))*sin(1.38*gz+sin(1.53*gy+j))
        q[...,0]+=cooked*t*(1-t)*(.0042*fibres+.0047*fibril[side])
        T=b.core[j]*(1-t)+temp[side]*t
        cut=blend([.635,.189,.144],[.79,.607,.387],np.maximum(cooked,np.clip((T-44)/25,0,1)))
        cut=tint(cut,1+.14*bundles+.089*cos(2*gy-gz+j)+.079*t*grain[side]+.14*cooked*fibres)
        cut=blend(cut,[.824,.675,.401],wet*(.25+.12*bundles+.27*t*t))
        cut=blend(cut,c[side],t**9)
        if side==-1:q,cut,T=q[::-1],cut[::-1],T[::-1]
        self.add(q@rz(a).T+p,cut,mat,T,'cut_%02d_%d'%(j,side))
 def leaf(self,k,j,p,a,L=.02):
    u=np.linspace(-1,1,22)[:,None];v=np.linspace(-1,1,11)[None,:]
    b=self.b
    tear=np.clip(.2+.95*cos(u*15+j*5+v*7)+.3*sin(32*u+v*9),0,1)
    width=(1-u*u)**.72*(1-.26*tear*abs(v)**6)
    if k.startswith('coriander'):width*=.68+.3*sin(u*11+v*5+j)
    if k=='lime_leaf':width*=1-.52*np.exp(-u*u*48)
    bend=.0021*sin(u*4+j)+.0029*v*v+.0014*sin(u*6+v*3+2*j)
    x=vec(L*u,L*.54*v*width+.0018*cos(u*4+j),bend+.0007*cos(v*6))@rz(a).T+p
    veins=.19*np.exp(-abs(v)*14)+.11*np.maximum(0,cos(27*u-8*abs(v)+j))**11
    wilt=b.soft if k in ['basil','lime_leaf'] else 0
    c=tint([.045+.047*wilt,.202-.083*wilt+.026*cos(j),.019],1+veins+.22*noise(u,v,j))
    self.add(x,c,'leaf',key=k+str(j),wrap=False)
    self.add(x[:,5:7]*.4+x[:,5:6]*.6+[0,0,.00022],[.187,.313,.044],'moist',key=k+'_rib',wrap=False)
    for f in [3+(j%6),14+j%5]:
        ix=(f+j)%5+3
        self.add(ell([.00082,.00073,.00054],6)+x[f,ix]+[0,0,.00035],c[f,ix]*1.38,'film',key=k+'_dew')
 def veg(self,k,j,p,a):
    b=self.b
    u,v=grid(19,20)
    if k in ['lime_leaf','basil']:
        self.leaf(k,j,p+[0,0,.003],a,.023 if k=='lime_leaf' else .019);return
    if k=='green_bean':
        r=.0043*(1+.085*cos(u*10+j)+.05*cos(v*5))*np.minimum(1,20*(1-abs(u)))
        x=vec(.022*u*(b.origin[j]/2.5)**.44,r*cos(v)+.003*sin(u*3+j),.004+r*sin(v)+.0018*u*u)
        c=tint([.05+.042*b.soft,.267-.087*b.soft,.026],.82+.21*cos(v*3)+.16*noise(u,v,j))
        c=blend(c,[.47,.59,.17],np.clip((abs(u)-.92)*24,0,1))
    else:
        # Oblique quarter cuts. A dark, curved rind joins two flat faces
        # and a short inner bevel, with individually inclined end cuts.
        u,v=grid(36,48)
        sc=(b.origin[j]/6.25)**(1/3)
        phase=.51+.68*sin(j*2.13)
        alpha=.66+.17*sin(3*j)
        w=(1-abs(u)**26)**.142
        arc=np.clip((v/pi)*2,0,1)
        face=np.clip((v-.5*pi)/(.75*pi),0,1)
        back=np.clip((v-1.25*pi)/(.75*pi),0,1)
        y=.016*sin(alpha*(2*arc-1))
        z=.016*cos(alpha*(2*arc-1))-.007
        y=y*(1-.87*face)*(1-back)-.016*sin(alpha)*(.13+.87*back)*back
        z=z-.013*face+.013*back
        y=y*w*(1+.078*u+.043*sin(3*u+j))
        z=z*w*(1+.035*noise(u,v,j)-.061*b.soft)
        x=vec(.014*u*(1+.148*cos(j))+.22*y*sin(j)+.21*z*cos(3*j),
              y*cos(phase)-z*sin(phase),y*sin(phase)+z*cos(phase))*sc
        rind=np.clip(np.minimum(v+.10,pi/2+.10-v)*16,0,1)*np.clip((1-abs(u))*14,0,1)
        c=blend([.60,.477,.20],[.038,.009,.034],rind)
        c=tint(c,1+.15*noise(u,v,j)+.057*sin(7*v+u+j))
        wash=b.glaze[j]*np.clip(.10+.24*noise(u,v*.6,j)+.28*abs(u)**4+.12*(1-sin(v))-.13*rind,0,.78)
        c=blend(c,[.827,.677,.409],wash)
        x[...,2]-=x[...,2].min()
        for m in range(5):
            q=x[(m*7+j)%20+5,17+(j+m)%8]@rz(a).T+p
            self.add(ell([.00145,.0008,.00054],6)+q,[.503,.352,.124],'moist',b.skin[j],key='ovules')
    self.add(x@rz(a).T+p,c,'moist',b.skin[j],k+str(j))
 def ribbons(self,k,q,j,a):
    u,v=grid(29,8)
    if k=='spring_onion':
        h=self.b.curl*(2.2+.89*sin(j))
        x=vec(.027*sin(u*h)/max(h,.001),.0014*cos(v)+.007*cos(u*h),.001*sin(v)+.006*sin(u*h+j)+.005)
    else:
        x=vec(.019*u,.00143*cos(v)+.006*sin(2*u+j),.0011*sin(v)+.003*cos(3*u+j)+.003)
    c=tint(shade(k),.96+.16*sin(u*6+j))
    if k=='spring_onion':
        c=blend([.894,.931,.628],[.158,.491,.081],np.clip(.5+.38*u+.19*sin(j*13),0,1))
    self.add(x@rz(a).T+q,c,'moist',key=k)
 def cloud(self,x,c,mat,key,temps=None):
    # Many independent ellipsoidal / fusiform grains in one indexed buffer.
    n,a,b,_=x.shape
    index=patch(a,b,True)[None,:,:]+(np.arange(n)*a*b)[:,None,None]
    code=self.idmap.setdefault(self.key+'/'+key,len(self.idmap)+1)
    self.groups[mat].append((x.reshape(-1,3)@self.R.T+self.P,index.reshape(-1,3),
            np.broadcast_to(c,x.shape).reshape(-1,3),np.full(n*a*b,self.T) if temps is None else np.repeat(temps,a*b),code))
 def grains(self,k,r,h,offset,seed):
    # Dense wet starch underneath, individually oriented split kernels on top.
    rng=np.random.default_rng(1357+seed)
    u,v=grid(27,80);u=(u+1)/2
    def bed(x,y):
        a=(x*x+y*y)/(r*r)
        return h*(1-.38*a**2)+.00075*noise(33*x,33*y,seed)
    x=r*u*cos(v);y=r*u*sin(v)
    z=bed(x,y)
    self.add(vec(x,y,z)+offset,tint([.79,.719,.568],1+.087*noise(x*21,y*25,seed)),'food',key='starch')
    self.lathe([(r*.86,0),(r,.62*h)],[.83,.769,.64],'food','packed_grains',72,offset)
    n=max(45,int(900*(r/.06)**2))
    rr=r*sqrt(rng.random(n))
    ang=np.arange(n)*2.399963+.34*rng.normal(size=n)
    x,y=rr*cos(ang),rr*sin(ang)
    p=vec(x,y,bed(x,y)+rng.uniform(.00035,.0011,n))
    u,v=grid(7,8);u=u[None];v=v[None]
    a=rng.uniform(-pi,pi,(n,1,1))
    w=.00108*rng.uniform(.79,1.18,(n,1,1))*np.maximum(0,1-u*u)**.52
    l=.00335*rng.uniform(.75,1.28,(n,1,1))*u
    s=w*cos(v)+.00036*u*u
    t=.91*w*sin(v)+.00034*u*sin(a)
    q=vec(l*cos(a)-s*sin(a),s*cos(a)+l*sin(a),t)+p[:,None,None,:]+offset
    c=tint([.976,.939,.826],rng.uniform(.85,1.09,(n,1,1))*(1-.09*u*u+.029*cos(v*3)))
    self.cloud(q,c,'moist','rice_grain')
 def wedge(self,q,a,j=0):
    R=rz(a);sc=(weights['lime_wedge'][j]/11.5)**(1/3)
    L=.025*sc;radius=.021*sc
    alpha=.63+.035*sin(9*j)
    u=np.linspace(-1,1,55)[:,None];v=np.linspace(-1,1,34)[None,:]
    def frame(u,theta,rho):
        r=radius*np.maximum(0,1-u*u)**.49*(1+.048*u*sin(j+2))*rho
        return vec(L*u,r*sin(theta),radius-r*cos(theta))@R.T+q
    rind=frame(u,alpha*v,1+.008*noise(3*u,v,j))
    self.add(rind,tint([.092,.247,.009],1+.25*noise(u,v,j)+.15*noise(u*4,v*5,j)),'moist',key='flavedo',wrap=False)
    rng=np.random.default_rng(874+j)
    for side in [-1,1]:
        s=(1+v)/2
        face=frame(u,alpha*side,s)
        pulp=tint([.557,.674,.169],.94+.145*noise(u*2,s,j)+.088*sin(s*38+u*13))
        white=np.clip(1.2-np.minimum(s,1-s)*10+abs(u)**9,0,1)
        c=blend(pulp,[.845,.841,.519],white)
        c=blend(c,[.156,.351,.012],np.clip((s-.945)*18,0,1))
        self.add(face,c,'moist',key='albedo_and_segments',wrap=False)
        for phase in [-.55,-.04,.51]:
            x=phase+.085*cos(3*s+phase+j)
            membrane=frame(np.vstack([x,x+.024]),side*(alpha+.018),s)
            self.add(membrane,[.837,.83,.477],'film',key='membrane',wrap=False)
        n=133
        t=rng.uniform(-.87,.87,n);r=rng.uniform(.18,.84,n)
        centers=frame(t,side*(alpha+.014),r)
        g=ell([.00099,.00043,.00133],8)[None]*rng.uniform(.71,1.22,(n,1,1,3))
        g[...,0]+=.36*g[...,2]*t[:,None,None]
        g=g@rx(side*alpha).T@R.T+centers[:,None,None,:]
        self.cloud(g,tint([.633,.746,.211],rng.uniform(.76,1.13,(n,1,1))),'film','juice_sacs')
    self.rod(frame(-.98,0,0),frame(.98,0,0),.00104,[.843,.814,.515],'moist','pith')
 def ladle_pool(self,r,head,c,T):
    # A tilted pool is a circular segment at each depth. Solve its
    # horizontal head by quadrature, including submerged displacement.
    b=self.b;h=b.scoopH
    sa=sin(b.angle);ca=cos(b.angle)
    z=np.linspace(0.,h,81)[:,None]
    lo=-r-abs(ca)*h;hi=-lo
    for _ in range(18):
        level=(lo+hi)*.5
        y=np.clip((level-ca*z)/(sa*r),-1,1)
        f=.5+(np.arcsin(y)+y*sqrt(1-y*y))/pi
        if (f[1:]+f[:-1]).mean()*h*.5<head:lo=level
        else:hi=level
    arc=np.linspace(-1,1,65)[None,:]
    ytop=np.clip((level-ca*h)/sa,-r,r)
    # Surface at the mouth of the spilling ladle.
    y=-r+(ytop+r)*np.linspace(0,1,38)[:,None]
    x=arc*sqrt(np.maximum(0,r*r-y*y))
    if ytop>-r+1.e-6:
        self.add(vec(x,y,h),tint(c,1+.036*noise(19*x,19*y)),'film',T,'emulsion',wrap=False)
    # Inside the opening the free surface is level in the kitchen frame.
    y=(level-ca*z)/sa
    use=abs(y[:,0])<r
    if use.sum()>1:
        y=y[use];z=z[use]
        x=arc*sqrt(np.maximum(0,r*r-y*y))
        self.add(vec(x,y,z)[::-1],tint(c,1+.042*noise(26*x,26*z))[::-1],'film',T,'emulsion_plane',wrap=False)
 def jet(self,b):
    # Reconstruct contiguous sauce parcels from current centreline
    # samples, retaining their advection and varying cross-section.
    drops=[e for e in b.flying if not e[3] and 'jus' in e[2]]
    if len(drops)<2:return set()
    xyz=[e[0] for e in reversed(drops)]
    volume=[sum(e[2].values())*1.e-6 for e in reversed(drops)]
    if b.flow>0 and b.destination and normal(b.lip()-xyz[0])<.028:
        xyz.insert(0,b.lip());volume.insert(0,0.)
    xyz=A(xyz);T=drops[0][4]
    axis=np.gradient(xyz,axis=0)
    step=np.maximum(.001,np.linalg.norm(axis,axis=1))
    radii=sqrt(A(volume)/(pi*step))
    if not volume[0]:radii[0]=radii[1]
    radii=np.minimum(radii,.017)
    u=np.arange(24)[None,:]*2*pi/24
    tangent=axis/step[:,None]
    side=np.cross(tangent,[1.,0.,0.])
    side/=np.maximum(1.e-6,np.linalg.norm(side,axis=1,keepdims=True))
    perp=np.cross(tangent,side)
    wet=xyz[:,None,:]+radii[:,None,None]*(cos(u)[...,None]*side[:,None,:]+sin(u)[...,None]*perp[:,None,:])
    self.key='flight'
    self.add(wet,[.816,.674,.408],'film',T,'emulsion_jet')
    return {id(e[2]) for e in drops}
 def liquid(self,k,r,h,c,t,kind='liquid',off=0.,grain=0.):
    if h<=.00001:return
    b=self.b;u,v=grid(50 if r>.06 else 18,116 if r>.06 else 46);u=(u+1)/2
    x=r*u*cos(v);y=r*u*sin(v);z=h+.0007*u**15
    spat=noise(x*17,y*17,3)+.5*noise(x*60,y*60,11)
    z=z+spat*grain
    gloss=tint(c,1+spat*(.024+grain*51))
    if k=='pan' or k in bowls or (k=='cup' and b.tool=='ladle'):
        # Tracer concentration and thermal convection change the film continuously.
        fluid=sum(m for l,m in b.box[k].items() if l not in solid+trim+['cooked_rice'])
        f=unit((b.fat_at(k)/max(1.,fluid))**.56*3.35)
        fat_origin=sum(map(ord,k))
        curd=noise(x*44,y*38,fat_origin)
        wave=noise(x*8+.012*b.wake*b.t,y*6,fat_origin)
        gloss=tint(gloss,1+.041*curd+.056*wave)
        z+=.00016*curd+.00029*wave+.0011*u**34
        heat=unit(b.boil*2.5) if k=='pan' else 0.
        z+=.00035*sin(210*x+134*y+7*b.t)*heat
        oil=np.clip((noise(x*6.2+.003*b.t*b.wake,y*8.3,fat_origin)+spat*.23+f-.84)*4,0,1)
        gloss=blend(gloss,[.743,.416,.089],oil*f*.61)
        z+=.00057*oil*f
        if k in bowls:
            # Exposed emulsion carries the bowl's own released coconut fat.
            band=np.clip((noise(x*11.+wave,y*12.,fat_origin)+.69*curd+.08)*2.7,0.,1.)
            gloss=blend(gloss,[.878,.444,.094],f*band*.53)
            gloss=tint(gloss,1.+.078*curd+.040*wave)
            z+=f*(.00024*curd+.00036*band)
        if k=='pan':
            sector=(np.arctan2(y,x)*6/pi).astype(int)%12
            t=b.field[sector]
            if b.tool=='wood' and b.where=='pan':
                dist=np.hypot(x-b.p[0],y-b.p[1])
                groove=np.exp(-((np.hypot(x,y)-normal(b.p[:2]))/.017)**2)
                drag=np.exp(-(dist/.049)**2)
                depth=b.stir*(groove*.54+drag*.9)*unit(1-b.dilute/290)
                z=np.where(depth>.53,-.0006,z*np.maximum(.04,1-1.73*depth))
            z+=np.minimum(.002,b.splash)*sin(170*np.hypot(x,y)+b.t*34)
        count=int((246 if k=='pan' else 118)*min(1,heat+f*4))
        if count:
            if np.min(z[5:-1])>=.0001:
                beads=bead_samples(k,*x.shape)[:count]
            else:
                beads=bead_samples.__wrapped__(k,*x.shape,count,z)
            if len(beads):
                j,i,l=beads[:,:3].astype(int).T
                hot=heat*(.52+.48*sin(15*b.t+j*17))
                size=beads[:,3]*(.30+f*.62+hot)
                if k in bowls:
                    ok=np.hypot(x[i,l],y[i,l])+1.25*size<=radius(z[i,l]-.0002)
                    j,i,l,hot,size=[v[ok] for v in (j,i,l,hot,size)]
                if len(j):
                    base=vec(x[i,l],y[i,l],z[i,l])+off
                    temp=t[i,l] if np.ndim(t)>0 else np.full(len(j),t)
                    beads=ell([1.,1.,1.],10)[None]*vec(size,size*(.77+.17*sin(j)),.00018+.00075*hot)[:,None,None,:]
                    bx,by,bz=np.moveaxis(beads,-1,0)
                    by+=.12*size[:,None,None]*sin(bx*2/size[:,None,None]+j[:,None,None])
                    ang=j[:,None,None]*2.399
                    pts=vec(bx*cos(ang)-by*sin(ang),bx*sin(ang)+by*cos(ang),bz)+base[:,None,None,:]
                    cc=np.where((j%4)[:,None]>0,blend(c,[.831,.46,.079],.36+.38*f),A(c)*.89)
                    self.cloud(pts,cc[:,None,None,:],'film','oil_bead',temp)
    if k in bowls:
        z=np.maximum(z,.00003)
        # Follow every change of slope up to the meniscus, matching the
        # top boundary at each azimuth. Wall clearance includes the facet sag.
        bound=radius(z)
        x=np.minimum(r*u,bound)*cos(v);y=np.minimum(r*u,bound)*sin(v)
        levels=np.minimum(Z[Z<h,None],z[-1])
        side=vec(radius(levels)*cos(v),radius(levels)*sin(v),levels)
        side=np.concatenate((side,vec(x[-1:],y[-1:],z[-1:])))
        self.add(side+off,c,'moist',t,kind+'_side')
    else:self.lathe([(r,0),(r,h)],c,'moist',kind+'_side',60,off)
    self.add(vec(x,y,z)[::-1]+off,gloss[::-1],'film' if grain<.0008 else 'moist',t[::-1] if np.ndim(t) else t,kind)
 def flecks(self,k,r,h,n,col,d,off=0.,part='fleck'):
    if n<1:return
    rng=np.random.default_rng(7+sum(map(ord,self.key+part)))
    a=rng.uniform(-pi,pi,n);rr=r*sqrt(rng.random(n))
    p=vec(rr*cos(a),rr*sin(a),h+.00046*rng.random(n))+off
    u=ell(d,6)
    shape=u[None,:,:,:]*rng.uniform(.72,1.33,(n,1,1,3))
    v=rng.uniform(-pi,pi,n)[:,None,None]
    x,y,z=np.moveaxis(shape,3,0)
    q=vec(cos(v)*x-sin(v)*y,sin(v)*x+cos(v)*y,z)+p[:,None,None,:]
    # Independent tips per grain or speck.
    t=self.b.field[(a*6/pi).astype(int)%12] if k=='pan' else np.full(n,self.T)
    self.cloud(q,tint(col,.74+.21*cos(np.arange(n)*4.1))[:,None,None,:],'food',part,t)
 def contents(self,k,r,h):
    b=self.b;data=b.box[k];T=self.T=b.T[k]
    total=b.g(k);ids=b.ids[k]
    if total<1.e-5:return
    if k in ('pan','cup') or k in bowls:
        m=sum(v for key,v in data.items() if key not in solid+trim+['cooked_rice'])
        if m>1e-4:
            fresh=unit(sum(data.get(x,0) for x in seeds+aroma)/max(1,m)*5)
            wet=unit((data.get('serum',0)+data.get('chicken_stock',0))/max(.01,.36*m))
            if k=='pan' or k in bowls:rr,level=surface(b,k)
            else:rr=r-.001;level=min(h,(m+.56*(total-m))*1e-6/(rr*rr*pi))
            c=blend(shade('cream'),[.454,.362,.156],fresh)
            c=blend(c,[.882,.613,.266],wet*.91)
            if k=='cup' and fresh>.92 and not wet:c=A([.267,.221,.078])
            tilted=k=='cup' and b.tool=='ladle' and sin(b.angle)>.01
            if tilted:self.ladle_pool(rr,level,c,T)
            else:self.liquid(k,rr,level,c,T,'emulsion',grain=(.00013+.00165*fresh)*(1-.85*wet))
            if fresh>.02 and not tilted:
                self.flecks(k,rr-.002 if k in bowls else rr,level,183 if k=='pan' else 66,[.211,.134,.036],[.00115,.00059,.00044])
        if data.get('cooked_rice',0)>.01:
            plate=k in bowls
            rr=.061 if plate else .039
            h0=(.015 if plate else .028)*(data['cooked_rice']/100)
            self.grains(k,rr,h0,np.zeros(3),bowls.index(k) if plate else b.held_rice)
    if k in ['mill','jar']:
        m=b.grind
        level=total*1e-6/(pi*(r*.96)**2)
        if k=='mill':level*=m
        self.liquid(k,r*.96,level,[.28,.24,.087],T,'ground',grain=.00145)
        self.flecks(k,r*.95,level,int(285*m),[.196,.206,.049],[.0015,.0011,.00059])
        if k=='mill' and b.wall>.005 and hasattr(self,'cache'):
            from .pulse import wall
            wall(self)
        elif k=='mill' and b.wall>.005:
            for j in range(16):
                a=2.399*j
                pt=A([.064*cos(a),.064*sin(a),.049+.034*cos(5*j)])
                self.add(ell([.004,.008,.007],8)*min(1,b.wall*.8)@rz(a).T+pt,[.214,.24,.061],'moist',key='wall')
        if k=='jar':return
    if k.startswith('can'):
        level=total*1e-6/(pi*r*r)
        self.liquid(k,.998*r,level,shade('cream' if data['cream']>.1 else 'serum'),T,grain=.00022);return
    if k=='rice':
        for index,p in b.rice.items():self.grains(k,.039,.028,A([*p,0]),index)
    if k in ('spices','toast','saucer'):
        count=round(148*total/5.4)
        for lot,(indices,forms) in zip(seeds,seed_forms()):
            j=indices[indices<count]
            if len(j):
                x=forms[:len(j)].copy()
                x[...,:2]+=b.seedXY[j,None,None,:]*(1 if k=='toast' else .66)
                c=tint(shade(lot),(1-.32*unit(b.fragrant))*(1+.19*sin(j*13)))
                self.cloud(x,c[:,None,None,:],'food',lot)
        return
    for j in ids:
        lot,i=b.idkeys[j];a=b.rot[j]
        if k in ('pan','cup','chicken') or k in bowls:
            p=A([*b.X[j],b.Y[j]])
        else:
            ann=12
            z0=.011
            phase=i*2*pi/ann+(i//ann)*1.37
            rad=r*(.62 if i%ann else .51)
            p=A([rad*cos(phase),rad*sin(phase),z0*(i//ann)])
            if lot=='aubergine':p[2]+=.018
            if lot=='basil':p[2]=.002*i
            a=phase+pi*.5+.134*sin(j)
        if k in bowls and b.roll[j]:
            self.R=rx(b.roll[j])
            if j<20:self.chicken(j,p@self.R,a)
            else:self.veg(lot,j,p@self.R,a)
            self.R=I
        elif lot=='chicken' and j in b.rolling:
            self.R=rx(b.rolling[j][0])
            self.chicken(j,p@self.R,a)
            self.R=I
        elif lot=='chicken':self.chicken(j,p,a)
        else:self.veg(lot,j,p,a)
    for lot,m in data.items():
        if m<1.e-5 or lot in solid+['cream','serum','jus','cooked_rice'] or k=='pan':continue
        if lot in trim:continue
        elif k in bowls or k=='cup':continue
        elif lot in ('lime_juice','vegetable_oil','fish_sauce','onion_ice_water','chicken_stock'):
            self.liquid(k,r*.83,m*1e-6/(pi*(r*.83)**2),shade(lot),T,lot)
        elif lot in seeds:continue
        else:
            n={'lemongrass':24,'shallot':5,'green_chilli':6,'garlic_clove':4,'galangal':9,'shrimp_paste':1,'palm_sugar':22}.get(lot,12)
            if k=='mill' and hasattr(self,'cache'):
                from .pulse import herbs
                herbs(self,lot,n,1-b.grind,level)
                continue
            for j in range(n):
                a=j*2.399+len(lot)*4.438
                s=1-b.grind if k=='mill' else m/mass[lot]
                if s<.05:continue
                if k=='mill':a+=b.phase*.068
                rad=(.27+.41*abs(cos(j*.87)))*r
                if k=='mill':rad=.023+.021*abs(cos(j))
                z0=(.007+.033*(.52+.48*sin(4*a)))*s+level if k=='mill' else .001
                p=A([rad*cos(a),rad*sin(a),z0])
                if lot.startswith('coriander'):
                    self.leaf(lot,j,p+[0,0,.005],a,.019*s);continue
                d={'shallot':[.014,.013,.017],'galangal':[.013,.012,.002],'green_chilli':[.021,.005,.005],'garlic_clove':[.012,.007,.006],'lemongrass':[.008,.007,.0018],'shrimp_paste':[.013,.009,.007]}.get(lot,[.004,.004,.004])
                xyz=s*chopped(tuple(d),j)
                xyz[...,1]+=.003*s*sin(xyz[...,0]*105+j)
                p[2]+=d[2]*s+.0014*(j%6)
                c=tint(shade(lot),.91+.13*sin(xyz[...,0]*735+j))
                self.add(xyz@rz(a+.86).T+p,c,'moist',key=lot)
 def cart(self):
    self.key='cart';self.T=21.
    # Worktop, end grain and four legs in the same room as the range
    f=np.linspace(0,1,76)[:,None];g=np.linspace(0,1,85)[None,:]
    grain=cos(165*f+2*sin(g*9+f*14))*.046+noise(f*6,g*3,11)*.065
    self.add(vec(-.351+1.1*f,-1.091+.94*g,0),tint([.301,.182,.104],1+grain),'wood',key='top',wrap=False)
    for a,d in [((-.351,-1.091),(.749,-1.091)),((.749,-1.091),(.749,-.151)),((.749,-.151),(-.351,-.151)),((-.351,-.151),(-.351,-1.091))]:
        self.rod([a[0]*.92,a[1]*.96-.024,-.976],[a[0]*.92,a[1]*.96-.024,0],.018,STEEL,'alloy','leg')
        self.add(A([[list(a)+[-.031],list(d)+[-.031]],[list(a)+[0],list(d)+[0]]]),WOOD,'wood',key='side',wrap=False)
 def assemble(self):
    b=self.b
    self.cart()
    for k,(x,y,z,r,h) in sites.items():
        self.key=k;self.P=site(k);self.R=I;self.T=21.
        if b.attached==k and b.tool=='clamp':self.P=b.p;self.R=rx(b.angle)
        self.vessel(k);self.contents(k,r,h)
    self.tools()
    self.garnishes()
    self.stroke()
    return self
 def tools(self):
    b=self.b
    self.P=b.p;self.key='tool';self.R=rx(b.angle);self.T=22.
    if b.tool in ('measure','scoop','rice','ladle','pinch'):
        r,h=b.scoopR,b.scoopH
        if b.tool!='pinch':
            # Rolled rim, thin walls and overlapping radial closure leaves.
            bore=(r-.001)*(1-b.gate)
            self.lathe([(bore,-.00043),(r-.001,-.00043),(r,.0006),(r,h-.0008),(r+.0004,h),
                        (r-.00075,h+.00038),(r-.001,h-.0006),(r-.001,.00028),(bore,.00028)],STEEL,'alloy','scoop',88)
            if b.gate>.01:
                for t in np.arange(0,2*pi,pi/6):
                    self.rod([bore*cos(t),bore*sin(t),.00029],[(r-.001)*cos(t),(r-.001)*sin(t),.00029],
                        .00014,[.281,.259,.242],'alloy','gate_seam')
            if b.tool=='ladle':
                self.rod([r+.0003,0,h-.001],[r+.0036,0,h+.008],.00085,STEEL,'alloy',r2=.0038)
                self.rod([r+.0036,0,h+.008],[r+.0036,.004,h+.119],.0038,STEEL,'alloy')
            else:self.rod([r*.96,0,h*.79],[r*.96,.004,h+.119],.0038,STEEL,'alloy')
            self.rod([r+.0036 if b.tool=='ladle' else r*.96,.004,h+.116],[r+.081,.031,h+.167],.0057,WOOD,'wood')
            self.contents('cup',r,h)
        else:
            for side in (-1,1):
                x=side*(b.gap+.001)
                self.rod([x,0,.012],[side*.006,0,.136],.002,STEEL,'alloy','jaw_stem',r2=.003)
                u,v=grid(20,26)
                surf=vec(x+.0012*cos(v),b.hand[0]*sin(v),.011+.010*u)
                self.add(surf,[.168,.078,.049],'moist',key='grip_pad')
            self.rod([-.006,0,.136],[.006,0,.136],.003,STEEL,'alloy','hinge')
 def garnishes(self,items=None):
    b=self.b
    self.R=I
    for name,o in (b.trims.items() if items is None else items):
        k=o['owner'];q=o['q'];j=o['i'];lot=o['lot'];a=o['a']
        self.key=k+'/'+name
        self.P=b.p if k=='pads' else np.zeros(3) if k=='air' else site(k)
        self.T=b.T[k] if k in ('onion','garnish') else o['T']
        if lot=='lime_wedge':self.wedge(q,a,j)
        elif lot=='coriander_garnish':self.leaf(lot,j,q+[0,0,.003],a,.014+.003*cos(5*j))
        else:self.ribbons(lot,q,j,a)
 def stroke(self):
    b=self.b
    self.P=b.p;self.key='tool';self.R=rx(b.angle);self.T=22.
    if b.tool in ('wood','scraper'):
        scr=b.tool=='scraper'
        d=[.011,.006,.022] if scr else [.021,.009,.033]
        x=ell(d,28);x[...,1]+=.004*(x[...,0]/d[0])**2
        self.add(x+[0,0,d[2]-.009],tint([.5,.036,.01] if scr else WOOD,.87+.135*sin(x[...,0]*1450+sin(x[...,2]*260))),'wood',key='spoon')
        self.rod([0,0,d[2]+.009],[.079,.034,.257],.0058,WOOD,'wood',r2=.0086)
    self.P=np.zeros(3);self.R=I
    stream=self.jet(b) if b.tool=='ladle' else set()
    for j,(q,v,d,ids,T,k) in enumerate(b.flying):
        if id(d) in stream:continue
        self.T=T;self.key='flight'
        for i in ids:
            if i in b.airroll:
                self.R=rx(b.roll[i])
                anchor=q@self.R-b.centre[i]
                if i<20:self.chicken(i,anchor,b.rot[i])
                else:self.veg(b.idkeys[i][0],i,anchor,b.rot[i])
                self.R=I
            elif i in b.rolling:
                self.R=rx(b.rolling[i][0])
                self.chicken(i,q@self.R,b.rot[i])
                self.R=I
            elif i<20:self.chicken(i,q,b.rot[i])
            else:self.veg(b.idkeys[i][0],i,q,b.rot[i])
        rem={key:g for key,g in d.items() if key not in solid}
        if not rem:continue
        m=sum(rem.values());lot=max(rem,key=rem.get)
        col=shade(lot)
        if lot in seeds and len(d)<=3:
            self.flecks('fall',.014,q[2],max(1,round(m/.036)),SPICE,[.002,.0016,.0018],A([*q[:2],0]),'seed');continue
        if lot=='cooked_rice':
            self.grains(k,.010,.006,q,j)
            continue
        if lot in aroma and len(rem)>4:col=[.278,.203,.072]
        if 'jus' in d:col=PALE
        dz=max(.004,abs(v[2])*.015)
        rad=sqrt(m*1.e-6/(4.189*dz))
        x=ell([rad,rad,dz],12)
        x[...,0]+=.13*rad*sin(x[...,2]*437+b.t*27)
        self.add(x+q,col,'film',T,lot)
    return self
