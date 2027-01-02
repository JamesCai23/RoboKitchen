"""Continuous tissue charts, utensils, rice, citrus and herbs in metres."""
from .model import *
from functools import lru_cache
def mix(a,b,t):
    u=np.asarray(t)[...,None]
    return A(a)*(1-u)+A(b)*u
@lru_cache(None)
def grid(n,m,wrap):
    g=np.arange(n*m).reshape(n,m)
    a=g[:-1].ravel();b=np.roll(g,-1,axis=1)[:-1].ravel()
    if not wrap:
        keep=a%m!=m-1
        a,b=a[keep],b[keep]
    return np.vstack([np.column_stack([a,b,b+m]),np.column_stack([a,b+m,a+m])])
def surface(x,y,z,c,t,wrap=False,flip=False):
    v=np.stack(np.broadcast_arrays(x,y,z),-1)
    f=grid(*v.shape[:2],wrap)
    return v.reshape(-1,3),f[:,::-1] if flip else f,np.broadcast_to(c,v.shape).reshape(-1,3),np.broadcast_to(t,v.shape[:2]).ravel()
def concat(*meshes):
    v,f,c,t=zip(*meshes)
    off=np.cumsum([0]+list(map(len,v)))
    return np.vstack(v),np.vstack([a+i for a,i in zip(f,off)]),np.vstack(c),np.concatenate(t)
def turn(mesh,p,angle=0):
    v,f,c,t=mesh
    if angle:
        x,y=cos(angle),sin(angle)
        v=v@A([[x,y,0],[-y,x,0],[0,0,1]])
    return v+p,f,c,t
def lathe(prof,col,t=T,n=88,aspect=1):
    a=np.arange(n)*2*pi/n
    r,z=A(prof).T[:,:,None]
    return surface(r*np.cos(a),aspect*r*np.sin(a),z,col,t,True)
def beads(p,dim,col,t,theta=0,n=7,l=5):
    p=np.atleast_2d(p)
    k=len(p)
    phi=np.linspace(-1.565,1.565,l)[:,None]
    th=np.arange(n)*2*pi/n
    g=np.stack(np.broadcast_arrays(np.cos(th)*np.cos(phi),np.sin(th)*np.cos(phi),np.sin(phi)),-1).reshape(1,l*n,3)
    v=g*np.broadcast_to(dim,p.shape)[:,None,:]
    x=v[:,:,0].copy();y=v[:,:,1].copy()
    a=np.broadcast_to(theta,(k,))[:,None]
    v[:,:,0]=x*np.cos(a)-y*np.sin(a)
    v[:,:,1]=x*np.sin(a)+y*np.cos(a)
    f=grid(l,n,True)[None,:,:]+np.arange(k)[:,None,None]*l*n
    return (p[:,None,:]+v).reshape(-1,3),f.reshape(-1,3),np.repeat(np.broadcast_to(col,p.shape),l*n,axis=0),np.repeat(np.broadcast_to(t,(k,)),l*n)
def vessel(r,h,d,clr,aspect=1):
    prof=[(.0001,0),(r*.54,0),(r*.6,.0005),(.72*r,d*.65),(r*.95,h*.65),(r,h-.001),
          (r-.00025,h),(r-.00145,h+.0004),(r-.0027,h),(r-.003,h-.001),(r*.89,h*.62),(r*.73,d+.001),(r*.65,d),(.0001,d)]
    return lathe(prof,clr,aspect=aspect)
def boxboard():
    a=np.arange(156)*2*pi/156
    x,y=np.cos(a),np.sin(a)
    r,z=A([[.001,-.022],[.97,-.022],[.995,-.020],[1,-.017],[1,-.005],[.99,-.001],[.98,0],[.94,0],[.92,-.0015],[.9,0],[.0001,0]]).T[:,:,None]
    return surface(r*.202*np.sign(x)*abs(x)**.165,r*.153*np.sign(y)*abs(y)**.165,z,[.44,.236,.102],T,True)
@lru_cache(2)
def spoon_body(position):
    a=np.arange(40)*2*pi/40
    r,z=A([(.0001,.0),(.45,.001),(.72,.003),(.94,.009),(1,.015),(.98,.017),(.92,.017),(.78,.012),(.62,.009),(.41,.006),(.01,.005)]).T[:,:,None]
    x=.017*r*np.cos(a)*(1-.16*np.sin(a));y=.024*r*np.sin(a)
    c=(.91+.08*np.cos(x*1370+np.sin(y*140)))[:,:,None]*[.52,.265,.093]
    bowl=surface(x,y,z,c,T,True)
    h=np.linspace(0,1,44)[:,None]
    r=.006+.002*np.cos(6*h)+.002*np.sin(10*h)
    x=r*np.cos(a)
    handle=surface(x,.017+.17*h-r*np.sin(a)*.72,.012+.176*h+r*np.sin(a)*.69,(.93+.065*np.sin(1810*x+np.cos(20*h)))[:,:,None]*[.48,.251,.107],22,True,True)
    return turn(concat(bowl,handle),np.asarray(position))[:3],len(bowl[0])
def woodspoon(b):
    shape,count=spoon_body(tuple(b.p[S]))
    temp=np.full(len(shape[0]),T)
    temp[:count]=T+.44*(b.sauce-T)*(b.shear/(b.shear+3))
    return (*shape,temp)
def knife(b):
    x,z=A([(0,0),(.00065,.004),(.001,.028),(.0009,.032),(-.0009,.032),(-.001,.028),(-.00065,.004),(0,0)]).T[:,None,:]
    u=np.linspace(0,1,38)[:,None]
    metal=surface(x,-.055+.11*u,z+(1-u)**18*(.029-z*.91),[.49,.474,.451],T)
    a=np.arange(22)*2*pi/22
    y=np.linspace(.051,.151,26)[:,None]
    r=.008+.0015*np.sin(83*y)
    grip=surface(r*np.sin(a),y,.036+.011*np.cos(a)+.22*(y-.051),[.073,.034,.016],T,True)
    return turn(metal,b.p[K],b.knife),turn(grip,b.p[K],b.knife)
def weld(mesh):
    # Share indices and area-weighted normals across intact tissue planes.
    v,f,c,t=mesh
    _,first,rev=np.unique(np.round(v,8),axis=0,return_index=True,return_inverse=True)
    ids=rev.ravel()[f]
    keep=(ids!=np.roll(ids,1,axis=1)).all(axis=1)
    return v[first],ids[keep],c[first],t[first]
@lru_cache(None)
def flesh(i):
    k=i//6
    x0=(i%3-1)*.034
    y0=(i%6//3-.5)*.035
    y,x=np.mgrid[-.0175:.0175:43j,-.017:.017:45j]
    x=x+x0
    y=y+y0
    h,g,f=tissue(k,x,y*np.maximum(0,1-abs(x/.051)**2.8)**(1/2.15))
    h*=HEIGHT[k]
    y=y*outline(k,x)
    floor=np.maximum(0,.0019-.19*h)*(.65+.32*np.cos(109*x+1.3*k+43*y))
    attrs=np.stack((g,f,x),-1)
    # Each border stores its cut id. Adjacent pieces use the same parent
    # coordinates on opposing faces, even before the edge enters.
    a=[surface(x-x0,y-y0,floor+h,attrs,1),surface(x-x0,y-y0,floor,attrs,0,flip=True)]
    faces=[]
    c=i%3
    for plane,sl in [(9+k,np.s_[0,:] if i%6>=3 else np.s_[-1,::-1]),
                     (12+k*2+c,np.s_[:,-1]),(11+k*2+c,np.s_[::-1,0])]:
        if plane!=9+k and (plane<12+k*2 or plane>13+k*2):continue
        z=np.linspace(0,1,33)[:,None]
        xx=x[sl];yy=y[sl];zz=floor[sl]+z*h[sl]
        field=noise(k,6,xx+yy,zz+.146*xx-.24*yy,.005,.00135)
        strands=.57*field+.39*noise(k,7,xx+yy,zz,.002,.003)+.18*g[sl]
        dx=.00026*np.sin(pi*z)*strands
        marble=f[sl]*(.3+.7*np.cos(95*zz+132*xx)**2)+.42*np.exp(-((zz-.009-.004*np.sin(142*yy+34*xx))/.0008)**2)
        faces.append((plane,surface(xx-x0+dx,yy-y0+dx*.56,zz,np.stack((strands,marble,np.broadcast_to(xx,zz.shape)),-1),z)))
    return concat(*a),faces
def section(i,b):
    outer,walls=flesh(i)
    result=[outer]
    for j,(p,f,c,t) in walls:
        if b.depth[j]<=0:continue
        if b.depth[j]<.036:
            f=f[p[f,2].max(1)>=.036-b.depth[j]]
        result.append((p,f,c,t))
    return concat(*result) if len(result)>1 else outer
def curry(b):
    mixed=np.maximum(b.left[7:10]-b.streak_g(),0)
    grams=max(.01,b.left.sum()-b.streak_g().sum())
    cream=min(1,mixed[0]/grams*8.5)
    nut=min(1,mixed[1]/grams*16)
    return mix([.618,.043,.004],[.871,.238,.018],.73*cream+.27*nut)

@lru_cache(None)
def split_bundles(i):
    """Unequal tapered fascicles sharing the top chart of this cut."""
    rng=np.random.default_rng(60678+i)
    strips=[]
    u=np.linspace(0,1,21)[:,None]
    w=np.linspace(-1,1,7)[None,:]
    for j in range(4):
        cx,cy=rng.uniform([10,9],[34,32])
        for n in range(rng.integers(2,6)):
            x=cx+rng.uniform(9,21)*(u-rng.uniform(.24,.75))
            # Follow the same parent grain as tissue(). Bend towards the seam.
            xx=(x-22)*(.034/44)+(i%3-1)*.034
            along=cy+1.55*n+rng.uniform(-1.1,1.1)+.16*(x-cx)+3.6*np.sin(78*xx+1.8*(i//6))
            r=np.maximum(0.,np.sin(np.pi*u))**rng.uniform(.4,1.2)
            y=along+w*r*rng.uniform(.47,1.5)+.37*np.sin(8*u+n)
            h=rng.uniform(.00029,.00112)*r*(1-w*w)**.6*(.83+.42*u+.16*np.sin(17*u+i))
            strips.append((np.clip(x+0*w,0,43.999),np.clip(y,0,41.999),h))
    x,y,h=(np.stack(arr) for arr in zip(*strips))
    base=y.astype(int)*45+x.astype(int)
    dx=x%1
    dy=y%1
    # Precise barycentric attachment to each triangle, including the ends.
    idx=np.stack((base,base+np.where(dx>dy,1,45),base+46),-1)
    weights=np.stack((1-np.maximum(dx,dy),abs(dx-dy),np.minimum(dx,dy)),-1)
    f=grid(21,7,False)[:,::-1][None,:,:]+np.arange(len(strips))[:,None,None]*147
    return idx.reshape(-1,3),weights.reshape(-1,3),h.ravel(),f.reshape(-1,3)

def fray(i,mesh,contraction,coat):
    p,f,c,t=mesh
    idx,w,h,faces=split_bundles(i)
    v=(w[...,None]*p[idx]).sum(1)
    raised=h*contraction
    v[:,2]+=raised-.00004
    v[:,1]-=.37*raised
    pigment=(w[...,None]*c[idx]).sum(1)
    pigment=mix(pigment,[.97,.633,.252],np.clip(raised*510,0,.68)*(.95-.25*coat))
    return concat(mesh,(v,faces,pigment,(w*t[idx]).sum(1)))

def meat(i,b):
    pts,f,fields,z=section(i,b)
    g,fat,X=fields.T
    a=b.set[i];d=b.brown[i];coat=b.adhere[i]
    k=i//6
    cut=min(1,b.depth[9+k]/.036,b.depth[12+2*k]/.036,b.depth[13+2*k]/.036)
    p=pts.copy()
    x,y,h=pts.T
    Y=y+(i%6//3-.5)*.035
    # Only the two margins of each actually severed plane recoil.
    for j,axis,coord,dist,sign in [(9+k,1,Y,.0,1 if i%6>=3 else -1),
                     (12+2*k,0,X,-.017,1 if i%3>0 else -1),
                     (13+2*k,0,X,.017,1 if i%3>1 else -1)]:
        if b.depth[j]>0:
            fracture=np.clip((h+b.depth[j]-.036)/.003,0,1)
            p[:,axis]+=sign*.00066*np.exp(-abs(coord-dist)/.0035)*fracture
    curl=np.clip(np.linalg.norm(b.p[i]-home[i])/.08,0,1)*cut
    edge=np.clip((x/.017)**4+(y/.0175)**4,0,2)
    tip=.042*np.sin(230*x+312*y+110*h+i)+.017*g
    radius=np.maximum(1,np.hypot(x,y)/(.0208-.001*a))
    scallop=(1+curl*(tip-.05*edge-.27*(z-.51)**2))/((1-curl)+curl*radius)
    p[:,:2]*=(scallop*(1-.04*a))[:,None]
    p[:,2]=h*(1-.56*b.lost[i]/CM[i])+.0027*curl*edge*(1-z)+.0014*curl*np.sin(210*x+i)*np.cos(166*y)*z
    p[:,2]-=curl*p[:,2].min()
    # Unequal contraction of neighbouring bundles, with a common field
    # through each edge and its wall. Preserve the intact raw cut chart.
    pull=a*curl
    along=Y-.16*X-.003*np.sin(78*X+1.8*k)+.0016*g
    ridges=noise(k,44,X+.19*h,along+.14*h,.007,.00105)
    split=noise(k,47,X-.29*h,Y+.14*h,.0042,.0047)
    crimp=noise(k,45,X+.1*h,Y-.13*h,.009,.009)
    grit=noise(k,48,X+.18*h,Y+.19*h,.0014,.0015)
    warp=pull*(.068*crimp+.061*split+.029*ridges-.06*z)
    p[:,0]+=x*warp+pull*(.0019*z*sin(i*2.8)+.00093*split)
    p[:,1]+=y*warp+pull*(.0023*z*cos(i*1.67)+.00059*ridges)
    # Keep the contact radius consistent with the mechanical lobe proxies.
    r=np.hypot(*p[:,:2].T)
    p[:,:2]*=(1-pull+pull*np.minimum(1,.01845/np.maximum(r,.0001)))[:,None]
    crest=np.clip(.77*ridges-.42*split,-1.5,1.5)
    p[:,2]+=pull*z*(.00158*crimp+.00122*split+.00067*crest+.00027*grit)
    p[:,2]=np.maximum(0.,p[:,2])
    # Seared pieces contract across the fibres. Restore lost thickness
    # from the measured retained tissue mass, within the same footprint.
    if pull>.04:
        ml=abs(np.einsum('ij,ij->',np.cross(p[f[:,0]],p[f[:,1]]),p[f[:,2]]))*1.e6/6
        stretch=np.clip((CM[i]-b.lost[i])/(1.05*max(.01,ml)),1.,1.25)
        p[:,2]*=1.+pull*(stretch-1.)
    local=b.skin[i]*(1-z)+b.top[i]*z
    local+=np.sin(169*X+251*Y)*(.024*(local-22))
    raw=mix([.445,.102,.092],[.809,.401,.329],np.clip(.47+.195*g+.06*np.sin(k+63*X+44*Y),0,1))
    pale=mix(raw,[.799,.541,.292],np.clip((local-43)/28,0,1))
    cooked=mix(pale,[.326,.089,.015],np.clip(d*(.89-.53*z+.2*g),0,1))
    c=mix(cooked,[.91,.712,.505],np.clip(fat*(1-a*.65),0,.95))
    # Gravity leaves more curry in torn recesses and on the lower flanks.
    pigment=mix([.38,.067,.011],curry(b),min(1,b.left[5]/max(.01,b.left.sum())*2.7))
    wet=np.clip(.938-.146*z-.103*crest-.136*crimp-.091*g+.076*grit,.18,.997)
    film=np.clip(wet*coat+.17*coat*pull,0,.986)
    p[:,2]+=z*film*(.00033+.0001*split)
    pigment=mix(pigment,[.972,.414,.041],np.clip((.24+.25*split+.16*g)*z,0,.88))
    pigment=mix(pigment,[.371,.029,.002],np.clip((grit+.31*split-1.27)*.5,0,.85))
    c=mix(c,pigment,film)
    c*=np.clip(1+.054*g+.026*fat+coat*(.064*grit+.07*crimp+.052*crest),.54,1.38)[:,None]
    filmT=b.tp[i//9] if b.carried[i//9].sum()+b.plated[i//9].sum()>0 else b.sauce
    temp=local+film*(filmT-local)
    mesh=p,f,c,temp
    if pull>.04:mesh=fray(i,mesh,pull,coat)
    return turn(mesh,b.p[i],b.rot[i]+curl*(.49*sin(i*71)+.17*i))
@lru_cache(None)
def bulb_slice(j):
    # Build both onion sections and the full outer onion envelope before loading.
    u=np.linspace(-.5,.5,15)[:,None]
    a=np.linspace(0,pi,73)[None,:]
    x=OW*u
    X=x+OW*(j-4.5)
    r=np.sqrt(np.maximum(0,ORAD**2-X**2))
    c=(.945+.039*np.cos(22*a+X*72)+.016*np.sin(84*a-X*40))[:,:,None]*[.858,.827,.576]
    dome=surface(x,r*np.cos(a),r*np.sin(a),c,T)
    underside=surface(x,r*np.linspace(-1,1,73),0.,[.88,.842,.652],T)
    ends=[]
    for side in (-1,1):
        border=j-(side<0)
        if not 0<=border<9:continue
        a1=np.linspace(.0,1.,55)[:,None]
        radius=a1*r[0 if side<0 else -1]
        rings=.12*np.cos(12*pi*a1+.22*np.sin(3*a))**7
        face=surface(side*.5*OW,radius*np.cos(a),radius*np.sin(a),(.91+rings)[:,:,None]*[.92,.892,.714],T,False,side>0)
        ends.append((border,side,face))
    return [dome,underside],ends
def onion(j,b):
    i=18+j
    tilt=b.onion_tip[j]
    if tilt<=0:
        skin,ends=bulb_slice(j)
        parts=list(skin)
        for border,side,face in ends:
            if b.depth[border]<=0:continue
            v,f,c,t=face
            parts.append((v,f[v[f,2].max(1)>=.035-b.depth[border]],c,t))
        v,f,c,t=concat(*parts)
        for border,side,_ in ends:
            depth=b.depth[border]
            if depth:
                v[:,0]-=side*.00043*np.exp(-abs(v[:,0]-side*OW*.5)/.0018)*np.clip((v[:,2]+depth-.035)/.002,0,1)
        return turn((v,f,c,t),b.p[i])
    theta=np.linspace(0,pi,43)[None,:]
    meshes=[]
    for ring_i in range(6):
        u=np.linspace(0,2*pi,9)[:,None]
        w=(.497*OW)*np.sign(np.cos(u))*abs(np.cos(u))**.34
        r=np.sqrt(np.maximum(0,ORAD**2-((j-4.5)*OW+w)**2))*(ring_i+.5+.48*np.sign(np.sin(u))*abs(np.sin(u))**.48)/6
        y=r*np.cos(theta);z=r*np.sin(theta)
        dx=sin(j*51+ring_i*13)*(.005+.013*b.soft)
        x=w*(1-tilt)+tilt*(z-.015+dx)*(.96-.31*b.soft)
        y=y*(1-.16*b.soft)+tilt*(.003*np.sin(4*theta+j)+.004*cos(j+ring_i*22))
        z=z*(1-tilt)+tilt*((w+OW*.5)*(.6-.3*b.soft)+.00064*ring_i+.0028*(1+np.cos(4*theta+j+ring_i)))
        z*=max(.22,b.onion_g[j]/OM[j])**.6
        col=mix([.87,.825,.593],[.384,.119,.008],min(1,b.gold*(1+.33*sin(ring_i+j))))
        c=(.89+.1*np.sin(u)+.025*np.cos(41*theta))[:,:,None]*col
        meshes.append(surface(x,y,z,c,b.onT if b.onion_loc[j]<0 else b.tp[b.onion_loc[j]]))
    return turn(concat(*meshes),b.p[i],(b.onang[j]-pi/2)*tilt)
def grains(i):
    from .grains import basmati
    return turn(basmati(i),np.zeros(3),ANGLE[i])
def lime(i):
    a=np.linspace(0,pi,55)[None,:]
    s=np.linspace(-1,1,21)[:,None]
    x=.030*np.cos(a)
    y=s*.0108*np.sin(a)
    z=.024*np.sin(a)*np.sqrt(1-.18*s*s)
    c=(.76+.17*np.cos(a*57+s*48)*np.cos(a*31-s*62)+.11*np.sin(a*4))[:,:,None]*[.206,.417,.012]
    fruit=[surface(x,y,z,c,T)]
    for sign in (-1,1):
        r=np.linspace(0,1,38)[:,None]
        membrane=np.maximum(np.cos(18*(a+.07*np.sin(2*a))),0)**12
        pulp=.06*np.cos(141*r+63*a)+.039*np.cos(314*r-49*a)+.2*membrane
        y=sign*.0108*r*np.sin(a)*(1+.042*pulp)
        c=mix([.56,.706,.115],[.92,.888,.55],np.clip(.24+pulp+(r>.90)*.84,0,1))
        fruit.append(surface(x*r,y,.024*np.sqrt(.82)*r*np.sin(a),c,T))
    return turn(concat(*fruit),A([0,0,.0002]),ANGLE[i]+.39-.76*i)
def leaves(org,seed,n,size,Tc):
    rng=np.random.default_rng(710+seed)
    meshes=[]
    for j in range(n):
        a=rng.uniform(0,2*pi)
        l=size*rng.uniform(.78,1.18)
        origin=A(org)+[l*.65*cos(j*4),l*.71*sin(j*8),.00038*j]
        u=np.linspace(-1,1,12)[None,:];v=np.linspace(0,1,19)[:,None]
        for off in [-.93,0,.96]:
            x=l*u*.3*np.sin(pi*v)**.52*(1-.21*np.sin(8*pi*v))
            y=l*v*(1+.06*np.cos(4*pi*u))*(1 if off==0 else .82)
            z=l*(.19*np.sin(pi*v)+.095*u**2-.073*v+.062*np.cos(6*u+8*v))
            c=(.59+.12*np.cos(u*12+v*14)+.25*(abs(u)<.12)+.13*rng.random())[:,:,None]*[.069,.37,.016]
            meshes.append(turn(surface(x,y,z,c,Tc),origin,a+off))
    return concat(*meshes)


def stream(packets,col,lip=None,density=1.,squash=1.):
    """Continuous cross sections on the measured ballistic path. Integrate
    the area along the path so the visible jet carries the mass in flight."""
    from scipy.ndimage import gaussian_filter1d
    pts,grams,deg=zip(*packets)
    g=np.asarray(grams)*1e-6/density
    if len(g)<3:
        return beads(pts,(g[:,None]*.75/pi)**(1/3)*[1,1,1],col,deg,n=12,l=10)
    p=gaussian_filter1d(np.asarray(pts),1.45,axis=0,mode='nearest')
    attached=lip is not None
    if lip is None:lip=p[-1]+(p[-1]-p[-2])*.65
    p=np.vstack([p[0]+(p[0]-p[1])*.75,p,lip])
    ds=np.maximum(.0001,np.linalg.norm(np.diff(p,axis=0),axis=1))
    radius=gaussian_filter1d(np.sqrt(2*g/((ds[1:]+ds[:-1])*pi)),1.35)
    r=np.r_[.00017,radius,radius[-1] if attached else .00015]
    r*=math.sqrt(g.sum()/(pi/3*(ds*(r[:-1]**2+r[1:]**2+r[:-1]*r[1:])).sum()))
    d=np.gradient(p,axis=0)
    d/=np.maximum(1e-9,np.linalg.norm(d,axis=1,keepdims=True))
    ex=np.cross([0.,1.,0.],d)
    ex/=np.maximum(1e-9,np.linalg.norm(ex,axis=1,keepdims=True))
    ey=np.cross(d,ex)
    a=np.arange(28)*2*pi/28
    phase=np.r_[0,ds.cumsum()][:,None]
    phi=np.cos(a*3+phase*71)+.47*np.sin(a*5-phase*123)
    rho=r[:,None]*(1+.035*phi)
    xyz=p[:,None,:]+ex[:,None,:]*(rho*np.cos(a)/squash)[...,None]+ey[:,None,:]*(rho*np.sin(a)*squash)[...,None]
    return surface(*xyz.transpose(2,0,1),(.98+.04*phi)[...,None]*col,np.r_[deg[0],deg,deg[-1]][:,None],True)
