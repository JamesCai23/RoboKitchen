"""Material-space skins, section sampling and tools. World metres. No texture swaps."""
from soda import *
from functools import lru_cache
S=np.sin;C=np.cos
def sat(a):return np.clip(a,0,1)
def xyz(x,y,z):return np.stack(np.broadcast_arrays(x,y,z),axis=-1)
def mix(a,b,f):
    return A(a)+(A(b)-A(a))*np.asarray(f)[...,None]
def warp(p,d,offset=0.):
    x,y,z=np.moveaxis(p,-1,0);y=y-offset
    return xyz(x,y*cos(d.a)-z*sin(d.a),z*cos(d.a)+y*sin(d.a))+d.x
def noise(x,y,z=0.,scale=.01):
    x=x/scale;y=y/scale;z=z/scale
    return .38*S(2.3*x+1.7*y+z+1.8*S(.73*x-1.4*y))+ .31*C(-1.7*x+3.8*y-2*z+1.1*C(3*y+z))+.31*S(3.7*x-2.15*y+z*3+1.1*S(y+x))
@lru_cache(None)
def faces(n,m):
    u=np.arange(n*m,dtype=np.int32).reshape(n,m)[:-1,:-1].reshape(-1,1)
    return np.ascontiguousarray((u+np.array([[0,1,m,m,1,m+1]],dtype=np.int32)).reshape(-1,3))
def grid(p):return faces(*p.shape[:2])
def bar(a,b,r,r1=None,N=20):
    e=b-a;e=e/norm(e);i=np.cross(e,vec(0,1) if abs(e[2])>.9 else Z);i/=norm(i);j=np.cross(e,i)
    q=np.linspace(0,2*pi,N+1)[None,:,None]
    v=A([0,0,.034,.96,1,1])[:,None,None]
    R=np.asarray([0,.89,1,1,.9,0])[:,None,None]*(r*(1-v)+(r1 or r)*v)
    return a+(b-a)*v+R*(C(q)*i+S(q)*j)
def lathe(o,profile,N=96):
    r,z=A(profile).T;q=np.linspace(0,2*pi,N+1)
    return xyz(r[:,None]*C(q),r[:,None]*S(q),z[:,None])+o
def slab(center,size,grain=False):
    w,l,h=A(size)*.5
    t=np.linspace(0,2*pi,321)
    a,b=map(lambda a:np.sign(a)*abs(a)**.13,(C(t),S(t)))
    u=np.r_[0,.98,1,1,.99,np.linspace(.984,0,110 if grain else 4)][:,None]
    z=np.r_[-1,-1,-.76,.76,.97,np.ones(len(u)-5)][:,None]
    return xyz(a*u*w,b*u*l,z*h)+center
def graincolor(p):
    x,y,z=p.transpose(2,0,1);bands=y*1290+2.4*S(x*17+22*y)+1.6*S(53*y+4*x)
    return mix([.27,.109,.037],[.61,.327,.13],.48+.19*S(bands)+.26*noise(x*.23,y,scale=.013)+.07*S(y*144))
def flecks(centers,radii,angles):
    # irregular bean-shaped rolled grains with longitudinal groove
    t=np.linspace(0,2*pi,10)[None,None,:];p=np.linspace(-pi/2,pi/2,6)[None,:,None]
    a=angles[:,None,None];r=radii[:,None,None];x=C(t)*C(p)*r;y=S(t)*C(p)*r*.54
    z=(S(p)*.21-.063*np.exp(-50*(y/r)**2))*r
    return xyz(C(a)*x-S(a)*y,S(a)*x+C(a)*y,z)+centers[:,None,None,:]
def tiled(p):
    return tile_faces(*p.shape[:3])
@lru_cache(48)
def tile_faces(n,k,l):
    return (faces(k,l)[None]+np.arange(n,dtype='i')[:,None,None]*k*l).reshape(-1,3)
# Material coordinates are fixed at reset, shared by both walls of each kerf.
from scipy.ndimage import gaussian_filter,map_coordinates
@lru_cache(None)
def field(seed,dim):
    g=np.random.default_rng(seed).standard_normal((80,)*dim,dtype=np.float32)
    g=gaussian_filter(g,.78,mode='wrap')
    return g/g.std()
def mottling(x,y,scale,seed):
    return map_coordinates(field(seed,2),np.stack(np.broadcast_arrays(x,y))/scale,order=1,mode='grid-wrap')
def gas_field(x,y,z):
    p=np.stack(np.broadcast_arrays(x,y,z))
    # Local large blisters, fine bubbles, and a coarser irregular variation in aeration.
    F=lambda r,i:map_coordinates(field(i,3),p/r,order=1,mode='grid-wrap')
    coarse=F(.0036,635)
    cell=np.maximum(F(.00135,613)+.24*coarse, F(.0027,609)-.55)
    return sat((np.maximum(cell,F(.00062,620)-.14)-.91)*1.38)
for seed in (635,613,609,620):field(seed,3)
def section(b,u,y):
    # normalized lateral coordinate at each crosswise position
    R=b.radius
    x=u*np.sqrt(np.maximum(0.,R**2-y*y))
    q=x*x/R**2+y*y/R**2
    fine=np.tanh(mottling(x,y,.00082,57))
    lumps=np.tanh(mottling(x,y,.0101,58))
    rough=.45*np.tanh(mottling(x,y,.00225,59))+.29*fine+.26*lumps
    # Keep lateral coordinates monotone. Only the shoulder carries millimetric lobes.
    x=x*(1+.023*np.tanh(mottling(x,y,.021,62))+.008*lumps)
    h=b.heat
    a=np.linspace(-.1,.1,81)
    dzx=np.interp(x,a,b.groove[0]);dzy=np.interp(y,a,b.groove[1])
    width=.0024+.010*h.crack
    # elastoplastic opening and gas-driven fissures along actual blade tracks
    g=np.exp(-abs((y+.0029*lumps+.0004*rough)/width)**1.4)
    j=np.exp(-abs((x-.0027*lumps+.00035*rough)/width)**1.4)
    gouge=np.maximum(g*dzx,j*dzy)
    wall=sat(gouge/.012)
    col=np.where(wall>.35,3,np.where(q>.76,2,np.where(q>.45,4,np.where(q>.17,1,0))))
    zz=b.height*np.maximum(0,1-q)**.31
    zz*=1+.027*lumps+.032*np.tanh(mottling(x,y,.020,64))+.018*rough
    zz+=sat(zz/.012)*(.00065*np.tanh(mottling(x,y,.0033,54))+.00020*fine)
    zz+=h.crack*.0033*wall*(1-wall)*4*lumps
    zz-=gouge*(1+.25*h.crack)
    if b.stage.startswith('cut') and len(b.cuts)<len(CUTS):
        idx=len(b.cuts)
        if idx==int(b.stage[-1]):
            zz-=b.kerf[idx]*np.exp(-((y-CUTS[idx])/.0014)**2)
    return x,np.maximum(.00004,zz),rough,fine,col,wall
grain=A([.58,.374,.175]);pale=A([.88,.786,.62])
colors=dict(white_flour=[.92,.84,.73],wholemeal_flour=[.54,.37,.218],porridge_oats=[.72,.523,.286],butter=[.98,.736,.255],
    bicarbonate=[.94,.935,.885],salt=[.96,.934,.88],dusting_flour=[.92,.85,.74],buttermilk=[.995,.935,.83])
def topcolor(b,x,y,z,r,f,col,wall):
    h=b.heat
    oats=sat(b.added['porridge_oats']/100)
    blendflour=sat(b.added['wholemeal_flour']/250)
    base=mix(colors['white_flour'],colors['wholemeal_flour'],blendflour*sat(.5+(.5-b.dry*.49)*np.tanh(240*(x+y*.25))))
    base=mix(base,[.46,.267,.119],b.hyd*.72)
    milk=b.added['buttermilk']/515
    puddle=sat(milk*2-145*(x**2+y**2)+r*.31)*(1-b.hyd)
    base=mix(base,colors['buttermilk'],puddle)
    brown=sat(h.brown[col,4]*1.05*(1-.57*wall)+.18*r*h.gas)
    roast=mix([.67,.326,.095],[.221,.061,.013],sat(brown*1.21-.42+.49*r+.10*f))
    base=mix(base,roast,sat(brown*1.5))
    flour=sat((mottling(x,y,.011,65)*.47+f*.67+r*.45-.42)*2.3)*(1-wall)*min(.82,b.adhere*.21)
    return mix(base*(1+.36*r+.14*f)[...,None],pale,flour)
def cut_face(b,edge):
    if edge in b.sections:return b.sections[edge][0]
    xx,zz=np.meshgrid(np.sin(np.linspace(-pi/2,pi/2,437)),np.linspace(0,1,121))
    # A vertical column has just one crown sample.
    X,H,l,j,c,w=section(b,xx[:1],edge+xx[:1]*0)
    X,H,c=[np.broadcast_to(t,xx.shape) for t in (X,H,c)]
    Z0=H*zz
    cavities=gas_field(X,edge,Z0/(1+.686*b.heat.gas))*b.heat.gas
    skin=sat(np.minimum(np.minimum(zz,1-zz)*H,(1-abs(xx))*b.radius)/.0029)
    tone=np.tanh(mottling(X,Z0,.00054,72))
    relief=(.00005+.00148*cavities**.76+.00010*(.5+.5*tone))*skin
    return X,Z0,zz,c,cavities,skin,tone,relief

def prepare_section(b,edge):
    data=cut_face(b,edge)
    X,Z0,zz,c,cavities,skin,tone,relief=data
    bran=np.tanh(mottling(X,Z0,.0012,74))
    crumb=mix([.73,.493,.276],[.135,.052,.016],sat(.81*cavities-.10*tone+.13*bran))
    crumb*=(1+.20*tone-.11*bran+.09*np.tanh(mottling(X,Z0,.0040,76)))[...,None]
    crumb=mix(crumb,[.932,.744,.481],sat((mottling(X,Z0,.0010,78)-1.31)*1.56)*(1-cavities))
    crumb=mix([.337,.118,.031],crumb,skin).astype('f')
    tint=mix([.985,.688,.205],[.998,.885,.51],sat(.49+.30*tone+.27*bran)).astype('f')
    band=(c*5+np.rint(zz*4)).astype('B')
    b.sections[edge]=(data,crumb,tint,band)

def press(b,x,y,z):
    # Compliant surface around the actual moving contact. Blend the footprint
    # into a wider raised rim of displaced material. Coordinates are loaf-local.
    if b.press is None:return z
    dx,dy,dz=b.drive[b.active].x-b.drive['loaf'].x
    a=x-dx;v=y-dy
    if b.active=='fingertips':
        lateral=np.minimum(abs(a),abs(abs(a)-.017))
        rr=(lateral**2+v**2)/.000064
    else:
        rr=(np.maximum(0,abs(a)-.011)**2+v*v)/.000009
    w=np.clip((rr-0.63)/5.,0,1)
    fall=1-w*w*(3-2*w)
    push=np.maximum(z-dz,0)
    return np.maximum(.00004,z+push*(.19*np.exp(-((rr-6)/3.6)**2)-fall))

def piece(b,emit,key,low,high,shell=None):
    from native import exterior
    R=b.radius;h=b.heat
    # At division hold the set rim in its parent frame. Thermal nodes remain live.
    frozen=bool(b.sections) and not (key=='loaf' and b.stage.startswith('cut') and int(b.stage[-1])==len(b.cuts))
    stamp=(key,len(b.cuts) if key=='loaf' else key)
    cache=b.cache.get(stamp) if frozen else None
    if cache is None:
        oats=embedded(b,low,high)
        p,color,base,under,col=exterior(b,low,high) if shell is None else shell.result()
        if b.press is not None:p[...,2]=press(b,*np.moveaxis(p,-1,0))
        if frozen:b.cache[stamp]=(p,color,base,under,col,oats)
    else:p,color,base,under,col,oats=cache
    emit(key+'__rind',p,color,h.T[col,4],rough=.76-.28*b.hyd+.23*h.gas)
    emit(key+'__sole',base,under,h.T[col[:,::-1],0])
    for edge,sgn,label in [(low,1,'front'),(high,-1,'back')]:
        if edge not in b.sections:continue
        data,crumb,tint,band=b.sections[edge]
        X,Z0,zz,c,cavities,skin,tone,relief=data
        mark=(edge,sgn)
        if mark not in b.cache:b.cache[mark]=xyz(X,edge+sgn*relief,Z0).astype('f')
        face=b.cache[mark]
        if key=='slice' and label=='back' and b.slice_map is not None:
            layer=b.film/b.cell_mass_per_m
            wetting=sat((b.soak+b.film)/b.cell_mass_per_m*960)*skin
            crumb=crumb+(.54*wetting.astype('f'))[...,None]*(np.array([.88,.57,.165],'f')-crumb)
            filmP=face.copy()
            filmP[...,1]+=layer
            fr=grid(filmP)
            occ=layer>.000002
            visible=fr[occ.ravel()[fr].any(axis=1)]
            if len(visible):
                shade=crumb+(.96*sat(layer/.00145).astype('f'))[...,None]*(tint-crumb)
                emit('butter_film',filmP,shade,b.cream_T,rough=.265,indices=visible)
        emit(key+'__'+label,face,crumb,h.T.ravel()[band],rough=.78)
    if oats is not None:
        p,color,c,idx=oats
        emit(key+'__oats',p,color,h.T[c,4][:,None,None],indices=idx)

@lru_cache(None)
def oat_parcels():
    seed=np.random.default_rng(603)
    return (seed.uniform(-1,1,(1580,2)),seed.uniform(.0010,.0031,1580),
            seed.uniform(-pi,pi,1580),seed.random(1580))

def embedded(b,low,high):
    R=b.radius;h=b.heat
    # Embedded rolled oats follow the same material parcel through division
    uv,ov,rot,take=oat_parcels()
    t=uv[:,1]*R
    mask=(np.sum(uv*uv,axis=1)<.96)&(t>low+.002)&(t<high-.002)
    mask&=take<unit(b.added['porridge_oats']/100)*(.84-.53*b.hyd)
    if mask.any():
        a=t[mask];q=uv[mask,0]/np.sqrt(1-uv[mask,1]**2)
        x,z,_,_,c,_=section(b,q,a)
        p=flecks(xyz(x,a,press(b,x,a,z)-.00025),ov[mask],rot[mask])
        color=mix([.812,.636,.357],[.375,.174,.042],h.brown[c,4])
        return p,color[:,None,None,:],c,tiled(p)


metal=[.465,.5,.52];blue=[.098,.222,.216];cream=[.784,.737,.617];wood=[.225,.082,.031]
def fixtures(b,e):
    for n,center,size in [('bench',BOARD,[.324,.235,.02]),('service',SERVE+vec(-.120,0,0),[.639,.238,.024])]:
        p=slab(center-Z*size[2]/2,size,True)
        e(n,p,graincolor(p),21.)
    p=lathe(B,[(0,-.009),(.083,-.009),(.087,-.008),(.099,-.003),(.128,.015),(.139,.044),
        (.149,.098),(.151,.103),(.15,.106),(.145,.107),(.142,.103),(.134,.041),(.127,.012),(.114,.001),(0,0)])
    e('stoneware',p,mix(blue,cream,sat((p[...,2]-.938)*31)),21.,rough=.214)
    # Wheel-thrown charcoal glaze, pale rolled edge and a shallow butter dish.
    p=lathe(PLATE,[(0,-.006),(.066,-.006),(.069,-.008),(.074,-.008),(.076,-.006),
        (.104,-.004),(.115,0),(.123,.007),(.124,.010),(.123,.012),(.121,.012),(.120,.010),
        (.116,.005),(.111,.002)]+[(r,0.) for r in np.linspace(.107,0,105)],300)
    x,y,z=np.moveaxis(p-PLATE,-1,0)
    c=mix([.038,.040,.044],[.145,.145,.149],sat(.55+.38*mottling(x,y,.00092,66)))
    e('plate',p,mix(c,[.56,.462,.36],sat((z-.009)*450)),21.,rough=.29)
    e('saucer',lathe(PAT,[(0,-.007),(.024,-.007),(.029,-.004),(.035,.001),(.035,.002),
        (.033,.003),(.031,.002),(.028,.001),(.023,0),(0,0)]),[.425,.482,.52],21.,rough=.21)
    e('towel_bar',bar(PARK-vec(.164,0,.005),PARK+vec(.164,0,-.005),.005),metal,21.,.32,.7)
def cluster(e,key,arr,c,t,metallic=.75):
    p=np.stack(arr)
    e(key,p,c,t,rough=.27,metallic=metallic,indices=tiled(p))
def pitcher(b,e):
    d=b.drive['buttermilk'];a=d.a;r=MILK_R
    def place(p):
        x,y,z=np.moveaxis(p,-1,0)
        return d.x+xyz(x*cos(a)+z*sin(a),y,z*cos(a)-x*sin(a))
    body=lathe(vec(),[(0,0),(r-.004,0),(r+.002,.003),(r+.003,.009),(r+.003,LIP-.004),
        (r+.004,LIP-.002),(r+.003,LIP),(r,LIP),(r,.006),(r-.003,.004),(0,.004)])
    e('buttermilk_measure',place(body),mix(blue,cream,sat((body[...,2]-.046)*33)),21.,.21)
    # A horizontal free surface cut by the circular wall and the tilted floor.
    g=b.stock['buttermilk']
    if g<=1.e-6 or a>=pi/2:return
    slope=math.tan(a)
    lo,hi=.004-r*abs(slope),LIP+r*abs(slope)
    for _ in range(22):
        mid=(lo+hi)*.5
        fill=AREA@np.clip(mid+slope*MX-.004,0,LIP-.004)
        if fill*1.03e6<g:lo=mid
        else:hi=mid
    start=max(-r,min(r,(.004-mid)/slope)) if slope>1.e-6 else -r
    x,t=np.meshgrid(np.linspace(start,r,112),np.linspace(-1,1,58))
    y=t*np.sqrt(np.maximum(0.,r*r-x*x))
    z=np.clip(mid+x*slope,.004,LIP)
    e('buttermilk',place(xyz(x,y,z)),colors['buttermilk'],b.wetC,.19)

def stream(b,e):
    # Each ring encloses one 5 ms parcel. Gravity stretches the cross section downstream.
    d=b.drive['buttermilk']
    data=list(reversed(b.fall))
    P=np.stack([p for n,q,p,v in data])
    V=np.array([q/1.03e6 for n,q,p,v in data])
    if b.lip_flow and len(P)>1:
        P=np.vstack((d.x+lip(d.a),P));V=np.r_[V[0],V]
    if len(P)<2:
        droplet=flecks(P,(V*.6)**(1/3),np.zeros(len(V)))
        e('fall_buttermilk',droplet,colors['buttermilk'],b.wetC,.23,indices=tiled(droplet))
        return
    delta=np.gradient(P,axis=0)
    ds=np.maximum(.001,np.linalg.norm(delta,axis=1))
    R=np.clip(np.sqrt(V/(pi*ds)),.0004,.016)[:,None]
    t=np.linspace(0,2*pi,31)[None]
    normal=np.cross(delta,vec(0,1))
    normal/=np.maximum(1.e-8,np.linalg.norm(normal,axis=1,keepdims=True))
    side=np.cross(normal,delta)/ds[:,None]
    p=P[:,None,:]+normal[:,None,:]*(R*C(t))[...,None]+side[:,None,:]*(R*S(t))[...,None]
    e('fall_buttermilk',p,colors['buttermilk'],b.wetC,.18)

@lru_cache(None)
def cloth_grid():
    x,y=np.meshgrid(np.linspace(-.169,.169,99),np.linspace(-.158,.158,98))
    r=np.hypot(x,y)
    z=-.075*sat((r-.072)/.076)+(.0032*S(127*x+6*y+S(38*y))+.0022*S(167*y+3*S(22*x)))*(.4+r*4)
    stripe=(np.abs(np.abs(x)-.134)<.0035)|(np.abs(np.abs(x)-.148)<.0018)
    return x,y,r,z,mix(cream,[.32,.033,.028],stripe.astype(float))*(1+.063*S(x*2100)*S(y*2106))[...,None]

@lru_cache(1)
def pan_skin(position):
    p=A(position)
    rim=[]
    for k in [-1,1]:
        rim+=[bar(p+vec(.159*k,-.121,.009),p+vec(.159*k,.121,.009),.004),
              bar(p+vec(-.16,k*.121,.009),p+vec(.16,k*.121,.009),.004)]
    return slab(p+Z*.003,[.324,.248,.006]),np.stack(rim)

@lru_cache(1)
def tray_flour(position,parcels):
    p=A(position)
    seed=np.random.default_rng(41)
    g=A(parcels);pts=np.repeat(g[:,:2],10,axis=0)+seed.normal(0,.014,(10*len(g),2))
    pts=pts-TRAY[:2]+p[:2]
    return flecks(xyz(*pts.T,p[2]+.0062),seed.uniform(.00045,.0026,len(pts)),seed.uniform(0,pi,len(pts)))

@lru_cache(2)
def butter_skin(position,g):
    dz=fat_height(g)
    p=slab(A(position)+Z*dz*.5,[2*PAD_X,2*PAD_Y,dz])
    texture=np.tanh(mottling(p[...,0],p[...,1],.003,89))
    return p,A(colors['butter'])*(1+.055*texture[...,None])

def draw(b,e,shell=None):
    h=b.heat
    if 'rack' not in b.cache:
        # Two rims and feet supporting actual cooling deck
        wires=[]
        for x in np.arange(-.132,.138,.014):
            wires.append(bar(RACK+vec(x,-.133,-.002),RACK+vec(x,.133,-.002),.002))
        for y in (-.119,.119):
            wires.append(bar(RACK+vec(-.145,y,-.007),RACK+vec(.145,y,-.007),.003))
            for x in (-.122,.122):wires.append(bar(RACK+vec(x,y,-.042),RACK+vec(x,y,-.007),.003))
        b.cache['rack']=np.stack(wires)
    wires=b.cache['rack']
    e('rack',wires,metal,h.rack,rough=.27,metallic=.75,indices=tiled(wires))
    # Only geometry is memoized, using the exact solved inputs. Always
    # sample the live thermal state, including while the tray is at rest.
    position=tuple(b.drive['tray'].x)
    sheet,rim=pan_skin(position)
    e('sheet',sheet,[.24,.254,.262],h.tray,.36,.66)
    e('rim',rim,metal,h.tray,rough=.27,metallic=.75,indices=tiled(rim))
    if b.flour_board:
        stamp=('flour',len(b.flour_board))
        if stamp not in b.cache:
            seed=np.random.default_rng(49)
            g=A(b.flour_board);pts=np.repeat(g[:,:2],26,axis=0)+seed.normal(0,.038,(26*len(g),2))
            pts=np.clip(pts,BOARD[:2]-[.149,.112],BOARD[:2]+[.149,.112])
            v=flecks(xyz(*pts.T,BOARD[2]+.00013),seed.uniform(.0004,.0026,len(pts)),seed.uniform(0,pi,len(pts)))
            b.cache[stamp]=v
        v=b.cache[stamp]
        e('bench_flour',v,pale,21.,indices=tiled(v))
    if b.dust:
        v=tray_flour(position,tuple(b.dust))
        e('flour',v,pale,h.tray,indices=tiled(v))
    for n,(x,y,r,rho,hole) in CUPS.items():
        o=b.drive[n].x
        pouring=b.stage=='pour_'+n or (n=='dusting_flour' and b.stage=='board_dust')
        stamp=(tuple(o),b.stock[n],b.drive[n].a,pouring,b.wetC)
        if n not in b.cache or b.cache[n][0]!=stamp:
            mesh=[]
            def collect(*a,**kw):mesh.append((a,kw))
            cup(b,collect,n,o,r,rho,hole)
            b.cache[n]=(stamp,mesh)
        for a,kw in b.cache[n][1]:e(*a,**kw)
    if b.fall and b.fall[0][0]=='buttermilk':
        stream(b,e)
    elif b.fall:
        n=b.fall[0][0];pts=np.stack([g[2] for g in b.fall]);r=(.001*A([g[1] for g in b.fall])/CUPS[n][3]*.23873)**(1/3)
        milky=n=='buttermilk';seed=np.random.default_rng(17)
        if not milky and n!='butter':
            pts=np.repeat(pts,36,axis=0);r=np.repeat(r,36)
            pts+=seed.normal(size=pts.shape)*r[:,None]*1.18
            r*=.44
        p=flecks(pts,r*1.35,seed.random(len(r))*pi)
        p[...,2]=pts[:,None,None,2]+(p[...,2]-pts[:,None,None,2])*4
        e('fall_'+n,p,colors[n],14 if milky else 21.,.23 if milky else .65,indices=tiled(p))
    if b.mass>1e-4:
        R=b.radius
        piece(b,e,'loaf',b.cuts[-1] if b.cuts else -R,R,shell)
        if b.cuts:piece(b,e,'heel',-R,b.cuts[0])
        for idx in range(1,len(b.cuts)):
            piece(b,e,PIECES[idx],b.cuts[idx-1],b.cuts[idx])
        if b.added['butter']>.05 and b.rub<.997 and b.hyd<.97:
            seed=np.random.default_rng(65);a=seed.uniform(0,2*pi,15);q=np.sqrt(seed.uniform(0,.67,len(a)))
            y=q*S(a)*R;x,z,*_=section(b,q*C(a)/np.sqrt(1-(y/R)**2),y)
            r=(b.added['butter']*(1-b.rub)*(1-b.hyd)*.001/915/len(a)/2.)**(1/3)
            pts=b.drive['loaf'].x+xyz(x,y,press(b,x,y,z))
            v=flecks(pts,seed.uniform(.75*r,1.3*r,len(a)),a)
            v[...,2]=pts[:,None,None,2]+3*(v[...,2]-pts[:,None,None,2])
            e('fat_rub',v,colors['butter'],h.T[1,4],.38,indices=tiled(v))
    for label,g,o in [('pat',b.stock['serving_butter'],PAT),
                      ('blade_fat',b.loaded,b.drive['spreader'].x-Z*fat_height(b.loaded))]:
        if g>.0001:
            # The adhesive face sits flush against the underside of the steel.
            p,color=butter_skin(tuple(o),g)
            e(label,p,color,19.,.36)
    # Towel hangs from a guided spreader and conforms against the expanding bread
    center=b.drive['cloth'].x
    x,y,r,z,threads=cloth_grid()
    if norm(center[:2]-RACK[:2])<.144:
        z=np.maximum(z,RACK[2]-center[2]+.002+np.maximum(0,1-(r/(b.radius*1.05))**2)**.31*b.height*1.13)
    e('linen',center+xyz(x,y,z),threads,h.linen,.96)
    tools(b,e)

def tools(b,e):
    n=b.active
    # Removable implements, presented and returned to an external force fixture
    if n not in ['tableknife','fingertips','knuckle','lame','saw','spreader']:return
    o=b.drive[n].x
    if n=='knuckle':
        a=b.drive['loaf'].a
        # The pole of this hemisphere is the solver's contact point.
        theta=np.linspace(0,pi/2,21)
        profile=list(zip(NOSE*S(theta),-NOSE*C(theta)))+[
            (.014,.004),(.011,.016),(.008,.027),(.009,.100),(.010,.124),(.008,.130),(0,.131)]
        x,y,z=np.moveaxis(lathe(vec(),profile,48),-1,0)
        p=o+xyz(x,y*cos(a)+z*sin(a),y*sin(a)-z*cos(a))
        e(n,p,A(wood)*(1+.11*S(1430*x+13*S(z*25)))[...,None],22.)
    elif n=='fingertips':
        v=[]
        for k in range(-1,2):
            p=o+vec(.017*k,0,.002*abs(k))
            # Rounded silicone pads joined to tapered fixture fingers
            pad=lathe(p,[(0,0),(.003,.0006),(.0055,.002),(.0069,.0045),
                         (.0074,.008),(.0077,.033),(.0088,.087),(.009,.105),(0,.106)],28)
            w=(pad[...,2]-p[2])/.106
            pad[...,0]+=.004*k*w*w
            pad[...,1]-=.056*w*w
            v.append(pad)
        cluster(e,n,v,[.19,.34,.365],23.,0.)
    else:
        if n=='saw':
            # sharpened scallops with a thick, eased spine and tang
            x=np.linspace(-.151,.153,601)[None]
            y=A([0,-.001,-.001,.001,.001,0])[:,None]
            z=A([0,.004,.023,.023,.004,0])[:,None]+.0011*(1+C(x*1280))*(abs(y)<.0004)
            p=xyz(x,y,z)
            a=vec(.148,0,.016);end=vec(.279,0,.025)
        elif n=='spreader':
            p=slab(Z*.001,[2*PAD_X,2*PAD_Y,.002])
            a=vec(.044,0,.016);end=vec(.148,0,.059)
            e('spreader_tang',bar(o+vec(.017,0,.0018),o+a,.0018,.004),metal,21.,.215,.87)
        else:
            dx=.014 if n=='lame' else .024
            p=slab(vec(0,0,.05),[dx,.0017,.1])
            if b.stage[-1:]=='1' and n=='lame':p=p[...,[1,0,2]]
            a=vec(0,0,.094);end=vec(0,.008,.204)
        e(n,o+p,metal,21.,.215,.87)
        e(n+'_grip',bar(o+a,o+end,.009,.014),wood,21.,.36)



def cup(b,e,n,o,r,rho,hole):
    if n=='buttermilk':
        pitcher(b,e)
        return
    L=.018+.001*G[n]/(pi*r*r*rho)
    p=lathe(o,[(hole,0),(r,0),(r+.003,.002),(r+.004,L-.003),(r+.005,L),(r+.003,L+.002),(r,L),(r,.004),(hole,.004),(hole,0)],60)
    e(n+'_measure',p,mix(blue,cream,sat((p[...,2]-o[2])/(L*.68))),21.,.23)
    # Guided metering shutter
    dx=(hole*2.1 if b.stage=='pour_'+n or (n=='dusting_flour' and b.stage=='board_dust') else 0)
    e(n+'_gate',bar(o+vec(dx,0,0),o+vec(dx,0,.002),hole),metal,21.,.39,.54)
    if b.stock[n]>1e-5:
        level=.001*b.stock[n]/(pi*r*r*rho)
        a,q=np.meshgrid(np.linspace(0,2*pi,80),np.linspace(.999,0,37))
        x=r*q*C(a);y=r*q*S(a);f=noise(x,y,scale=.003)
        z=.004+level*(1+(.006 if n=='buttermilk' else .107)*f)
        p=o+xyz(x,y,z)
        e(n,p,A(colors[n])*(1+(.01 if n=='buttermilk' else .24)*f[...,None]),14 if n=='buttermilk' else 21,.23 if n=='buttermilk' else .77)
        if n=='porridge_oats':
            seed=np.random.default_rng(74)
            t=seed.uniform(0,2*pi,540);q=seed.uniform(0,.94,540)**.5*r
            x=q*C(t);y=q*S(t)
            v=flecks(o+xyz(x,y,.004+level*(1+.107*noise(x,y,scale=.003))),seed.uniform(.002,.004,len(x)),seed.uniform(0,pi,len(x)))
            e('rolled',v,mix([.59,.358,.143],pale,seed.random((len(x),1,1))),21.,indices=tiled(v))
