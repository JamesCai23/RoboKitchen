"""Material-coordinate reconstructions for the existing pastry, fruit and plate."""
from .batch import *
from . import crumb,fruit
from .service import deform,tear
from .contact import grain as noise, crown
from functools import lru_cache

def xyz(x,y,z):
    return np.stack(np.broadcast_arrays(x,y,z),-1)
def ramp(c,u):
    return np.asarray(c)*np.asarray(u)[...,None]
@lru_cache(None)
def gridfaces(m,n):
    i=np.arange((m-1)*n).reshape(m-1,n)[:,:-1]
    return np.concatenate((np.stack((i,i+1,i+n),-1),np.stack((i+n,i+1,i+1+n),-1))).reshape(-1,3).astype(np.int32)

RAW=np.array([.775,.485,.192])
BROWN=np.array([.36,.106,.016])
CREAM=np.array([.92,.635,.285])
WHITE=np.array([.97,.948,.9])
JAM=np.array([.079,.014,.003])
N=97
TAU=pi*2
def location(x,y,h,p,sign,cap=False):
    return xyz(deform(x,y,h+(.022 if cap else 0))-(p.crack if sign<0 else 0),y,h)
def rim_shape(p,x,y,h,dr):
    return h+dr*np.clip((h-.018)/.004,0,1)*(contact.lip_height(p,x,y)-.022)
def lamina(s,k,o,lo,hi,p,sign,cap,T,seed):
    # Both sides are built before loading the fork. Subdivide the measured
    # thickness in strata, continuing the same crack field into the floor.
    u=np.linspace(0,1,12)[:,None,None]
    coords=lo[None]*(1-u)+u*hi[None]
    x,y,h=coords.transpose(2,0,1)
    a=noise(y*167,h*132,seed)
    b=noise(y*411,h*326,seed+8)
    w=u[...,0]
    x=x+.00039*(a+b)*np.sin(pi*w)
    v=location(x,y,h,p,sign,cap)
    C=ramp(CREAM, .84+.32*a+.27*b+.09*np.cos(29*w+3*a))
    C+=(BROWN-CREAM)*np.maximum(0,.76-3.5*np.minimum(w,1-w))[...,None]
    s.add(k+'layers',o+v,gridfaces(*v.shape[:2])[:,::sign],C,T)
    if p.fruit<=0:return
    # Small fractured butter pockets and loose end-grain along the interface.
    rng=np.random.default_rng(seed)
    m=105 if cap else 89
    j=rng.integers(1,len(lo),m)
    l=rng.integers(1,11,m)
    r=rng.uniform([.00018,.00018,.00011],[.00081,.00123,.00057],(m,3))
    crumb.chips(s,k+'pockets',o,v[l,j],r,ramp(CREAM,rng.uniform(.44,1.02,m)),T,seed)

def scales(s,k,o,p,seed,T,setfrac,lift):
    # Jagged, thin lifted flakes with dark lower edges. Aspect, curl and lift
    # vary in the material frame. The base vertices sit in the pastry skin.
    if setfrac<.001:return
    rng=np.random.default_rng(seed+6)
    n=705 if not p.i else 390
    a=rng.uniform(0,TAU,n)
    d=np.sqrt(rng.uniform(.12,.98,n))
    d[:n//2]=rng.uniform(.80,.982,n//2)
    u=.035*d*np.cos(a)
    y=.035*d*np.sin(a)
    phi=rng.uniform(0,TAU,n)
    t=np.arange(8)*TAU/8
    ell=rng.uniform(.00035,.00196,n)*setfrac
    r=ell[:,None]*rng.uniform(.61,1.22,(n,8))
    x0=r*np.cos(t)
    y0=r*np.sin(t)*rng.uniform(.23,.85,(n,1))
    xs=x0*np.cos(phi[:,None])-y0*np.sin(phi[:,None])
    ys=x0*np.sin(phi[:,None])+y0*np.cos(phi[:,None])
    width=np.array([.34,1,.77,0])[None,:,None]
    x=u[:,None,None]+xs[:,None,:]*width
    y=y[:,None,None]+ys[:,None,:]*width
    h=crown(p,x,y,lift,setfrac)+setfrac*np.array([-.00049,.00004,.00023,.00037])[None,:,None]
    h+=x0[:,None,:]*.24*width+.00021*noise(x*248,y*288,seed)*setfrac
    v=xyz(deform(x,y,.022+h)-p.crack*(u<0)[:,None,None],y,h)
    col=ramp(.39*RAW+.61*BROWN,rng.uniform(.43,1.24,(n,1,1))*np.array([.61,.74,1.,1.11])[None,:,None])
    from .surface import faces
    s.left=np.repeat(u<0,32)
    s.add(k+'flake',o+v,faces(4,8)+np.arange(n)[:,None,None]*32,col,T)
def dust(s,k,o,p,seed,T,lift,baked,patch=None):
    for idx,kind in enumerate(('sprinkling_sugar','icing_sugar')):
        rng=np.random.default_rng(seed+idx*51)
        points=np.array([(x,y,m) for j,x,y,m in p.sprays if j==kind])
        if not points.size:continue
        times=np.maximum(1,np.round(points[:,2]*((16800 if p.i==0 else 5700) if idx else 430))).astype(int)
        xy=np.repeat(points[:,:2],times,axis=0)+rng.normal(0,.0035,(times.sum(),2))
        x,y=xy.T
        good=(np.hypot(x,y)<.0344)&((abs(y)>.008)|(abs(x)>.0022))
        x,y=x[good],y[good]
        h=crown(p,x,y,lift,baked)+(.00010 if idx else .00003)
        v=xyz(deform(x,y,h+.022)-p.crack*(x<0),y,h)
        r=rng.uniform(.42,1.34,(len(v),1))*([.00048,.00044,.00017] if idx else [.00039,.00034,.00029*(1-.67*baked)])
        if p.i==0 and getattr(p,'probe',None) and p.probe.peak.any():
            from .fork import OFFSETS
            dx=-.012-p.crack
            dsq=(v[:,0]-dx)**2+np.min((v[:,1,None]-OFFSETS)**2,axis=1)
            v[:,2]-=.0015*np.exp(-dsq/.0000035)
        s.left=np.repeat(x<0,30)
        s.cloud(k+kind,o+v,r,WHITE if idx else CREAM*(1-.42*baked),T,p.i,'dry',.85,5)
        if patch is not None:
            patch.setdefault('grains',{})[k+kind+'_dry']=v

@lru_cache(maxsize=24)
def _lid_grid(i,count,samples,sign):
    """Only the undeformed material grid and its fixed pore field."""
    a=np.linspace(-pi/2,pi/2,samples)[None,:]
    radial=np.linspace(0,1,count)
    edge=np.linspace(0.,1.,16 if i==0 else 6)[1:-1]
    rr=np.r_[radial,1.-.015*edge+.009*np.sin(pi*edge),radial[::-1]*.985][:,None]
    z=np.r_[np.zeros(count),edge,np.ones(count)][:,None]
    wav=noise(sign*rr*np.cos(a),rr*np.sin(a),i+2)
    u=.035*a
    cavity=crumb.cells(u,z*.004,i+17)
    corr=noise(124*u,z*1.8,i)+.51*noise(312*u,3.1*z,i+5)
    return a,rr,z,wav,np.sin(pi*z),cavity,corr,noise(u*64,rr*14,i)

def crust(s,p,b,cap,patch=None,pigments=None,separate_dust=False):
    i=p.i
    k=('Crown' if cap else 'Case')+str(i)
    o=p.cap_pos(b) if cap else p.pos(b)
    if not cap and p.draw>0 and p.slot=='lift' and not p.lid:
        o=b.tin.p+well(i)+up(.020*(1-p.draw))
    hot=b.heat
    setfrac=hot.structure[2 if cap else 1,i]
    factor=hot.brown[2 if cap else 1,i]
    t0=hot.T[2 if cap else 1,i]
    dr=p.draw
    lift=hot.lift[i]
    seed=SEED+131*i
    detail_pie=i==0
    samples=265 if detail_pie else N
    for sign in (-1,1):
        s.left=sign<0
        if cap:
            count=87 if detail_pie else 36
            a,rr,z,wav,side,cavity,corr,ripple=_lid_grid(i,count,samples,sign)
            flutes=1.+(.017+.009*p.seal)*np.sin((22+2*(i%2))*a+i)+.021*wav*setfrac
            radius=.035*rr*flutes
            if setfrac:
                radius+=setfrac*rr**12*(side*(.00077*corr-.00067*cavity)+.00048*ripple)
            y=radius*np.sin(a)
            rx=radius*np.cos(a)
            gap=p.vent*np.clip(1-(y/.008)**2,0,1)*(.00087+lift*.34)*np.maximum(0,1-rx/.006)
            x=sign*(rx+gap)
            h=crown(p,x,y,lift,setfrac,z)
            detail=noise(x*186,y*235,i+28)
            if setfrac:
                pits=crumb.cells(x,y,i+5)
                h+=setfrac*(.00024*side*corr-.00031*z*pits)
            cellx=np.clip(np.rint(x/contact.STEP).astype(int)+25,0,50)
            celly=np.clip(np.rint(y/contact.STEP).astype(int)+25,0,50)
            wet=np.clip(p.film[celly,cellx]/(contact.DENSITY*contact.STEP**2*.00032),0,1)*(z>.91)
            gain=1.2+.32*wet+.4*rr**4
            bias=.21*wav*setfrac+.07*detail
            toast=np.clip(factor*gain+bias,0,1)
            C=RAW+toast[...,None]*(BROWN-RAW)
            C+=(np.array([.85,.374,.042])-C)*(.74*wet*(1-setfrac))[...,None]
            light=1.+((.045+.37*setfrac)*wav+.21*detail*setfrac)
            if setfrac:light*=np.maximum(.34,1+setfrac*(side*(.35*corr-.62*cavity)-.44*z*pits))
            C*=light[...,None]
            # Retain the physical interpolation, never the sampled temperature.
            def field(T,radial=rr**6,inner=.37*(1-z),shape=x.shape):
                temp=T[2]+(T[1]-T[2])*radial*.68+(T[3]-T[2])*inner
                return np.broadcast_to(temp,shape)
            T=field(hot.T[:,i])
            v=location(x,y,h,p,sign,True)
            tris=gridfaces(*x.shape)[:,::sign]
            if sign<0:
                if patch is not None:
                    # Preserve the unloaded left leaflet in material coordinates.
                    # Tine work only affects this sheet and the sugar above it.
                    patch['sheet']=v.copy()
                v,tris=crumb.pierce(p,x,y,v,tris,True,o)
            if detail_pie and setfrac>.01:
                crumb.flecks(s,k,o,v[count-1:-count+1],y,h,sign,t0,seed+sign*15)
            mask=wet.ravel()[tris].mean(axis=1)>.13
            for active,mat in ((mask,'glazed'),(~mask,'dry')):
                if active.any():
                    s.add(k,o+v,tris[active],C,T,mat,field=field)
                    if pigments is not None:
                        pigments.setdefault(k+'_'+mat,[]).append((gain,bias,light*(1-.74*wet*(1-setfrac))))
            for end in (0,-1):
                raw=xyz(x,y,h)[:,end]
                lamina(s,k,o,raw[:count],raw[-count:][::-1],p,sign,True,t0,seed+64+end)
        else:
            # A material strip bent from the original sheet, ending in a
            # 4 mm flat land. Underside and inside are paired across the cut.
            a=np.linspace(-pi/2,pi/2,samples)[None,:]
            r0=[0,.004,.009,.014,.019,.022,.024,.025,.026,.027,.028,.029,.030,.031,.032,.033,.034,.035]
            h0=[0,0,0,0,0,0,0,.0006,.0017,.004,.0066,.009,.0117,.014,.016,.018,.019,.020]
            r1=[0,.004,.008,.013,.018,.020,.021,.022,.023,.024,.025,.026,.027,.028,.029,.030,.032,.034]
            h1=[.003]*6+[.0031,.0033,.004,.005,.007,.010,.013,.016,.019,.022,.022,.022]
            if detail_pie:
                u=np.linspace(0,len(r0)-1,77)
                r0,h0,r1,h1=[np.interp(u,np.arange(len(a0)),a0) for a0 in (r0,h0,r1,h1)]
            length=len(r0)
            rr=np.r_[r0,r1[::-1]][:,None]
            zz=np.r_[h0,h1[::-1]][:,None]
            flat=np.r_[np.linspace(0,.05,length),np.linspace(.05,0,length)][:,None]
            rr=rr*dr+flat*(1-dr)
            x=sign*rr*np.cos(a)
            y=rr*np.sin(a)
            w=noise(x*44,y*41,i)
            texture=noise(x*127+zz*102,y*158,i+13)
            pore=crumb.cells(a*.030,zz,i+14)*np.minimum(1,zz/.005)
            scale=1.-dr*setfrac*.018*pore+dr*(.013*np.cos(22*a)+.009*w+setfrac*(.024*texture+.012*w))
            x,y=x*scale,y*scale
            h=rim_shape(p,x,y,zz*dr+(1-dr)*p.thick*(np.arange(len(zz))[:,None]>=length),dr)
            h+=dr*np.minimum(1,zz/B)*np.minimum(1,(.022-zz)/.004)*(.00024*w+.00051*texture*setfrac)
            v=location(x,y,h,p,sign)
            frac=np.clip(zz/.022,0,1)
            def field(T,frac=frac,shape=x.shape):
                return np.broadcast_to(T[0]+frac*(T[1]-T[0]),shape)
            T=field(hot.T[:,i])
            gain=2.3+2.2*frac+.9*texture
            light=1+.095*w+setfrac*(.44*texture+.23*noise(327*x,291*y,i)-.48*pore)
            C=ramp(RAW+np.clip(factor*gain,0,1)[...,None]*(BROWN-RAW),light)
            if pigments is not None:
                pigments.setdefault(k+'_dry',[]).append((gain,np.zeros_like(gain),light))
            s.add(k,o+v,gridfaces(*x.shape)[:,::sign],C,T,field=field)
            for end in (0,-1):
                raw=xyz(x,y,h)[:,end]
                lamina(s,k,o,raw[:length],raw[-length:][::-1],p,sign,False,t0,seed+19+end)
            if p.edge and p.draw and p.cap not in ('seated','joined'):
                r=np.array([.0301,.0306,.0315,.0336,.034])[:,None]
                x,y=sign*r*np.cos(a),r*np.sin(a)
                film=contact.at(p.rim,x,y)/(contact.DENSITY*contact.AREA)
                h=contact.lip_height(p,x,y)+film*np.array([.15,.87,1,.91,.09])[:,None]+.000025
                f=gridfaces(*x.shape)[:,::sign]
                f=f[film.ravel()[f].mean(axis=1)>.000002]
                if len(f):s.add(k+'wash',o+location(x,y,h,p,sign),f,ramp([.92,.453,.045],.93+film*330),t0,'wet')
            if setfrac>.001:
                rng=np.random.default_rng(seed+sign)
                m=420
                row=rng.integers(int(length*.44),length,m)
                col=rng.integers(1,samples-1,m)
                pos=v[row,col]
                radius=rng.uniform([.00035,.00032,.00017],[.00121,.00131,.00073],(m,3))*setfrac
                crumb.chips(s,k+'crumb',o,pos,radius,ramp(.36*RAW+.64*BROWN,rng.uniform(.5,1.3,m)),t0,seed+sign)
    if cap:
        if not separate_dust:dust(s,k,o,p,seed,t0,lift,setfrac,patch)
        scales(s,k,o,p,seed,t0,setfrac,lift)
    s.left=None

def filling(s,p,b,liquid_only=False):
    # Structural fruit and embedded inclusions are present from dosing.
    # Height shrinks as the same parent loses vapour and then mobile juice.
    i=p.i
    k='Mince'+str(i)
    origin=p.pos(b)
    t,c=b.heat.T[3:,i]
    mass=p.fruit-b.heat.ev[3:,i].sum()-p.juice
    height=max(0.,mass/1.105*1.e-6/.00179)
    if height<1.e-6:return
    bottom=p.thick+.00013
    for sign in (-1,1):
        a=np.linspace(-pi/2,pi/2,61)[None,:]
        r=np.r_[np.linspace(0,.0205,21),.022,.023,.024,.0249,np.linspace(.0245,0,21)][:,None]
        q=np.r_[np.zeros(21),.036,.22,.48,.85,np.ones(21)][:,None]
        x=sign*r*np.cos(a)
        y=r*np.sin(a)
        w=noise(x*100,y*110,46+i)
        z=bottom+height*q*(1+.136*w+.053*noise(x*173,y*257,i))
        v=location(x,y,z,p,sign)
        s.add(k,origin+v,gridfaces(*x.shape)[:,::sign],ramp(JAM,1+.56*w),t,'wet')
        for end in (0,-1):
            # A through-thickness interface rather than a flat coloured cap.
            # Join the bottom and upper rings with their own ragged boundary.
            Y=np.linspace(y[:21,end],y[-21:,end][::-1],18)
            Z=np.linspace(z[:21,end],z[-21:,end][::-1],18)
            d=noise(Y*115,Z*127,i)
            X=.00066*d*np.sin(np.linspace(0,pi,18))[:,None]
            cross=location(X,Y,Z,p,sign)
            s.add(k+'core',origin+cross,gridfaces(18,21)[:,::sign],ramp(JAM,.82+.62*d),c,'wet')
            border=v[20:26,end]
            wedge=np.stack((border,cross[[0,1,4,8,14,17],-1]))
            s.add(k+'core',origin+wedge,gridfaces(2,6),JAM,c,'wet')
    if liquid_only:return
    # Embedded fruit pieces, skins and dice on both sides of the ligament.
    # The material coordinates persist through cooking, lift and fracture.
    raw,r,pieces,C=fruit.packing(i)
    pos=fruit.rest(p,height)
    if p.inclusions is not None:
        pos=p.inclusions.x
        strain=p.inclusions.strain
        r=r*np.column_stack(((1-strain)**-.5,(1-strain)**-.5,1-strain))
    temp=c+(t-c)*np.clip((raw[:,2]/.012-.59)/.36,0.,1.)
    for j,name in enumerate(['raisin','peel','apple','satsuma','zest']):
        mask=pieces==j
        if not mask.any():continue
        if not i:
            crumb.morsels(s,k+name,origin+pos[mask],r[mask],C[mask],temp[mask],i*5+j,j)
        else:
            s.cloud(k+name,origin+pos[mask],r[mask],C[mask],temp[mask],i*5+j,'wet',.57 if j==2 else .93,10)

def plate(s,b,base_only=False):
    d=b.dish
    o=d.center
    # Foot ring below a shallow well and turned, blue-grey glazed lip.
    profile=[(0,-.005),(.043,-.005),(.045,-.0068),(.046,-.007),(.049,-.007),(.051,-.005),
              (.062,-.004),(.071,-.003),(.078,-.0012),(.086,.0023),(.093,.007),
              (.095,.009),(.096,.011),(.0957,.0121),(.0947,.0125),(.093,.0124),(.090,.0109),
              (.085,.0075),(.081,.0053),(.078,.0034),(.074,.0014),(.071,.00037),(.068,0),
              (.062,0),(.058,0),(.046,0),(.037,0),(.022,0),(.008,0),(0,0)]
    a=np.arange(192)[None]*TAU/192
    r,z=np.asarray(profile).T[:,:,None]
    x,y=r*np.cos(a),r*np.sin(a)
    clay=np.array([.734,.721,.677])
    blue=np.array([.235,.287,.339])
    C=clay+(blue-clay)*np.clip((r-.067)/.032,0,1)[...,None]
    C=ramp(C,1+.043*noise(x*157,y*183,12))
    from .surface import faces
    s.add('ServicePlate',o+xyz(x,y,z),faces(len(r),192),C,d.T,'china')
    rng=np.random.default_rng(361)
    m=450
    a=rng.uniform(0,TAU,m)
    r=rng.uniform(.073,.094,m)
    z=np.interp(r,*np.array(profile[14:23][::-1]).T)
    s.cloud('StonewareSpeckle',o+xyz(r*np.cos(a),r*np.sin(a),z),[.000145,.00015,.000055],blue,d.T,11,'china',n=5)
    if not base_only:runoff(s,b,rng)

def runoff(s,b,rng=None):
    d=b.dish
    if rng is None:
        rng=np.random.default_rng(361)
        rng.random(900)  # same two 450-point draws as the plate speckles
    p=b.pies[0]
    if p.slot!='plate':return
    floor=p.pos(b)
    h=d.depth()
    if h.max()>0.:
        # Integrate the nodal height field on the physical plate. The surface
        # perimeter follows the mobile wet front. Keep the actual energy field.
        # Curved free surface, pinned perimeter and meniscus along each lip.
        lip=tear(d.Y,0.)
        rim=np.exp(-np.minimum(abs(d.X-lip),abs(d.X-lip+p.crack))/.0014)
        H=h*(1+.30*rim+.030*noise(d.X*96,d.Y*115,17))
        H*=h.sum()/H.sum()
        v=floor+xyz(d.X,d.Y,H)
        f=gridfaces(*h.shape)
        f=f[h.ravel()[f].max(axis=1)>.000005]
        C=ramp([.157,.035,.007],.21+1.7*np.exp(-h/.00047)+.19*noise(d.X*114,d.Y*150,1))
        T=np.where(d.film>1.e-11,d.tm/np.maximum(d.film,1.e-11),d.T)
        s.add('PlateJuice0',v,f,C,T,'syrup')
    if d.drops:
        for iscrumb in (False,True):
            drops=[k for k in d.drops if k[-1]==iscrumb]
            if not drops:continue
            X,_,M,T,_=zip(*drops)
            R=(np.array(M)[:,None]/(3.6e6 if iscrumb else 5.2e6))**(1/3)
            s.cloud('FallingCrumb0' if iscrumb else 'Draining0',floor+np.array(X),R*[.9,.87,1.22],
                    RAW if iscrumb else JAM,T,61,'dry' if iscrumb else 'syrup')
    if d.crumbs:
        X,M,T=zip(*d.crumbs)
        R=(np.array(M)[:,None]/3.6e6)**(1/3)
        aspect=rng.uniform(.82,2.7,R.shape)
        crumb.chips(s,'PlateCrumbs0',floor,np.array(X),R*np.hstack([aspect,1.28/aspect,np.full_like(R,.76)]),
                    ramp(CREAM,rng.uniform(.39,1.02,len(X))),T,19)

@lru_cache(None)
def syrup_grid():
    # The two unbroken sides use the same rings as filling(). Only material
    # coordinates and the fixed noise multipliers are independent of heating.
    a=np.linspace(-pi/2,pi/2,61)
    r=np.r_[np.linspace(0,.0205,21),.022,.023,.024,.0249,np.linspace(.0245,0,21)][:,None]
    q=np.r_[np.zeros(21),.036,.22,.48,.85,np.ones(21)][:,None]
    x=np.array([-1.,1.])[:,None,None]*r*np.cos(a)
    y=r*np.sin(a)
    seed=np.arange(12)[:,None,None,None]
    multiplier=1+.136*noise(x*100,y*110,46+seed)+.053*noise(x*173,y*257,seed)
    return x,y,q,multiplier

@lru_cache(1)
def syrup_floor(bottoms):
    # q == 0 on the first 21 rings at the pastry interface. The tear
    # coordinates there only depend on the current twelve base thicknesses.
    x,y,_,_=syrup_grid()
    return deform(x[:,:21],y[:21],np.asarray(bottoms)[:,None,None,None])

def sealed_syrup(b):
    """Vectorized liquid surfaces in all twelve moving wells. No observed data."""
    x,y,q,multiplier=syrup_grid()
    ps=b.pies
    height=np.array([fruit.head(p,b) for p in ps])[:,None,None,None]
    bottoms=tuple(p.thick+.00013 for p in ps)
    bottom=np.asarray(bottoms)[:,None,None,None]
    z=bottom+height*q*multiplier
    v=np.empty(z.shape+(3,),dtype=z.dtype)
    v[:,:,:21,:,0]=syrup_floor(bottoms)
    v[:,:,21:,:,0]=deform(x[:,21:],y[21:],z[:,:,21:])
    v[...,1]=y
    v[...,2]=z
    origin=np.stack([p.pos(b) for p in ps])[:,None,None,:]
    shell=(v.reshape(12,2,-1,3)+origin).astype('f').reshape(12,-1,3)
    # Both ends of each side, in the original sign/end/strip/wedge order.
    z=z[:,:,:,[0,-1]].swapaxes(-2,-1)
    y=y[:,[0,-1]].T
    Y=np.linspace(y[:,:21],y[:,-21:][:,::-1],18,axis=-2)
    Z=np.linspace(z[...,:21],z[...,-21:][...,::-1],18,axis=-2)
    d=noise(Y*115,Z*127,np.arange(12)[:,None,None,None,None])
    X=.00066*d*np.sin(np.linspace(0,pi,18))[:,None]
    cross=xyz(deform(X,Y,Z),Y,Z)
    border=np.take(v[:,:,20:26],(0,-1),axis=3).swapaxes(2,3)
    wedge=cross[:,:,:,[0,1,4,8,14,17],-1]
    core=np.concatenate((cross.reshape(12,2,2,-1,3),border,wedge),axis=3)
    core=(core.reshape(12,2,-1,3)+origin).astype('f').reshape(12,-1,3)
    color=np.empty((12,2,2,390,3),'f')
    color[:,:,:,:378]=np.clip(ramp(JAM,.82+.62*d.reshape(12,2,2,378)),.001,1.)
    color[:,:,:,378:]=JAM
    return shell,core,color.reshape(12,-1,3)
