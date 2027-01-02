"""Procedural food in metres. The very same vertices carry native calibration data."""
from .cook import *
from .gratin import pool_surface
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor

# All workers read a single live Cook state. No state advances until every
# job and all derived material arrays for this exposure have been joined.
_workers=ThreadPoolExecutor(4,thread_name_prefix='surface')

def _curd(s,j):
    x,y,_,_,_,_,t=torn(j)
    return pool_surface(s,j,x,y,crust_height(s,j),t)

@lru_cache(32)
def _faces(shapes):
    offset=0
    parts=[]
    for b,r,k,rev in shapes:
        parts.append(grid(b,r,k,rev)+offset)
        offset+=b*r*k
    result=np.ascontiguousarray(np.concatenate(parts),dtype='i')
    return result

def _join(key,items):
    pts,shapes,colors,temp,ids,roughness=zip(*items)
    rough=None
    if key=='molten':
        rough=np.concatenate([np.broadcast_to(.18 if w is None else w.ravel(),(len(v),))
                              for v,w in zip(pts,roughness)]).astype('f')
    return (key,np.concatenate(pts,dtype='f'),_faces(shapes),np.concatenate(colors,dtype='f'),
            np.concatenate(temp,dtype='f'),np.concatenate(ids,dtype='i',casting='unsafe'),rough)


def unit(a):
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-9)
def xyz(*a):
    return np.stack(np.broadcast_arrays(*a),-1)
@lru_cache(None)
def wave(n):
    return np.arange(n)*2*np.pi/n
def tint(c,d,t):
    return A(c)+(A(d)-A(c))*np.asarray(t)[...,None]
@lru_cache(None)
def grid(b,r,k,rev):
    a=np.arange(b*r*k,dtype=np.int32).reshape(b,r,k)[:,:-1].ravel()
    h=a-(a%k)+(a%k+1)%k
    f=np.concatenate([xyz(a,h,a+k),xyz(h,h+k,a+k)])
    return f[:,::-1] if rev else f
metal=[.39,.385,.356]
tin=[.17,.179,.18]
cream=[.795,.722,.585]
black=[.037,.032,.029]
PAD_R=A([.003,.013,.009])
PAD_EXP=.38
PAD_OFFSET=Z*PAD_R[2]
def tube_points(p,r,k=10,squash=1):
    p=np.asarray(p)
    d=unit(np.gradient(p,axis=-2))
    ref=np.where((np.abs(d[...,:1])>.94),Y,X)
    b=unit(np.cross(d,ref))
    a=np.cross(b,d)
    t=wave(k)
    return p[...,None,:]+np.asarray(r)[...,None,None]*(a[...,None,:]*np.cos(t)[:,None]+squash*b[...,None,:]*np.sin(t)[:,None])

@lru_cache(maxsize=160)
def static_tube(points,r,squash):
    return tube_points(np.frombuffer(points,np.float64).reshape(-1,3),r,10,squash)

def blob_points(p,r,n=10,exp=1):
    t=wave(n)
    phi=np.linspace(-1.568,1.568,9)[:,None]
    x=xyz(np.cos(phi)*np.cos(t),np.cos(phi)*np.sin(t),np.sin(phi))
    x=np.sign(x)*np.abs(x)**exp
    return np.asarray(p)[...,None,None,:]+x*np.asarray(r)[...,None,None,:]

def jaws(s):
    for d,opening in zip((-1,1),s.pads):
        x0=d*opening
        # The steel backing sits behind the compliant contact face.
        axis=s.tong.p+A([[x0+d*.001,0,.002],[x0+d*.003,0,.03],[x0+d*.011,0,.074],[d*.017,0,.167],[0,0,.181]])
        center=s.tong.p+x0*X+PAD_OFFSET
        yield center,blob_points(center,PAD_R,exp=PAD_EXP),tube_points(axis,.003,squash=1.8)

# A small material-space cache. Geometry depends exactly on slice spin,
# softness, browning, thickness, scale and assigned microstructure. Fluid
# displacement, walls, oxidation shading and temperature remain live.
_fibres={}
def fields(s,projection=None,on_mesh=None):
    # Conservative expanded bounds include the whole food and its edges.
    # No solver state is culled. Unbound material is always tessellated.
    if projection is not None:
        x,y,z=projection.astype(float)
        planes=A([x,1152*z-x,y,648*z-y])
        planes/=np.linalg.norm(planes[:,:3],axis=1)[:,None]
    def in_view(center,extent):
        return projection is None or (planes[:,:3]@center+planes[:,3]+abs(planes[:,:3])@extent>=-.032).all()

    curds={j:_workers.submit(_curd,s,j) for j,p in enumerate(s.b)
           if s.curls[j] and s.melt[j].max()>=.001 and in_view(p,[.056,.082,.088])}
    bins={}
    def put(kind,id,v,c,T=21.,rev=False,rough=None):
        shape=v.shape[:-1]
        b,r,k=v.size//(3*v.shape[-2]*v.shape[-3]),v.shape[-3],v.shape[-2]
        f=(b,r,k,rev)
        L=bins.setdefault(kind,[])
        def expand(x,shape):
            x=np.asarray(x)
            if x.shape==shape:return x
            out=np.empty(shape,dtype=x.dtype)
            out[...] = x
            return out
        L.append((v.reshape(-1,3),f,expand(c,v.shape).reshape(-1,3),
            expand(T,shape).reshape(-1),expand(id,shape).reshape(-1),rough))
    def lathe(kind,id,p,profile,col,T=21,R=None,n=88):
        t=wave(n)
        r,z=A(profile).T[:,:,None]
        v=xyz(r*np.cos(t),r*np.sin(t),z)
        put(kind,id,p+(v if R is None else v@R.T),col,T)
    def tube(kind,id,p,r,c,T=21,k=10,squash=1):
        if np.ndim(r)==0 and k==10 and kind in ('steel','element') and id in (34,36,37,38):
            q=np.asarray(p,dtype=np.float64)
            v=static_tube(q.tobytes(),float(r),squash)
        else:v=tube_points(p,r,k,squash)
        put(kind,id,v,c,T)
    def blobs(kind,id,p,r,c,T=21,n=10,exp=1):
        put(kind,id,blob_points(p,r,n,exp),c,T)
    def liquid(id,p,r,z,color,T,amplitude=0,caul=0):
        t=wave(112)
        u=np.linspace(.0001,1,29)[:,None]
        x=r*np.cos(t)*u
        y=r*np.sin(t)*u
        d=np.sin(x*191+s.seconds*8+id)*np.sin(y*152-s.seconds*5)+.4*np.sin(73*(x+y)+s.seconds*11)
        heat=T+(T-21)*(.009*d*amplitude-.035*u**8)
        zz=z+.0012*u**19+amplitude*.00084*d
        sw=np.sin(332*x+15*np.sin(37*y)+2*d)+np.sin(431*y+13*np.sin(23*x))
        gloss=clip(caul)*(.5+.5*np.cos(sw*2+2*d))**8
        c=tint(A(color)*(1+.065*sw[...,None]),[.51,.224,.043],gloss*.55)
        put("film",id,xyz(x+p[0],y+p[1],zz),c,heat,True)
        if caul>.04:
            count=min(170,int(120*caul))
            rng=np.random.default_rng(120+id)
            a,rad,shape=rng.random((3,count))
            pos=p+xyz(r*.94*np.sqrt(rad)*np.cos(6.28*a),r*.94*np.sqrt(rad)*np.sin(6.28*a),z-p[2])
            rr=(.0005+shape**3*.0026)*(.78+.22*np.sin(23*s.seconds+a*35))
            blobs('film',id,pos,rr[:,None]*A([1,1,.65]),A(color)*1.58,T,n=7)
    levels=s.levels()
    for d,p in enumerate(s.base):
        r=radius[d]
        T=s.wall if d==0 else s.glaze[d-1]
        if d==0:
            lathe('steel',1,p,[(.001,0),(.096,0),(.114,.002),(.118,.008),(.118,.126),(.121,.13),(.12,.132),(.116,.132),(.115,.13),(.115,.016),(.113,.01),(.109,.007),(.0001,.007)],metal,T,n=144)
            for sign in [-1,1]:
                t=np.linspace(-1.51,1.51,28)
                tube('steel',1,p+xyz(sign*(.108+.047*np.cos(t)),.042*np.sin(t),.095+.006*np.cos(t)),.005,metal,T)
            lathe('steel',1,p,[(.118,.011),(.1185,.0115),(.118,.012)],tin,T)
        else:
            prof=[(.0001,.001),(.051,.001),(.053,0),(.06,0),(.062,.001),(.065,.0015),(.078,.004),(.085,.009),(.088,.019),(.09,.036),(.091,.038),(.090,.04),(.088,.041),(.085,.04),(.084,.038),(.083,.016),(.078,.008),(.066,.006),(.0001,.006)]
            tint0=A([.795,.767,.686])*(.99+.01*m.sin(d))
            lathe('china',1+d,p,prof,tint0,T,n=144)
            lathe('china',1+d,p,[(.08988,.034),(.0901,.036),(.09018,.0365)],[.11,.105,.075],T,n=128)
        if not in_view(p+.065*Z,[r+.008,r+.008,.08]):continue
        total=s.soup[d].sum()
        if total>.1:
            broth=clip(s.soup[d,6:].sum()/max(.01,total)*1.35)
            fat=s.soup[d,1]+s.fat*s.soup[d,0]
            if fat>.001:
                z=levels[d] if broth>.08 else p[2]+bottom[d]+(fat+.12*s.soup[d,2])*1e-6/(m.pi*r*r)
                col=tint([.69,.475,.05],[.115,.031,.006],broth)
                col=tint(col,[.24,.067,.007],s.extracted*.42)
                liquid(11+d,p,r-.0008,z,col,s.T if not d else s.water[d-1],min(1,s.ripple[d]+(s.boil*2 if not d else 0)),.8*broth+min(.65,s.boil*2) if not d else .47)
            if d==0:
                rng=np.random.default_rng(70)
                if s.fat<1 and s.soup[0,0]>.01:
                    u=np.arange(7)*2.4
                    scale=((1-s.fat)*s.soup[0,0]/50)**.333
                    v=p+xyz(np.cos(u)*.058,np.sin(u)*.055,.007+.009*scale)
                    blobs('dough',41,v,A([.011,.011,.009])*scale,[.95,.746,.21],s.T,n=20,exp=.28)
                for i in [3,4,5]:
                    if not s.soup[0,i]:continue
                    amount=s.soup[0,i]/issue[i]
                    if i==5:amount*=1-s.roux
                    if i==3:amount*=max(0,1-s.scrape)
                    if i==4:amount*=1-.86*s.dispersion
                    if amount<.005:continue
                    n=42 if i==4 else 310
                    a,b,e=rng.random((3,n))
                    v=p+xyz(.072*(a-.5),.062*(b-.5)+.027,levels[d]-p[2]+.004*e)
                    blobs('dough',41+i,v,A([.005,.004,.0016] if i==4 else [.0025,.0024,.0016])*amount**.33,cream,s.T)
    sL=s.lid.p
    lathe('steel',31,sL,[(.0001,.029),(.107,.007),(.116,0),(.122,.0003),(.122,.003),(.116,.004),(.105,.013),(.05,.029),(.026,.032),(.0001,.032)],metal,s.wall if s.sealed else 21)
    lathe('matte',31,sL,[(.012,.031),(.011,.042),(.020,.045),(.019,.051),(.004,.053)],black)
    # Vessels and their current mobile free surfaces.
    ladle_level=None
    for c in s.tools[:9]:
        i=c.key
        p=c.axis()
        r,h=c.r,c.h
        R=rot(c.a)
        prof=[(.0001,0),(.81*r,0),(.94*r,.001),(.992*r,.003),(r+.002,h-.002),(r+.003,h), (r+.001,h+.001),(r,h),(.986*r,.006),(.94*r,.003),(.0001,.002)]
        if i==8:prof=cup.PROFILE
        lathe('steel' if i in (2,6,7,8) else 'china',51+i,p,prof,metal if i in (2,6,7,8) else black if i<2 else cream,c.T,R,n=cup.RINGS if i==8 else 88)
        if i==8:
            # Rear mounting lug rises outside the liquid.
            tube('steel',59,p+A([[-.064,0,.015],[-.068,0,.029],[-.076,.004,.096],[-.10,.006,.245],[-.107,0,.293]])@R.T,A([.003,.004,.006,.009,.008]),metal,c.T,k=14,squash=.51)
        elif i in (6,7,2):
            a=np.linspace(-1.57,1.57,19)
            tube('steel',51+i,p+xyz(-r-.033*np.cos(a),0,h*(.54+.36*np.sin(a)))@R.T,.004,metal)
        if c.volume()<.01 or i==2:continue
        if i!=8 and not in_view(p,[r+h,r+h,r+h]):continue
        depth=h*clip(c.volume()/c.cap)
        color=[[.91,.70,.25],[.43,.322,.015],cream,[.89,.82,.7],[.82,.69,.36],[.88,.825,.708],[.68,.532,.197],[.142,.042,.009],[.117,.025,.003]][i]
        if i==8:
            # The terminal ring sits in the gravity plane through the posed
            # wall. Use the same clipped polyhedron as the discharge solver.
            plane=cup.section(c.a)[2](c.volume())
            if plane is not None:
                edge=p+plane@R.T
                center=edge.mean(0)
                u=np.linspace(.00001,1,18)[:,None]
                surface=center+(edge-center)*u[...,None]
                ladle_level=center[2]
                dye=tint([.123,.030,.004],[.203,.059,.009],.35+.23*np.cos(
                    surface[...,0]*247+1.4*np.sin(surface[...,1]*309)))
                put('film',69,surface,dye,c.T,True)
            continue
        if i in (0,4):
            n=7 if i==0 else 36
            a=np.arange(n)*2.392
            q=np.sqrt(np.arange(n)/n)
            centers=xyz(.70*r*q*np.cos(a),.70*r*q*np.sin(a),.012 if i==0 else .005+.007*(q%1))
            blobs('dough',61+i,p+centers@R.T,A([.010,.010,.010] if not i else [.005,.004,.002])*clip(c.volume()/50)**.33,color,n=16,exp=.32 if not i else .7)
        else:
            a=wave(68)
            u=np.linspace(.0001,.985,16)[:,None]
            x=r*u*np.cos(a)
            y=r*u*np.sin(a)
            # Solve the fill height in cup space against gravity and current inventory.
            z0,z1=-1.,1.
            slope=m.tan(min(1.54,c.a))
            for _ in range(18):
                z=(z0+z1)/2
                if np.clip(z+c.r*slope*globals()['u'],0,h)@chord/chord.sum()<depth:z0=z
                else:z1=z
            z=np.clip(z+x*slope,.002,h)
            if i in (3,5):z+=.002*(1-u)+.0008*np.sin(x*1205)*np.cos(y*1103)
            put('dough' if i in (3,5) else 'film',61+i,p+xyz(x,y,z)@R.T,color,c.T,True)
    # Curved laminae. The outer epidermis runs along the length and folds
    # down the cut edges. Width and thickness contract separately as water leaves.
    def ribbons(idx,cent,scale,T,rotation=None,bed=None):
        if not len(idx):return
        mode=0
        cfg=np.zeros(26)
        cfg[0]=scale
        if rotation is not None:
            c=rotation[2]
            mode=3 if c.key==8 else 2
            cfg[1:4]=rotation[1]
            cfg[4:10]=[c.r,c.h,np.nan if ladle_level is None else ladle_level,0.,
                       c.a,clip(c.volume()/(cup.DOSE/cup.DENSITY))]
            cfg[10:18],cfg[18:26]=cup.z,cup.r
        elif bed is not None:
            mode=1
            cfg[1:4]=s.base[bed]
            cfg[4:8]=[radius[bed],s.base[bed,2]+bottom[bed],levels[bed],wet]
        params=np.column_stack((s.spin[idx],s.soft[idx],s.gold[idx],T,s.core[idx],idx))
        centers=np.ascontiguousarray(cent,dtype=np.float64)
        meta=s.pieces[idx]
        v=np.empty((len(idx),36,10,3),np.float32)
        color=np.empty_like(v)
        hot=np.empty(v.shape[:-1],np.float32)
        from .sensor import native_arrays
        stamp=(scale,params[:,:3].tobytes(),meta.tobytes())
        slot=(mode,bed if bed is not None else rotation[2].key if rotation else -1)
        old,local=_fibres.get(slot,(None,None))
        update=int(stamp!=old)
        if update:
            local=np.empty((len(idx),36,10,7),'d')
            _fibres[slot]=(stamp,local)
        native_arrays().ribbons_native(len(idx),mode,update,*[a.ctypes.data for a in (local,cfg,centers,params,meta,v,color,hot)])
        put('layer' if s.soft[idx].mean()<.3 else 'soft',1000+idx[:,None,None],v,color,hot)
    for d in (2,8,10,11,12,13,14):
        idx=np.flatnonzero(s.where==d)
        if not len(idx):continue
        a=s.spin[idx]
        f=s.layer[idx]
        if d<10:
            c=s.tools[d]
            r=(c.r-.032)*s.rad[idx]
            h=.012+f*.069*clip(c.volume()/c.cap) if d==2 else (
                cup.z[0]+.002+np.sqrt(f)*max(.001,(c.h-.003)*clip(c.volume()/c.cap)))
            ribbons(idx,xyz(r*np.cos(a),r*np.sin(a),h),1 if d==2 else .68,np.full(len(idx),c.T),(rot(c.a),c.axis(),c))
        else:
            j=d-10
            p=s.base[j]
            # Wall-constrained in xy. Full liquid column, raw turgor
            # elevation and ribbon thickness are included in the z bound.
            half=.5*(max(0.,levels[j]-p[2])+.09)
            if not in_view(p+half*Z,[radius[j],radius[j],half]):continue
            r=(radius[j]-(.038 if not j else .029))*s.rad[idx]
            g=s.soup[j]
            wet=clip(g[6:].sum()/max(1,g.sum())*2.1)
            if j:
                # The ladle's falling jet spreads layers out on the free surface.
                r=np.minimum(radius[j]-.008,r*(1+.37*wet*s.dispersion))
            T=s.skin[idx] if j==0 else s.water[j-1]+.12*(s.core[idx]-s.water[j-1])
            # Depth follows loss of turgor, shrinkage and suspension in stock.
            depth=levels[j]-p[2]-bottom[j]
            z=p[2]+bottom[j]+.003+f*(max(.0005,depth-.005)+(.038 if not j else 0)*(1-s.soft[idx]))
            z+=wet*(.002+.0016*f)
            if j:
                # The top strands are only partly emerged. Dissolved stock
                # darkens the submerged edge of each folded strip.
                z+=wet*(.0015+.0018*np.sin(s.pieces[idx,5]*12.8+a))
            z+=s.ripple[j]*.0013*np.sin(a*5+s.seconds*9)
            centers=xyz(p[0]+r*np.cos(a),p[1]+r*np.sin(a),z)
            if s.spoon.active and s.spoon.p[2]<levels[0] and j==0:
                diff=centers[:,:2]-s.spoon.p[:2]
                centers[:,:2]+=unit(diff)*np.maximum(0,.029-np.linalg.norm(diff,axis=1))[:,None]
            ribbons(idx,centers,1. if j==0 else .86,T,bed=j)
    for a in s.air:
        if len(a.who):
            jitter=(s.pieces[a.who,:3]-.5)*[.018,.061,.023]
            ribbons(a.who,a.p+jitter,.76,np.full(len(a.who),a.T))
        if a.src!=2:
            col=[[.95,.7,.2],[.52,.35,.02],cream,cream,cream,cream,[.63,.47,.11],[.17,.055,.01],[.137,.038,.01]][a.src]
            if a.src in (0,3,4,5):
                n=18 if a.src!=0 else 1
                blobs('dough',81+a.src,a.p+.015*(s.pieces[:n,:3]-.5),np.ones(3)*(.000001*a.g.sum()/n*.235)**.333,col,a.T)
            else:
                length=max(.002,norm(a.v)/60)
                rr=min(.013,(a.g.sum()*1e-6/m.pi/length)**.5)
                tube('film',81+a.src,a.p+np.linspace(-.56,.56,4)[:,None]*a.v/60,rr*A([.69,1,1,.85]),col,a.T,k=12)
    # These bins are complete before the tool and toast passes. Finish them
    # in original insertion order and in parallel with later material fields.
    joined={}
    def join(key,items):
        row=_join(key,items)
        if on_mesh is not None:on_mesh(row)
        return row
    def submit(keys):
        for key in keys:
            if key not in joined:
                joined[key]=_workers.submit(join,key,tuple(bins[key]))
    submit(k for k in bins if k in ('soft','layer','film','china'))
    tools(s,put,lathe,tube,blobs)
    submit(k for k in bins if k!='dough')
    # Bounding volume includes the full deposited cheese and all attached tails.
    bread(s,put,tube,blobs,in_view,curds)
    submit(bins)
    for key in bins:yield joined[key].result()

def tools(s,put,lathe,tube,blobs):
    p=s.spoon.p
    t=wave(26)
    u=np.linspace(-1.52,1.54,28)[:,None]
    h=.032*(1+np.sin(u))
    wood=xyz(.007*np.cos(t)*np.cos(u),.021*np.sin(t)*np.cos(u),h)
    grain=.85+.15*np.sin(31*t+u+np.sin(t)*3)+.07*np.sin(12*t+4*u)
    T=21+clip((s.levels()[0]-p[2])/.027)*clip(1-norm(p[:2]-pot[:2])/.118)*(s.T-21)
    put('wood',32,wood+p,grain[...,None]*[.42,.19,.067],21+(T-21)*(1-h/.064))
    tube('wood',32,p+A([[0,0,.055],[0,-.004,.071],[.013,-.021,.196],[.018,-.032,.288],[.019,-.033,.294]]),A([.008,.007,.007,.010,.001]),[.413,.184,.053])
    # Slender sprung jaws with compliant pads.
    for center,pad,arm in jaws(s):
        put('steel',33,arm,metal)
        put('matte',33,pad,[.12,.028,.012])
    c=s.mill
    p=c.p
    a=wave(38)
    y=np.linspace(-.039,.039,18)[:,None]
    cut=xyz(.023*np.cos(a+s.turn),y,.024+.023*np.sin(a+s.turn))
    put('steel',34,p+cut,metal,rev=True)
    t,w=np.meshgrid(wave(14)+s.turn,np.linspace(-.034,.034,10))
    blades=p+xyz(.0235*np.cos(t),w,.024+.0235*np.sin(t))
    blobs('steel',34,blades.reshape(-1,3),A([.002,.003,.002]),black,n=6)
    for d in (-1,1):
        tube('steel',34,p+A([[.026*d,-.037,.023],[.026*d,.037,.023],[.026*d,.037,.131],[.026*d,-.037,.131],[.026*d,-.037,.023]]),.0025,tin)
    if s.block>.01:
        h=.021*s.block/140
        blobs('dough',35,p+[0,0,.046+h],A([.024,.032,h]),[.93,.741,.326],exp=.22,n=34)
    tube('steel',34,p+A([[0,-.039,.024],[0,-.052,.024],[.034*m.sin(s.turn),-.052,.024+.034*m.cos(s.turn)],[.034*m.sin(s.turn),-.077,.024+.034*m.cos(s.turn)]]),.004,tin)
    # Rack, sliding overhead radiant grill. Open gaps for a grazing view.
    p=A([-1.05,-.287,.944])
    for i in range(19):
        tube('steel',36,p+A([[-.214,(i-9)*.017,0],[.214,(i-9)*.017,0]]),.002,tin)
    for d in (-1,1):
        tube('steel',36,p+A([[.20*d,-.153,-.014],[.20*d,-.153,-.004],[.20*d,.153,-.004],[.20*d,.153,-.014]]),.003,tin)
    p=s.grill.p
    for j in (-1,1):
        tube('steel',37,p+A([[.234*j,-.216,0],[.234*j,.216,0]]),.009,metal)
        tube('steel',37,p+A([[-.234,.212*j,0],[.234,.212*j,0]]),.008,tin)
    temp=s.coil
    for y in np.linspace(-.19,.19,10):
        tube('element',38,p+A([[-.235,y,0],[.235,y,0]]),.004,tint(tin,[1.,.122,.009],clip((temp-315)/355)),temp)
    for i in [s.grill,s.spoon,s.ladle,s.tong,s.mill]:
        if not i.active and i.key in [8,10,11,12]:
            lathe('steel',39,i.home-i.r*X-i.h*Z,[(.026,0),(.031,0),(.034,.005),(.031,.007),(.022,.007),(.022,.003)],tin)
    for j in (-1,1):
        x=-1.053+j*.262
        tube('steel',37,[[x,-.62,1.44],[x,.537,1.44],[x,.537,.936]],.009,tin)
        tube('steel',37,[p+[j*.232,0,0],[x,p[1],p[2]+.008],[x,p[1],1.44]],.005,metal)

@lru_cache(None)
def torn(j):
    rng=np.random.default_rng(9877+j)
    t=wave(100)
    u=np.linspace(.0001,1,40)[:,None]
    form=1+.034*np.cos(3*t+j)+.047*np.sin(5*t+j*.52)+.019*np.cos(13*t-j)+.010*np.sin(29*t+j*7)+.012*rng.normal(size=t.shape)
    x=np.cos(t)*.0215*u*form
    y=np.sin(t)*(.046+.002*np.sin(j))*u*form
    x+=.0029*np.sin(y*51+j*3)*u
    y+=.002*np.sin(t*2+j)*u
    pores=np.zeros(x.shape)
    for i in range(115):
        a=rng.uniform(0,6.28)
        d=.87*m.sqrt(rng.random())
        size=.00046+.0028*rng.random()**3
        r=((x-.021*d*m.cos(a))/size)**2+((y-.046*d*m.sin(a))/(1.43*size))**2
        pores=np.maximum(pores,np.exp(-1.8*r))
    n=rng.normal(0,1,x.shape)
    z=.019+.0012*np.sin(116*x+75*y+j)+.0005*n-.0041*pores+.0008*np.cos(86*y+3*j)
    return x,y,z,u,pores,n,t

q_edge=np.linspace(0,1,16)[:,None]
@lru_cache(None)
def rim_xy(j):
    x,y,_,_,_,n,t=torn(j)
    edge=.983+.042*np.sin(np.pi*q_edge)+.018*np.sin(15*t+q_edge*11)+.011*n[:16]
    return x[-1]*edge,y[-1]*edge

def crust_height(s,j):
    _,_,z,_,_,_,t=torn(j)
    w=((t*6/np.pi).astype(int))%12
    return z-.0014*s.toast[j,w]-.002*s.sip[j].sum()/bread_g[j]

# Cross-sections of the same nine rings and ten meridians used by blobs().
_phi=np.linspace(0,1.568,5)
_theta=wave(10)[:3]
_pz=np.sin(_phi)**PAD_EXP
_pr=np.cos(_phi)**PAD_EXP
_py=np.sin(_theta)**PAD_EXP
_px=np.cos(_theta)**PAD_EXP
def pad_stops(s,j):
    """Distances to first rind contact on either side of the moving tool."""
    dx,dy,dz=s.b[j]-s.tong.p-PAD_OFFSET
    x,y=rim_xy(j)
    z=q_edge*crust_height(s,j)[-1]
    scale=np.interp(abs(z+dz)/PAD_R[2],_pz,_pr,right=0.)
    u=abs(y+dy)/(PAD_R[1]*np.maximum(1.e-12,scale))
    reach=PAD_R[0]*scale*np.interp(u,_py,_px)
    # Exclude vertices beyond the end rings and the sides.
    reach=np.where((scale>0)&(u<=_py[-1]),reach,-np.inf)
    # Reserve 0.12 mm for contact between sampled vertices on a rounded pad.
    # This is below the 0.198 mm loaded deflection of the face.
    return A([(reach-x).max()-dx,(reach+x).max()+dx])+.00012

def shavings(put,part,origin,x,y,angle,mass,T,melt,bed=None):
    """Tapered ribbons with a rolled edge. Same blade marks in flight and on toast."""
    q=np.linspace(-1,1,16)[None,:]
    phase=angle[:,None]
    f=melt[:,None]
    bow=np.sin(phase*3.138)
    length=(.0135+.0037*np.sin(phase*4.34))*(1+.13*f)
    along=q*length
    across=(.0045*bow*(q*q-.35)+.0012*np.sin(phase*1.51+q*5.3)
            +.00058*np.cos(phase*3.85+q*7.7))*(1-f)
    xx=x[:,None]+along*np.cos(phase)-across*np.sin(phase)
    yy=y[:,None]+along*np.sin(phase)+across*np.cos(phase)
    curl=(.00118*np.sin(phase+q*4)+.00089*bow*np.cos(7*q+phase)+.0021*bow*q**3)
    if bed is None:
        zz=curl
    else:
        # Keep the bottom shavings seated on the irregular crumb. Collapse
        # the pile with local melt as mass enters the connected fluid film.
        t=np.mod(np.arctan2(yy/.046,xx/.0215),2*m.pi)
        theta=np.rint(t*(bed.shape[1]/(2*m.pi))).astype(int)%bed.shape[1]
        radial=np.minimum(1.,np.hypot(xx/.0215,yy/.046))
        edge=bed[(radial*(len(bed)-1)).astype(int),theta]
        stack=.00054*(np.cumsum(mass)-mass)[:,None]
        zz=(.8*bed.mean()+.2*edge)+(.00065+stack+curl)*(1-f)
        zz=np.maximum(zz,edge+.00042*(1-f))
    line=xyz(xx,yy,zz)
    d=unit(np.gradient(line,axis=1))
    side=unit(np.cross(Z,d))
    up=np.cross(d,side)
    turn=(.59*np.sin(phase*3+3.7*q)+1.13*bow*q)*(1-f)
    across=side*np.cos(turn[...,None])+up*np.sin(turn[...,None])
    normal=np.cross(d,across)
    u=A([1.,.84,.13,-.81,-1,-.84,-.07,.82])
    v=A([0.,.91,1,.89,.03,-.91,-1,-.92])
    # Convert the chip mass using the Gruyere density used by the melt model.
    # Narrow both axes as material passes into that film.
    arc=np.linalg.norm(np.diff(line,axis=1),axis=-1).sum(1)
    w=np.sqrt((mass*1.e-6/1.07)/np.maximum(.0001,arc)/1.66)[:,None]
    w=w*(1-.52*q**8+.085*np.cos(q*10+phase))*np.sqrt(np.maximum(0.,1-f))
    rolled=.29*(u*u-.32)+.11*np.cos(7*q+phase)[...,None]*u
    section=u[:,None]*across[:,:,None,:]+(.52*v+rolled)[...,None]*normal[:,:,None,:]
    verts=line[:,:,None,:]+w[...,None,None]*section
    shade=(.92+.093*np.sin(phase*3.3)+.051*np.cos(phase+7*q))[...,None]*(1+.068*u)
    put('curd',part,origin+verts,shade[...,None]*[.971,.849,.55],T[:,None,None])

@lru_cache(8)
def _crumb(j):
    x,y,z,u,pores,n,t=torn(j)
    w=((t*6/np.pi).astype(int))%12
    return (w,1.03+.23*np.sin(155*y+j),.39*u**12,np.maximum(.07,1-.86*pores+.12*n)[...,None],
            np.clip((u-.854)*8,0,1),.69+.22*np.sin(t*15+np.sin(t*6)+4*q_edge)+.19*n[:16],
            xyz(x,y,x*0),pores*.4)

@lru_cache(16)
def _sites(j,curls):
    a,b,turn,idx,mass=np.asarray(curls).T
    x,y=torn(j)[:2]
    order=np.argsort((a/.022)**2+(b/.048)**2)[::-1][:20]
    rim=[np.argmin((x[-1]-a[i])**2+(y[-1]-b[i])**2) for i in order]
    return a,b,turn,idx.astype(int),mass,list(zip(order,rim))

def bread(s,put,tube,blobs,in_view,curds):
    from .sensor import native_arrays
    nearest=native_arrays().nearest_native

    levels=s.levels()
    for j,p in enumerate(s.b):
        if not in_view(p,[.056,.082,.088]):continue
        x,y,z,u,pores,n,t=torn(j)
        w,wave0,uv,grain,edge,bake,flat,air=_crumb(j)
        toast=s.toast[j,w]
        soak=s.sip[j].sum()/bread_g[j]
        h=crust_height(s,j)
        shade=np.clip(toast*wave0+uv,0,1)
        crumb=tint([.84,.715,.47],[.428,.143,.021],shade)*grain
        crust=tint([.455,.154,.028],[.186,.048,.008],toast)
        temp=s.skinB[j,w][None,:]+(s.crumb[j]-s.skinB[j,w][None,:])*air
        put('dough',200+j,p+xyz(x,y,h),tint(crumb,crust,edge),temp,True)
        # Irregular torn crust and underside, edge fissures through the full depth.
        q=q_edge
        v=p+xyz(*rim_xy(j),q*h[-1])
        v[0,:,2]=p[2]
        baked=bake*(1-soak*(1-q))
        put('rind',220+j,v,crust*baked[...,None],s.crumb[j]+q*(temp[-1]-s.crumb[j]))
        put('rind',220+j,p+flat,crust*.81,s.crumb[j])
        if not s.curls[j]:continue
        a,b,turn,idx,mass,sites=_sites(j,tuple(s.curls[j]))
        f=s.melt[j,idx]
        unmelted=f<.9999
        if unmelted.any():
            shavings(put,240+j,p,a[unmelted],b[unmelted],turn[unmelted],mass[unmelted],
                     s.top[j,idx[unmelted]],f[unmelted],h)
        if f.max()<.001:continue
        surface,color,top,rough=curds[j].result()
        put('molten',260+j,p+surface,color,top,True,rough=rough)
        # Drawn tails remain anchored to the curd and the wet crust.
        # Prefer deposited shreds near the edge of the slice.
        taken=[]
        trails=[];tints=[];temperatures=[];sizes=[]
        for n0,k in sites:
            if len(taken)==5:break
            if f[n0]<.4:continue
            pos=np.array([a[n0],b[n0]])
            if any(norm(pos-q)<.011 for q in taken):continue
            taken.append(pos)
            i0,i1=divmod(nearest(top.size,surface.ctypes.data,x[-1,k],y[-1,k]),top.shape[1])
            start=surface[i0,i1]
            across=A([1.014*x[-1,k],1.014*y[-1,k],h[-1,k]+.0004])
            end=across.copy()
            end[2]=.012 if s.support[j]<=0 else levels[s.support[j]]+.00025-p[2]
            tail=np.vstack([start,.52*start+.48*across+.0005*Z,across,
                            .57*across+.43*end,.24*across+.76*end,end])
            trails.append(p+tail);tints.append(color[i0,i1]);temperatures.append(top[i0,i1]);sizes.append(f[n0])
        if trails:
            tube('molten',260+j,A(trails),A([.00145,.00109,.00089,.00046,.00041,.0010])*A(sizes)[:,None],
                 A(tints)[:,None,None,:],A(temperatures)[:,None,None])
    if s.flying:
        origin=A([a.p for a in s.flying])[:,None,None,:]
        angle=A([a.a for a in s.flying])
        mass=A([a.g for a in s.flying])
        zeros=np.zeros_like(angle)
        shavings(put,299,origin,zeros,zeros,angle,mass,21+zeros,zeros)
