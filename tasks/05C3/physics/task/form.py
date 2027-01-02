"""Procedural geometry in metres. Per-vertex temperature shares the tessellation used by RTX."""
from .kitchen import *
from .surface_cpu import sampler,place,film_weights,shift_hulls
from functools import lru_cache
rng=np.random.default_rng
steel=(.52,.55,.57)
glaze=(.87,.84,.76)
teal=(.035,.137,.15)
wood=(.53,.246,.092)
black=(.028,.033,.038)
puree=(1.,.417,.022)
yog=(1.,.96,.82)
oil=(.55,.38,.033)
broth=(.63,.256,.015)
@lru_cache(None)
def grid(n,m,repeat=1,wrap=True):
    j=np.arange(n*m).reshape(n,m)[:-1]
    b=np.roll(j,-1,axis=1)
    if not wrap:j=j[:,:-1];b=b[:,:-1]
    f=np.stack((j,b,b+m,j+m),axis=-1).reshape(-1,4)
    return (f[None]+np.arange(repeat)[:,None,None]*m*n).reshape(-1,4).astype('i')
def pack(x,y,z):
    return np.stack(np.broadcast_arrays(x,y,z),axis=-1).reshape(-1,3)
@lru_cache(maxsize=48)
def polar(n=34,m=96):
    return np.linspace(.00001,1,n)[:,None],np.arange(m)[None,:]*(2*pi/m)
def lathe(p,prof,m=84,ratio=1):
    r,h=A(prof).T[:,:,None]
    t=polar(2,m)[1]
    return p+pack(r*np.cos(t),r*ratio*np.sin(t),h),grid(len(r),m)
def pipe(points,r,n=12):
    p=A(points);t=np.gradient(p,axis=0)
    t/=np.maximum(1e-10,np.linalg.norm(t,axis=1))[:,None]
    a=np.cross(t, [0,1.,0] if np.max(abs(t[:,1]))<.96 else [1.,0,0])
    a/=np.maximum(1e-10,np.linalg.norm(a,axis=1))[:,None]
    b=np.cross(t,a)
    theta=np.arange(n)[None,:,None]*2*pi/n
    v=p[:,None,:]+np.asarray(r).reshape(-1,1,1)*(np.cos(theta)*a[:,None,:]+np.sin(theta)*b[:,None,:])
    return v.reshape(-1,3),grid(len(p),n)
def ell(pos,sz,phi=0.,kind='drop',n=6,m=9):
    p=A(pos).reshape(-1,1,1,3)
    a=np.broadcast_to(phi,(len(p),)).reshape(-1,1,1)
    z=np.linspace(-1.55,1.55,n)[None,:,None]
    th=polar(2,m)[1]
    c,s=np.cos(th),np.sin(th)
    v=np.asarray(sz).reshape(-1,1,1,3)
    x=np.cos(z)*c;y=np.cos(z)*s
    h=np.sin(z)
    if kind=='lentil':
        h=np.maximum(-.23,h)*1.5-.25
        x=x*(1+.065*np.sin(3*th+a))
        y=y*(1+.04*np.cos(5*th+a))
    if kind=='seed':
        x=np.sin(z);y=c*np.cos(z)*(.9+.1*np.cos(th*5))+.18*x*x
        h=s*np.cos(z)*(.9+.1*np.cos(th*5))
    x=x*v[...,0];y=y*v[...,1];h=h*v[...,2]
    if len(p)>64:return place(p,a,x,y,h,n,m),grid(n,m,len(p))
    q=pack(x*np.cos(a)-y*np.sin(a),x*np.sin(a)+y*np.cos(a),h)
    q.reshape(len(p),n*m,3)[:] += p.reshape(-1,1,3)
    return q,grid(n,m,len(p))
def carrots(pos,angle,length,width,bend):
    p=A(pos)[:,None,None,:]
    a=A(angle)[:,None,None]
    u=np.linspace(-1,1,7)[None,:,None]
    t=polar(2,6)[1]
    x=u*length[:,None,None]*.5
    thick=width[:,None,None]*(1-.44*u**4+.11*np.sin(a+5*u))
    y=thick*(np.cos(t)+bend[:,None,None]*(u*u-.45)+.35*np.sin(a+3*u))
    z=thick*(.57*np.sin(t)+.68*np.cos(3*u+a)+.6*u*np.sin(2*a))
    if len(p)>64:return place(p,a,x,y,z,7,6),grid(7,6,len(p))
    q=pack(x*np.cos(a)-y*np.sin(a),x*np.sin(a)+y*np.cos(a),z)
    q.reshape(len(p),42,3)[:] += p.reshape(-1,1,3)
    return q,grid(7,6,len(p))
def loaf(i):
    # Rough torn chord, alveoli, blisters and char on prepared naan.
    g=rng(5024+i)
    r,t=polar(66,176)
    fringe=1+.034*np.sin(5*t+2*i)+.028*np.cos(3*t-i)+.017*np.sin(11*t-1.3*i)+.009*np.sin(23*t+i)
    x=r*np.cos(t)*fringe;y=r*np.sin(t)*fringe
    edge=-.55+.05*np.sin(10*x+i)+.035*np.cos(33*x)+.023*np.sin(93*x+3*i)+.012*g.normal(size=y.shape)
    y=np.where(y<-.3,-.3+(y+.3)*(-edge-.3)/.7,y)
    x=.093*x;y=.076*(y-.215)
    h=.0112+.0016*np.sin(77*x+70*y+3*i)+.0019*np.cos(26*x-62*y+i)
    heat=.11+.054*np.sin(166*y+103*x)+.04*g.normal(size=x.shape)
    for j in range(85):
        a=g.uniform(-.087,.087);b=g.uniform(-.057,.056)
        q=g.uniform(.0019,.014) if j<28 else g.uniform(.0008,.0037)
        f=np.exp(-((x-a)**2+((y-b)*g.uniform(.8,1.8))**2)/q**2)
        h+=f*q*.62
        heat+=f*g.uniform(.18,1.2)
    z=h*(.5+.5*np.sqrt(1-r**12))+.00028*g.normal(size=x.shape)
    v=pack(x,y,z)
    crust=A([.98,.729,.361])*np.exp(-np.clip(heat.reshape(-1,1),0,1.2)**2*A([2.2,3.5,5.4]))
    rim=v[-176:]
    ring=np.tile(rim,(5,1))
    ring[:,:2]*=np.repeat([1.006,1.011,1.006,.98,.005],176)[:,None]
    ring[:,2]*=np.repeat([.74,.46,.16,0,0],176)
    torn=ring[:,1]<-.046
    ring[torn,:2]+=g.normal(0,.00088,(torn.sum(),2))
    c=np.where(torn[:,None],A([.97,.795,.53]),A([.78,.453,.18]))*g.uniform(.60,1.04,(len(ring),1))
    return (np.vstack([v,ring]),grid(71,176)),np.vstack([crust,c])
def boardmesh(pos,rx,ry,height):
    t=polar(2,104)[1]
    x,y=np.cos(t),np.sin(t)
    u=np.sign(x)*abs(x)**.25*rx;v=np.sign(y)*abs(y)**.25*ry
    f=np.array([.001,.975,.995,1,.98,.001])[:,None]
    z=np.array([0,0,.002,height-.002,height,height])[:,None]
    return pos+pack(f*u,f*v,z),grid(6,104)
def shell(r,h):
    return [(.0001,0),(r*.81,0),(r*.95,.001),(r+.002,.005),(r+.002,h-.003),(r+.003,h-.001),(r+.002,h),(r,h),(r,.006),(r*.94,.0035),(.0001,.0035)]
def tools(put):
    O=A([0.,0.,0.])
    for i,k in enumerate(keys):
        r,h=spec[k][3:5]
        def add(name,shape,c,mat='ceramic'):
            put(name,shape,c,mat,k)
        if k.startswith('naan'):
            geo,col=loaf(i-14)
            add('crumb',geo,col,'dry')
            continue
        if k=='blender':
            add('grip',lathe(O,[(.008,.147),(.018,.161),(.021,.176),(.022,.203),(.018,.236),(.024,.28),(.022,.296),(.015,.300),(.0001,.301)]),teal,'satin')
            add('ferrule',lathe(O,[(.009,.145),(.017,.152),(.02,.167),(.02,.174),(.018,.174)]),steel,'metal')
            add('stick',lathe(O,[(.011,.019),(.0095,.059),(.009,.151)]),steel,'metal')
            add('button',ell([.018,.0,.232],[.004,.010,.022],n=12,m=18),black)
            add('guard',lathe(O,[(.032,0),(.032,.005),(.029,.015),(.024,.024),(.012,.030),(.009,.036),(.008,.035),(.022,.022),(.03,.006),(.03,0)]),steel,'metal')
            add('hub',lathe(O,[(.001,.006),(.004,.006),(.004,.026)]),black)
            continue
        if k=='paddle':
            add('spoon',lathe(O,[(.001,0),(.012,.003),(.019,.015),(.017,.033),(.011,.049),(.006,.063),(.0055,.13),(.008,.226),(.007,.233),(.002,.237)],ratio=.46),wood,'dry')
            continue
        if k=='scoop':
            add('spoon',lathe(O,[(.0001,.001),(.017,0),(.021,.001),(.024,.005),(.025,.007),(.024,.0078),(.022,.005),(.016,.0018),(.0001,.0017)],ratio=1.24),steel,'metal')
            add('shank',pipe([[.020,0,.004],[.025,0,.012],[.029,0,.035],[.041,0,.14],[.067,0,.211],[.068,0,.215]],[.005,.004,.003,.004,.007,.002]),steel,'metal')
            continue
        color=glaze if k!='oil' else (.37,.49,.063)
        metal=k in ('stock','server')
        hole=spec[k][6] if k in ('cream','server') else .0001
        profile=shell(r,h)
        profile[0]=(hole,0)
        profile[-1]=(hole,.0035)
        profile.append((hole,0))
        add('cup',lathe(O,profile),steel if metal else color,'metal' if metal else 'ceramic')
        if k in ('milk','cream'):
            from .dairy import marking
            field,ink=marking(k,r,h)
            add('paper',field,(.995,.985,.918),'dry')
            add('print',ink,(.003,.010,.018),'dry')
        if k=='server':
            add('ladleNeck',pipe([[r,0,h-.008],[r+.006,0,h],[r+.010,0,.079],[r+.014,0,.13],[r+.022,0,.153],[r+.032,0,.168]],[.006,.005,.005,.005,.005,.005]),steel,'metal')
            add('grip',pipe([[r+.028,0,.16],[r+.033,0,.17],[r+.053,0,.21],[r+.055,0,.215]],[.006,.009,.009,.001]),teal,'satin')
        if k in ('stock','milk'):
            add('ear',pipe([[r,0,h*.89],[r+.017,0,h*.89],[r+.026,0,h*.78],[r+.028,0,h*.4],[r+.018,0,h*.29],[r,0,h*.29]],.0045),steel if metal else color,'metal' if metal else 'ceramic')
        if k=='cream':
            add('barrel',lathe(O,[(.008,.005),(.009,h),(.008,h+.005)]),steel,'metal')
            add('pump',lathe(O,[(.009,h),(.008,h+.024),(.017,h+.026),(.018,h+.03),(.001,h+.035)]),teal)
        add('foot',lathe(O,[(.86*r,.0001),(.87*r,.0005),(.88*r,.003)]),teal,'satin')
    put('pot',lathe(P,[(.001,-.007),(.09,-.007),(.103,-.0065),(.108,-.004),(.111,.002),(.111,.122),(.112,.125),(.114,.127),(.114,.129),(.111,.130),(.108,.128),(.108,.006),(.105,.001),(.099,0),(.00001,0)],144),steel,'metal')
    for j,d in enumerate((-1,1)):
        t=np.linspace(-pi/2,pi/2,38)
        pts=P+pack(d*(.103+.044*np.cos(t)),.039*np.sin(t),.085+.015*np.cos(t))
        put('handle%d'%j,pipe(pts,.0052,16),steel,'metal')
        for s in [-1,1]:
            put('rivet%d_%d'%(j,s+1),ell(P+[d*.10,s*.039,.085],[.006,.006,.006]),steel,'metal')
    for j,b in enumerate(B):
        put('bowl%d'%j,lathe(b,[(.001,-.009),(.047,-.009),(.049,-.012),(.051,-.012),(.052,-.007),(.061,-.006),(.067,-.002),(.072,.004),(.084,.026),(.091,.049),(.091,.052),(.089,.053),(.086,.052),(.083,.046),(.079,.038),(.064,.007),(.059,0),(.001,0)],128),glaze)
        put('line%d'%j,lathe(b,[(.0907,.048),(.0913,.049),(.0914,.050)]),teal)
        put('platter%d'%j,boardmesh(board[j]-[0,0,.013],.122,.067,.013),wood,'dry')
        put('linen%d'%j,boardmesh(b-[0,0,.017],.123,.092,.005),(.43,.218,.209),'dry')
    put('griddle',boardmesh([-.601,-.795,.945],.133,.35,.017),black,'satin')
    put('rest',lathe(home[9]-[0,0,.035],[(.032,0),(.032,.032),(.048,.033),(.048,.035),(.001,.035)]),steel,'metal')
    put('trivet',lathe(home[5]-[0,0,.003],[(.076,0),(.079,.003),(.001,.003)]),black)
    # A curved, perforated grater rests behind the prep cups. Carrot starts grated.
    g=A([-.652,-1.583,.91])
    put('grater',lathe(g,[(.051,0),(.054,.002),(.041,.106),(.04,.108),(.038,.108),(.051,.002)]),steel,'metal')
    t,z=np.meshgrid(np.arange(19)*2*pi/19,np.arange(9)*.0106+.009)
    r=.054-.12*z
    put('teeth',ell(g+pack(r*np.cos(t),r*np.sin(t),z),[.0017,.003,.0029],t.flatten()),(.15,.14,.13),'metal')

@lru_cache(maxsize=16)
def seed_template(name,n,flakes):
    # The private generator describes individual hulls, independent of the
    # packet trajectories and roasting. Never cache the packet centres.
    g=rng(len(name)+40)
    a=g.uniform(-pi,pi,n)
    fl=g.random(n)<flakes
    size=g.uniform(.78,1.19,(n,1))*np.where(fl[:,None],[.0018,.0015,.00026],[.00245,.00072,.00061])
    v,faces=ell(np.zeros((n,3)),size,a,'seed',6,10)
    base=np.where(fl[:,None],A([.67,.056,.007]),A([.39,.215,.069]))
    return v.reshape(n,60,3),faces,base,g.uniform(.64,1.3,(n,1))

@lru_cache(maxsize=16)
def seed_color(name,n,flakes,toast):
    _,_,base,variation=seed_template(name,n,flakes)
    c=base*(1-.54*toast)*variation
    # Thirty repetitions of the alternating light and dark hull ridges.
    pair=(c[:,None,:]*A([1.2,.82])[None,:,None]).astype(np.float32)
    return pair.repeat(30,axis=0).reshape(-1,3)

def seeds(put,name,p,temp,toast=0,hot=False,flakes=.11):
    n=len(p)
    if not n:return
    offsets,faces,_,_=seed_template(name,n,flakes)
    # Reuse only exact rest positions, never a threshold on seed jumps.
    pos=np.asarray(p)
    saved=_rest_hulls.get(name) if name.startswith(('hulls','garnish')) else None
    if saved and saved[0] is offsets and np.array_equal(saved[1],pos):
        v=saved[2]
    else:
        v=shift_hulls(offsets,pos)
        if name.startswith(('hulls','garnish')):_rest_hulls[name]=offsets,pos,v
    put(name,(v,faces),seed_color(name,n,flakes,toast),'wet' if hot else 'dry',
        temp=np.broadcast_to(temp,(n*60,)) if np.isscalar(temp) else np.repeat(np.broadcast_to(temp,(n,)),60))
# Only untouched dry lots can reuse the same local tessellation. Apply
# live pose and temperature on every call, discard on any change of shape.
_last_raw={}
_last_pose={}
_vessels={}
_rest_hulls={}

@lru_cache(maxsize=10)
def liquid_wedge(k,mass,pitch):
    # Local coordinates of the metered liquid. Body pose and temperatures
    # are still taken from the current state, including tiny changes in pitch.
    q,a=polar(19,60)
    r=spec[k][3]-.00015
    bulk=mass*1e-6/(pi*r*r*rho.get(k,1.03))
    maxh=spec[k][4]-.0035
    slope=math.tan(np.clip(pitch-repose(k),0.,1.565))
    if slope:
        low,high=0.,slope
        for _ in range(24):
            mid=.5*(low+high)
            if weights@np.maximum(0.,maxh-r*mid*(strip+1))<bulk:high=mid
            else:low=mid
        slope=low
    left,right=0.,maxh
    for _ in range(21):
        y=.5*(left+right)
        if weights@np.maximum(0.,y-r*slope*(strip+1))>bulk:right=y
        else:left=y
    xx=q*r*np.cos(a)
    yy=q*r*np.sin(a)
    level=y-slope*(xx+r)
    v=pack(xx,yy,.0035+np.maximum(0.,level)+.00055*q**14)
    faces=grid(19,60)
    return v,faces[np.max(level.ravel()[faces],axis=1)>0]

@lru_cache(maxsize=8)
def food_detail(kind,n,wet):
    # Intrinsic variations are seeded independently of movement and cuts.
    # Water, cut length, swelling and bearing still enter every mesh.
    g=rng(130)
    if kind=='carrot':
        dimensions=g.uniform(.011,.036,n),g.uniform(.001,.00196,n),g.uniform(-2.5,2.5,n)
        c=A([.99,.144+.126*wet,.005+.013*wet])*g.uniform(.69,1.15,(n,1))
        c[:,1]*=g.uniform(.54,1.39,n)
        col=(c[:,None,:]*A([1.07,.86,.94,1.07,.91,1.12])[None,:,None]).astype('f').repeat(7,axis=0)
    else:
        dimensions=g.uniform(.86,1.15,(n,1))*A([.0027,.0023,.00119])
        c=A([.98,.289+.17*wet,.078+.073*wet])*g.uniform(.65,1.15,(n,1))
        col=(c[:,None,:]*g.uniform(.88,1.07,(n,45,1))).astype('f')
    return dimensions,col.reshape(-1,3)

def texturefood(put,name,p,a,T,kind,f=1,w=1,wet=0):
    n=len(p)
    if not n:return
    raw=name in ('carrotLot','lentilLot')
    if raw and name in _last_raw:
        old_p,old_a,mesh,col,offsets=_last_raw[name]
        if np.array_equal(a,old_a):
            if not np.array_equal(p,old_p):
                mesh=((offsets+p[:,None,:]).reshape(-1,3),mesh[1])
                _last_raw[name]=(p,a,mesh,col,offsets)
            put(name,mesh,col,'dry',temp=T)
            return
    centres=np.zeros_like(p) if raw else p
    dimensions,col=food_detail(kind,n,wet)
    if kind=='carrot':
        length,width,bend=dimensions
        mesh=carrots(centres,a,length*f,width*w,bend)
    else:
        size=dimensions*np.broadcast_to(w,(n,))[:,None]
        mesh=ell(centres,size,a,'lentil',5,9)
    if raw:
        offsets=mesh[0].reshape(n,-1,3)
        mesh=((offsets+p[:,None,:]).reshape(-1,3),mesh[1])
        _last_raw[name]=(p,a,mesh,col,offsets)
    put(name,mesh,col,'wet' if wet>.2 else 'dry',temp=T)
def exposed(put,s):
    x=s.rig.x
    g=rng(223)
    doses=s.load()
    for i,k in enumerate(keys[:11]+['server']):
        if k=='server':i=13
        mass=doses[i]
        if k in ('cream','server') and not (k=='cream' and k in s.aperture or k=='server' and s.action in ('draw','meter')):
            radius=spec[k][6]
            v,faces=lathe(A([0.,0.,0.]),[(.00005,.0002),(radius,.0002),(radius,.0035),(.00005,.0035)],36)
            put(k+'Valve',(x[i]+rotate(v,s.rig.pitch[i]),faces),steel,'metal',temp=s.T(k))
        if mass<1.e-5:continue
        # A flooded ladle shares the pan's exposed interface. Its contained
        # mass is still on the carrier, with no second air-liquid boundary.
        if k=='server' and s.ladle_state()['flooded']:continue
        pos=x[i];r=spec[k][3]-.0029
        T=s.T(k)
        pitch=s.rig.pitch[i]
        # Preserve the exact private RNG sequence even when an earlier
        # vessel was emptied. This generator never drives the solver.
        dry=k in ('reserve','scoop','cumin','chilli','carrot','lentil')
        token=(mass,*pos,pitch,s.toast if i in (9,10) else None,
               g.bit_generator.state if dry else None)
        saved=_vessels.get(k)
        if saved and saved[0]==token:
            if dry:g.bit_generator.state=saved[1]
            for name,shape,c,mat,per_vertex in saved[2]:
                put(name,shape,c,mat,temp=np.broadcast_to(T,(len(shape[0]),)) if per_vertex else T)
            continue
        parts=[]
        def carried(name,shape,c,mat='dry',temp=T):
            v,faces=shape
            # Only the unaltered raw mesh can recur by identity. A change
            # in dose, random layout, body translation or pitch invalidates it.
            prev=_last_pose.get(name)
            if prev and prev[0] is v and prev[1]==pitch and np.array_equal(prev[2],pos):
                world=prev[3]
            else:
                world=pos+rotate(v-pos,pitch)
                if name in _last_raw:_last_pose[name]=(v,pitch,pos.copy(),world)
            parts.append((name,(world,faces),c,mat,np.ndim(temp)>0))
            _vessels[k]=(token,g.bit_generator.state if dry else None,parts)
            put(name,(world,faces),c,mat,temp=temp)
        if k in ['reserve','scoop','cumin','chilli']:
            n=max(2,int(mass*242))
            a=g.random(n)*2*pi
            span=.015 if k=='scoop' else min(.028,r*.84)
            rr=span*np.sqrt(g.random(n))
            floor=.002 if k=='scoop' else .0042
            h=floor+g.random(n)*min(.009,mass*2.e-6/pi/span**2)*(1.42-(rr/span)**2)
            if pitch>.01:
                # Dry grains slide down to the downhill rim as the rest angle is exceeded.
                fraction=clamp((pitch-repose(k))/(pi*.5))
                offset=.024 if k=='scoop' else spec[k][3]-.0025
                xx=rr*np.cos(a)*(1-fraction)-offset*fraction
                yy=rr*np.sin(a)*sqrt(max(0.,1-fraction**2))
                h=h*(1-fraction**3)+lip(k)[2]*fraction**3
                seeds(carried,k+'Lot',pos+pack(xx,yy,h),T,s.toast if i>=9 else 0,flakes=1 if i==1 else .10 if i>=9 else 0)
                continue
            seeds(carried,k+'Lot',pos+pack(rr*np.cos(a),rr*np.sin(a),h),T,s.toast if i>=9 else 0,flakes=1 if i==1 else .10 if i>=9 else 0)
        elif k in ['carrot','lentil']:
            h=mass*(2.98 if i==3 else 1.34)*1e-6/(pi*r*r)
            n=max(1,int((1300 if i==3 else 1720)*min(1.,h/.009)))
            q,a=polar(28,72)
            height=h*(1.17-.34*q**2)
            carried(k+'Bulk',(pos+pack(q*r*np.cos(a),q*r*np.sin(a),.004+height),grid(28,72)),(.8,.143 if i==3 else .248,.025),'dry',temp=T)
            rad=(r-(.012 if i==3 else .003))*np.sqrt(g.random(n))
            phi=g.uniform(0,2*pi,n)
            p=pos+pack(rad*np.cos(phi),rad*np.sin(phi),.004+h*(1.17-.34*(rad/r)**2)+g.random(n)*.005)
            texturefood(carried,k+'Lot',p,g.uniform(0,pi,n),T,k)
        else:
            color={'stock':(.90,.47,.033),'milk':yog,'cream':yog,'server':puree,'oil':oil,'salt':glaze}[k]
            v,faces=liquid_wedge(k,mass,pitch)
            if len(faces):carried(k+'Lot',(pos+v,faces),color,'wet' if k!='salt' else 'dry',temp=T)
    if s.spice and s.pot[3]<90:
        for kind in range(2):
            packets=[(p,m[kind],z) for p,m,z,v in s.spice if m[kind]>0]
            if not packets:continue
            # Each packet consumes 2*n horizontal draws then n vertical
            # draws. Vectorized indexing keeps the original per-grain order.
            centers,counts,z=zip(*packets)
            counts=np.maximum(1,np.rint(np.asarray(counts)*290).astype(int))
            group=np.repeat(np.arange(len(counts)),counts)
            first=(np.cumsum(counts)-counts)[group]
            i=np.arange(len(group))-first
            g0=g.random(3*len(group))
            offset=3*first+2*i
            xy=A(centers)[group]+(-.004+.008*g0[offset[:,None]+[0,1]])
            height=.00068+A(z)[group]+g0[3*first+2*counts[group]+i]*.0011
            seeds(put,'hulls'+str(kind),P+np.column_stack((xy,height)),s.seedT,s.toast,flakes=float(kind))
    for k in sorted(set(a[0] for a in s.fall)):
        items=[a for a in s.fall if a[0]==k]
        p=A([a[1] for a in items])
        masses=A([a[3].sum() for a in items])
        T=A([a[4] for a in items])
        if k in ('carrot','lentil','cumin','chilli','salt','reserve','scoop'):
            count=np.maximum(1,(masses*(12 if k=='carrot' else 27 if k=='lentil' else 255)).astype(int))
            loc=np.repeat(p,count,axis=0)+g.normal(0,.002,(count.sum(),3))
            T=np.repeat(T,count)
            if k in ('carrot','lentil'):texturefood(put,k+'Fall',loc,g.random(len(loc))*pi,np.repeat(T,42 if k=='carrot' else 45),k)
            elif k=='salt':put('saltFall',ell(loc,[.00051,.00051,.00064]),glaze,'dry',temp=np.repeat(T,54))
            else:seeds(put,k+'Fall',loc,T,s.toast,flakes=1. if k=='chilli' else .1)
        else:
            col=dict(stock=(.95,.52,.056),milk=yog,cream=yog,oil=oil,server=puree)[k]
            h=A([max(.0008,-a[2][2]*.0047) for a in items])
            r=np.sqrt(masses*1e-6/(pi*2*h))
            if len(p)>1:
                order=np.argsort(p[:,2])
                tube=p[order]
                width=r[order]
                temps=T[order]
                if k in s.aperture:
                    end=s.rig.rim(k) if k in tips else s.rig.pos(k)
                    if np.linalg.norm(tube[-1]-end)>.00005:
                        tube=np.vstack([tube,end])
                        width=np.r_[width,width[-1]]
                        temps=np.r_[temps,s.T(k)]
                put(k+'Flow',pipe(tube,width,16),col,'wet',temp=np.repeat(temps,16))
            put(k+'Drops',ell(p,pack(r*.96,r*.96,h*1.18)),col,'wet',temp=np.repeat(T,54))
    a=s.angle
    d=x[12]
    put('cutters',ell(d+[0,0,.011],[.021,.004,.0016],a),steel,'metal',temp=s.bulk if np.linalg.norm(d-P)<.045 else 21.)
@lru_cache(maxsize=1)
def film_grid():
    axis=np.arange(-.084,.0841,.001)
    return (*np.meshgrid(axis,axis),np.arange(axis.size**2).reshape(axis.size,axis.size))

@lru_cache(maxsize=1200)
def dollop(dx,dy,w):
    # Newly arriving packets leave earlier centres and masses unchanged.
    xx,yy,cells=film_grid()
    a,b0=np.round((A([dx,dy])+.084)*1000).astype(int)
    sl=np.s_[max(b0-14,0):b0+15,max(a-14,0):a+15]
    u=((xx[sl]-dx)**2+(yy[sl]-dy)**2)/.000032
    return sl,np.exp(-u)*(w/1.032*1.e-6/(pi*.000032)),cells[sl].ravel()

@lru_cache(maxsize=8)
def coating(footprint,h,r,dx,side):
    # Geometry and mixing weights depend only on deposited mass/position
    # and liquid depth. Re-apply live surface waves and temperatures below.
    footprint=np.frombuffer(footprint,dtype=np.float64).reshape(-1,3)
    xx,yy,_=film_grid()
    film=np.zeros_like(xx)
    index=[];weights=[]
    for dot in footprint:
        sl,high,cells=dollop(*dot)
        film[sl]+=high
        index.append(cells)
        weights.append(high.ravel())
    mask=film[:-1,:-1]>.00054
    if h is not None:mask&=xx[:-1,:-1]**2+yy[:-1,:-1]**2<(.057+.5*h)**2
    faces=grid(len(xx),len(xx),1,False)[mask.flatten()]
    # Dense cell numbers allow direct remapping in ascending order.
    live=np.zeros(xx.size,bool)
    live[faces]=True
    use=np.flatnonzero(live)
    inverse=np.cumsum(live,dtype=np.int32)-1
    x,y=xx.ravel()[use],yy.ravel()[use]
    return (film,x,y,film.ravel()[use],inverse[faces],film_weights(xx.size,index,weights,use),
            stencil(x,y,r,dx,side))

@lru_cache(maxsize=12)
def bowl_grid(radius,cx,cy,scale,mean_depth,r,dx,side):
    # Only spatial weights are reusable. Sample the three live arrays with
    # Surface.value's exact bilinear order, including partially wet cells.
    n,b=polar(69,148)
    x=cx+radius*n*np.cos(b)
    y=cy+radius*n*np.sin(b)
    rr=((x-cx)**2+(y-cy)**2)/max(radius**2,1.e-12)
    cap=mean_depth*(1.+.78*(1.-scale)*(1.-2.*rr))
    ix=np.clip(np.rint(84+1000*x).astype(int),0,168)
    iy=np.clip(np.rint(84+1000*y).astype(int),0,168)
    return x,y,ix,iy,rr<=1.000001,cap,.0012*scale*n**26,stencil(x,y,r,dx,side)

def stencil(x,y,r,dx,side):
    a,d=[np.clip((u+r)/dx,0,side-1-1.e-7) for u in (x,y)]
    i,j=a.astype(int),d.astype(int)
    a-=i;d-=j
    return sampler(a,d,j*side+i,side)

@lru_cache(maxsize=3)
def pan_grid(radius,r,dx,side):
    n,b=polar(69,148)
    x=radius*n*np.cos(b)
    y=radius*n*np.sin(b)
    return x,y,stencil(x,y,r,dx,side)

_detail={}
def bowl_detail(i,f,g):
    # Pulp offsets, colours and interpolation stencils only. A different
    # grain sequence, wet radius or impact centre changes the pattern.
    key=(g.bit_generator.state,f.radius,f.scale,*f.center,f.r,f.dx,len(f.x))
    prev=_detail.get(i)
    if prev and key==prev[0]:
        g.bit_generator.state=prev[1]
        return prev[2]
    n,b=polar(69,148)
    grain=g.normal(size=(69,148))
    colors=A(puree)*(1+grain*.035+.018*np.sin(n*52+2*b+i))[...,None]
    rad=(f.radius-.001*f.scale)*np.sqrt(g.random(max(1,round(410*f.scale**2))))
    a=g.uniform(0,2*pi,len(rad))
    x=f.center[0]+rad*np.cos(a);y=f.center[1]+rad*np.sin(a)
    width=g.uniform(.00015,.00081,len(x))
    offsets,faces=ell(np.zeros((len(x),3)),pack(width,width,.45*width),a,n=4,m=5)
    col=np.repeat(np.where(g.random((len(x),1))<.58,A([.96,.527,.084]),A([.68,.269,.042])),20,axis=0)
    data=(grain*.000106,colors.reshape(-1,3),x,y,offsets.reshape(-1,20,3),faces,col,
          stencil(x,y,f.r,f.dx,len(f.x)))
    _detail[i]=(key,g.bit_generator.state,data)
    return data

@lru_cache(maxsize=2)
def pan_pattern(phase,blend,wet,milk,mix,oilonly):
    # No inventory, temperature, wave or ladle state in the cache. Keep
    # the generator continuation so later grain samples are identical.
    g=rng(2223)
    n,b=polar(69,148)
    a=b+.12*np.sin(17*n+phase)+4*n-phase
    grain=g.normal(size=(69,148))
    twist=np.sin(9*a+3*np.sin(4*b-3*n+phase))
    if oilonly:
        color=A(oil)
        peaks=None
    else:
        l=clamp(milk/128.75)
        color=A([.84,.189,.022])*(1-wet)+wet*(A(broth)+l*A([.195,.095,.057]))
        color=color*(1-blend)+A(puree)*blend
        peaks=(.016*(1-2*n**2)+.004*twist+.0025*grain)*(1-wet)
    rim=.0012*n**23+(.00011+.00016*(1-blend))*grain
    c=(1+.036*grain+.062*twist*(1-.56*blend))[...,None]*color
    if milk>.01 and mix!=1.:
        dairy=np.maximum(0.,twist)**3*(1-mix)*clamp(milk/75)
        c=c*(1-dairy[...,None])+dairy[...,None]*A(yog)
    return peaks,rim,c.reshape(-1,3),g.bit_generator.state

_last_surface={}
def surface_points(key,p,x,y,z,offsets=None):
    # p is the fixed pan/bowl origin for key. x,y come from immutable
    # stencils. Compare fresh FP64 heights even at fully settled service.
    saved=_last_surface.get(key)
    if (saved and saved[0] is x and saved[1] is y and saved[2] is offsets
            and np.array_equal(saved[3],z)):
        return saved[4]
    v=p+pack(x,y,z)
    if offsets is not None:v=(offsets+v[:,None,:]).reshape(-1,3)
    _last_surface[key]=(x,y,offsets,z,v)
    return v

_last_flecks=None
def fleck_mesh(pts,scale,a):
    global _last_flecks
    old=_last_flecks
    if old and np.array_equal(old[0],pts) and np.array_equal(old[1],scale) and np.array_equal(old[2],a):
        return old[3]
    mesh=ell(pts,pack(scale*1.25,scale,scale*.65),a,n=4,m=5)
    _last_flecks=(pts,scale,a,mesh)
    return mesh

def liquid(put,s):
    f=s.skin
    m=s.pot
    d,h=s.immersion()
    g=rng(2223)
    if h>1e-6:
        isdry=m[3]>0 and s.wet<.5
        oilonly=m[3]<.01
        x,y,pan_sample=pan_grid(max(s.oilRadius,.013) if oilonly else R-.0004,f.r,f.dx,len(f.x))
        ripple=pan_sample(f.h)
        peaks,edge,c,state=pan_pattern(f.phase,1-s.cut.mean(),s.wet,m[6],s.saltMix,oilonly)
        g.bit_generator.state=state
        if oilonly:
            z=min(.002,h*(R/max(.014,s.oilRadius))**2)+ripple*.1
        else:
            z=h+ripple+peaks
            if s.wet<.4:z=np.maximum(.001,z)
        z+=edge
        temp=pan_sample(f.T)
        if isdry:temp=temp*s.wet+s.tissue*(1-s.wet)
        panfaces=grid(69,148)
        ladle=s.rig.pos('server')-P
        mask_cup=d>0. and h<=ladle[2]+spec['server'][4]
        if mask_cup:
            rr=np.hypot(x-ladle[0],y-ladle[1])
            panfaces=panfaces[np.mean(rr.ravel()[panfaces],axis=1)>.069]
        put('surface',(surface_points('pan',P,x,y,z),panfaces),c,'dry' if isdry else 'wet',temp=temp.ravel())
        if m[3]>.1:
            for kind,lo,hi,amount,T in [('carrot',0,448,m[3]/600,s.tissue),('lentil',448,768,m[4]/140,s.grain)]:
                if amount<.001:continue
                ids=np.arange(lo,hi)
                cut=s.cut[ids]
                mask=(cut>.025)&(g.random(len(ids))<min(1.,amount*1.87))
                ids=ids[mask]
                if not len(ids):continue
                rep=3 if kind=='carrot' else 5
                a=np.repeat(s.phi[ids],rep)+g.normal(0,.088,len(ids)*rep)
                rad=np.clip(np.repeat(s.rr[ids],rep)+g.normal(0,.006,len(a)),0,.091 if kind=='carrot' else .102)
                # Clusters follow arrival sites while the solids are packed dry.
                pile=[p for k,p,n1 in s.cloud if k==kind]
                x=rad*np.cos(a);y=rad*np.sin(a)
                if pile:
                    xy=A(pile)[np.arange(len(a))%len(pile)]
                    mu=(1-s.wet)*(.54 if kind=='lentil' else .22)
                    x=x*(1-mu)+xy[:,0]*mu;y=y*(1-mu)+xy[:,1]*mu
                rr=np.hypot(x,y)/R
                z=h+f.top(x,y)+(.016*(1-2*rr**2)+.004)*(1-s.wet)
                z+=g.uniform(-.002,.006,len(a))-s.wet*(g.uniform(.0,.009,len(a))+.001)
                if kind=='lentil':z+=(1-s.wet)*.003*(1-rr)
                if kind=='carrot':z-=(1-s.wet)*.006*min(1.,m[4]/120)*np.exp(-rr**2*5)
                sc=np.repeat(s.cut[ids],rep)
                width=sc**.52*((1+.68*s.water/max(1,m[4]))**.35 if kind=='lentil' else 1-.23*s.cooked)
                texturefood(put,kind+'Pan',P+pack(x,y,z),a+g.normal(0,1.27,len(a)),T,kind,sc*(1-.36*s.cooked),width,s.wet)
        if f.bubbles:
            x,y,t,r=A(f.bubbles).T
            r=r*np.sin(pi*t/(.095+13*r))**.54
            pts=P+pack(x,y,h+f.top(x,y)-r*.15)
            put('boil',ell(pts,pack(r,r,.78*r),n=8,m=14),(.96,.522,.142),'film',temp=s.bulk)
        if s.wet>.04:
            # Fine fleck field of the milled hulls and microfoam
            rad=.106*np.sqrt(g.random(940))
            a=g.uniform(0,2*pi,len(rad))+f.phase
            x=rad*np.cos(a);y=rad*np.sin(a)
            scale=g.uniform(.00012,.00068,len(x))
            pts=P+pack(x,y,h+f.top(x,y)+scale*.08)
            if mask_cup:
                mask=np.hypot(x-ladle[0],y-ladle[1])>.070
                pts=pts[mask]
                x,scale,a=x[mask],scale[mask],a[mask]
            put('flecks',fleck_mesh(pts,scale,a),np.repeat(np.where(g.random((len(x),1))<.76,A([.99,.59,.151]),A([.39,.146,.023])),20,axis=0),'wet',temp=s.bulk-.5)
    for i,p in enumerate(B):
        h=s.fill(i)
        if h<.00001:continue
        f=s.skins[i]
        x,y,ix,iy,inside,cap,rim,sample=bowl_grid(f.radius,*f.center,f.scale,f.mean_depth,f.r,f.dx,len(f.x))
        rough,colors,px,py,offsets,pfaces,col,psample=bowl_detail(i,f,g)
        z=np.where(inside,np.maximum(.00005,cap+sample(f.h)),0.)+rim+rough
        film=0.
        if s.cream[i]:
            dots=A(s.cream[i])
            # A 29 x 29 mm stencil reaches at most sqrt(2)*14.5 mm
            # beyond its centre. Keep the exact rim test if it can clip.
            clear=np.max(np.hypot(dots[:,0],dots[:,1]))+.021 < .057+.5*h
            film,xx,yy,depth,faces,weights_map,top=coating(dots[:,:3].tobytes(),None if clear else h,f.r,f.dx,len(f.x))
            z-=.78*film[iy,ix]
            if len(faces):
                zz=h+top(f.h)+depth*.22+.00008
                heat=weights_map(dots[:,3])
                put('swirl%d'%i,(surface_points(('cream',i),p,xx,yy,zz),faces),yog,'wet',temp=heat/np.maximum(depth,1e-12))
        mass=sample(f.cell_g)
        energy=f.cell_g*f.T
        bulk=energy.sum()/max(f.grams,1.e-12)
        temp=np.where(mass>1.e-12,sample(energy)/np.maximum(mass,1.e-12),bulk)
        put('soup%d'%i,(surface_points(('soup',i),p,x,y,z),grid(69,148)),colors,'wet',temp=temp.ravel())
        points=surface_points(('pulp',i),p,px,py,f.level(px,py),offsets)
        pmass=psample(f.cell_g)
        ptemp=np.where(pmass>1.e-12,psample(energy)/np.maximum(pmass,1.e-12),bulk)
        put('pulp%d'%i,(points,pfaces),col,'wet',temp=np.repeat(ptemp,20))
        if s.seeds[i]:
            a=A(s.seeds[i]);xx,yy,m,t=a.T
            height=h+f.top(xx,yy)+.00065
            if s.cream[i]:height+=.22*film[np.clip((84+1000*yy).astype(int),0,168),np.clip((84+1000*xx).astype(int),0,168)]
            seeds(put,'garnish%d'%i,p+pack(xx,yy,height),t,s.toast,True)
