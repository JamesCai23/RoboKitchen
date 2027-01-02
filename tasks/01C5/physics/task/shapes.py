"""Metric food and utensils. Vertex albedo is linear. All vertices in dining-local metres."""
from .mill import *
from . import surface, rim, grains, fragments
import sys
from functools import lru_cache
def color(c):
    return (np.array(c,float)/255.)**2.2
def tint(c,n):
    return np.broadcast_to(color(c),(n,3)).copy()
@lru_cache(None)
def grid(n,m,wrap=True):
    i=np.arange((n-1)*m).reshape(n-1,m)
    j=np.roll(i,-1,1)
    if not wrap:i=i[:,:-1];j=j[:,:-1]
    i=i.ravel();j=j.ravel()
    return np.concatenate([np.c_[i,j,j+m],np.c_[i,j+m,i+m]]).astype('i')
def merge(parts):
    vs=[];fs=[];cs=[];off=0
    for v,f,c in parts:
        vs.append(v);fs.append(f+off);cs.append(c);off+=len(v)
    return np.concatenate(vs),np.concatenate(fs),None if cs[0] is None else np.concatenate(cs)
def lathe(center,profile,c,n=80):
    a=np.arange(n)*2*pi/n
    r,z=A(profile).T
    v=np.stack(np.broadcast_arrays(r[:,None]*np.cos(a),r[:,None]*np.sin(a),z[:,None]),-1).reshape(-1,3)+center
    return v,grid(len(r),n),tint(c,len(v))
def box(center,d,c,rounding=.065):
    # Rolled edges cut into a closed rectangular section.
    a,b,z=np.array(d)*.5
    r=min(a,b)*rounding
    q=np.linspace(0,pi/2,5)
    xy=np.concatenate([np.c_[(a-r)*x+r*np.cos(q+j*pi/2),(b-r)*y+r*np.sin(q+j*pi/2)] for j,(x,y) in enumerate([(1,1),(-1,1),(-1,-1),(1,-1)])])
    n=len(xy)
    v=np.concatenate([np.c_[xy*u,np.full(n,h*z)] for u,h in [(.0001,-1),(.98,-1),(1,-.83),(1,.83),(.98,1),(.0001,1)]])+center
    return v,grid(6,n),tint(c,len(v))
@lru_cache(maxsize=32)
def kernel_shape(n,b,power):
    t=np.arange(n)*2*pi/n
    q=np.linspace(-1.55,1.55,b)[:,None]
    v=np.stack(np.broadcast_arrays(np.cos(t)*np.cos(q),np.sin(t)*np.cos(q),np.sin(q)),-1).reshape(-1,3)
    v=np.sign(v)*abs(v)**power
    return v

@lru_cache(maxsize=32)
def lump_faces(m,n,b):
    return (grid(b,n)[None]+np.arange(m,dtype='i')[:,None,None]*(n*b)).reshape(-1,3)

@lru_cache(maxsize=24)
def layer_faces(n,j):
    # The ordering of parcel shells, 19 fragments each and the matrix
    # rows is independent of tissue position, mass and cooking state.
    f=grid(17 if j==1 else 61,187)
    return np.concatenate((lump_faces(n,12,8),lump_faces(n*19,5,4)+n*96,
                           (f if j else f[:,::-1])+n*(96+19*20)))

def lumps(center,radius,c,rng,n=10,b=7,rough=.1,power=.85):
    center=A(center).reshape(-1,3)
    m=len(center)
    v=kernel_shape(n,b,power)
    points=v[None]*np.broadcast_to(radius,(m,3))[:,None,:]*(1+rng.normal(0,rough,(m,n*b,1)))+center[:,None]
    f=lump_faces(m,n,b)
    rgb=np.broadcast_to(color(c),(m,3))[:,None,:]*(1+rng.normal(0,.115,(m,n*b,1)))
    return points.reshape(-1,3),f.reshape(-1,3),rgb.reshape(-1,3)
metal=[166,171,174];black=[29,31,34];china=[228,222,208]
def vessel(p,r,h,col=china):
    return lathe(p,[(.0001,-p[2]),(.67*r,-p[2]),(.86*r,.002),(r,h-.002),(r,h),*rim.dish(r,h)[::-1]],col)
def stone():
    # Round the two customer-side corners along the real dining worktop.
    # The stone and the bowl each bear on wood, with a gap between them.
    x=np.linspace(-.417,.417,149)
    y=np.maximum(-.454,-np.sqrt(.556**2-x*x))
    y+=.007*np.clip((abs(x)-.404)/.013,0,1)**2
    ring=np.r_[np.c_[x,y],np.c_[x[::-1],np.full_like(x,-.247)]]
    centre=np.array([0,-.34])
    v=np.concatenate([np.c_[centre+(ring-centre)*r,np.full(len(ring),h)]
                      for r,h in ((0.,0.),(.99,0.),(1.,.003),(1.,.019),(.99,.022),(0.,.022))])
    return v,grid(6,len(ring)),tint([83,80,76],len(v))

def equipment():
    # Fixed appliance domains include heat source, ceramic and stainless support.
    yield 'induction',box(pan-[0,0,.021],[.354,.348,.022],black),.24,0
    yield 'panwall',merge([lathe(pan,rim.PAN,[45,43,45],rim.FACETS),box(pan+[0,.184,.038],[.036,.063,.013],metal),box(pan+[0,.288,.041],[.039,.181,.023],black,.8)]),.34,.32
    yield 'turnplate',vessel(hob,.149,.012),.27,0
    yield 'toaststone',stone(),.74,0
    for g,centre in enumerate(dip):
        yield 'service'+str(g),vessel(centre,.045,.007,[153+g*3,77+g,44]),.28,0
    yield 'motor',merge([box(mill-[0,0,.028],[.195,.193,.040],[124,129,134],.45),lathe(mill,[(.0,-.01),(.098,-.008),(.104,0),(.104,.005),(.098,.005),(.097,0),(.0,0)],metal),lathe(mill,[(.001,0),(.016,0),(.016,.106),(.014,.11),(.001,.111)],black)]),.32,.32
    yield 'processor',merge([lathe(mill,[(.103,.002),(.107,.106),(.106,.108),(.102,.108),(.10,.002)],[204,224,230]),box(mill+[-.123,0,.078],[.038,.032,.017],black),box(mill+[-.141,0,.043],[.014,.03,.082],black)]),.11,.03
    yield 'drain_basin',vessel(col-[0,0,.029],.116,.025),.31,.2
    # butcher block with local wood grain
    p=board+[.016,.01,-.010]
    B=box(p,[.254,.178,.018],[160,97,57])
    x,y=np.meshgrid(np.linspace(-.126,.126,193),np.linspace(-.088,.088,125))
    v=np.c_[x.ravel(),y.ravel(),np.full(x.size,.010)]+p
    g=np.sin(y*4900+12*np.sin(20*x+30*y)+np.sin(89*x))*.075+.14*np.sin(15*y+3*np.sin(y*370+x*3))+.08*np.sin(y*95)
    yield 'block',merge([B,(v,grid(*x.shape,False),color([179,115,71])*(1+g.reshape(-1,1)))]),.54,0
    for k,p in enumerate(cups):
        if k!=4:yield 'sideDish'+str(k),vessel(p,[.083,.070,.071,.060,.05,.058][k],[.042,.037,.029,.027,.04,.03][k],china if k in (0,1,2) else [113,76,53]),.27,0

@lru_cache(None)
def cup_mesh(j):
    centre,b,r,h,t,*_=dose.specs[j]
    floor=-centre[2]
    if j:
        profile=[(0,floor),(.86*b,floor),(b+.001,floor+.001),(b+t,.0),
           (r+t,h-.0012),(r+t,h-.0004),(r+.0015,h+.00012),(r+.0005,h+.00012),
           (r,h),(b,0.),(.94*b,0.),(0,0.)]
        v,f,c=lathe(np.zeros(3),profile,[227,220,203],80)
        c[400:560]*=[.49,.65,.69]
        return v,f,c
    # Annular flange on the catch bowl, contact at its 34 mm high rim.
    profile=[(.094,-.003),(.116,-.003),(.116,-.001),(.101,0.),(r+t,h-.002),
        (r+t,h),(.111,h+.0007),(r,h),(b,0.),(.094,0.),(.094,-.003)]
    screen=[lathe(np.zeros(3),profile,metal,96)]
    for k in range(-18,19):
        span=.002+2*sqrt(max(.0001,.095**2-(k*.005)**2))
        screen+=[box([k*.005,0,-.00075],[.00145,span,.0015],metal),
                 box([0,k*.005,-.00215],[span,.00145,.0015],metal)]
    return merge(screen)

def measure_mesh(cup):
    v,f,c=cup_mesh(cup.j)
    return cup.xyz(v),f,c

def blade():
    parts=[]
    for i in (0,1):
        x=np.linspace(.009,.090,30)
        y=(x-.065)**2*7-.012
        t=np.array([0,.001,.015,.020,.02,.001])
        v=np.stack(np.broadcast_arrays(x[:,None],y[:,None]+t,[0,.001,.002,.001,0,-.0003]),-1).reshape(-1,3)
        v[:,:2]*=1-2*i;v[:,2]+=i*.002
        parts.append((v,grid(len(x),6),tint(metal,len(v))))
    return merge(parts)
@lru_cache(None)
def steel():
    # Tapered, slotted blade in the contact frame. The bridge behind
    # the load rises outside the crumb envelope and clears the pan rim.
    black_grip=box([0,-.201,.084],[.020,.104,.018],black,.83)
    parts=[black_grip,*turner.head(tint,metal)]
    v,f,c=box([0,-.130,.041],[.016,.046,.0022],metal)
    v[:,2]-=(v[:,1]+.130)*1.80
    parts.append((v,f,c))
    v,f,c=merge(parts)
    return v,f,c

def knife_mesh(k):
    # Thin ground edge, heel, rounded spine, tang and riveted handle.
    y=np.linspace(-.063,.077,34)
    h=(np.maximum(0,y-.026)/.051)**2
    v=np.stack(np.broadcast_arrays([0,.0007,.0015,.0015,-.0015,-.0015,-.0007],y[:,None],h[:,None]*.029+(1-h[:,None]*.78)*[0,.003,.018,.037,.037,.018,.003]),-1).reshape(-1,3)+k
    return merge([(v,grid(len(y),7),tint([188,193,198],len(v))),box(k+[0,-.114,.028],[.019,.104,.023],black,.85)])

def toolmesh(m,changed):
    for cup in m.measures:
        key='doseDish'+str(cup.j-1) if cup.j else 'colander'
        if not changed(key,(*cup.p,cup.a)):
            yield key,None,.30,.03
            continue
        v,f,c=measure_mesh(cup)
        data=v,f,c if changed(key+'C',True) else None
        if cup.j:yield key,data,.30,.03
        else:yield key,data,.26,.68
    if changed('knife',tuple(m.knife)):
        if not hasattr(m,'knife_origin'):
            m.knife_origin=m.knife.copy()
            yield 'knife',knife_mesh(m.knife_origin),.23,.72
        else:
            yield 'knife',Translation(m.knife-m.knife_origin),.23,.72
    else:yield 'knife',None,.23,.72
    if changed('turner',(*m.spade,m.handle_angle,m.pitch)):
        v,f,c=steel()
        yield 'turner',(v@turner.frame(m.handle_angle,m.pitch)+m.spade,f,c),.23,.74
    else:yield 'turner',None,.23,.74
    if changed('paper',(*m.towel,m.absorb)):
        position=changed('sheet_xyz',tuple(m.towel))
        dye=changed('sheet_water',m.absorb)
        v,f,c,w=cloth_local()
        yield 'paper',(v+m.towel if position else None,f,c*(1-.64*(w*m.absorb)) if dye else None),.89,0
    else:yield 'paper',None,.89,0
    yield from oilmesh(m,changed)

@lru_cache(1)
def cloth_local():
    x,y=np.meshgrid(np.linspace(-.097,.097,77),np.linspace(-.093,.093,72))
    z=.001*np.sin(x*104+y*75)+.0016*np.cos(95*y)+.001*np.cos(x*150)+.006*(x/.1)**8
    v=np.c_[x.ravel(),y.ravel(),z.ravel()]
    w=np.clip(np.cos(x*219+y*322)+np.sin(y*400),0,1)
    return v,grid(*x.shape,False),tint([237,235,228],len(v)),w.reshape(-1,1)
def cloth(m):
    v,f,c,w=cloth_local()
    return v+m.towel,f,c*(1-.64*(w*m.absorb))
@lru_cache(1)
def outlet():
    v,f,_=lathe(col,[(0.,-.028),(0.,-.028),(0.,-.025),(0.,-.025)],[183,145,84])
    a=np.arange(80)*2*pi/80
    return v,np.tile(np.c_[np.cos(a),np.sin(a)],(2,1)),f

def oilmesh(m,changed):
    if changed('oiljug',(*m.nozzle,m.tilt)):
        v,f,c=lathe(np.zeros(3),[(0,-.024),(.028,-.024),(.030,-.022),(.030,.015),
            (.029,.016),(.028,.016),(.028,-.020),(.0,-.020)],china)
        yield 'oiljug',(oil.rotate(v,m.tilt)+m.nozzle,f,c),.29,0
    else:yield 'oiljug',None,.29,0
    if m.emitted<oil.count:
        if changed('reservoir',(*m.nozzle,m.tilt,m.oil_level)):
            pool=oil.free_mesh(m,sys.modules[__name__])
            if pool:yield 'reservoir',pool,.11,.07
        elif cos(m.tilt)>=.01:yield 'reservoir',None,.11,.07
    if m.film>.1 and not changed('sunflower_oil',m.film):yield 'sunflower_oil',None,.105,.42
    elif m.film>.1:
        r=.145*sqrt(m.film/M['sunflower_oil'])
        v,f,c=lathe(pan,[(.001,.00016),(r,.00016),(r,.00048),(.001,.00048)],[82,69,32])
        v[:,0]=pan[0]+(v[:,0]-pan[0])*(1+.022*np.sin(v[:,1]*130))
        yield 'sunflower_oil',(v,f,c),.105,.42
    if m.emitted>m.poured.sum():
        stream=oil.jet(m,sys.modules[__name__])
        if stream:yield 'pour',stream,.105,.12
    if m.runoff>.01 and not changed('drained',m.runoff):yield 'drained',None,.14,.15
    elif m.runoff>.01:
        v,unit,faces=outlet()
        points=v.copy()
        points[80:240,:2]+=unit*(.008*sqrt(m.runoff))
        yield 'drained',(points,faces,None),.14,.15
    if m.steam>.001:
        R=np.random.default_rng(m.tick)
        ang=R.uniform(-pi,pi,(4,int(270*m.steam)+8))
        ctr=burn[:,None,:]+np.stack([.047*np.cos(ang),.047*np.sin(ang),np.full_like(ang,.001)],-1)
        yield 'bubbles',lumps(ctr[m.contact_face.sum(1)>0].reshape(-1,3),[.0014,.0014,.0012],[225,189,126],R,6,4),.16,.4

@lru_cache(maxsize=40)
def allium_local(i,b,l,r,fold):
    # Matching concentric laminations on both sides of each dry knife plane.
    rad=dims[b]
    t=np.linspace(l,r,10)
    rho=lambda x:np.sqrt(np.maximum(.0001,1-(x/rad[0])**2))
    n=64
    a=np.arange(n)*2*pi/n
    rr=np.linspace(.001,1,66)
    x=np.r_[l+np.sin(rr*50)*.00011,t,r+np.sin(rr[::-1]*50)*.00011]
    scales=np.r_[rho(l)*rr,rho(t),rho(r)*rr[::-1]]
    profile=scales[:,None]*(1+.023*np.sin(a*3)+.006*np.sin(a*7))
    w=np.stack(np.broadcast_arrays(x[:,None]-(l+r)/2,profile*np.cos(a)*rad[1],profile*np.sin(a)*rad[2]),-1).reshape(-1,3)
    # Cut slices can bend open into thin fans at garnish time.
    if fold>0:
        X,Y,Z=w.copy().T
        w[:,0]=cos(fold)*X+sin(fold)*Z
        w[:,2]=-sin(fold)*X+cos(fold)*Z+.003*np.sin(Y*100)
        # Bow the outer laminae as the slice is fanned at the mouth.
        w[:,2]+=.005*profile.ravel()**4*np.sin(np.arctan2(Y,Z)*3+i)
        w[:,0]+=.0018*np.cos(Y*140+i)
        flat=min(1.,fold/(pi*.5))
        # Curled laminae around a continuous, approximately 2 mm section.
        # Bound the midline curvature so neither cut face is squashed flat.
        centre=.00147*np.sin(132*Y+.52*i+1.1*np.cos(90*Z))+.00032*np.sin(229*Z+i)
        z=np.clip(-X+centre,-pocket.down[4],pocket.up[4])
        w[:,2]+=flat*(z-w[:,2])
        w[:,1]+=flat*.0026*np.sin(w[:,0]*134+i)
        # Blend the cut outer edge into a flexible skin as the layer bends.
        edge=np.clip((profile.ravel()-.966)/.034,0.,1.)
        w[:,2]+=flat*X*.40*edge*edge
        w[:,0]+=flat*.00066*np.sin(Y*221+i+Z*74)*edge
    C=tint([239,223,193] if b else [231,205,224],len(w))
    if not b:
        purple=np.clip((np.cos(profile*51+np.sin(a*2)*.6+profile*(1.5*np.sin(a*3+i)+.45*np.cos(a*7)))-.35)*1.7,0,1)
        purple[66:76]=.94+.06*np.sin(a*13)
        C+=purple.reshape(-1,1)*(color([121,17,70])-C)
    return w,grid(len(x),n)[:,::-1],C

def allium(i,b,l,r,p,fold=0.):
    w,f,c=allium_local(i,b,l,r,fold)
    return w+p,f,c
def chick(m,ix):
    R=np.random.default_rng(seed)
    p=m.P[ix]
    v,f,c=lumps(p,[.00552,.0052,.0054],[219,177,110],R,14,10,.043,1.)
    q=(v.reshape(len(p),-1,3)-p[:,None,:])
    x,y,z=q.transpose(2,0,1)
    k=np.exp(-((x-.0039)**2+y**2+(z-.0035)**2)/.000004)
    x+=k*.0018;z+=k*.0012
    y*=1-.21*np.exp(-((x+.0015)/.0015)**2)
    a=np.arange(len(ix))[:,None]*4.17
    q[:,:,0],q[:,:,1]=x*np.cos(a)-y*np.sin(a),x*np.sin(a)+y*np.cos(a)
    c*=np.repeat(R.uniform(.72,1.12,(len(p),1)),140,0)
    return (q+p[:,None]).reshape(-1,3),f,c
def mince(m,ii,g,j,bake=None):
    # Local fractured aggregates, satellite grits and herb flakes share the
    # parent mass and temperature. No separate cooked mesh.
    R=np.random.default_rng(seed+g*7+j)
    idx=np.where(ii)[0];n=len(idx)
    if m.pats is None:
        center=m.P[ii]
    else:
        center=m.off[ii].copy()

        # Friable edge opens along the weak hydrated interface under load.
        fissure=(abs(center[:,0]-.004)<.015)&(center[:,1]<-.019)
        center[fissure,0]+=np.sign(center[fissure,0]-.004)*min(.006,(1-m.bond[g])*.033)
    tone=0 if m.pats is None else (.38*np.mean(m.brown[g]) if j==1 else m.brown[g,j//2])
    c=surface.crust(center,tone,g,R,bake)
    c[m.lot[ii]=='parsley']=[57,91,25]
    c*=R.uniform(.91,1.08,(n,1))
    c[m.lot[ii]=='red_onion']=[169,93,119]
    r=.00565
    v,f,C=lumps(center,[r,r,.0046],c,R,12,8,.13,.84)
    # Rough secondary structure follows each aggregate through the roll.
    d=R.normal(0,1,(n,19,3));d/=np.linalg.norm(d,axis=2,keepdims=True)
    grit=(center[:,None,:]+d*[r,r,.00435]).reshape(-1,3)
    cc=np.repeat(c,19,0)*R.uniform(.66,1.22,(n*19,1))
    fleck=R.random(n*19)<.058
    red=R.random(n*19)<.027
    cc[fleck]=[60,78,19]
    cc[red]=[134,50,69]
    # Porous crisp packing and embedded split centres. Oil-darkened tips
    # and dry protrusions follow the same aggregates through both turns.
    opened=R.random(n*19)
    cc[opened<.027]=np.array([239.,198.,113.])*(1.-.22*tone)
    cc[opened>.935]*=1.-.44*tone
    if bake is not None:
        # Index 0 = non-browning herbs, 1 = exposed centre. The second
        # bank after these indices includes the oil-darkened satellite tips.
        ids=2+np.arange(n,dtype=np.int32)
        ids[np.isin(m.lot[ii],['parsley','red_onion'])]=0
        sat=np.repeat(ids,19)
        sat[fleck|red]=0
        sat[opened<.027]=1
        sat[opened>.935]+=n+2
        bake['index']=np.r_[np.repeat(ids,96),np.repeat(sat,20)]
    rr=R.uniform(.00034,.00167,(n*19,1))*R.uniform(.62,1.38,(n*19,3))*[1.2,.86,.83]
    extra=lumps(grit,rr,cc,R,5,4,.24,.77)
    if bake is None:
        v,f,C=merge([(v,f,C),extra])
    else:
        v=np.concatenate((v,extra[0]))
        C=np.concatenate((C,extra[2]))
        f=layer_faces(n,j)
    if m.pats is not None:
        # Oil film flattens only loaded outer asperities.
        rho=np.linalg.norm(v[:,:2],axis=1)
        theta=np.arctan2(v[:,1],v[:,0])
        edge=m.half_width[g]-.0011*(1+np.cos(5*theta+g)*np.sin(9*theta-2*g))
        v[:,:2]*=np.minimum(1.,edge/np.maximum(1.e-8,rho))[:,None]
        uneven=.00062*(1+np.sin(819*v[:,0]+g)*np.cos(923*v[:,1]))**1.35
        uneven*=.89+.20*np.cos(270*v[:,0]-g+231*v[:,1])
        v[:,2]=np.clip(v[:,2],-m.height_pat+uneven,m.height_pat-uneven)
        if bake is None:C=surface.grain(v,C,g)
    return v,f,C

def dry_z(m,g,z):
    # Damp centre contracts more than the fried faces. Keep actual peaks
    # flattened by the pan as the persistent external contact points.
    q=np.clip(m.evap[g].sum()/8,0.,1.)
    return z*(1-.064*q*(1-(z/m.height_pat)**2))

def layer(m,g,j,local=False,bake=None):
    ii=(m.groups==g)&(np.digitize(m.off[:,2],[-.0035,.0035])==j)
    if bake is not None:
        assert local
        v,f,c=mince(m,ii,g,j,bake)
        body,_,rgb=surface.matrix(m,g,j,bake)
        return np.concatenate((v,body)),f,np.concatenate((c,rgb))
    v,f,c=merge([mince(m,ii,g,j),surface.matrix(m,g,j)])
    v,c=surface.torn(m,g,j,v,c,bake)
    if not local:
        y=v[:,1].copy()
        z=dry_z(m,g,v[:,2])
        roll=m.turn[g]
        v[:,1]=y*cos(roll)-z*sin(roll)
        v[:,2]=y*sin(roll)+z*cos(roll)
        v+=m.pats[g]
    return v,f,c

@lru_cache(None)
def parsley_leaf(i,r):
    x,y=np.meshgrid(np.linspace(-1.,1.,10),np.linspace(0,1,18))
    w=x*np.sin(pi*y)**.54*(.66+.17*np.sin(20*y+i))
    arr=np.c_[w.ravel(),(2*y-1).ravel(),(.14*np.sin(14*y+i)+w*w*.37).ravel()]
    return (spinxy(arr*r*1.3,i*4.19),grid(*x.shape,False),
            tint([47,104,27],len(arr))*(1.42-.52*abs(x.reshape(-1,1))))

class Translation:
    def __init__(self,delta):self.delta=delta

def food(m,changed):
    if not hasattr(m,'tissue'):m.tissue=fragments.tissue(m)
    uncut=m.frac<.24
    if m.pats is not None:uncut &= ~m.core
    whole=uncut[:m.n]
    if whole.any():
        # Keep the beak, crease and tint of each original bean even
        # when its neighbours have already fractured.
        if not hasattr(m,'whole_beans'):
            v,f,c=chick(m,np.arange(m.n))
            delta=(v.reshape(m.n,140,3)-m.P[:m.n,None]).astype("f")
            m.whole_beans=(np.arange(m.n,dtype=np.int64),accel.local_bounds(delta),
                           np.clip(c,0,1).astype("f").reshape(-1,3),f,None)
        arrays=None
        if changed('beans',(whole.tobytes(),m.P[:m.n].tobytes())):
            from .loose import Motion
            arrays=Motion(m.whole_beans,m.P,whole.copy(),changed,'beans')
        yield 'beans',arrays,.37+.22*(1-m.liquid/6),0
    for i,b,l,r in m.slices:
        if not uncut[i]:continue
        pos=m.P[i]
        fold=0
        if i in m.garnish and m.tick>=9600:
            g=m.garnish.index(i)
            pos=m.spos[4,g]
            fold=(pi/2)*smooth((board[1]-pos[1])/.32)
        key='onion'+str(i)
        if changed(key,(*pos,fold)):
            local,tri,colours=allium_local(i,b,l,r,fold)
            # The processor slices never flex. Keep both laminated faces
            # and their normals on the original lattice, translate by the
            # measured centre displacement only. Garnish can still bend.
            fresh=changed(key+'C',fold)
            if i not in m.garnish and not fresh:
                yield key,Translation(pos-m.start[i]),.32,0
                continue
            # Translation cannot change the cut tissue's albedo.
            yield key,(local+pos,tri,colours if fresh else None),.32,0
        else:yield key,None,.32,0
    for name,c in zip(herbs,[[47,104,27],[147,94,44],[169,131,77],[169,40,15],[238,227,209],[249,244,232]]):
        k=herbs.index(name)
        cup=m.measures[k+1]
        live=uncut[cup.ii]
        if live.any():
            r=m.dose_r[k]
            ids=cup.ii[live]
            centres=m.P[ids]
            if not changed(name,(centres.tobytes(),m.V[ids].tobytes(),cup.a,cup.air.tobytes(),cup.inside.tobytes())):
                yield name,None,(.45 if not k else .215 if k==3 else .71),0
                continue
            # Resolve smaller agglomerates on the exposed surface of each
            # parcel. Draw leaf tips on the parsley instead of powder.
            if k==0:
                # 108 assigns the leaf shape by rank among intact leaves.
                if not hasattr(m,'leaves'):
                    v,f,t=merge([parsley_leaf(i,r) for i in range(len(cup.ii))])
                    m.leaves=accel.local_bounds(v.reshape(len(cup.ii),-1,3)),f,t
                fields,f,t=m.leaves
                live=np.arange(len(cup.ii))<len(centres)
                p=np.empty((len(live),3));p[:len(centres)]=centres
                v,box=accel.slots(fields,p,live)
                yield name,(v,f,t if changed(name+'C',True) else None,None,box),.45,0
            else:
                yield name,grains.geometry(m,uncut,k,c,changed(name+'C',True)),.215 if k==3 else .71,0
    if m.pats is None:
        ix=~uncut
        if ix.any():yield from fragments.bed(m,ix,changed)
    else:
        for g in range(4):
            accel.bound_cell_group(m,g)
            params=accel.params(m,g)
            rotation=(*params,m.bond[g])
            pose=(*m.pats[g],*rotation)
            xf=np.asarray(pose[:-1])
            migration=m.migration[g].sum()/(.10*m.group_mass[g])
            # shade() already consumes a float, including in the reference.
            moisture=np.float32(max(0.,1.-migration))
            for j in range(3):
                face=j//2
                oil=min(1.,m.fat[g,face]/1.5)
                wet=min(1.,m.wet[g,face]/3.05)
                gloss=.51-.23*oil-.09*wet+.055*m.brown[g,face]
                if j==1:gloss=.235+.086*min(1.,migration)
                name=f'patty{g}_layer{j}'
                v,f=accel.cell(m,g,j)[:2]
                pos=norm=None
                if changed(name,pose):
                    pos,norm=accel.project(m,g,j,v,f,xf,changed(name+'N',rotation))
                tone=accel.tone(m,g,j)
                colour=(tone,moisture,m.bond[g])
                albedo=accel.pigment(m,g,j,tone,moisture) if changed(name+'C',colour) else None
                yield name,(pos,f,albedo,norm),gloss,0

@lru_cache(maxsize=4)
def sliced(g):
    # The three slices and two olives translate without changing their
    # material coordinates. Preserve the original per-portion RNG stream.
    R=np.random.default_rng(g+335)
    R.bit_generator.state=surface.salsa_seed(g)[3]
    result={}
    for k,fn,n in ((2,surface.cucumber,3),(3,surface.olive,2)):
        v,f,c=merge([fn(g,i,R) for i in range(n)])
        v[:,2]=np.clip(v[:,2],-pocket.down[k],pocket.up[k])
        result[k]=v,f,c
    return result

def garnish(m,changed):
    for g,bb in enumerate(bread):
        key='pitta'+str(g)
        shape=changed(key,m.lip[g])
        toasted=changed(key+'C',np.float32(m.toast[g]))
        if shape or toasted:
            v,f,c=surface.loaded_loaf(g,m.lip[g],shape)
            yield key,(v if shape else None,f,baked(g,c,m.toast[g]) if toasted else None),.83,0
        else:yield key,None,.83,0
        for k in (0,1,2,3,5):
            p=m.spos[k,g]
            key=sides[k]+str(g)
            rough=[.41,.142,.262,.198,.29,.342][k]
            dirty=changed(key,(*p,m.side_support[k,g] if k==1 else m.smear_work[g] if k==5 else 0.))
            if not dirty:
                yield key,None,rough,0
                continue
            if k==0:items=[surface.greens(m,g,p)]
            if k==1:items=[surface.salsa(m,g)]
            if k in (2,3):items=[sliced(g)[k]]
            if k==5:
                # Translation alone doesn't change the swept volume.
                if not hasattr(m,'paste_shapes'):m.paste_shapes={}
                state=(m.smear_work[g],m.side_mass[5,g],m.swipe[g])
                if m.paste_shapes.get(g,(None,))[0]!=state:
                    m.paste_shapes[g]=(state,surface.hummus(m,g))
                items=[m.paste_shapes[g][1]]
            v,f,c=items[0] if len(items)==1 else merge(items)
            if not changed(key+'C',True):c=None
            yield key,(v+p,f,c),rough,0

from . import accel
@lru_cache(None)
def toast_fields(g,side):
    u,v,thick,spots,rough,edge=surface.sheet(g,side)
    return np.ascontiguousarray((.067+spots*1.17).reshape(-1,1),'f'),np.ascontiguousarray(rough.reshape(-1,1),'f')
@lru_cache(maxsize=4)
def crumb_colour(g):
    # Fixed interior crumb, torn lip, flour detail and underside.
    return np.clip(surface.aperture_fields(g)[2],0.,1.).astype('f')

def baked(g,c,toast):
    if not toast:return crumb_colour(g)
    result=crumb_colour(g).copy()
    for side in (0,1):
        scale,rough=toast_fields(g,side)
        begin=len(c)//2*side+len(scale)
        base=color([227,194,151])
        ink=np.concatenate((base,color([119,54,23])-base)).astype('f')
        out=result[begin:begin+len(scale)]
        accel.toast(scale,rough,toast,ink,out)
        np.clip(out,0.,1.,out=out)
    return result

SIDE_KEYS=tuple('pitta'+str(g) for g in range(4))+tuple(
    sides[k]+str(g) for g in range(4) for k in (0,1,2,3,5))

def objects(m,changed):
    yield from toolmesh(m,changed)
    yield from food(m,changed)
    # Compare the entire garnish inputs in bulk. The small cost of doing
    # 24 individual lookups is useful only if a pose or surface changed.
    sides_stamp=(m.lip.tobytes(),m.toast.tobytes(),m.spos.tobytes(),
                 m.side_support[1].tobytes(),m.smear_work.tobytes())
    if changed('garnish_inputs',sides_stamp):
        yield from garnish(m,changed)
    else:
        for key in SIDE_KEYS:yield key,None,None,None
