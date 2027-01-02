"""Material-coordinate render surfaces. All lengths in metres and colours linear."""
from .model import *
from .herbs import strips, U,V
from .tissue import noise,mince,clot
from functools import lru_cache
def xyz(x,y,z):return np.stack(np.broadcast_arrays(x,y,z),axis=-1)
def rx(x):return A([[1.,0,0],[0,cos(x),sin(x)],[0,-sin(x),cos(x)]])
def rz(x):return A([[cos(x),sin(x),0],[-sin(x),cos(x),0],[0,0,1.]])
def ry(x):return A([[cos(x),0,-sin(x)],[0,1,0],[sin(x),0,cos(x)]])
def lerp(c,d,u):return A(c)+(A(d)-A(c))*np.asarray(u)[...,None]
def col(c,s):return A(c)*np.asarray(s)[...,None]
def lin(n):return np.linspace(0,1,n)
def clip(x):return np.clip(x,0,1)
def grid(n,m):return np.meshgrid(lin(n),lin(m),indexing='ij')
@lru_cache(None)
def quads(shape):
    a=np.arange(math.prod(shape),dtype=np.int32).reshape(shape)[...,:-1,:-1].ravel()
    return np.stack((a,a+shape[-1],a+shape[-1]+1,a+1),axis=1)
def tube(a,b,r,r2=None,n=14):
    a,b=A(a),A(b);d=b-a;d=d/norm(d)
    v=np.cross(d,[0,0,1] if abs(d[2])<.92 else [0,1,0]);v/=norm(v)
    w=np.cross(v,d);t=lin(n)*2*pi
    circ=np.cos(t)[:,None]*v+np.sin(t)[:,None]*w
    return np.stack((a+0*circ,a+r*circ,b+(r if r2 is None else r2)*circ,b+0*circ))
@lru_cache(32)
def revolved(section,n):
    r,h=A(section).T;t=lin(n)*2*pi
    return xyz(r[:,None]*np.cos(t),r[:,None]*np.sin(t),h[:,None])
def turn(p,section,n=96):
    return revolved(tuple(section),n)+p
@lru_cache(None)
def sphere_grid(n):
    u,t=grid(n//2+2,n+1);t*=2*pi;u*=pi
    return xyz(np.sin(u)*np.cos(t),np.sin(u)*np.sin(t),np.cos(u))
def beads(pos,r,n=8):
    ball=sphere_grid(n)
    return pos[:,None,None,:]+np.asarray(r)*ball if np.ndim(r)<2 else pos[:,None,None,:]+r[:,None,None,:]*ball
def profile(j,x):
    # Continuation of the same tissue on either side of the knife plane.
    a=R[j*2]*np.interp(x,[0,.15,.36,.56,.71,.79,.86,.92,.967,.99,1],
                         [.63,.71,.89,.995,1,.96,.866,.713,.47,.26,.008])
    return a*(1+.024*np.sin(7*x+2.2*j)+.014*np.sin(11*x-1.8*j))
def curve(j,x):return (.0015,.0028,-.0012)[j]*np.sin(x*pi)+.00065*np.sin(7*x+j)
def opening(x):
    a=clip((x-.5)/.172)
    return a*a*(3-2*a)
def drape(b,i,x,y):
    """Smooth gravity sag in local tissue coordinates. Zero on the raw cut.
    Keep a common vertical map for the two slit walls, seeds and filling.
    """
    q=b.soft[i]
    up=max(0.,-cos(b.angle[i]))
    cant=(.966+.043*np.sin(1.83*i+2.1*x))
    free=clip((.617-x)/.555)
    free=free*free*(3.-2.*free)
    span=.98*b.gap[i]+.93*(R[i]-profile(i//2,x))
    # Unsupported neck bends towards the contact plane. The underside of
    # the opposite orientation stays against its original bearing surface.
    dz=q*up*cant*(span*free+.00079*np.sin(13*x+1.37*i)*np.sin(x*pi)**2)
    side=np.clip(y/.022,-1,1)
    warp=q*(.061*np.sin(6*x+1.27*i)*side+.044*np.sin(11*x+i)*side*side)
    taper=clip((x-.80)/.20)
    return dz,1+warp-q*(.45+.12*np.sin(2.4*i))*taper**1.4

def bend(b,i,x,y,z):
    dz,scale=drape(b,i,x,y)
    return dz+scale*z

def spoon_support(b,i):
    # lift_tool remembers the scoop through the whole pack operation. Once
    # clamped, only a loaded spoon can indent the bottom of the filling.
    return (b.tag=='pack' and i==b.i and b.lift_tool and not b.shed[i]
            and (not b.bond[i] or bool(b.contact.spoon.any())))

def cup_contact(b,i,points):
    # Press the underside of the yielding charge onto the steel. A narrow
    # band follows the rolled rim as the utensil slides out under load.
    if not spoon_support(b,i):return points
    local=(points-b.p[SP])@spoon_matrix(b).T
    x,y,z=np.moveaxis(local,-1,0)
    rho=np.hypot(x/.01955,y/.01173)
    seat=-.00225+.00305*np.minimum(1,rho)**2
    seat-=.010*np.maximum(0,rho-1.052)
    handle=.0002+.133*(x-.019)+.0018-1.55*np.maximum(0,abs(y)-.0018)
    floor=np.maximum(seat,np.where((x>.0175)&(x<.042),handle,-.03))
    points[...,2]+=np.maximum(0,floor+.000065-z)
    return points

def pocket(b,i,c):
    # Keep the original tissue coordinates at pickup, then deform the
    # underside against the spoon and the narrowing gap around the hinge.
    raw=c+b.p[6+i]
    inserting=(b.tag=='pack' and i==b.i and b.lift_tool and b.gap[i]>.012)
    if not b.bond[i] and not inserting:return cup_contact(b,i,raw)
    rot=rx(b.angle[i]);q=b.soft[i]
    offset=(b.p[6+i]-b.p[i])@rot.T
    x=clip(.5+(offset[0]+c[...,0])/D[i])
    x=.521+.437*clip((x-.521)/.437)
    a=profile(i//2,x)
    w=.977*np.tanh((offset[1]+c[...,1])/.0152)/.87
    w=np.clip(w,-.98,.98)
    dz=offset[2]-(.008+b.gap[i]*.5)
    z=.008+.984*clip(.5+(c[...,2]+dz)/(.019-.002*b.set[i]))
    yy=(w*a*cos(.422)+(-1)**i*curve(i//2,x))*(1-.032*q)
    seated=b.p[i]+xyz((x-.5)*D[i]*(1-.033*q),yy,
        bend(b,i,x,yy,a*sin(.422)*(1-.07*q)+z*b.gap[i]*opening(x)))@rot
    if b.bond[i]:return cup_contact(b,i,seated)
    align=clip(1.-abs(offset[0]-.24*D[i])/.009)*clip(1.-max(0.,abs(dz)-.003)/.009)
    entered=clip((.043-abs(offset[1]))/.038)
    u=entered*entered*(3-2*entered)*align
    return cup_contact(b,i,lerp(raw,seated,u))

def margins(b,data):
    """Measure each attached mesh back in its own independently moving tissue frame."""
    checks=[]
    for i in range(6):
        if not b.bond[i]:
            checks.append(None)
            continue
        keys=['pork%d'%i,'leek_bits%d'%i,'pepper%d'%i,'matrix%d'%i]
        points=np.concatenate([data[k][0] for k in keys if k in data])
        X,Y,Z=((points-b.p[i])@rx(b.angle[i]).T).T
        q=b.soft[i];x=.5+X/(D[i]*(1-.033*q));a=profile(i//2,x)
        dz,scale=drape(b,i,x,Y)
        Z=(Z-dz)/scale
        y=Y/(1-.032*q)-(-1)**i*curve(i//2,x)
        low=a*sin(.422)*(1-.07*q)
        clear=np.minimum.reduce([(x-.5)*D[i],(1-x)*D[i],a*cos(.422)-abs(y),Z-low,
                                   low+b.gap[i]*opening(x)-Z])
        checks.append(dict(id=i,points=len(x),outside=int((clear<-.00002).sum()),
                           min_clearance_m=clear.min(),open_end_m=(1-x.max())*D[i]))
    return checks
def fruit(add,b,i):
    j=i//2;rng=np.random.default_rng(473+i)
    D0=D[i];p=b.p[i];sign=(-1)**i; rot=rx(b.angle[i])
    q=b.soft[i];glaze=min(1,b.coat[i]*.32);gap=b.gap[i]
    wet=1-exp(-b.oil[i]*.36-b.film[i,1]*1.75)
    intensity=b.film_solids[i,1]/max(.01,b.film[i,1])
    def skinpos(x,y,z,upper):
        yy=(y+sign*curve(j,x))*(1-.032*q)
        return p+xyz((x-.5)*D0*(1-.033*q),yy,
                     bend(b,i,x,yy,z*(1-.07*q)+gap*opening(x)*upper))@rot
    def skin(x,t,side):
        # Register all three patches to one field around the fruit. Warm
        # streaks follow the flow out of the calyx, with a torn pale collar.
        angle=(t if side>0 else pi-t)
        v=(angle+(i%2)*pi)/(2*pi)
        seed=197+j*71
        pigment=noise(x,v,seed,6,26,True)
        fleck=noise(x,v,seed+1,47,57,True)
        pools=noise(x,v,seed+2,13,11,True)
        ridge=noise(x,v,seed+3,21,37,True)
        neck=clip(1-4.85*x+.18*pigment+.045*fleck)
        wax=lerp([.009,.0035,.017],[.039,.009,.063],clip(.42+.39*pigment+.18*pools+.063*fleck))
        rgb=lerp(wax,[.31,.029,.183],neck**1.45)
        rgb=lerp(rgb,[.75,.53,.346],clip((neck-.78)*4.1)**1.6)
        trail=clip(.24+.31*pools+.21*ridge+.19*fleck)
        rgb=lerp(rgb,[.161,.033,.006],clip(glaze*(.085+trail*intensity)+b.brown[i,1]*.14))
        rgb=col(rgb,1+.082*fleck+.064*ridge)
        # Stagger short collapsed wrinkles around oil-wet islands. Avoid
        # disturbing the slit lips, contact neck or matching half boundaries.
        fold=np.sin(angle*(24+2*j)+12*x+4*pools+1.41*np.sin(23*x+j))
        stress=q*(.43+.59*clip(.5+pools+.35*pigment))
        disp=(.00011*pigment+.000041*fleck+.000095*pools
              +stress*(.00061*fold+.00047*ridge+.00016*fleck)+wet*.00012*trail)
        return rgb,disp
    for upper in [0,1]:
        x,v=grid(119,89 if upper else 25)
        a=profile(j,x)
        if upper:t=.422+(pi-.844)*v
        else:t=.422*v
        for side in ([1] if upper else [-1,1]):
            rgb,wrinkle=skin(x,t,side)
            wrinkle*=clip(abs(np.sin(t)-sin(.422))*13)*clip((x-.10)*11)
            rad=a+wrinkle*np.sin(t)*a/R[i]
            pos=skinpos(x,side*rad*np.cos(t),rad*np.sin(t),upper)
            add('skin%d_%d_%d'%(i,upper,int(side>0)),pos,rgb,.232-.083*wet,b.T[i,2])
    # Flattened irregular beads follow both the local normal and roll of
    # the softened upper flap. Concentrated sauce sits in scattered pools.
    if b.film[i,1]>.04:
        dr=np.random.default_rng(2195+i)
        xx=dr.uniform(.069,.903,103)
        theta=dr.uniform(.54,pi-.54,len(xx));a=profile(j,xx)
        _,delta=skin(xx,theta,1)
        a+=delta*np.sin(theta)*a/R[i]*clip(abs(np.sin(theta)-sin(.422))*13)*clip((xx-.10)*11)
        mid=skinpos(xx,a*np.cos(theta),a*np.sin(theta),1)
        size=(.00014+.00077*dr.random(len(xx))**2)*wet
        u,v=grid(6,10);v*=2*pi
        dx=size[:,None,None]*np.sin(u*pi)*np.cos(v)*dr.uniform(1.15,2.8,(len(xx),1,1))
        across=size[:,None,None]*np.sin(u*pi)*np.sin(v)
        h=size[:,None,None]*(.43*np.cos(u*pi)-.036)
        t=theta[:,None,None]
        drops=xyz(dx,h*np.cos(t)-across*np.sin(t),h*np.sin(t)+across*np.cos(t))@rot
        add('dew%d'%i,drops+mid[:,None,None,:],[.218,.058,.009],.051,b.T[i,2],.012,.72)
    x,v=grid(161,83);a=profile(j,x);yy=(v*2-1)
    wave=noise(x,v,61+j,9,7)+.32*noise(x,v,60+j,29,24)
    pores=noise(x,v,70+j,73,48)
    blotch=noise(x,v,95+j,17,12)
    facewet=1-exp(-1.03*b.film[i,0]-.39*b.oil[i])
    # Thin amber film fills local sponge pores; contact streaks run along
    # the fibres. Colour and specular width follow the retained sauce.
    longitudinal=noise(x,v,431+i,9,55)
    pits=noise(x,v,415+i,107,73)
    browning=noise(x,v,102+i,7,6)+.36*blotch+.19*pores
    shine=clip(.49+.31*wave+.32*pores+.31*browning)
    crust=clip(b.brown[i,0]*(1.05+1.1*np.sin(x*pi)**2-.58*yy**2+.78*browning+.34*longitudinal+.27*pits))
    flesh=lerp([.931,.887,.559],[.48,.607,.173],abs(yy)**4)
    flesh=lerp(flesh,[.88,.471,.083],q*.75)
    flesh=lerp(flesh,[.435,.088,.009],crust)
    flesh=lerp(flesh,[.131,.021,.002],clip((crust+.44*blotch+.17*pits-.95)*1.95))
    sauce=clip(1-np.exp(-1.45*b.film[i,0]))
    flesh=lerp(flesh,[.48,.092,.008],sauce*clip(.28+.52*shine+.22*longitudinal))
    runnels=noise(x,v,257+i,6,16)+.43*wave+.54*browning
    flesh=lerp(flesh,[.096,.011,.001],sauce*clip((runnels-.24)*1.22))
    flesh=lerp(flesh,[.822,.336,.026],sauce*clip((-.41-runnels)*1.26))
    flesh=lerp(flesh,[.13,.016,.002],q*clip((abs(yy)-.79)*4.73)*(.62+.18*blotch))
    height=.000043*pores+.000059*wave+q*(.00037*blotch+.00034*wave+.00017*longitudinal+.000053*pits)-facewet*.00015*shine
    height=(height+.00052*sauce*runnels+.00040*q*np.sin(24*x+i+3*wave))*(1-yy**2)
    add('face%d'%i,skinpos(x,a*yy,height,False),
        col(flesh,1+.075*pores+.058*wave+.05*pits),.36-.251*facewet-.046*sauce,b.T[i,0],.08*sauce)
    # paired seed clusters anchored to the original fruit
    rg=np.random.default_rng(916+j);sx=rg.uniform(.25,.91,57)
    sy=sign*rg.choice([-1,1],57)*(.32+.17*np.sin(sx*13+j)+rg.normal(0,.08,57))
    local=height[(sx*160).astype(int),((sy+1)*41).astype(int)]
    centers=skinpos(sx,profile(j,sx)*sy,local-.00006,False)
    add('seeds%d'%i,beads(centers,[.00085,.00042,.00017]) if abs(cos(b.angle[i]))>.98 else
        (beads(centers*0,[.00085,.00042,.00017])@rot+centers[:,None,None,:]),
        lerp([.595,.453,.21],[.24,.068,.009],q),.36-.19*glaze,b.T[i,0])
    t,v=grid(44,21);a=profile(j,0)*v
    add('collar%d'%i,skinpos(t*0,a*np.cos(pi*t),a*np.sin(pi*t),False),
        col(lerp([.7,.689,.29],[.41,.22,.06],q),.9+rng.random(t.shape)*.15),.38,b.T[i,1])
    for k in [0,1]:
        x,v=grid(43,32);x=.50+.50*x;a=profile(j,x)
        pos=skinpos(x,a*(v*2-1)*cos(.422),a*sin(.422)+k*.00003,k)
        add('pocket%d_%d'%(i,k),pos,col(lerp([.76,.747,.385],[.47,.192,.067],q),
            .91+rng.random(x.shape)*.17),.32,b.T[i,1])
    x=rng.uniform(.539,.922,129);v=rng.uniform(-.87,.87,129);a=profile(j,x)
    if b.dust[i]>0:
        pos=skinpos(x,a*v*cos(.422),a*sin(.422)+.00021,0)
        add('flour%d'%i,beads(pos,[.00085,.00086,.00039],6),lerp([.94,.91,.85],[.51,.28,.095],q),.49,b.T[i,1])
        dust=PREP[i]+xyz(x*.054-.013,rng.normal(0,.018,len(x)),.00012)
        add('residue%d'%i,beads(dust,[.00046,.00041,.00015],5),[.77,.749,.66],.75,21)
    if i%2==0:
        x,v=grid(22,64);th=v*2*pi
        # Offcut rests on the far side of its own trim station.
        off=RAW[i]+[-D0/2-.041*b.trim[j],0,-.006*b.trim[j]]
        rr=profile(j,0)*(.99-.54*x**2)*(1+.083*np.cos(6*th+j))
        a=xyz(-.019*x+.007*np.cos(th*6+j)*np.exp(-x*7),rr*np.cos(th),rr*np.sin(th))
        add('calyx%d'%j,a+off,col([.026,.016,.029],1+.28*np.cos(th*6+j)+.14*rng.random(x.shape)),.55,21)
        add('stem%d'%j,tube(off+[-.016,0,0],off+[-.033,.003,.003],.006,.004),[.046,.044,.029],.55,21)
def pork(add,b,i):
    rng=np.random.default_rng(332+i)
    mix=b.tack;compact=b.pack[i];gel=b.set[i];T=b.T[i,3]
    coag=1-exp(-max(0,T-48)*.08)
    wet=1-exp(-.75*b.coat[i]-.25*b.oil[i])
    dry=min(1.,b.evap[i,1]/1.2)
    crust=coag*(.62*b.brown[i,0]+.38*dry)
    t,ang,seed,rad,x,y,z,curl,k,fat,a,h,turn=mince(i)
    # Mixing folds the mince inward and rotates short segments across the
    # strands. Compression pushes the individual curds into the wet matrix.
    reach=1+compact*.34
    x=reach*x+mix*(.0015*k+.003*a*curl)
    y=y*(1-.17*mix)+mix*(.0033*np.sin(11*t+seed)+.0018*k+.002*h)
    z=z*(1-.24*compact)+mix*(.0019*curl+.0011*k)
    radius=rad*(1+.125*mix-.19*gel)
    c=xyz(x-radius*np.cos(ang)*np.sin(turn),y+radius*np.cos(ang)*np.cos(turn),z+radius*np.sin(ang))
    c[...,0]*=1-.21*mix
    c[...,1]*=1-.12*mix
    c*=1-.068*gel
    c=c@rz((1-compact)*mix*(.22*sin(i+b.mix_angle*4)+.06))
    muscle=lerp([.425,.067,.065],[.89,.285,.21],clip(.47+.37*h+.24*curl+.11*k))
    raw=lerp(muscle,[.98,.789,.66],fat**1.45)
    cooked=lerp([.552,.269,.146],[.818,.534,.31],fat)
    cooked=lerp(cooked,[.212,.048,.009],crust*clip(.58+.31*curl+.28*a))
    cooked=lerp(cooked,[.225,.042,.004],wet*clip(.36+.26*k+.22*curl+.24*h))
    rgb=lerp(raw,cooked,coag)
    rgb=col(rgb,.98+.055*np.sin(5*ang+2*t+k)+.055*k)
    add('pork%d'%i,pocket(b,i,c),rgb,.207+.043*dry-.117*wet,T)
    if mix>.001:
        u,theta,wav,pore,lump,grain,crack=clot(i)
        shrink=1-.054*gel
        rough=.065*wav+.043*pore+.119*lump+.135*(grain-.5)+.053*np.cos(3*theta+1.6*i)
        corrugation=1+rough-(.043+.085*crust)*crack
        taper=np.minimum(1,(u*(1-u)*8.7)**.44)*corrugation
        core=xyz((.026+.015*compact)*(u-.5)+.00137*lump+.0013*gel*np.sin(theta+2*i),
                 (.0145+.0039*compact+.0018*gel*np.sin(i*1.49))*taper*np.cos(theta)+.00049*wav,
                 .0105*taper*np.sin(theta)+.00047*lump)*mix*shrink
        lean=lerp([.56,.122,.102],[.957,.414,.321],clip(.41+.43*wav+.18*pore+.18*lump))
        lean=lerp(lean,[.951,.736,.522],clip((pore+grain-.98)*1.23))
        curd=lerp([.35,.118,.046],[.87,.548,.311],clip(grain+.16*wav+.19*pore))
        roast=crust*clip(.46-.42*lump+.27*pore+.34*crack+.31*grain)
        curd=lerp(curd,[.159,.031,.006],roast)
        color=lerp(lean,curd,coag)
        color=col(color,(1-.49*crack*(.34+.66*crust))*(1+.11*pore+.065*wav))
        color=lerp(color,[.317,.071,.006],wet*clip(.28+.28*lump+.20*crack+.18*pore))
        add('matrix%d'%i,pocket(b,i,core),color,.231+.041*dry-.171*wet,T)
    if b.leekcut:
        t=rng.random((round(52*min(1.,b.leekcut/37)),3))-.5;v=b.leek_g/G['long_onion']
        source=b.p[ON]+[0,0,.002]+t*[.061,.043,.014]
        dest=t*[.039,.031,.013]
        bits=beads(dest,[.0018,.0013,.0014],6)
        bits=lerp(beads(source,[.0018,.0013,.0014],6),pocket(b,i,bits),v)
        add('leek_bits%d'%i,bits,
            lerp([.76,.836,.489],[.418,.262,.114],b.set[i]),.43,b.T[i,3] if v>.5 else 21.)
    if b.dispensed['black_pepper']:
        c=beads(rng.uniform([-.014,-.013,.006],[.013,.013,.009],(21,3)),.00038,5)
        add('pepper%d'%i,pocket(b,i,c),[.036,.015,.008],.58,b.T[i,3])
@lru_cache(12)
def curls(j,leafcut,wilt):
    rng=np.random.default_rng(628+j)
    n=24;u,v=grid(U,V)
    x=(np.arange(n)[:,None,None]+u)/n
    width=.027*np.sin(pi*x)**.73*(1+.12*np.sin(72*x+j)+.07*np.sin(201*x))
    y=(v-.5)*2*width
    initial=xyz((x-.5)*.08,y,.00053*j+.0019*np.sin(v*pi)+.00041*np.sin(49*x+4*v))
    late=strips()[j]
    alpha=(np.arange(n)[:,None,None]>=n-leafcut)*1.
    current=lerp(initial,late,alpha)
    rib=np.exp(-((v-.5)/.018)**2)
    vein=rib+.62*np.abs(np.cos(32*x+7*abs(v-.5)+.22*np.sin(4*pi*x)))**22
    current[...,2]+=(1-alpha)*(.00038*vein+.00029*np.cos(69*x)*abs(v-.5))
    return current,col(lerp([.051,.232,.012],[.084,.078,.003],wilt),.64+.64*vein+.31*rng.random(xyz(x,y,y).shape[:-1]))
@lru_cache(4)
def leaf_stem(j):
    return tube(HERB+[.037,0,.00035*j],HERB+[.053,.002,.00035*j],.0006,.0004)

def greens(add,b):
    if b.leekcut<37:
        x,v=grid(66,28);t=2*pi*v
        a=.0099*(1-.12*x+.023*np.sin(8*t+2*x))
        add('white',LEEK+xyz((x-.5)*.19-.19*clip(b.leekcut/37)*x,.002*np.sin(x*4)+a*np.cos(t),a*np.sin(t)),
            col(lerp([.864,.83,.633],[.63,.77,.35],x**4),.97+.042*np.sin(13*t+x*4)),.31,21)
    for j in range(4):
        current,colors=curls(j,b.leafcut,b.wilt)
        add('perilla%d'%j,b.p[SH]+current,colors,.35,b.leaf_C)
        add('petiole%d'%j,leaf_stem(j),[.093,.29,.017],.4,21.)
METAL=[.56,.573,.594];WOOD=[.225,.072,.021];BLACK=[.015,.014,.016];GOLD=[.84,.369,.008]
def bowl(p,r,h):
    return turn(p,[(0,-.007),(.55*r,-.007),(.68*r,-.004),(.82*r,.003),(.92*r,.27*h),(r,h),(r-.001,h+.001),(r-.003,h),(r-.004,h*.93),(.87*r,.22*h),(.77*r,.003),(.69*r,0),(0,0)])
def table(add):
    # Routed board, dense longitudinal fibre bands and pore noise.
    x,y=grid(133,203);rng=np.random.default_rng(103)
    y0=y+.014*np.sin(8*x+4*y)+.0016*np.sin(25*x+13*y)
    grain=.89+.064*np.sin(715*y0)+.061*np.sin(385*y0)+.04*np.sin(58*y0)+rng.normal(0,.047,x.shape)
    X=(x-.5)*.362;Y=(y-.5)*.329
    add('board',B+xyz(X,Y,-.00132*np.exp(-((np.maximum(abs(X)/.181,abs(Y)/.1645)-.93)/.014)**2)),col([.32,.127,.043],grain),.49,21)
    for sign in [-1,1]:
        a,b=grid(2,2)
        add('sideA%d'%(sign>0),B+xyz((a-.5)*.362,.1645*sign,-.018*b),WOOD,.46,21)
        add('sideB%d'%(sign>0),B+xyz(.181*sign,(a-.5)*.329,-.018*b),WOOD,.46,21)
    add('dish',turn(PL,[(0,-.004),(.081,-.004),(.084,-.007),(.088,-.007),(.093,-.004),(.138,-.002),(.149,.002),(.163,.013),(.166,.017),(.164,.019),(.161,.018),(.151,.008),(.142,.0015),(.135,0),(0,0)],144),[.79,.504,.38],.18,21)
    add('bindBowl',bowl(M,.092,.059),[.615,.765,.757],.122,21,0,.40)

    add('handle',tube(PAN+[-.146,0,.028],PAN+[-.213,0,.047],.013,.01),METAL,.26,21,.82)
    add('grip',tube(PAN+[-.207,0,.045],PAN+[-.35,0,.062],.016,.012),BLACK,.369,21)
    add('secondSpoon',tube([2.03,-.215,.934],[2.164,-.215,.934],.003,.007),METAL,.226,21,.86)
    add('secondCup',beads(A([[2.02,-.215,.934]]),[.024,.016,.006],18),METAL,.24,21,.8)
    # Dock supports span the adjacent grate.
    for j in range(3):
        v=A([cos(2*pi*j/3),sin(2*pi*j/3),0])*.133
        add('dock%d'%j,tube(DOCK+v-[0,0,.055],DOCK+v,.009,.007),BLACK,.37,21)
@lru_cache(24)
def contents(k,is_bowl,r,h,angle,amount):
    # Free surface of the inventory left behind in each tipping vessel.
    x,y=grid(31,64);a=2*pi*y
    rad=(.046 if is_bowl else r-.0007)*x
    xx=rad*np.cos(a)
    height=amount/flow.DENSITY[k]*1.e-6/(pi*rad.max()**2)
    slope=math.tan(min(1.53,angle))
    lo,hi=-r*slope,h+r*slope
    for _ in range(14):
        z=(hi+lo)/2
        if np.average(np.clip(z-xx*slope,0,h),weights=x)<height:lo=z
        else:hi=z
    fill=np.clip((hi+lo)/2-xx*slope,.00003,h)
    fill+=.00043*x**19
    return xyz(xx,rad*np.sin(a),fill)
# Only invariant material coordinates, frequencies and pigment fields.
# Actual spread radius, film height, bubble size, pose and heat stay live.
@lru_cache(6)
def glaze_grid(i):
    x,v=grid(36,122);a=v*2*pi
    shape=1+.105*np.cos(3*a+i)+.116*np.sin(5*a+i*1.77)+.042*np.cos(8*a+2*i)
    center=PL+[SERVE[i,0]-PL[0]+.017,SERVE[i,1]-PL[1],0]
    h=.00012+.00053*(1-x**4)+.000095*np.sin(8*a)*x
    pigment=lerp([.155,.029,.004],[.493,.152,.014],x**4).astype(np.float32)
    return x,shape,np.cos(a),np.sin(a),center,h,pigment

@lru_cache(None)
def oil_grid():
    x,v=grid(48,116);t=v*2*pi
    return x,6*t,.003*np.cos(17*t),np.cos(t),np.sin(t),11*t+17*x

@lru_cache(None)
def bubble_grid():
    rng=np.random.default_rng(89)
    v=rng.random(273);t=rng.random(273)*2*pi;rr=.131*np.sqrt(rng.random(273))
    return v*21,rr*np.cos(t),rr*np.sin(t)

@lru_cache(None)
def lid_grid():
    rng=np.random.default_rng(955);t=rng.uniform(-pi,pi,360);r=.082*np.sqrt(rng.random(360))
    return xyz(r*np.cos(t),r*np.sin(t),.03-1.92*r*r)

def kitchen(add,b):
    add('skillet',turn(PAN,[(0,-.008),(.116,-.008),(.136,-.006),(.144,.002),(.151,.041),(.152,.046),(.151,.047),(.148,.047),(.146,.044),(.141,.01),(.136,.001),(.131,0),(0,0)],146),[.023,.024,.025],.356,b.pan,.38)
    add('lip',turn(PAN,[(.151,.044),(.152,.046),(.151,.0475),(.148,.0475),(.147,.046)],141),METAL,.18,b.pan,.792)
    if b.dispensed['vegetable_oil']>0:
        x,phase,edge,cs,sn,wave=oil_grid()
        rr=x*(.129+.005*np.sin(phase+.13*b.t)+edge)
        tide=.00045*(b.dispensed['vegetable_oil']-b.oil.sum())/20+.000022*b.wet
        a=PAN+xyz(rr*cs,rr*sn,tide+.000094*np.sin(wave+b.t*.27))
        add('jus',a,lerp([.123,.088,.023],[.139,.032,.003],clip(b.wet/10)),.079,b.liquid if b.wet>1 else b.pan,.03,.8 if b.wet else .36)
        if b.hiss>.012:
            phase,bx,by=bubble_grid()
            size=(.00056+.0012*np.sin(b.t*.51+phase)**2)*min(1,b.hiss*5)
            add('foam',beads(PAN+xyz(bx,by,tide),size[:,None],6),[.34,.138,.031],.103,b.liquid if b.wet else b.pan,0,.71)
    l=b.p[LID]
    add('enamel',turn(l,[(.149,0),(.151,.004),(.145,.011),(.135,.012),(.131,.016),(.104,.019),(.102,.021),(.097,.021),(.094,.018),(.083,.017),(.083,.013),(.147,.001)]),GOLD,.201,b.lid,.21)
    add('glass',turn(l,[(.086,.016),(.063,.024),(.025,.03),(0,.03)]),[.442,.463,.448],.107,b.lid,0,.23+.46*clip((b.lid-48)/40))
    add('pull',turn(l,[(.009,.028),(.011,.036),(.022,.047),(.021,.057),(.015,.059),(0,.06)]),BLACK,.26,b.lid)
    if b.lid>40:
        add('condensate',beads(l+lid_grid(),.001*clip((b.lid-40)/36),5),[.46,.46,.389],.12,b.lid,.1,.45)
    colors=[[.91,.91,.86],[.057,.038,.012],[.72,.69,.527],[.86,.842,.798],[.084,.019,.003],[.69,.42,.064],[.927,.907,.841],[.655,.515,.14],[.159,.042,.009]]
    for j,k in enumerate((*DOSES,'sauce')):
        is_bowl=k=='sauce'
        idx=SB if is_bowl else CUP[k]
        angle=b.charge[idx];tilt=ry(-angle);p=b.p[idx]
        r,h=(flow.BOWL_R,flow.BOWL_H) if is_bowl else (flow.RIM,flow.HEIGHT)
        amount=(b.mass[SB]-.162)*1e3 if is_bowl else b.reserve[k]
        color=lerp([.71,.582,.304],[.078,.017,.002],clip(b.dispensed['soy_sauce']/27)) if is_bowl else colors[j]
        if is_bowl:
            add('sauceBowl',bowl(np.zeros(3),.064,.045)@tilt+p,[.573,.661,.681],.15,21,0,.41)
        else:
            cup=turn(np.zeros(3),[(0,-.007),(.017,-.007),(.023,-.004),(.0245,0),(.025,h-.002),(.026,h-.001),(.025,h+.0008),(r,h),(r,.002),(.021,0),(0,0)],64)
            add('ramekin_'+k,cup@tilt+p,[.78,.708,.623],.23,21)
        if amount>.0001:
            add('lot_'+k,contents(k,is_bowl,r,h,angle,amount)@tilt+p,color,.117 if k in ('sake','soy_sauce','sauce','vegetable_oil') else .43,21)
        packets=[(m,v) for name,m,v,vel,dest,radius in b.packets if name==k]
        if packets:
            dm=A([m for m,_ in packets])
            radius=(.75e-6*dm/(math.pi*flow.DENSITY[k]))**(1/3)
            pos=A([v for _,v in packets])
            if k in ('sake','soy_sauce','sauce','vegetable_oil'):
                add('stream_'+k,beads(pos,radius[:,None]*[.85,.85,1.39],10),colors[j],.087,21,0,.88)
            else:
                rng=np.random.default_rng(277+j)
                pts=pos[:,None,:]+rng.normal(size=(len(pos),9,3))*[.0018,.0022,.0017]
                add('stream_'+k,beads(pts.reshape(-1,3),np.repeat(radius/2.08,9)[:,None],6),colors[j],.37,21)
    for i,m in enumerate(b.puddle):
        if m<.001:continue
        x,shape,cs,sn,center,h,pigment=glaze_grid(i)
        radius=(m/1.12e6/(.00054*pi*.5))**.5
        rho=radius*x*shape
        add('reduction%d'%i,center+xyz(rho*cs,rho*sn*.79,h),pigment,.105,.6*b.plate+.4*b.T[i,0])
@lru_cache(None)
def steel():
    # A single offset tang keeps the handle up over the other ingredients
    # in both the edge-down and the broadside grip.
    u,v=grid(62,6)
    edge=xyz(.119*(u-.5),.0018*(v-.5),.00042*v+.011*(1-u)**24)
    blade=xyz(.119*(u-.5),.0009+.00036*v,.00042+.011*(1-u)**24+v*.036*(1-(1-u)**7))
    elbow=tube([.052,.001,.027],[.057,.035,.041],.003,.004)
    grip=tube([.057,.035,.041],[.164,.042,.044],.009,.0105,n=24)
    return dict(edge=edge,knife=blade,tang=elbow,knifeGrip=grip)

def blade_matrix(b):
    return rx(pi/2 if b.tag=='slit' else 0)@rz(b.yaw)

# Shallow pressed steel serving spoon. Both sides of the bowl and the
# rolled lip share the same section as the load contact in packing.py.
@lru_cache(None)
def spoon_steel():
    a=np.linspace(0,1,17)
    outer=[(.020*t,-.0029+.0034*t*t) for t in a]
    inner=[(.01955*t,-.00225+.00305*t*t) for t in a[::-1]]
    cup=turn([0,0,0],outer+inner,49)*[1,.6,1]
    neck=tube([.019,0,.0002],[.040,0,.003],.00145,.0021,16)
    handle=tube([.040,0,.003],[.14,.012,.083],.0021,.005,22)
    return dict(spoon=cup,spoonNeck=neck,spoonHandle=handle)
def spoon_matrix(b):
    yaw=-pi/2*smooth((b.u-.23)/.21) if b.tag=='pack' else 0.
    return rz(yaw)

@lru_cache(2)
def sieve_net(position):
    a=np.array(position)
    net=np.stack([tube(a+[x,-math.sqrt(.025**2-x*x),-.003],a+[x,math.sqrt(.025**2-x*x),-.003],.00024,n=5) for x in np.linspace(-.024,.024,20)])
    return net
def tools(add,b):
    for name,part in steel().items():
        colr,rough,metal={'edge':(METAL,.115,.94),'knife':(METAL,.235,.874),
            'tang':(METAL,.23,.85),'knifeGrip':([.055,.018,.007],.306,0.)}[name]
        add(name,b.p[KN]+part@blade_matrix(b),colr,rough,21,metal)
    for name,part in spoon_steel().items():
        add(name,b.p[SP]+part@spoon_matrix(b),METAL,.21,21,.82)
    a=b.p[SIEVE]
    add('sieveRim',turn(a,[(.025,-.004),(.026,.008),(.025,.009),(.024,.008),(.024,-.004)]),METAL,.2,21,.73)
    add('sieveHandle',tube(a+[.025,0,0],a+[.108,0,.018],.0023),METAL,.232,21,.8)
    net=sieve_net(tuple(a))
    add('mesh',net,METAL,.24,21,.7)
    if b.sifter_g>.0001:
        add('sift_charge',turn(a,[(.021,-.0028),(.018,-.002+b.sifter_g*.00097),(0,-.002+b.sifter_g*.0012)]),[.91,.871,.81],.47,21.)
    if b.tag=='dust' and 0<b.dose<.99999:
        rng=np.random.default_rng(87);t=(rng.random(142)+b.t*.18)%1
        add('powder',beads(a+xyz(rng.normal(0,.009,142),rng.normal(0,.008,142),-.003-.056*t*t),.00064,5),[.94,.927,.91],.558,21)
    if b.sticks.grip>=0:
        # Tip positions are the same as the two driven contacts. Angle the
        # handles clear of the rim until the grip rises enough for rolling.
        for n,tip in enumerate(b.sticks.tips):
            side=2*n-1
            u=clip((min(b.sticks.tips[:,2])-1.047)/.048)
            pitch=1.18-.98*u
            shaft=A([-cos(pitch),.047*side,sin(pitch)])
            if b.sticks.grip==SH:shaft[0]*=-1.
            end=tip+.183*shaft
            add('chop%d'%n,tube(tip,end,.00195,.0035,n=24),[.663,.416,.092],.231,21)
            add('chopTip%d'%n,beads(tip[None,:],.00195,12),[.44,.207,.036],.23,21)
            add('band%d'%n,tube(end,end+.006*shaft,.00352,n=22),[.141,.037,.009],.189,21)
            add('chopGrip%d'%n,tube(end+.006*shaft,end+.079*shaft,.00354,.004,n=26),[.659,.548,.38],.285,21)
def surfaces(b,static=False):
    data={}
    def add(k,p,c,r,T,metal=0,opacity=1):
        # At the loaded bearing plane compress the spongy outer skin rather
        # than exposing the solver's penalty penetration in the render mesh.
        if k.startswith(('skin','face','seeds','collar','dew','pocket','flour')):
            i=int(next(q for q in k if q.isdigit()))
            if b.soft[i]>.01 and b.support[i]>0:
                loc=b.p[i,:2]
                floor=PAN[2] if norm(loc-PAN[:2])<.137 else PL[2] if norm(loc-PL[:2])<.142 else B[2]
                h=p[...,2]-floor
                p[...,2]=floor+.000017+.00017*np.logaddexp(0.,(h-.000017)/.00017)
        shape=p.shape
        faces=quads(shape[:-1])
        colors=np.ascontiguousarray(np.broadcast_to(c,shape).reshape(-1,3),dtype=np.float32)
        data[k]=(np.ascontiguousarray(p.reshape(-1,3),dtype=np.float32),faces,colors,float(r),float(T),float(metal),float(opacity))
    if static:table(add)
    kitchen(add,b);tools(add,b);greens(add,b)
    for i in range(6):fruit(add,b,i);pork(add,b,i)
    return data
