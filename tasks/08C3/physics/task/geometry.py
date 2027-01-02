"""Metric material coordinates. Opposite faces of a new tear share the same map."""
import numpy as np
from math import pi
from functools import lru_cache
from scipy.ndimage import map_coordinates

@lru_cache(maxsize=24)
def texture(seed):
    return np.random.default_rng(803+int(seed)).standard_normal((39,43,37)).astype('f')

def noise(p,scale,seed):
    return map_coordinates(texture(seed),(p/np.array(scale)).T+17,order=1,mode='grid-wrap')



def boundary(kind, a, seed):
    u, v, w = a.T
    # A continuous warping field makes the two sides of each fracture match.
    warp = np.sin(7*u+2*v+seed)*np.sin(5*w+v)*np.cos(11*v-2*w)
    U = u + (1-u*u)*(.051 if kind == 'bread' else .004)*warp
    if kind=='bread':
        U+=(1-u*u)*(.024*noise(a,[.18,.36,.39],11)+.009*noise(a,[.065,.14,.13],16))
    V = v + (1-v*v)*.075*np.sin(9*u+4*w+seed)
    if kind=='bread':
        V+=(1-v*v)*.088*noise(a,[.17,.31,.45],19)
    W = w + (1-w*w)*.06*np.cos(8*v+2*u)
    if kind == 'bread':
        # Oblique fracture ridges run through the loaf. Both faces share
        # the deformation all the way to the intersection with the crust.
        U+=(1-u*u)*(.056*w*np.cos(6*u+1.7*v)+.023*v*np.sin(9*u))
        V+=(1-v*v)*(.103*w*np.sin(7*u+seed)+.044*noise(a,[.07,.23,.18],31))
        crust=noise(a,[.042,.101,.154],61)
        p=np.column_stack((.117*U*(1-.07*V**2),
              .042*V*(1-.24*U**4)*(1+.025*np.sin(12*U+seed)),
              .0205*W*(1-.38*U**4)*(1-.22*V**4)+.0020*(1+W)*np.sin(8*U+2*V)+.0016*noise(a,[.108,.29,.31],34)
              +.00078*crust+.00038*noise(a,[.013,.038,.061],62)))
        return p
    if kind == 'chicken':
        # Rounded ends of a single pectoral lobe. The diagonal fascia and
        # curved bundles continue across paired fracture grids.
        taper=(.82+.214*U-.31*U**4-.118*U**8)*(1+.032*np.sin(6*U+seed))
        wrinkles=noise(a,[.106,.054,.33],seed+111)
        folds=noise(a,[.054,.028,.16],seed+120)
        groove=np.exp(-((V-.57+.14*np.sin(5*U+seed))/.12)**2)
        flank=V**2+.72*W**2
        x=.072*U-.0088*U**9*flank+.0013*(1-U**2)*(V*np.sin(6*U+seed)+.56*W)
        y=.045*V*taper*(1-.167*W**4)+.0045*np.sin(2.6*U+seed)+.002*W*np.cos(6*U+seed)
        y+=V*(.00086*wrinkles+.00036*folds)+.00095*np.sin(U*12+3*W+seed)
        z=.015*W*(1-.56*U**6)*(1-.48*V**4)*(.87+.22*U)*(1-.127*groove)
        z+=.00165*(1+W)*np.cos(4*U-1.5*V+seed)+.00031*noise(a,[.13,.17,.38],seed+21)
        z+=w*(.00046*wrinkles+.00018*folds)+.00125*V*np.sin(6*U+seed)
        return np.c_[x,y,z]
    return np.column_stack((.057*U, .031*V*(.89+.11*U), .0175*W*(.90+.095*U)))


def piece(kind, cuts, seed):
    uvw0, uvw1 = map(np.asarray, cuts)
    center = boundary(kind, ((uvw0+uvw1)/2)[None,:], seed)[0]
    groups = {}
    for axis, side in [(i,j) for i in range(3) for j in (0,1)]:
        other = ((axis+1)%3, (axis+2)%3)
        resolution={'chicken':(29,117,51),'bread':(51,61,59)}.get(kind,(31,33,31))
        nu,nv=map(resolution.__getitem__,other)
        a,b = np.meshgrid(np.linspace(0,1,nu),np.linspace(0,1,nv),indexing='ij')
        s = np.zeros((a.size,3))
        s[:,axis]=side
        s[:,other[0]]=a.ravel()
        s[:,other[1]]=b.ravel()
        loc=uvw0+(uvw1-uvw0)*s
        p=boundary(kind,loc,seed)-center
        outer=abs(abs(loc[0,axis])-1)<1e-8
        region=('FaceB' if axis==2 and side==0 else 'FaceA') if outer else 'Inside'
        u,v,w=loc.T
        if kind=='bread':
            parent=p+center
            mottled=noise(parent,[.007,.005,.004],seed)
            crumb=noise(parent,[.0026,.0021,.0024],seed+6)
            fine=noise(parent,[.0012,.001,.00092],seed+80)
            cells=crumb+.41*fine+.32*mottled
            pores=np.clip((cells-(.73 if outer else .27))*1.97,0,1)
            # Open air cells have concave walls, a broken rim and a dark
            # floor, larger on the torn crumb. Keep all patch edges closed.
            rim=np.exp(-((cells-(.66 if outer else .18))/.17)**2)
            edge=np.minimum.reduce([a,1-a,b,1-b]).ravel()
            mask=np.clip(14*edge,0,1)
            relief=mask*((.00165 if outer else .0038)*pores-.00042*rim+.00048*fine)
            p[:,axis]+=(1-2*side)*relief
            base=np.array([.65,.32,.084]) if outer else np.array([.91,.76,.50])
            shade=np.clip(.99+.19*mottled+.10*fine+.16*rim,.55,1.34)*(1-(.61 if outer else .79)*pores)
        elif kind=='chicken':
            base=np.array([.73,.36,.31]) if outer else np.array([.62,.29,.26])
            # Bundles arch through the parent, with narrower secondary grain
            # and small interstitial channels shared across each exposed pair.
            a0=p+center
            x,y,z=a0.T
            field=np.c_[x,y-.12*x+.003*np.sin(90*z+30*x+seed),z+.22*y+.0009*np.sin(120*y+seed)]
            bundles=noise(field,[.028,.0021,.0052],seed+29)
            fibrils=noise(field,[.014,.00076,.0029],seed+39)
            seam=np.clip((bundles+.32*fibrils-.56)*1.3,0,1)
            # Fascicle boundaries curve into the slice. The deeper grooves
            # track the same parental coordinates on both opposing faces.
            muscle=np.c_[x,y+.32*z+.0017*np.sin(102*z+46*x+seed),z-.14*y]
            threads=noise(muscle,[.017,.00125,.009],seed+45)
            split=np.clip((threads+.36*fibrils-.47)*1.7,0,1)
            shade=.96+.11*bundles+.075*fibrils+.12*seam
            if not outer:
                envelope=np.sin(.5*np.pi*(v+1))*np.sin(.5*np.pi*(w+1))
                p[:,0]+=envelope**.56*(.00052*bundles+.00031*fibrils+.00063*threads-.00044*split)
                shade+=.13*threads-.33*split+.051*noise(a0,.00079,34+seed)
            else:shade+=.044*noise(a0,[.005,.002,.003],seed+18)
        else:
            base=np.array([.86,.64,.29])
            shade=.91+.07*np.sin(32*u+seed)*np.cos(15*v-8*w)
        col=np.clip(shade[:,None]*base,0,1)
        ids=np.arange(a.size).reshape(a.shape)
        f=np.stack([ids[:-1,:-1],ids[1:,:-1],ids[1:,1:],ids[:-1,1:]],-1).reshape(-1,4)
        if not side: f=f[:,::-1]
        groups.setdefault(region,[]).append((p,f,col))
    return center, {name:combine(parts) for name,parts in groups.items()}


def combine(parts):
    points,faces,colors=[],[],[]
    offset=0
    for p,f,c in parts:
        points.append(p); faces.append(f+offset); colors.append(c); offset+=len(p)
    return np.concatenate(points),np.concatenate(faces),np.concatenate(colors)


def leaf(k, count=16):
    rng=np.random.default_rng(4803+k)
    u,v=np.meshgrid(np.linspace(0,1,83),np.linspace(-1,1,59),indexing='ij')
    h=k/count;phi=k*2.399963;phase,a,b,c=rng.uniform(-pi,pi,4)
    length=.095+.029*(1-h)+rng.uniform(-.012,.012)
    # Stalk flare, different amounts of torn heel and broken outer edge,
    # a meandering keel and unequal widths either side of it.
    amp=np.clip((u+.12)*1.25,0,1)
    w=(.038+.009*(1-h)+.005*np.cos(phi))*np.sin(pi*(.105+.85*u))**(.40+.17*np.cos(a))
    w*=1+.18*v*np.sin(5*u+b)+.075*np.sin(11*u+c)
    edge=np.abs(v)**2.5
    rag=noise(np.c_[u.ravel(),v.ravel(),np.full(u.size,h)],[.026,.064,.3],70+k).reshape(u.shape)
    frill=.089*np.sin((24+3*a)*u+3*v+c)+.052*np.sin(59*u-4*v+b)+.047*rag
    y=w*v*(1+edge*frill)+.006*np.sin(4*u+phase)*u
    x=length*u+.005*np.sin(b)*v*u+.0027*rag*(edge*.44+u**8+(1-u)**10)-.005*edge*u**7
    # Curled margins and raised secondary veins fan out of a broad pale rib.
    rib=np.exp(-(v/(.095+.14*(1-u)))**2)*(1-u)**.69
    branch=(21+1.25*a)*u-(4.8+.68*c)*abs(v)**1.44+1.28*np.sin(6*u+b)+v*np.cos(a)+.17*rag
    vein=np.exp(-18*np.sin(branch)**2)*(1-abs(v))**.6
    z=(.004+.014*h)*u**2+(.010+.005*np.sin(c))*v**2*np.sin(pi*u)
    z+=.008*v*np.sin(5*u+phase)+.005*u*np.sin(9*u+b)+.0028*rib+.00083*vein
    z+=amp*(.0036*np.cos(30*u+3*v+b)*edge+.0011*rag*(.32+edge)+.0014*np.sin(13*v+16*u+a))
    p=np.c_[x.ravel(),y.ravel(),z.ravel()]
    chl=np.clip(.42*h+.52*(1-u)+.11*np.sin(phi)+.08*rag,0,1)
    leaf_green=np.array([.067,.285,.019])+(np.array([.53,.695,.158])-[.067,.285,.019])*chl[...,None]
    shade=.96+.09*rag+.08*np.sin(14*v+10*u+b)
    c=(leaf_green*shade[...,None]).reshape(-1,3)
    pale=np.clip(.86*rib+.26*vein+.08*(1-u),0,1).reshape(-1,1)
    c=c*(1-pale)+[.86,.89,.54]*pale
    ids=np.arange(u.size).reshape(u.shape)
    f=np.stack([ids[:-1,:-1],ids[1:,:-1],ids[1:,1:],ids[:-1,1:]],-1).reshape(-1,4)
    # Natural head fan: layers share the stem; leaves grow outward and upward.
    tilt=.04+.58*h
    x0=p[:,0]*np.cos(tilt)-p[:,2]*np.sin(tilt)
    z0=p[:,0]*np.sin(tilt)+p[:,2]*np.cos(tilt)
    angle=.63*np.sin(phi)
    p=np.column_stack((x0*np.cos(angle)-p[:,1]*np.sin(angle),x0*np.sin(angle)+p[:,1]*np.cos(angle),z0))
    p+=np.array([0,.006*np.sin(phi),.001*k])
    mid=(p.max(0)+p.min(0))/2
    return mid,{'Blade':(p-mid,f,np.clip(c,0,1))}


def spindle(length,width,height,color,seed,fish=False):
    s,t=np.meshgrid(np.linspace(-1,1,23),np.linspace(0,2*pi,21),indexing='ij')
    r=np.sqrt(np.maximum(.0004,1-s*s))
    p=np.column_stack(((length/2*s).ravel(),(width/2*r*np.cos(t)+(.0015 if fish else .0004)*np.sin(4*s+seed)).ravel(),
                       (height/2*r*np.sin(t)*(1+.055*np.sin(6*s+3*t+seed))).ravel()))
    v=.91+.07*np.sin(18*s+2*t+seed)+.035*np.cos(31*t+seed)
    c=v.ravel()[:,None]*np.array(color)
    ids=np.arange(s.size).reshape(s.shape)
    f=np.stack([ids[:-1,:-1],ids[:-1,1:],ids[1:,1:],ids[1:,:-1]],-1).reshape(-1,4)
    return {'Skin':(p,f,c)}
