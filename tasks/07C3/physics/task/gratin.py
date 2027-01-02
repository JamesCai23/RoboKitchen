"""Melt surface in toast coordinates. Distances in metres, temperature in Celsius."""
from functools import lru_cache
import numpy as np


def unit_interval(a):
    return np.clip(a, 0., 1.)


def noise(rng, x, y, step):
    """Smooth scalar variation fixed to the curd, independent of time and camera."""
    values = rng.normal(size=(int(.14/step)+3, int(.09/step)+3))
    u, v = (x+.045)/step, (y+.07)/step
    i, j = u.astype(int), v.astype(int)
    a, b = u-i, v-j
    a, b = a*a*(3-2*a), b*b*(3-2*b)
    return ((1-b)*((1-a)*values[j,i]+a*values[j,i+1])
            + b*((1-a)*values[j+1,i]+a*values[j+1,i+1]))


@lru_cache(maxsize=8)
def curd_map(j, curls):
    # Follow the torn edge for topology only. All material fields use
    # Cartesian distances from impacts, independently of mesh azimuth.
    rng = np.random.default_rng(510703+j)
    angle = np.arange(200)*2*np.pi/200
    radius = np.linspace(.0001,1,65)[:,None]
    x = .0215*radius*np.cos(angle)
    y = (.046+.002*np.sin(j))*radius*np.sin(angle)
    weight = np.zeros(x.shape+(12,))
    for a,b,turn,cell,mass in curls:
        c,s = np.cos(turn),np.sin(turn)
        along = (x-a)*c+(y-b)*s
        across = (y-b)*c-(x-a)*s
        influence = np.exp(-.5*((along/.009)**2+(across/.0058)**2))
        weight[...,int(cell)] += mass*influence
    amount = weight.sum(-1)
    weight /= np.maximum(amount[...,None],1e-20)
    density = amount / amount.mean()
    fold = noise(rng,x,y,.0045)
    grain = noise(rng,x,y,.00115)
    pool = noise(rng,x,y,.009)
    # Trapped pockets of different sizes, including ruptured skins and
    # smaller satellite bubbles. The solver determines when these expand.
    dome, lip, vent = (np.zeros_like(x) for _ in range(3))
    for k in range(85):
        a,b,_,_,_ = curls[rng.integers(len(curls))]
        a,b = a+rng.normal()*.005, b+rng.normal()*.009
        width = .0008+.0033*rng.random()**2
        d2 = ((x-a)/width)**2 + ((y-b)/(width*rng.uniform(.77,1.47)))**2
        d2 *= np.maximum(.6,1+.095*grain+.10*fold)
        height = min(.0028,.69*width)
        wall = np.exp(-4.5*(d2-.78)**2)
        lip = np.maximum(lip,wall)
        if rng.random()<.32:
            vent = np.maximum(vent,np.exp(-2.1*d2))
        else:
            dome = np.maximum(dome, height*np.maximum(0,1-d2)**1.45)
    return radius, angle, weight, density, fold, grain, pool, dome, lip, vent


def reference_surface(s, j, x, y, h, t):
    r,angle,weight,density,fold,grain,pool,dome,lip,vent = curd_map(j,tuple(s.curls[j]))
    # Continuous local fields from the same deposited masses that receive
    # radiation, latent heat and conduction in Cook.gratin.
    melt = weight @ s.melt[j]
    dose = weight @ s.brown[j]
    temp = weight @ s.top[j]
    mean_dose = s.brown[j] @ s.cheese[j] / s.cheese[j].sum()
    exposure = .72*dose+.28*mean_dose
    gas = melt * unit_interval((temp-83)/43 + exposure)
    dry = unit_interval(3*exposure + .32*gas)
    # Map the pool onto the actual torn outline, including the tipped ends.
    # The outermost curd thins and flows over the crust at local low points.
    span=np.clip(.59+.316*melt[-1]+.027*fold[-1]+.042*pool[-1]+.03*(density[-1]-1),.54,.995)
    # Along each ray extend monotonically out to this perimeter. Interior
    # irregularities vary in thickness without folding triangles under.
    radial=r*span
    a = angle%(2*np.pi) * len(t)/(2*np.pi)
    lo = a.astype(int)%len(t)
    hi = (lo+1)%len(t)
    f = a-np.floor(a)
    xx = radial*((1-f)*x[-1,lo]+f*x[-1,hi])
    yy = radial*((1-f)*y[-1,lo]+f*y[-1,hi])
    # Attenuate sub-millimetre crumb roughness through the thicker centre.
    index = radial*(len(h)-1)
    k = index.astype(int)
    g = index-k
    bed = ((1-f)*((1-g)*h[k,lo]+g*h[k+1,lo])
           + f*((1-g)*h[k,hi]+g*h[k+1,hi]))
    bed += (.15+.85*r**7-1)*(bed-h.mean())
    thickness = (1-r**7)*np.clip(.88+.12*density+.055*fold+.034*pool,.60,1.38)
    # Conserve melt volume (1.07 g/mL). Pocket height is gas, not curd.
    dx,dy = np.gradient(xx),np.gradient(yy)
    area = np.abs(dx[1]*dy[0]-dx[0]*dy[1])
    target = s.cheese[j] @ s.melt[j] * 1e-6/1.07
    height = thickness*melt
    height *= target / max(1.e-12, (height*area).sum())
    relief = gas*(dome+.00049*lip-.00127*vent+.00013*grain)
    zz = bed+np.maximum(.00008,height+relief*(1-r**9))
    # Thin curd at the margin and exposed bubble skins dry first. Folded
    # seams retain fat and reflect the kitchen lights at a lower roughness.
    edge = unit_interval((r-.64+.05*pool+.054*fold+.017*grain)*3.1)
    skin = .25*lip+.46*vent+128*dome
    activity = np.maximum(0,.41+.24*fold+.10*grain+.22*pool+.94*skin+1.26*edge)
    toast = 1-np.exp(-3.05*exposure*activity)
    cream = np.array([1.,.862,.51])
    gold = np.array([.965,.465,.064])
    amber = np.array([.44,.102,.011])
    cooked = unit_interval((toast-.09)*2.14)[...,None]
    col = cream+(gold-cream)*cooked
    col += (amber-col)*unit_interval((toast-.45)*2.38)[...,None]
    col *= np.clip(1+.037*grain+.045*fold-.13*vent,.58,1.14)[...,None]
    gloss = np.clip(.128+.036*fold-.022*pool+.042*grain+.24*toast+.075*(1-dry),.085,.49)
    return np.stack((xx,yy,zz),-1),col,temp,gloss

@lru_cache(maxsize=16)
def sample_angles(na,nx):
    a=np.arange(na)*2*np.pi/na
    g=a%(2*np.pi)*nx/(2*np.pi)
    return g.astype(np.int32)%nx,g-np.floor(g)

def pool_surface(s,j,x,y,h,t):
    from .sensor import native_arrays
    r,a,w,d,f,g,p,u,l,v=curd_map(j,tuple(s.curls[j]))
    nr,na=d.shape
    assert w.shape==(nr,na,12) and h.shape==x.shape==y.shape and h.shape[1]==len(t)
    lo,fraction=sample_angles(na,len(t))
    params=np.array([s.brown[j]@s.cheese[j]/s.cheese[j].sum(),h.mean(),s.cheese[j]@s.melt[j]*1.e-6/1.07])
    pos=np.empty((nr,na,3),'d');color=np.empty_like(pos)
    temp=np.empty_like(d);gloss=np.empty_like(d)
    src=(r,w,d,f,g,p,u,l,v,s.melt[j],s.brown[j],s.top[j],x[-1],y[-1],h)
    data=tuple(np.ascontiguousarray(q,dtype='d') for q in src)+(lo,fraction,params,pos,color,temp,gloss)
    assert len(data)==22 and all(q.flags.c_contiguous for q in data)
    native_arrays().curd_native(nr,na,len(t),len(h),*[q.ctypes.data for q in data])
    return pos,color,temp,gloss
