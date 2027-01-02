"""Session-layer surfaces in the original material coordinates, before attachment."""
from .art import *
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from functools import lru_cache

# Asymmetric deep spoon with a turned-up shank. The collision grip is rebuilt
# from the same centre line. The compliant bowl is handled by Fruit.web.
RX,RY=.033,.029
NECK=np.array([[32,0,21],[33.5,0,25],[34,0,33],[35,0,41],[37,0,48],
               [41,0,54],[47,0,58],[56,0,61],[71,0,63],[89,0,65],
               [133,0,69],[158,0,70],[170,0,70],[175,0,70],[177,0,70]])*.001
RADII=np.array([2.7,3,3.1,3.1,3.3,3.6,3.9,4.2,4.7,5.8,8,9.7,9.2,6.7,.15])*.001
def bottom(x,y):
    a=x/RX; b=y/RY
    return .00020+(.0161+.0051*a)*(a*a+b*b)
def spoon():
    t=np.linspace(0,2*pi,87)
    u=np.linspace(.0001,1.,30)[:,None]
    x=RX*u*np.cos(t);y=RY*u*np.sin(t)
    p=np.stack([x,y,bottom(x,y)],-1)
    steel=[.435,.467,.505]
    return union([patch(p,steel,.22,True),patch(p+.00065*Z,steel,.19),
         vein(p[-1]+.00032*Z,.00071,steel,.16,12),
         vein(NECK,RADII,steel,.217,27,.68)])

# A fixed 3-D field on the parent fruit, sampled by both sides of every
# boundary. Same outline, centre of mass and structural rind as the stock.
@lru_cache(None)
def noise(seed):
    return np.random.default_rng(seed).normal(size=(53,53,53))
def field(p,scale,seed=618):
    return map_coordinates(noise(seed),np.moveaxis(p/scale,-1,0),order=1,mode='grid-wrap')
def cork(t,u,i):
    # Low, irregular, conical cork spots (radius 0.6 to 2.2 mm). Fade
    # against all panel borders so the paired silhouettes remain watertight.
    rng=np.random.default_rng(150+i)
    fade=np.sin(pi*(t-t[0])/(t[-1]-t[0]))*np.cos(u)
    bumps=np.zeros_like(fade)
    for _ in range(rng.integers(24,54)):
        du=u-rng.uniform(-1.26,1.31)
        dt=t-rng.uniform(t[0,0],t[-1,0])
        radius=rng.uniform(.008,.028)
        d=np.hypot(dt*np.cos(u),du*rng.uniform(.42,1.2))
        bumps+=np.maximum(0.,1-d/radius)*rng.uniform(.45,1.3)
    return np.minimum(1.,bumps*np.maximum(fade,0.)**.45)

def tissue(i):
    a,b=THETA[i:i+2]
    u=np.linspace(-pi/2,pi/2,173)
    t=np.linspace(a,b,46)[:,None]
    out={}
    for outer,key in [(1.,'skin'),(0.,'cavity')]:
        p=surface(t,u,outer)
        fine=field(p,.00132)
        mid=field(p,[.0033,.0071,.0033],179)
        broad=field(p,.0193,91)
        radial=np.stack([np.sin(t)*np.cos(u),np.broadcast_to(np.sin(u),p.shape[:2]),-np.cos(t)*np.cos(u)],2)
        if outer:
            # Broken vertical stripes, cork and scattered tapering olive flecks.
            phase=11*t+.174*np.sin(4*u)+.48*np.sin(3*t+.53*u)+.145*mid
            mottled=np.clip((.58*mid+.29*fine+.62*broad+.48*np.cos(phase)-.35)*1.3,0,1)
            scale=.68+.2*broad+.19*mid+.088*fine
            scab=np.clip((fine+.37*mid-1.03)*2.8,0,1)
            raised=cork(t,u,i)
            scab=np.maximum(scab,raised)
            c=scale[...,None]*[.028,.106,.031]+mottled[...,None]*[.128,.196,.042]+scab[...,None]*[.235,.204,.066]
            g=.394+.049*mid+.047*fine+.06*scab
            lift=.00016*mid+.00009*fine+.00023*scab+.00057*raised
        else:
            # Torn pits, ridges following the interior grain.
            fibre=field(p,[.00085,.005,.001],72)
            ridges=np.maximum(0.,.56*fibre+.38*mid+.3*broad)
            c=(.79+.091*broad+.08*mid+.09*fine)[...,None]*[.867,.184,.008]+ridges[...,None]*[.16,.132,.025]
            g=.24+.042*fine+.037*mid
            lift=.00048*mid+.00031*fine-.00086*ridges
        p+=radial*(np.cos(u)*np.cos(t)*lift)[...,None]
        out[key]=patch(p,c.clip(.004,1),g.clip(.14,.61),bool(outer))
    v=np.r_[np.linspace(0.,.899,47),.915,.922,.935,.941,.956,.965,.972,.982,.99,1.][:,None]
    for key,t0 in [('left',a),('right',b)]:
        p=surface(t0,u,v)
        coarse=field(p,.0149)
        fine=field(p,.0013,237)
        grain=field(np.stack([.048*u+0*v,.011*v+u*0,np.zeros_like(p[:,:,0])+t0*.054],2),.0027)
        band=np.clip((v-.932+.008*grain)*41,0,1)
        gold=np.exp(-((v-.86-.027*coarse)/.095)**2)
        c=(.81+.063*coarse+.047*fine+.054*grain)[...,None]*[1.,.309,.019]
        c+=((v-.33)*.14+.045*grain+.021*fine)[...,None]*[.34,1.,.29]
        c+=gold[...,None]*[.039,.137,.064]
        c=c*(1-band[...,None])+band[...,None]*(.93+.33*fine+.21*coarse)[...,None]*[.032,.109,.031]
        g=.26+.024*grain+.047*fine+.18*band
        # Paired irregular relief is zero at both cavity and skin interfaces.
        h=np.sin(pi*v)*np.cos(u)*(.000115*grain+.000086*fine+.000137*coarse)
        p+=h[...,None]*[np.cos(t0),0,np.sin(t0)]
        out[key]=patch(p,c.clip(.004,1),g.clip(.15,.61),key=='right')
    return out

def pip(rng):
    s=np.linspace(-1,1,23)[:,None];a=np.linspace(0,2*pi,25)[None,:]
    taper=rng.uniform(.19,.44)
    r=np.sqrt(np.maximum(1.e-6,1-s*s))*(1-taper*s)
    # Raised rim follows the tapered testa. The hilum is at the pointed end.
    rim=np.exp(-(np.cos(a)*4.6)**2)
    v=np.stack([rng.uniform(.0047,.0067)*s+.00019*r*np.cos(a),
        rng.uniform(.00234,.00335)*r*np.sin(a)+rng.uniform(-.00061,.00057)*s*s,
        (.00102+.00057*rim)*r*np.cos(a)+rng.uniform(-.00037,.00041)*s*s],2)
    coat=rng.uniform(.64,.94)-.25*rim-.26*np.maximum(0.,(s-.71)/.29)+.041*np.sin(9*s+np.sin(a))
    c=coat[...,None]*[.944,rng.uniform(.698,.815),rng.uniform(.348,.511)]
    return patch(v,c,.245+.115*rim)
@lru_cache(None)
def web():
    rng=np.random.default_rng(35027)
    a=np.linspace(0,2*pi,72);u=np.linspace(-1.,1.,41)[:,None]
    r=np.sqrt(np.maximum(.00001,1.-u*u))*(1+.084*np.cos(5*a)*np.sin(9*u)+.093*np.sin(4*a-6*u))
    p=np.stack([.026*r*np.cos(a),.022*r*np.sin(a),.0103*u+0*a],2)
    p[...,2]+=.00185*field(p,.0059)*r
    parts=[patch(p,(.84+.14*field(p,.004))[...,None]*[.947,.186,.014],.216,True)]
    threads=[];tips=[]
    for j in range(38):
        t=j*2.399+rng.normal(0,.114)
        d=np.clip(np.sqrt((j+.14)/38)+rng.normal(0,.046),.05,1)
        x=.027*d*np.cos(t);y=.023*d*np.sin(t)
        z=.0122-.008*d*d+rng.uniform(-.0016,.002)+.0014*np.sin(3*t+d)
        A=rot((t+rng.normal(0,.71))*Z)@rot(rng.uniform(-.75,.68)*X)@rot(rng.uniform(-.32,.47)*Y)
        parts.append(affine(pip(rng),A,[x,y,z]))
        tips.append(np.array([x,y,z])+A[:,0]*.0048)
    # A few thick, damp branching ropes and fine broken strands, each attached
    # to the core or a seed. No constant-radius nest around the seeds.
    for j in range(119):
        i=rng.integers(len(tips));start=tips[i]
        a=np.arctan2(start[1],start[0])
        t=np.linspace(0.,1.,24)
        end=a+rng.normal(.34,.96)
        d=rng.uniform(.58,1.)
        dst=np.array([.029*d*np.cos(end),.025*d*np.sin(end),rng.uniform(-.002,.008)])
        bow=.0033+rng.uniform(0,.009)
        mid=dst+[bow*np.cos(a),bow*np.sin(a),rng.uniform(-.005,.014)]
        path=(1-t[:,None])**2*start+2*(t*(1-t))[:,None]*mid+t[:,None]**2*dst
        path+=np.sin(pi*t)[:,None]*np.sin(t[:,None]*[17.,11.,15.]+j)*[.0015,.0012,.0017]
        r=rng.uniform(.00022,.00071)*(1.96 if j%7==0 else 1.)
        width=r*(.22+np.sin(pi*t)**.55)*(.93+.17*np.sin(15*t+j))
        col=[rng.uniform(.69,.99),rng.uniform(.126,.365),rng.uniform(.008,.029)]
        threads.append(vein(path,width,col,rng.uniform(.16,.29),8,rng.uniform(.5,1.)))
    return dict(placenta=union(parts),threads=union(threads))

def install(stage):
    data=json.loads((WORK/'body.json').read_text())
    for i,k in enumerate(NAMES):
        cm=np.array(data[k]['centre'])
        for name,m in tissue(i).items():
            mesh=graphic(stage,PATH+'/'+k+'/'+name,affine(m,v=-cm))
            # The asset layer hides the inner faces. Author closed wedges in
            # the session BEFORE the Fabric delegate discovers these meshes.
            # Each pair has the same boundary in parent material space.
            # The bonds and occlusion keep it internal until physically opened.
            if name in ('left','right'):
                mesh.CreateVisibilityAttr().Set(UsdGeom.Tokens.inherited)
                if mesh.ComputeVisibility()!=UsdGeom.Tokens.inherited:
                    raise RuntimeError(('Missing material face', k, name))
    for name,m in web().items():graphic(stage,PATH+'/seed_web/'+name,m)
    graphic(stage,PATH+'/scoop/sterling',spoon(),'Alloy')
    # Piecewise convex shank, retaining the coupled compliant lip solver.
    for j,(lo,hi) in enumerate(((0,5),(4,9),(8,15))):
        collider(stage,PATH+'/scoop/hull'+str(j),vein(NECK[lo:hi],RADII[lo:hi],[1,1,1],sides=12,flat=.68)[0])

@lru_cache(None)
def pickup_clearance():
    # A sphere chain covers each segment of the rendered, tapered shank.
    # Bound the distance to any triangle by the nearest vertex less its
    # longest edge. Solve against all joined wedges, including both open lips.
    centres=[];radii=[]
    for p,q,r,s in zip(NECK,NECK[1:],RADII,RADII[1:]):
        n=int(np.ceil(np.linalg.norm(q-p)/.0008))
        centres.extend(np.linspace(p,q,n+1))
        radii.extend(np.linspace(r,s,n+1)+(.5/n)*(np.linalg.norm(q-p)+abs(r-s)))
    clouds=[];edge=0.
    for i in range(12):
        for k,(p,f,*_) in tissue(i).items():
            if (k=='left' and i!=0) or (k=='right' and i!=11):continue
            clouds.append(p)
            for j in range(3):
                edge=max(edge,np.linalg.norm(p[f[:,j]]-p[f[:,j-1]],axis=1).max())
    return cKDTree(np.vstack(clouds)),np.array(centres),np.array(radii),edge

def shank_margin(h):
    tree,centres,radii,edge=pickup_clearance()
    p=centres@h.A['scoop'].T+(h.x['scoop']-C)
    # Subtract a rigid motion bound for each wedge out to the maximum radius.
    if hasattr(h,'batch'):
        x,A=h.state[0][:12],h.state[1][:12]
        delta=x-(A@h.batch.centres[:,:,None])[:,:,0]-C
        motion=np.max(np.linalg.norm(delta,axis=1)+.09*np.linalg.norm(A-I,axis=(1,2)))
    else:
        motion=max(np.linalg.norm(h.x[k]-h.A[k]@h.cm[k]-C)+.09*np.linalg.norm(h.A[k]-I)
                   for k in NAMES)
    keep=(p[:,2]<.030)&(np.abs(p[:,0])<.111)&(np.abs(p[:,1])<.103)
    if not keep.any():return .018-motion
    d=tree.query(p[keep],distance_upper_bound=.030)[0]
    return (np.minimum(d,.030)-radii[keep]).min()-edge-motion

@lru_cache(None)
def probes():
    # Coarsen the actual central pulp and testa surfaces into contact sites.
    p=web()['placenta'][0]
    return p[(p[:,2]>.006)&(np.linalg.norm(p[:,:2],axis=1)<.020)][::9].copy()

def on_spoon(h,p):
    return p@(h.A['seed_web'].T@h.A['scoop'])+(h.x['seed_web']-h.x['scoop'])@h.A['scoop']

def overtravel(h):
    q=on_spoon(h,probes())
    x,y,z=q.T
    gap=z-bottom(x,y)
    valid=(x/RX)**2+(y/RY)**2<1.
    return max(0.,gap[valid].max(initial=0.))

def web_shape(h):
    # Compress the seed mat against the same metal surface as the spring.
    # Move points in the local material frame only, retaining all body poses.
    for name,(p,f,*_) in web().items():
        if h.f.seat_force>0:
            x,y,z=on_spoon(h,p).T
            dz=np.maximum(0.,z-bottom(x,y)+.00024)
            dz*=np.clip((1.06-(x/RX)**2-(y/RY)**2)*12,0,1)
            p=p-dz[:,None]*(h.A['seed_web'].T@h.A['scoop'][:,2])
        mesh=UsdGeom.Mesh.Get(h.stage,PATH+'/seed_web/'+name)
        mesh.GetPointsAttr().Set(arr(p))
        mesh.GetNormalsAttr().Set(arr(normals(p,f)))

@lru_cache(None)
def scrape_edge():
    a=np.linspace(.5*pi,1.5*pi,41)
    x=RX*np.cos(a);y=RY*np.sin(a)
    return np.stack([x,y,bottom(x,y)+.00032],1)
