"""04E. Geometry in metres in each parent fruit's material frame."""
import numpy as np

TAU=2*np.pi
COLORS=('red','yellow')
BOARD=np.array([1.846,-.493,.937])
PLATES=np.array([[1.755,-.218,.927],[2.036,-.218,.927]])
BOWL=np.array([2.163,-.500,.927])
PARK=np.array([1.85,-.605,1.09])
ROOT='/World/Prep04E'
ROOM_K=294.65
H=1/240
RIB_ANGLES=(4.18,4.97,5.61)
CORE_ORIGIN=np.array([-.014,.021,0.])
SEEDS=(19,22)
# The lowest vertices of the Japanese knife study are at local y = -0.99 mm.
# Its +90 degree mount maps this to +x. Stations are (local x, local z).
EDGE_X=.00099
PROFILE=np.array([[18.31,-37.50],[23.12,-37.33],[32.32,-36.97],[38.57,-36.68],
 [45.57,-36.29],[53.06,-35.79],[60.81,-35.21],[68.58,-34.56],[76.15,-33.86],
 [83.32,-33.14],[90.11,-32.40],[96.55,-31.63],[102.71,-30.85],[108.63,-30.05],
 [114.37,-29.23],[119.99,-28.39],[125.55,-27.52],[131.09,-26.61],[136.5,-25.70],
 [141.66,-24.77],[146.45,-23.86],[150.79,-22.97],[158.37,-21.20],[165.17,-19.35],
 [174.71,-16.35],[183.82,-13.03],[190.03,-10.38],[199.24,-5.84]])*.001

def angle(c,k):
    u=k*TAU/8
    return u+.043*np.sin(u)*np.cos(3*u+.8*c)

def wall(c,a,t,layer):
    a,t=np.broadcast_arrays(a,t)
    shoulder=np.sin(np.pi*t).clip(0)**.46
    lobe=np.cos((4-c)*a+.24*np.sin(a+3*t)+c*.8)
    scallop=1+.092*lobe+.026*np.cos(3*a-1.3*t)+.015*np.sin(7*a+2*t)
    r=(.00010+.0059*t**6+(.0425+.002*c)*shoulder*(.93+.15*t))*scallop
    y=(.092-.006*c)*(t-.5)+(.007*np.exp(-((t-.91)/.09)**2)
        -.0065*np.exp(-((t-.09)/.08)**2))*(.62+.38*lobe)
    thickness=.0051+.00065*lobe+.0005*np.sin(a+t*4)
    r-=layer*thickness*shoulder
    y+=layer*thickness*np.cos(np.pi*t)
    # Slight surface relief tied to the meridian, shared by both lips of a cut.
    r+=.00011*np.sin(19*a+7*t)*np.cos(24*t+c)*shoulder
    return np.stack((r*np.sin(a),y,r*np.cos(a)),axis=-1)

def grid(n,m):
    i,j=np.indices((n-1,m-1))
    k=i*m+j
    return np.stack((k,k+1,k+1+m,k+m),axis=-1).reshape(-1,4)

# Mechanical support under the broadest basal lobe. Keep other stations clear
# when rolling, using the bounded spring fixtures and the real board collider.
def start_centre(c):
    bottom=min(wall(c,a,t,0)[...,2].min() for a,t in
               [np.meshgrid(np.linspace(angle(c,k),angle(c,k+1),21),np.linspace(0,1,73)) for k in range(8)])
    return [1.736+.222*c,-.493,BOARD[2]-bottom+.00003]
CENTRES=np.array([start_centre(c) for c in range(2)])

# Densify both poles where radius changes fastest. Retain the original
# material stations for mass, body frames and the PhysX support hulls.
LATHE_T=.5-.5*np.cos(np.linspace(0,np.pi,145))
RIM_D=np.array([0,.04,.10,.19,.29,.39,.50,.62,.74,.84,.92,.97,1.])

def shell(c,k):
    a=np.linspace(angle(c,k),angle(c,k+1),21)
    t=np.linspace(0,1,73)
    aa,tt=np.meshgrid(a,t,indexing='ij')
    outer,inner=[wall(c,aa,tt,v) for v in (0,1)]
    centre=(outer+inner).mean(axis=(0,1))*.5
    # Keep the trace across both sides of a cut identical. Relief is in
    # material coordinates and tapers to zero at the two lips.
    az=np.linspace(a[0],a[-1],33)
    aa,tt=np.meshgrid(az,LATHE_T,indexing='ij')
    skin=wall(c,aa,tt,0)
    lining=wall(c,aa,tt,1)
    flute=(.00008*np.sin(39*aa+7*tt+.6*np.cos(14*tt))+
           .00006*np.sin(61*aa-8*tt+c))*np.sin(np.pi*tt)**2
    flute*=np.sin(np.linspace(0,np.pi,len(az)))[:,None]**2
    lining[...,0]+=flute*np.sin(aa)
    lining[...,2]+=flute*np.cos(aa)
    layers=[('skin',skin),('flesh',lining[:,::-1])]
    for i in (0,-1):
        d=RIM_D[:,None,None]
        p=(1-d)*skin[i]+d*lining[i]
        v=np.array([np.cos(a[i]),0,-np.sin(a[i])])
        ripple=.000018*np.sin(43*LATHE_T+7*a[i]+c)*np.sin(np.pi*LATHE_T)
        p+=v*ripple[:,None]*np.sin(np.pi*d)
        layers.append(('cut',p if i==0 else p[::-1]))
    for j in (0,-1):
        layers.append(('cut',np.stack([skin[:,j],lining[:,j]])))
    visual=[(name,g.reshape(-1,3)-centre,grid(*g.shape[:2])) for name,g in layers]
    # Inset convex supports stay inside their own angular wedges, including
    # where the wedges converge near the stem. Keep external native contacts.
    hulls=[]
    for lo,hi in [(.017,.10),(.10,.24),(.24,.38),(.38,.52),(.52,.66),(.66,.80),(.80,.92),(.92,.982)]:
        az,ax=np.meshgrid(np.linspace(a[0]+.036,a[-1]-.036,6),np.linspace(lo,hi,6))
        pts=np.concatenate([wall(c,az,ax,v).reshape(-1,3) for v in (0,.92)])-centre
        hulls.append(pts)
    mid=(outer+inner)*.5
    cross=np.cross(mid[1:,:-1]-mid[:-1,:-1],mid[:-1,1:]-mid[:-1,:-1])
    mass=997*np.abs((cross*(outer-inner)[:-1,:-1]).sum(axis=2)).sum()
    segments=np.diff(mid[len(a)//2],axis=0)
    seg=segments/np.maximum(np.linalg.norm(segments,axis=1,keepdims=True),1e-12)
    bend=np.rad2deg(np.arccos(np.clip(np.dot(seg[12],seg[-13]),-1,1)))
    return centre,visual,hulls,mass,float(bend),float(np.linalg.norm(outer-inner,axis=2).max()*1000)

def tube(centres,radii,profile=None,n=16):
    v=np.asarray(centres)
    d=np.gradient(v,axis=0)
    d/=np.linalg.norm(d,axis=1)[:,None]
    ref=np.eye(3)[np.argmin(abs(d[len(d)//2]))]
    e=np.cross(d,ref)
    e/=np.linalg.norm(e,axis=1)[:,None]
    f=np.cross(d,e)
    a=np.linspace(0,TAU,n+1)
    shape=1 if profile is None else profile(a)
    p=v[:,None,:]+np.asarray(radii)[:,None,None]*shape*(np.cos(a)[None,:,None]*e[:,None,:]+np.sin(a)[None,:,None]*f[:,None,:])
    return p.reshape(-1,3),grid(*p.shape[:2])

def pith_axis(y,c):
    f=np.clip((y-.022)/.020,0,1)
    return np.stack((-.015+.0116*f**3.1*(4.1-3.1*f),y,.00085*np.sin(119*y+c)*(1-f)),axis=-1)

def pith_radius(y,theta,c):
    u=(y+.006)/.048
    flutes=.085*np.cos(5*theta+3*u+c)+.021*np.sin(14*theta-4*u)+.012*np.cos(9*theta+31*u)
    return .00035+.0113*np.maximum(0,np.sin(np.pi*u))**.75*(1+flutes)

def core(c):
    rng=np.random.default_rng(404+c)
    u=np.linspace(0,1,41)
    y=-.006+.048*u
    axis=pith_axis(y,c)
    a=np.linspace(0,TAU,81)
    r=pith_radius(y[:,None],a[None,:],c)
    p=axis[:,None,:]+r[...,None]*np.stack((np.sin(a),a*0,np.cos(a)),axis=-1)
    parts=[('pith',p.reshape(-1,3),grid(*p.shape[:2]))]
    # The peduncle enters the socket beside the plane of the opening blade.
    stalk=np.stack((-.0034-.011*u**1.8,.040+(.036-.003*c)*u,.0028*u*np.sin(3*u+c)),axis=1)
    rad=.00157+.0018*u+.0019*np.exp(-((u-.56)/.2)**2)
    rad[-1]=.00003
    parts.append(('stem',*tube(stalk,rad,lambda a:(1+.095*np.sin(7*a))[None,:,None],28)))
    for j,a in enumerate(RIB_ANGLES):
        target=wall(c,a,.68,1)
        rib=(1-u[:,None])*axis[22]+u[:,None]*target
        rib[:,1]+=(.008+.002*np.sin(j+c))*np.sin(np.pi*u)
        rib[:,2]+=.0017*np.sin(2*np.pi*u+j)*np.sin(np.pi*u)
        parts.append(('rib',*tube(rib,.00085+.00285*np.sin(np.pi*u)**.72,
                                  lambda a:(1+.13*np.sin(4*a))[None,:,None])))
    # Irregular whorls along the placenta, raised rim and cupped cotyledon.
    # Index zero faces the camera after rolling. The last seed is independent.
    phi,lat=np.meshgrid(np.linspace(0,TAU,23),np.linspace(-np.pi/2,np.pi/2,15))
    for i in range(SEEDS[c]):
        row=i//6
        y=.0024+row*.0078+rng.uniform(-.00075,.00075)
        theta=(i%6)*TAU/6+row*.43+.16*c+rng.uniform(-.10,.10)+np.pi/2
        radial=np.array([np.sin(theta),0,np.cos(theta)])
        tang=np.array([np.cos(theta),0,-np.sin(theta)])
        v=pith_axis(y,c)+radial*(pith_radius(y,theta,c)+.00049)
        rho=np.cos(lat)
        # Low cotyledon, rolled testa and a small bevel at the hilum.
        rim=np.exp(-((rho-.87)/.117)**2)
        h=(.00066*np.sin(lat)+.00038*rho**4-.00032*np.cos(phi)*rho+
           .00025*rim*np.tanh(5*lat)+.00007*np.sin(5*phi+2*i)*rho**3)
        rho=rho*(1+.032*np.sin(3*phi+1.7*i)+.018*np.cos(5*phi-i))
        alpha=rng.uniform(-.48,.48)
        side=np.cos(phi)*rho*rng.uniform(.00212,.00258)
        along=np.sin(phi)*rho*(1-.18*np.cos(phi))*rng.uniform(.00265,.00313)
        pts=(v+(side*np.cos(alpha)+along*np.sin(alpha))[...,None]*tang+h[...,None]*radial
             +(along*np.cos(alpha)-side*np.sin(alpha))[...,None]*[0,1,0])
        parts.append(('seed',pts.reshape(-1,3),grid(*phi.shape)))
    return parts
