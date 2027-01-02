"""Quasi-static bowl/cup columns and gravity feed over wetted lip segments (SI)."""
import math
import numpy as np

R=.042
D=.031
T=.0012
H=D+T
rho=1.055e6  # g / m3
K=D/R**2
# Equal area radial quadrature on the actual paraboloid in tool coordinates.
cosines=np.cos(np.arange(72)*math.pi/36)
rr=R*np.sqrt((.5+np.arange(32))/32)[:,None]
xx=rr*cosines
lower=K*rr**2
dA=math.pi*R*R/xx.size
capacity=.5*math.pi*R**2*D*rho
floor=.003
def depth(vol):
    # Match the base of the actual stoneware cavity at +3 mm.
    return (math.sqrt((.026**2+.118*floor)**2+2*.118*vol/math.pi)-.026**2)/.118-floor

def inside(g,a):
    # World-horizontal free plane cut by the tilted cup. Before overflow
    # its footprint in the tool frame is an offset circle.
    c,s=math.cos(a),math.sin(a)
    if c<=.03:return H*c-R*abs(s)
    u=s/(2*K*c)
    return c*(T-K*u*u+D*math.sqrt(max(0.,g)/capacity))

def head(m):
    l,b=m.b['Ladle'],m.b['Bowl']
    c,s=math.cos(l.a),math.sin(l.a)
    rim=l.p[2]+H*c-R*s*cosines
    lowest=float(min(rim))
    vol=m.bowl_mass/rho
    z0=b.p[2]+floor
    level=z0+depth(vol)
    displaced=0.
    if np.linalg.norm(l.p[:2]-b.p[:2])<.068 and l.p[2]<level+.012 and c>.8:
        # Exclude the whole submerged outer cavity, including trapped air.
        # Its free plane therefore falls as the cup fills and then leaves.
        for i in range(9):
            zcut=(level-l.p[2]+s*xx)/c
            displaced=float(np.maximum(0.,np.minimum(zcut,H)-lower).sum()*dA)
            level=z0+depth(vol+displaced)
    fill=l.p[2]+inside(m.ladle,l.a)
    ext=np.maximum(0.,level-rim) if displaced else np.zeros(72)
    internal=np.maximum(0.,fill-rim)
    # Rectangular weir integrated along the circular crest. Discharge
    # coefficient estimates viscous losses in single-cream batter.
    rate=.46*(2/3)*math.sqrt(2*9.81)*rho*(2*math.pi*R/72)*np.maximum(0.,ext**1.5-internal**1.5).sum()
    return dict(surface_m=level,lowest_lip_m=lowest,head_m=level-lowest,
                wet_arc_m=float(np.count_nonzero(ext)*2*math.pi*R/72),
                cup_level_m=fill,displaced_ml=displaced*1e6,flux_g_s=float(rate),
                hydrostatic_N=displaced*rho*.00981)

def exchange(m,dt):
    state=head(m)
    m.displaced=state['displaced_ml']*1e-6
    g=min(m.bowl_mass,max(0.,capacity-m.ladle),dt*state['flux_g_s'])
    state.update(time_s=m.t,increment_g=g,before_g=m.ladle)
    if g>0:
        if not m.first_wet:
            m.first_wet=m.t
            m.event.append(('lip_inflow',m.t))
        m.wet_peak=max(m.wet_peak,state['head_m'])
        m.wet_min=min(m.wet_min,state['head_m'])
        total=m.bowl_mass
        m.slurry.scoop(g/total)
        for k in m.bowl:
            rem=g*m.bowl[k]/total
            m.bowl[k]-=rem
            m.mass_at_pick[k]=m.mass_at_pick.get(k,0.)+rem
        m.picked+=g
        m.ladle+=g
        m.signal['flow']+=.001*g/dt*math.sqrt(2*9.81*max(0.,state['surface_m']-state['cup_level_m']))
    m.pick_step=state
    return state['hydrostatic_N']

def cutout(m,base):
    # The outer surface is an annulus during immersion. Trace its inner
    # boundary in the horizontal plane against the curved cup and open top.
    l,b=m.b['Ladle'],m.b['Bowl']
    h=base+b.p[2]-l.p[2]
    c,s=math.cos(l.a),math.sin(l.a)
    u=s/(2*K*c)
    r2=(h/c+K*u*u)/K
    if r2<=0:return None
    a=np.arange(160)*math.pi/80
    ca,sa=np.cos(a),np.sin(a)
    # Rays originate at the bottom of the dipped cavity.
    t=np.full_like(a,math.sqrt(r2))
    t=np.minimum(t,np.sqrt(R*R-(u*sa)**2)-u*ca)
    if t.min()<0:return None
    x=(u+t*ca+h*s)/c
    return np.c_[x,t*sa]+l.p[:2]-b.p[:2]

def drawcup(m):
    l=m.b['Ladle']
    c,s=math.cos(l.a),math.sin(l.a)
    a=np.arange(80)*math.pi/40
    ca,sa=np.cos(a),np.sin(a)
    # A draining film retains a finite slope once the free surface
    # intersects the pouring edge.
    r=R*(m.ladle/capacity)**.25
    shift=np.clip(s/(2*K*max(.01,c)),r-R,R-r)
    x=shift+np.array([.0001,1.])[:,None]*r*ca
    y=np.array([.0001,1.])[:,None]*r*sa
    z=T+K*(r*r-shift**2+2*shift*x)
    return np.stack((x,y,z),axis=-1)

def inlet(m,state):
    # A thin falling film from the wetted arc runs down the inward wall.
    l=m.b['Ladle']
    c,s=math.cos(l.a),math.sin(l.a)
    h=state['surface_m']-l.p[2]
    if state['flux_g_s']<=0 or s<=0:return None
    theta=math.acos(np.clip((H*c-h)/(s*R),-1.,1.))
    a=np.linspace(-theta,theta,65)
    u=np.linspace(0,1,16)[:,None]
    ca,sa=np.cos(a),np.sin(a)
    slope=s/(2*K*c)
    r=R*(m.ladle/capacity)**.25
    disk=np.minimum(R,r)+0.*a
    # Taper film as the head falls to zero at each end of the wet arc.
    w=np.maximum(0,(h+s*R*ca)/c-H)
    f=u*np.minimum(1.,w/.00055)
    x=(1-f)*R*ca+f*(slope+disk*ca)
    y=(1-f)*R*sa+f*disk*sa
    z=K*(x*x+y*y)+T+(w*(1-f)**3+.00029*np.sin(np.pi*f)+.000035)
    return np.stack([x,y,z],axis=-1)
