"""Service meshes. Distances in m. All noodle lengths and radii belong to
one dry portion. The cooking solver supplies the changing absorbed mass.
"""
import numpy as np

TAU = 2*np.pi

def strands(s,rng,grams=None):
    # Offset coils. Stagger the ends, alternate handedness and let individual
    # loops cross into the adjacent layer at different points in each nest.
    centres=[];radii=[];lengths=[]
    # Retain the original dry packing bounds for the contact bodies.
    # Finer sections share the same dry mass over a longer centreline.
    fine=grams is not None
    for iz in range(12 if fine else 10):
        pitch=rng.uniform(-.21,.21)
        shift=rng.uniform(-.0014,.0014,2)
        for lane in range(6 if fine else 5):
            phase,warp,turn=rng.uniform(0,TAU,3)
            t=np.linspace(0,1,65 if fine else 73)
            a=phase+(-1)**(iz+lane)*TAU*rng.uniform(.83,1.06)*t
            # A loose curl across the top, becoming tighter towards the core.
            half_x=.0314-(.0039 if fine else .0046)*lane
            half_y=.0233-(.00365 if fine else .00445)*lane
            wave=.0015*np.cos(a*3+warp)+.00082*np.sin(a*7+turn)
            x=(half_x+wave)*np.cos(a)+.0021*np.sin(3*a+turn)
            y=(half_y+wave)*np.sin(a)+.0017*np.cos(2*a+warp)
            z=(iz-4.5)*.00445+.00115*np.sin(a*3+warp)+.001*np.sin(2*a+turn)
            if iz>=8:
                z+=.0013*np.sin(4*a+phase)
                x+=.0035*np.sin(2*a+turn)
                y+=.0023*np.cos(4*a+warp)
            if fine:
                z=(iz-5.5)*.00365+.00145*np.sin(3*a+warp)+.00085*np.cos(6*a+phase)
                # Offset the bends on each strand so the loose ends cross
                # neighbouring loops in the top layers.
                if iz>=8:
                    x+=.004*np.sin(a+turn)+.0016*np.cos(5*a+warp)
                    y+=.0035*np.sin(a+phase)+.003*np.cos(3*a+turn)
                    z+=.0018*np.sin(4*a+turn)
            theta=pitch+(.44*np.sin(turn) if fine else 0.)
            c,h=np.cos(theta),np.sin(theta)
            p=np.column_stack([x*c-y*h+shift[0],x*h+y*c+shift[1],z])
            centres.append(p)
            radii.append(rng.uniform(.93,1.07))
    centres=np.asarray(centres)
    # Size the packing envelope to the four actual pot seats.
    centres*=rng.uniform([.0334,.0255,.0223],[.035,.0267,.0236])/np.max(abs(centres),axis=(0,1))
    lengths=np.linalg.norm(np.diff(centres,axis=1),axis=2).sum(1)
    r0=np.sqrt((grams if fine else 25.)*1.e-6/(1.29*np.pi*np.dot(lengths,np.square(radii))))
    original=[]
    for p,f in zip(centres,radii):
        r=r0*f*(1+.036*np.sin(np.linspace(0,10,len(p))+rng.uniform(0,6)))
        r[[0,-1]]*=.24
        rgb=np.array([.87,.69,.34])*rng.uniform(.87,1.05)
        s.tube(p,r,rgb,8)
        original.append(np.repeat(p,8,axis=0))
    s.spines=np.concatenate(original).astype('f')
    s.strand_length=lengths.sum()

def bend_basis(centres):
    # Dry, immutable geometry terms only. The live wet weight, softness,
    # confinement and shape at this substep are never cached here.
    line=centres[::8].reshape(-1,65,3)
    phase=np.arctan2(line[:,0,1],line[:,0,0])[:,None]
    t=np.linspace(0.,1.,65,dtype='f')[None,:]
    x,y,z=np.moveaxis(line,2,0)
    crown=np.clip((z+.009)/.027,0.,1.)
    wave=phase+TAU*t
    edge=np.clip((x/.033)**2+(y/.026)**2,0.,1.35)
    bx=(.31+.14*np.sin(phase))*x+.006*np.sin(2*wave)+.003*np.cos(4*wave+phase)
    by=(.25+.11*np.cos(phase))*y+.005*np.sin(3*wave-phase)+.004*np.cos(wave)
    bz=.0032*np.sin(2*wave+phase)+.0015*np.cos(5*wave)-edge**2*(.004+.003*np.cos(wave))
    dx=np.sin(115*y+67*z);dy=np.sin(104*x+83*z);dz=.0013*np.sin(107*y+83*x)-.035*z
    return line,crown,bx,by,bz,dx,dy,dz,_tangent(line),_length(line)
def _tangent(v):
    dv=np.gradient(v,axis=1)
    return dv/np.maximum(np.linalg.norm(dv,axis=2,keepdims=True),1e-9)
def _length(v):return np.linalg.norm(np.diff(v,axis=1),axis=2).sum(1)
def hydrated(p,centres,soft,w,spread=0.,basis=None):
    if not (soft or w):return p
    line,crown,bx,by,bz,dx,dy,dz,a,dry_length=bend_basis(centres) if basis is None else basis
    free=soft*crown*(.19+.81*spread)
    q=line.copy()
    q[:,:,0]+=soft*.0014*dx+free*bx
    q[:,:,1]+=soft*.0015*dy+free*by
    q[:,:,2]+=soft*dz+free*bz
    if (q.dtype==a.dtype==p.dtype==centres.dtype==np.float32 and
        q.shape==(len(line),65,3) and len(p)==len(line)*65*8):
        from grains import library
        a=np.ascontiguousarray(a)
        axis=np.empty_like(q);den=np.empty(q.shape[:2],dtype='f')
        alpha=soft*.235
        library().bend(q.ctypes.data,axis.ctypes.data,den.ctypes.data,a.ctypes.data,
                       len(line),alpha,int(isinstance(alpha,np.float64)))
        gain=np.sqrt((1+1.29*w)*dry_length/_length(q))
        out=np.empty_like(p,order='C')
        args=[np.ascontiguousarray(v,dtype='f') for v in (p,centres,axis,q,den,gain)]
        library().section(*(v.ctypes.data for v in args),out.ctypes.data,len(p))
        return out
    for _ in range(4):
        q[:,1:-1]+=soft*.235*(q[:,2:]+q[:,:-2]-2*q[:,1:-1])
    b=_tangent(q)
    axis=np.cross(a,b)[:,:,None,:]
    offset=(p-centres).reshape(*line.shape[:2],8,3)
    cross=np.cross(axis,offset)
    rotated=offset+cross+np.cross(axis,cross)/np.maximum(.001,1+(a*b).sum(2)[:,:,None,None])
    gain=np.sqrt((1+1.29*w)*dry_length/_length(q))
    return (q[:,:,None,:]+rotated*gain[:,None,None,None]).reshape(-1,3)


def wilted(p,soft):
    v=p.copy()
    bend=np.clip((v[:,0]+.011)/.05,0.,1.)
    v[:,2]+=soft*bend*(.002*np.sin(240*v[:,1]+113*v[:,0])-.007*bend)
    v[:,1]*=1-.16*soft*bend
    return v


def wall_gap(q,profile):
    # Same 96-sided, fluted interior as forms.vessel, including the
    # bevel at the foot. Intersect the azimuth ray with its polygon edge.
    if q.ndim==2 and q.shape[1]==3:
        from grains import library
        raw=np.ascontiguousarray(q,dtype=np.float64)
        out=np.empty(len(q),np.float64)
        library().clearance(raw.ctypes.data,out.ctypes.data,len(q),*profile)
        return out
    a,b,base,top=profile
    r=np.hypot(q[:,0],q[:,1])
    angle=np.arctan2(q[:,1],q[:,0])
    arc=TAU/96
    lo=np.floor(angle/arc)*arc
    u=1+.017*np.cos(15*lo)
    v=1+.017*np.cos(15*(lo+arc))
    rim=np.interp(q[:,2],[base,base+.001,top],[a-.001,a+.001,b])
    inside=rim*u*v*np.sin(arc)/(u*np.sin(angle-lo)+v*np.sin(lo+arc-angle))
    return np.where(q[:,2]<=top,inside-r,np.inf)


class ContactBounds(dict):
    """The support limits are internal. Keep the public metrics unchanged."""
    __slots__=('low','high')

def seat(v,rotation,delta,profile):
    # In the fixed bowl frame the compliant part outside the rigid core
    # compresses into the rest of the portion. Distribute the interference
    # over a finite depth so neighbouring sections retain their curvature.
    v=np.ascontiguousarray(v,dtype='f')
    from grains import library
    rotation=np.ascontiguousarray(rotation,dtype='d');delta=np.ascontiguousarray(delta,dtype='d')
    out=np.empty_like(v);heights=np.empty(len(v));metric=np.empty(5)
    library().project(v.ctypes.data,rotation.ctypes.data,delta.ctypes.data,len(v),*profile,
                      out.ctypes.data,heights.ctypes.data,metric.ctypes.data)
    dz,dr,gap,lo,hi=metric
    metrics=ContactBounds(floor_gap_m=float(lo-profile[2]),
                  wall_gap_m=float(gap) if np.isfinite(gap) else None,
                  compression_z_m=float(dz),compression_r_m=float(dr))
    metrics.low=float(lo);metrics.high=float(hi)
    return (out if dz or dr else v),heights,metrics

def choi(s,rng):
    # White spoon-shaped stalk extends right through the folded blade.
    # Ribs are part of the blade and deform with the lamina.
    phase=rng.uniform(0,TAU)
    for j in range(3):
        t,v=np.meshgrid(np.linspace(0,1,37),np.linspace(-1,1,21),indexing='ij')
        a=(j-1)*.28+rng.uniform(-.10,.10)
        length=rng.uniform(.069,.075)
        x=length*(t-.47)
        curl=phase+1.79*j
        blade=np.clip((t-.29)/.4,0,1)
        width=(.0075+.011*blade)*np.power(np.sin(np.pi*(.04+.96*t)).clip(0),.53)
        w=width*(1+.075*blade*np.cos(27*t+curl+v))
        y=(j-1)*.003+v*w+.003*np.sin(4.5*t+curl)
        z=(j-1)*.004+.0045*np.sin(1.45*np.pi*t)+.22*w*v*v
        z+=blade*(.0016*np.sin(t*22-3*v+curl)+.0024*np.sin(5*v+curl)*v*v)
        xyz=np.stack([x*np.cos(a)-y*np.sin(a),y*np.cos(a)+x*np.sin(a),z],-1)
        midrib=np.exp(-np.abs(v)*9)
        lateral=np.exp(-6*np.abs(np.sin(6*np.pi*t-3.3*np.abs(v)+curl)))
        pale=np.clip(.86-.89*blade+.30*midrib,0,1)
        rgb=np.array([.022,.183,.013])+pale[...,None]*[.57,.57,.19]
        rgb+=lateral[...,None]*blade[...,None]*[.044,.088,.025]
        rgb*= (1+.09*np.sin(8*v+27*t+curl)+.09*np.cos(3*v-11*t+phase))[...,None]
        s.patch(xyz,rgb,False,reverse=True)
        u=t[:,0]
        c=np.array([.072,.25,.011])+(1-u[:,None,None])**1.5*[.68,.58,.29]
        s.tube(xyz[:,10],.0066*(1-u)**1.7+.0003,c,12,.68)
        for side in (-1,1):
            s.tube(xyz[:22,10+side*4],.00125*(1-u[:22]),[.52,.68,.18],7,.61)

def garnish(s,kind,rng,grams):
    # Portion proxies move together. Size the matchstick sections by lot
    # volume, accounting for the inscribed square vs round cross-section.
    shoot=kind=='beansprouts'
    n={'beansprouts':15,'carrot':30,'ginger_stick':10}[kind]
    lengths=rng.uniform(.041,.060,n) if shoot else rng.uniform(.034,.051,n)
    density={'beansprouts':.96,'carrot':1.03,'ginger_stick':1.04}[kind]
    radius=np.sqrt(grams*1e-6/(density*lengths.sum()*(np.pi if shoot else 2.)))
    c={'carrot':[1.,.173,.009],'ginger_stick':[.89,.64,.28],'beansprouts':[.96,.89,.71]}[kind]
    for j,L in enumerate(lengths):
        t=np.linspace(-.5,.5,23)
        a=np.clip(rng.normal(.04,.225 if shoot else .27),-.48,.48)
        r=radius*rng.uniform(.85,1.09)
        dy=.006*np.sin(t*5.4+j) if shoot else .0007*np.sin(t*3)
        offset=rng.uniform([-0.007,-.011,-.002],[.007,.011,.002])
        if not shoot:
            offset[1:]=[(j%6-2.5)*.0045,(j//6-(n//6-1)*.5)*.00225]+rng.normal(0,.001,2)
        z=.0017*np.sin(5*t+j)+.004*t if shoot else .004*t*np.sin(j)
        p=np.stack([L*t*np.cos(a)-dy*np.sin(a), L*t*np.sin(a)+dy*np.cos(a),z],1)+offset
        width=r*(1-(.78 if shoot else .22)*t)
        width[[0,-1]]*=.25
        color=np.array(c)*rng.uniform(.83,1.09)
        s.tube(p,width,color,8 if shoot else 4)
        if shoot:
            from forms import ellipsoid
            ellipsoid(s,p[0],[.0028,.0016,.00145],[.73,.59,.23],rng,n=10)
            s.tube([p[-2],p[-1],p[-1]+[.004,.002,.001],p[-1]+[.007,.005,-.001]],
                   [.00054,.0005,.00037,.00007],color,6)


def relax_garnish(s,kind,rng):
    # Retain the portion's measured packing dimensions and the individual
    # cut faces. Bend the shoot, root and seed together along the same arc.
    stride={'onion_green':5*20,'beansprouts':23*8+17*10+4*6,
            'carrot':23*4,'ginger_stick':23*4,'chopped_coriander':28*13+28*7}
    if kind not in stride:return
    raw=np.asarray(s.points)
    parts=raw.copy().reshape(-1,stride[kind],3)
    for piece in parts:
        c=piece.mean(0)
        x,y,z=(piece-c).T
        a,b=rng.uniform(0.,TAU,2)
        if kind=='onion_green':
            angle=np.arctan2(y,x)
            piece[:,0]+=x*(.10*np.sin(2*angle+a)+.07)+z*.34*np.cos(b)
            piece[:,1]-=.17*y+.22*z*np.sin(a)
            piece[:,2]+=.34*(x*np.sin(b)+y*np.cos(b))+.00038*np.sin(3*angle+a)
        elif kind=='chopped_coriander':
            # Curl the lobes and their fine ribs around the mid-vein.
            piece[:,2]+=.0022*np.sin(226*x+a)*np.cos(191*y+b)
            piece[:,1]+=.0012*np.sin(344*x+b)+.17*z
        else:
            shoot=kind=='beansprouts'
            bend=.0039 if shoot else .0022
            piece[:,1]+=bend*np.sin(x*133+a)+(.28 if shoot else .19)*x*np.cos(b)
            piece[:,2]+=bend*(.84*np.sin(97*x+b)-.5*(x/.024)**2)
            piece[:,0]+=.002*np.cos(a)-.25*y*np.cos(b)
    q=parts.reshape(-1,3)
    s.points=(q-q.min(0))*np.ptp(raw,axis=0)/np.ptp(q,axis=0)+raw.min(0)

# Immutable 6 x 19 x 19 material coordinates. Retain the per-vertex pores
# and the two adjoining charts, even when only one face is being heated.
_u,_v=(v.reshape(1,-1) for v in np.meshgrid(np.linspace(-1,1,19),np.linspace(-1,1,19)))
_face=np.arange(6)[:,None]
_edge=.87+.49*np.maximum(abs(_u),abs(_v))**4
_neighbours=[(2*((_face//2+j)%3)+(coord>=0),np.exp(-6.3*(1-abs(coord))))
             for j,coord in enumerate((_u,_v),1)]
_grain=1+.13*np.sin(9*_u+3*_v+_face)*np.cos(11*_v-_u)

_adj=np.ascontiguousarray(np.stack([a for a,b in _neighbours]),dtype=np.int32)
_fades=np.ascontiguousarray(np.stack([b for a,b in _neighbours]),dtype=np.float64)

def crust_color(x,c,f,rough=None):
    if rough is not None:
        from grains import library
        brown=np.ascontiguousarray(f['brown'],dtype=np.float64)
        assert c.dtype==np.float32 and c.shape==(2166,3) and c.flags.c_contiguous and brown.shape==(6,)
        out=np.empty(c.shape,dtype='d')
        library().crust(c.ctypes.data,brown.ctypes.data,f['coat'],int(isinstance(f['coat'],np.float64)),_edge.ctypes.data,
                        rough.ctypes.data,_adj.ctypes.data,_fades.ctypes.data,out.ctypes.data)
        return out
    brown=f['brown']
    local=brown[:,None]*_edge
    for idx,fade in _neighbours:local+=brown[idx]*fade*.84
    rough=_grain+.75*(.88-c[:,0]).reshape(6,-1)
    dose=(local*rough*(.69+.31*min(1.,f['coat']/.25))).reshape(-1,1)
    return (c+.06*f['coat'])*np.exp(-dose*[.51,2.13,4.9])
