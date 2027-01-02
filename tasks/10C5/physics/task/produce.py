"""Vegetable material coordinates in metres. All interfaces are present at reset.
The controller's 4 x 4 carrot partitions and asparagus joints own the pieces.
"""
import numpy as np
from .model import STALKS, RADII, carrot_centers

def clamp(u):
    return np.clip(u,0.,1.)

def blend(x,y,t):
    return np.asarray(x)+(np.asarray(y)-np.asarray(x))*t[...,None]

def end_section(rim,albedo,seed,green,side,bud=False):
    """Radial rows of cut tissue with continuous outer lip and broken vascular bundles.
    The same seed and X displacement are used by both sides of a stalk joint.
    """
    rng=np.random.default_rng(seed)
    m=len(rim)
    t=np.linspace(1.,0.,24)[:,None]
    center=rim.mean(axis=0)
    pts=center+(rim-center)*t[:,:,None]
    u,v=(pts[...,1:]-center[1:]).transpose(2,0,1)*1000
    rho=np.hypot(u,v)
    # Offset, torn fibre clusters on a shared plane in millimetres.
    from scipy.ndimage import map_coordinates,gaussian_filter
    p=rng.uniform(-np.pi,np.pi,7)
    noise=rng.normal(size=(96,96))
    def mottling(scale,sigma):
        f=gaussian_filter(noise,sigma)
        return map_coordinates(f,[47+scale*(u+.24*v),47+scale*.8*v],order=1)/f.std()
    fleck=mottling(4.8,.69)
    broad=mottling(2.5,2.6)
    cell=.65*fleck+.29*broad
    torn=clamp((cell-.48)*1.42)**1.7
    pores=clamp((-cell-.76)*1.55)**1.8
    angle=np.arctan2(v,u)
    veins=np.cos(19*angle+np.sin(7*angle+p[1])+rho*.46+.8*broad)*np.minimum(1.,rho)
    band=clamp(1-abs(rho-4.1-.22*np.cos(6*angle+p[3])+.16*broad)/.76)
    rimfade=clamp((1-t)*7.)
    # Short protruding strands, not a planar end disc. Tips terminate as a bud.
    if not bud:
        sign=1 if green else 2*side-1
        pts[...,0]+=sign*rimfade*(.000091*broad+.000020*cell+.000105*torn-.000062*pores+.000018*veins)
    if green:
        rind=clamp((t-.69+.023*veins+.017*cell)/.29)
        flesh=blend([.71,.842,.337],[.123,.364,.022],rind)
        flesh+=band[...,None]*[.082,.064,.021]
        if bud:flesh*=np.array([.19,.25,.099])
        tint=flesh*(1+.048*cell+.033*veins-.19*pores+.058*torn)[...,None]
    else:
        # Radial rays continue from cortex to core, with a lighter broken surface.
        flesh=blend(albedo,albedo.mean(0)*.49+[.51,.117,.009],clamp(1-t**4))
        tint=flesh*(1+.043*cell+.022*veins-.125*pores+.063*torn)[...,None]
    # Collapse the last loop to a single common vertex when meshing.
    return pts,tint

def stalk_profile(j,a,phi):
    """Whole shoot field from trim (a<0) to tip (a=2)."""
    L=(STALKS[j]-.006)*.5
    start=(1.665,1.729,1.694,1.640)[j]
    tip=clamp((a-start)/(2-start))
    theta=phi+.125*np.sin(a*4.1+1.3*j)+.075*np.sin(a*9-phi*3)
    ribs=(np.sin(15*theta+.35*j)+.74*np.sin(22*theta-3.7*j+a*2)+
          .58*np.cos(32*theta+.6*np.sin(a*3.1+j)))
    riblet=np.cos(39*theta+a*2.7+j)*np.cos(6*theta-.6*a)
    slow=np.sin(5.3*a+j+2.0*phi)+.61*np.cos(4*phi-a*4.5-1.2*j)
    # Gradual neck and a broad shoulder just under the crown. Preserve
    # the support radii and the angular locations of individual bracts.
    shoulder=np.exp(-((a-1.57-.06*np.sin(j))/.18)**2)
    swell=.021*np.sin(7.3*a+3*j)+.011*np.cos(14*a+.86*j+phi)
    width=.994-(.078+.012*np.sin(2*j))*a+.021*slow+swell+.046*shoulder
    width=np.minimum(width+.00145*ribs+.00047*riblet,1.022)
    width*=1-.95*tip**(1.6+.22*np.cos(j))
    radius=RADII[j]*width
    # Gentle bow and an off-axis crown. The shaft centreline is continuous at a=1.
    cy=.00040*np.sin(4.9*a+1.78*j)+.00018*np.sin(12.2*a-1.55*j)+.00086*tip*np.cos(j*1.6)
    cz=.00024*np.sin(a*6.11+.66*j)+.00027*tip*np.sin(2.54*j)
    # A common, splintered transverse cut through each bonded pair.
    cuts=np.exp(-(a/.009)**2)+np.exp(-((a-1)/.009)**2)
    dx=cuts*(.00032*np.sin(phi+.7*j)+.00013*np.sin(7*theta+2*j)+
             .00016*np.maximum(0,ribs-1.)+.000054*np.sin(26*theta))
    xyz=np.stack((a*L+dx,cy+radius*np.cos(phi),cz+radius*np.sin(phi)),axis=-1)
    contrast=1+.019*ribs+.009*riblet+.038*slow+.018*np.sin(37*a+phi*4)
    base=blend([.278,.552,.062],[.067,.269,.016],clamp(.17+.54*a+.052*slow))
    base=blend(base,[.069,.153,.023],tip)
    color=base*contrast[...,None]
    return xyz,color

def stalk(j,half):
    L=(STALKS[j]-.006)*.5
    start,end=((-0.006/L,0.) if half==2 else (half,half+1))
    a,phi=np.meshgrid(np.linspace(start,end,12 if half==2 else 123),
                      np.arange(96)*np.pi/48,indexing='ij')
    xyz,col=stalk_profile(j,a,phi)
    xyz[...,0]-=(start+end)*.5*L
    return xyz,col

def scales(j,half):
    """Folded lanceolate bracts. Bases lie in the epidermis, edges roll outwards.
    Successive, crowded whorls near the terminal bud carry shorter scales.
    """
    if half==2:return
    rng=np.random.default_rng(3407+j*113)
    L=(STALKS[j]-.006)*.5
    axial=list(np.array([.09,.31,.57,.82,1.04,1.23,1.39,1.51])+rng.uniform(-.055,.055,8))
    axial+=list(np.linspace(1.58+.017*np.cos(j),1.952,22+2*j)+rng.normal(0,.006,22+2*j))
    t,w=np.meshgrid(np.linspace(0.,1.,18),np.linspace(-1,1,13),indexing='ij')
    for idx,base in enumerate(axial):
        if int(base)!=half:continue
        crown=clamp((base-1.43)/.26)
        length=min((rng.uniform(.058,.094)+.028*crown)*(1-.55*clamp((base-1.77)/.24)),
                   (1.998 if half else .985)-base)
        theta=(idx*2.39996+j*1.72+rng.uniform(-.21,.21))
        # Sparse lower nodes become a close spiral of scales towards the bud.
        span=(.28+.44*crown)*rng.uniform(.8,1.17)
        twist=rng.uniform(-.4,.4)
        reach=.00047+.00072*crown
        a=base+length*(t-.10*w*w*t*(1-t))
        b=theta+twist*t+w*span*(.53+.62*np.sin(np.pi*t))*(1-.94*t**1.3)
        pts,shaft=stalk_profile(j,a,b)
        lift=reach*((.24+.72*np.sin(2.22*t))*(1-.61*w*w)+.17*np.exp(-w*w*23))
        lift*=clamp(5*t)-.15
        lift*=1-.61*clamp((a-1.87)/.12)
        pts[...,0]-=(half+.5)*L
        pts[...,1]+=np.cos(b)*lift
        pts[...,2]+=np.sin(b)*lift
        edge=clamp((np.abs(w)-.67)*3.4)
        dark=clamp(t**3*rng.uniform(.38,1.4)*crown)
        leaf=blend(shaft*[.71,.66,.87],[.116,.072,.047],dark)
        leaf+=([.147,.142,.053]*((edge*.72+.5*np.exp(-35*w*w))*(1-.55*t))[...,None])
        leaf*=rng.uniform(.84,1.22)
        yield pts,leaf

def carrot(j):
    """Coordinates on the same continuous root for every knife plane.
    Longitudinal furrows cross the angled shoulders into the broken end grain.
    """
    side=22
    h=np.arange(side)/side
    rim=np.vstack([np.c_[h,h*0],np.c_[1+h*0,h],np.c_[1-h,h*0+1],np.c_[h*0,1-h]])
    a,b=j%4*.5-1,j//4*.5-1
    u,v=(rim*.5+[a,b]).T
    x=np.linspace(-1,1,93)[:,None]
    q=.5+.5*x
    # A tapered section, with eccentric curvature of cortex relative to pith.
    sy=.016*(1.020-.164*q**1.54+.012*np.cos(5.3*x))
    sz=.016*(.991-.128*q**1.42+.008*np.sin(7*x))
    r=np.hypot(u+.029*np.sin(3*x),v-.054*np.cos(2.4*x))
    ray=np.arctan2(v-.054*np.cos(2.4*x),u+.029*np.sin(3*x))
    # Fibres are long along x, highly resolved across the grain; no per-child seam noise.
    phase=1.84*np.sin(9*u-8*v+2*x)+1.01*np.sin(3*x-5*u-v)
    fibre=(np.cos(103*u+27*v+phase)+np.sin(117*v-39*u+1.14*phase)+
           .72*np.sin(58*v+67*u+2*x)+.47*np.cos(137*u-102*v-x))
    vein=np.sin(28*ray+2.8*r+.85*np.sin(9*r+4*ray))*np.minimum(1,r*4)
    scar=np.maximum(0,np.sin(37*x+3*v+7*u+.81*np.cos(9*x)))**14
    skin=clamp((np.maximum(abs(u),abs(v))-.977)*48)
    furrow=.000009*fibre+.000013*vein-.000081*skin*scar
    # Shared bowed knife planes, with up to 0.31 mm variation.
    y=sy*u*np.sqrt(1-.252*v**6)+.00031*np.sin(3.4*x+3*v+4.9*u)+furrow*np.cos(3*u+v)
    z=sz*v*np.sqrt(1-.238*u**6)+.000235*np.cos(3*x+2.1*u-5*v)+furrow*np.sin(2*u-v)
    end=clamp((abs(x)-.89)*10)
    runout=.0021*u-.0015*v+.00057*np.sin(7*u+4*v+2*x)+.000026*fibre
    dx=.045*x+runout+.00012*end*clamp(fibre-1)**2
    center=carrot_centers()[j]
    xyz=np.stack((dx,y-center[0],z-center[1]),axis=-1)
    pith=clamp((.62-r+.045*vein)*6)
    core=blend([.82,.117,.005],[.982,.253,.023],pith)
    core=blend(core,[.705,.082,.004],np.broadcast_to(skin*.69,x.shape[:1]+skin.shape))
    core+=np.exp(-((r-.55-.03*vein)/.047)**2)[...,None]*[.097,.075,.012]
    shade=core*(1+.019*fibre+.017*vein+.038*np.sin(12*u+7*v+2*x)-.11*skin*scar)[...,None]
    # Post-fracture relaxation at free arrises, keyed to the two actual blade cuts.
    # Alternative surfaces share one attached mesh and interpolate with blade work.
    du,dv=rim.T-.5
    corner=clamp((abs(du)+abs(dv)-.80)*5)**2
    bevel=(.00123*corner+.00092*end**3)*(1+.21*np.sin(4*x+2.1*j+5*v))
    relax=np.stack((-.00051*x*end**3+np.zeros_like(u),-du*bevel,-dv*bevel),axis=-1)
    return xyz,shade,relax

def specimens(art):
    """Emit item-local surfaces and register all deformable bits for the renderer."""
    from .geometry import grid_faces, rgb
    art.relax={}
    def add(i,suffix,pts,c,closed,mat='food',trim=None,reverse=False):
        path=art.k.names[i]+'/'+suffix
        n,m=pts.shape[:2]
        faces=grid_faces(n if mat!='cut' else n-1,m,closed)
        if mat=='cut':
            faces+=[[(n-2)*m+q,(n-2)*m+(q+1)%m,(n-1)*m] for q in range(m)]
            if reverse:faces=[f[::-1] for f in faces]
        size=(n-1)*m+1 if mat=='cut' else n*m
        cloud=pts.reshape(-1,3)[:size]
        color=rgb(c.reshape(-1,3)[:size])
        obj=art.mesh(path,cloud,faces,mat,color)
        if mat=='cut' and i<32 and not (green and half==1 and side==1):
            # Thin translucent sap lens, pinned at the rim. The opaque tissue
            # remains underneath as the depth and temperature reference.
            lens=pts.copy()
            lens[...,0]+=(2*side-1)*(.000021+.000062*(1-np.linspace(1,0,n)[:,None]**3))
            add_lens=path+'_sap'
            sap=lens.reshape(-1,3)[:size]
            art.mesh(add_lens,sap,faces,'sap',color)
            art.parts.append((i,add_lens,sap,color))
            if trim is not None:art.relax[add_lens]=trim.reshape(-1,3)[:size]
        art.parts.append((i,path,cloud,color))
        if trim is not None:art.relax[path]=trim.reshape(-1,3)[:size]
    for i in range(8,36):
        green=i<16 or i>=32
        art.frame(art.k.names[i])
        if green:
            j,half=divmod(i-8,2) if i<16 else (i-32,2)
            pts,c=stalk(j,half)
            relax=None
            seed=860+4*j+(0 if half==2 else 1+half)
            for count,(leaf,tint) in enumerate(scales(j,half)):
                add(i,'bract_%02d'%count,leaf,tint,False,'shoot')
        else:
            pts,c,relax=carrot(i-16)
            seed=312+2*i
        add(i,'flesh',pts,c,True,'shoot' if green else 'cortex',relax)
        for side,edge in enumerate([0,-1]):
            end,tint=end_section(pts[edge],c[edge],seed+side,green,side,green and half==1 and side==1)
            inset=None
            if relax is not None:
                inset=relax[edge]*np.linspace(1.,0.,len(end))[:,None,None]
            add(i,'section'+str(side),end,tint,True,'cut',inset,not side)
