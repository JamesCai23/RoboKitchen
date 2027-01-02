"""Growth coordinates for relief and pigmentation of our nested napa blades."""
import numpy as np


def rib_fibres(u, t, variant):
    """Longitudinal fascicles spread into the fleshy base of the midrib."""
    width = .13 + .73*(1-t)**1.30
    chord = u/width
    fib = np.zeros_like(t)
    for k in range(9):
        lane = (k-4)*.205 + .041*np.sin(1.73*k+variant)
        lane += .041*np.sin(6.2*t+.77*k+variant)*(.4+.6*t)
        strength = .40+.60*(.5+.5*np.cos(7.3*t+1.22*k+variant))
        fib += strength*np.exp(-((chord-lane)/(.038+.014*np.cos(2.38*k)))**2)
    return fib


def tissue(u, t, variant):
    q = np.abs(u)
    rib_width = .105 + .76*(1-t)**1.36
    rib = np.exp(-(q/rib_width)**2.8)
    lateral = np.zeros_like(t)
    branch = np.zeros_like(t)
    blister = np.zeros_like(t)
    # Each side of a leaf initiates its veins independently. Different
    # take-off angles, tributaries and termination points break symmetry.
    for side in (-1,1):
        pick = u*side>=0 if side==1 else u<0
        width = q[pick]
        along = t[pick]
        rng = np.random.default_rng(1014+59*variant+int(side>0)*327)
        origins = -.41+np.cumsum(rng.uniform(.047,.136,26))
        lower = np.full_like(along,-.6)
        upper = np.full_like(along,1.6)
        cell = np.zeros_like(along)
        main = np.zeros_like(along)
        for index, base in enumerate(origins):
            lean = rng.uniform(.06,.25)
            bend = rng.uniform(-.045,.050)
            phase = rng.uniform(0,2*np.pi)
            end = rng.uniform(.63,1.27)
            size = rng.uniform(.0026,.0069)
            curve = base + width*(lean+bend*width+.016*np.sin(6*width+phase))
            before = (curve<=along)&(curve>lower)
            lower = np.where(before, curve, lower)
            cell = np.where(before, index, cell)
            upper = np.where((curve>along)&(curve<upper),curve,upper)
            strength = np.clip((end-width)/.17,0,1)
            main = np.maximum(main,strength*np.exp(-((along-curve)/(size*(1-.46*width)))**2))
        bay = np.clip((along-lower)/np.maximum(upper-lower,.008),0,1)
        phase = 1.71*cell+side+variant
        across = width*(3.3+.73*np.sin(phase)) + .65*bay + .30*np.sin(4.7*width+phase)
        across += .27*np.sin(4.5*bay+phase+2.3*width) + .19*np.sin(12*width-4*bay+phase)
        d = np.abs(across-np.rint(across))
        edge = np.maximum(0.,np.sin(np.pi*bay))
        lateral[pick] = main
        branch[pick] = np.exp(-(d/(.033+.024*(1-width)))**2)*edge**.65
        blister[pick] = edge**1.2*np.abs(np.sin(np.pi*across))**.79*(.63+.28*np.sin(phase+2*width))
    minor = np.sin(91*q+19*t+3*np.sin(14*t+4*q))*np.sin(103*t-11*q+2*np.sin(9*q+variant))
    return rib, lateral, branch, blister, minor


def _cut_sites():
    rng = np.random.default_rng(2251)
    sites = rng.uniform(-.016,.016,(47,2))
    directions = rng.uniform(-.75,.85,len(sites))
    length = rng.uniform(.0006,.0020,len(sites))
    width = rng.uniform(.00019,.00053,len(sites))
    return sites, np.cos(directions),np.sin(directions),length,width


_CUT_SITES = _cut_sites()


def cut_fibres(y,z):
    """Irregular cross sections of torn pith, stretched along the cut."""
    sites,c,s,length,width = _CUT_SITES
    # Broadcast over each point's own neighbourhood; no topology is changed.
    dy = np.asarray(y)[...,None]-sites[:,0]
    dz = np.asarray(z)[...,None]-sites[:,1]
    radius = ((dy*c+dz*s)/length)**2+((dz*c-dy*s)/width)**2
    return np.exp(-np.min(radius,axis=-1))


def grip_profile(x):
    """Transverse compliance and its axial gradient between the petiole and tip."""
    left = np.clip((x + .080) / .040, 0, 1)
    right = np.clip((.083 - x) / .033, 0, 1)
    smooth = lambda v: v*v*(3 - 2*v)
    w = smooth(left)*smooth(right)
    slope = (6*left*(1-left)*smooth(right)/.040
             - smooth(left)*6*right*(1-right)/.033)
    return w, slope


def sheath_track(angle, layer, j, count, phi):
    """Cut petiole band in basal radius fractions, with asymmetric tapered ends."""
    delta=np.arctan2(np.sin(angle-phi),np.cos(angle-phi))
    side=np.tanh(6*delta)
    half=(np.pi/count)*(.76+.14*np.sin(1.7*j+1.2*layer)+.09*side)
    coverage=np.maximum(0,1-(delta/half)**2)**1.5
    radius=(.86-.105*layer + .035*np.sin(2*angle+.79*j+.63*layer)
            + .029*delta/half + .014*np.sin(6*angle-1.21*j)
            + .009*np.cos(11*angle+layer))
    width=.034+.017*(.5+.5*np.cos(3*angle+layer+2*j))
    return radius,coverage,width

# The two opposed contacts share longitudinal x and height z. The local
# load is carried by the stiff rib and decays into the surrounding blade.
GRIP_JOINTS = ['Root','Root/Grip','Root/LeftFold','Root/LeftReturn',
               'Root/RightFold','Root/RightReturn']


def grip_weights(points):
    x,y,z=points.T
    along=x+.008
    height=z-.057
    axial=grip_profile(x)[0]
    distance=(along/.033)**2+(height/.024)**2
    pressure=axial*(.23+.77*np.exp(-distance))
    collar=axial*distance*np.exp(1-distance)*(1-pressure)*np.clip((np.abs(y)-.023)/.024,0,1)**2
    # Alternating flanks of the folded rib rotate about the pressure patch.
    wave=np.sin(184*along+69*height+.75*np.sin(105*height))
    left=np.clip(.5-12*y,0,1)
    folds=[collar*portion*part for portion in (left,1-left)
           for part in (np.maximum(wave,0),np.maximum(-wave,0))]
    return np.column_stack((1-pressure-sum(folds),pressure,*folds)).astype('f')


def grip_joints(strain):
    # Local planar affine transforms (cos, sin, y-scale, tx, ty).
    # Buckling begins above the elastic face strain. Each rotation is
    # pinned to the centre of its pressure patch, with a yielding outer lip.
    transforms=[(1.,0.,1.,0.,0.),(1.,0.,float(np.float16(1-strain)),0.,0.)]
    excess=max(0.,strain-.045)
    for side in (-1,1):
        cx,cy=-.008,side*.047
        for bend in (1,-1):
            angle=side*bend*1.10*excess
            c,s=np.cos(angle),np.sin(angle)
            tx=cx-(c*cx-s*cy)
            ty=cy-(s*cx+c*cy)+side*bend*.021*excess
            transforms.append((c,s,1.,tx,ty))
    return transforms


def pressed_points(points, weights, strain):
    result=points.copy()
    x,y=points[:,:2].T
    for j,(c,s,scale,tx,ty) in enumerate(grip_joints(strain)[1:],1):
        w=weights[:,j]
        result[:,0]+=w*((c-1)*x-s*scale*y+tx)
        result[:,1]+=w*(s*x+(c*scale-1)*y+ty)
    return result
