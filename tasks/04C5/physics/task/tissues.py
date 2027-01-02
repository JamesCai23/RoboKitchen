"""Tissue samples attached to the persistent material frames, in metres."""
import numpy as np
from numpy import pi, sin, cos, exp, sqrt
from .surfaces import xyz, rgb, blend, signed, polar

def noise(rng, shape, steps):
    # Smooth, non-tiling spatial variation. The material frame stays fixed.
    from scipy.ndimage import map_coordinates
    ns, na = steps
    table = rng.standard_normal((ns+4, na))
    table = np.pad(table, ((0,0),(2,3)), mode='wrap')
    s, a = polar(*shape)
    return map_coordinates(table, np.array(np.broadcast_arrays(
        2+s*(ns-1), 2+a*(na/(2*pi)))), order=3)

def fillet(add, i, H):
    rng = np.random.default_rng(58300+i)
    e = (-1)**i
    # Equal arc length along the section. Sample both cut ends all the
    # way to their centres, including the curved boundary of the belly.
    a = np.linspace(0,2*pi,2049)
    x, z = signed(cos(a),.59), -signed(sin(a),.53)
    dist = np.r_[0,np.cumsum(np.hypot(.0245*np.diff(x),H*.5*np.diff(z)))]
    a = np.interp(np.arange(124)*dist[-1]/124,dist,a)[None,:]
    cap = np.linspace(.0001,1,32)[:-1,None]
    t = np.r_[cap*0, np.linspace(0,1,401)[:,None], cap*0+1]
    u = 2*t-1
    rim = np.r_[cap,np.ones((401,1)),cap[::-1]]
    X, Z = signed(cos(a),.59)*rim, -signed(sin(a),.53)*rim
    def field(n,m):return noise(rng,X.shape,(n,m))*np.minimum(1,3*rim)
    coarse, fleck = field(13,9), field(65,34)
    # Follow individual folded myosepta through the side wall. Spacing,
    # obliquity, termination and short branches differ for every interface.
    depth, fat, lip, tone = np.zeros((4,)+X.shape)
    s = (78.5+2*e)*u
    seam = -89.+rng.uniform(-3,4)
    while seam < 95:
        pivot, slope, tilt, bend = rng.uniform([-.5,-6,3,2],[.55,4,9,8])
        peak = rng.uniform(-1,1)
        w = rng.uniform(.33,.73)
        phi = rng.uniform(0,2*pi)
        # Vertical deflection fans into the pale belly; the cut face
        # intersects these same sheets, rather than a separate texture.
        arc = 1.4*slope*X*e + 1.8*bend*sqrt((X-pivot)**2+.022) + tilt*Z
        arc += 2.4*sin(3*X+phi+Z)+.48*coarse+.24*fleck
        d = s-seam+arc
        strength = np.clip(.38+.41*cos(3.7*X+1.8*Z+phi)
                           +.21*coarse+.12*fleck,0,1)
        split = np.clip(.13+.92*exp(-((X-peak)/.63)**2)
                        +.28*sin(4*Z+phi)+.14*coarse,0,1)
        weak = exp(-(d/(w+.18))**2)
        branch = exp(-((d-2.8*(X-peak))/.38)**2-((X-peak)/.55)**2)
        fat = np.maximum(fat,(.14+.84*strength)*weak+.32*branch*split)
        depth = np.maximum(depth,split*(weak+.26*branch))
        lip += split*exp(-((d-1.58)/1.65)**2)
        tone += rng.uniform(-.14,.14)*exp(-((d-3.6)/4.6)**2)
        seam += rng.uniform(6.4,12.6)
    # Short fascicles run across the stepped edges. Fibre direction bends
    # around the long axis and rolls over the flank at the same coordinates.
    grain = 14.6*X+7.2*Z+7.7*t+1.3*sin(5*X+6*t+i)+.18*coarse+.05*fleck
    strand = exp(-(sin(pi*grain)/.45)**2)*np.clip(.51+.37*fleck,0,1)
    milk = np.clip(fat+.1*strand+.04*fleck,0,1)
    tap = .99-.19*u*e-.126*u*u+.051*sin(9*t+i)+.025*cos(21*t)
    # Taper both cut corners. The off-axis lateral line interrupts the
    # curved bands where pale belly meets the redder dorsal muscle.
    line=exp(-((X*e-.36-.12*sin(6*t+i))/.13)**2)
    ripples=sin(40*t+4*X+i)*sin(23*t-3*X)
    fibres=sin(59*X+18*t+5*Z+2*coarse)*(.5+.5*fleck)
    tip=np.abs(u)**6
    tap=tap*(1-tip*(.056+.04*cos(4*Z+i))+.012*coarse)
    milk=np.clip(milk+.17*line+.11*strand,0,1)
    texture = .00041*coarse+.000125*fleck+.00016*strand+.00046*ripples+.000073*fibres
    x = .0245*X*tap+.0026*sin(4.5*t+i)+X*(texture-.00025*depth)
    y = s*.001+.002*X*e+.0014*rim*sin(8*t+2*Z)
    y += (1-rim)*(.00037*fleck+.0011*Z)
    z = (.5+Z*.495)*H*(.982-.13*u*e-.142*u*u-.12*X*e-.06*X*X)
    z += np.maximum(0,Z)*(texture-.00046*depth+.00036*lip-.00052*line)
    # Local set opens narrow clefts and raises only the leading shoulder.
    opening = (depth-.71*lip-.13*coarse)*np.clip((Z+.82)*1.5,0,1)*rim
    blush = .5-.23*e*X+.13*cos(6*t+4*X+i)+.09*coarse+tone
    raw = blend(rgb('df4018'),rgb('ff9161'),blush)
    raw = blend(raw,rgb('ffe4c5'),.92*milk)
    crown = np.clip(.62*Z-.08*X*e+.18*coarse,0,1)
    cooked = blend(rgb('ef6120'),rgb('ffc6a0'),blush+.075-.31*crown+.08*ripples+.04*fibres)
    cooked = blend(cooked,rgb('ffefd6'),.72*milk+.18*lip+.095*(1-Z))
    value = 1+.078*fleck+.08*strand+.063*coarse+.054*fibres
    add('salmon',i,xyz(x,y,z),raw*value[...,None],
        cooked*(value-.18*depth+.078*lip)[...,None],factor=opening)

def rocket(add, i):
    rng = np.random.default_rng(58200+i)
    # Each bunch remains on its own original 20 g carrier. Elliptical
    # petioles merge into raised midribs and asymmetric, pinnatifid blades.
    for l in range(35):
        rank = l/34
        angle, roll, curl, bow, phase = rng.uniform(
            [-pi,-.8,-.75,-.012,0],[pi,.8,.75,.012,2*pi])
        L, W, neck = rng.uniform([.066,.009,.18],[.104,.016,.43])
        side = rng.uniform(-.018,.018)
        along = rng.uniform(-.009,.009)
        bend = rng.uniform(-.009,.009)
        slope = rng.uniform(-.013,.011)
        base = rng.uniform(.0015,.003)+.00076*l
        def point(t,x,dz):
            twist = roll+curl*sin(4.6*t+phase)
            lateral = side+bow*sin(pi*t)+bend*(t-.5)+x*cos(twist)
            y = L*(t-.49)+along
            h = base+.010*sin(2.95*t)+slope*(t-.5)+.003*sin(6*t+phase)
            z = h+dz+x*sin(twist)
            return xyz(lateral*cos(angle)-y*sin(angle),
                       lateral*sin(angle)+y*cos(angle),np.maximum(.00016,z))
        green = blend(rgb('17470d'),rgb('5a921c'),rng.uniform(.06,.86))
        rib = blend(green,rgb('bed867'),rng.uniform(.43,.78))
        # Rib passes visibly along the centre even on upward-facing leaves.
        t,a = polar(38,9)
        t *= .985
        radius = rng.uniform(.00077,.00123)*(1-.86*t**1.4)
        add('leaves',i,point(t,radius*cos(a),-radius*sin(a)),blend(rib,green,.84*t))
        t = np.linspace(0,1,59)[:,None]
        w = np.linspace(-1,1,13)[None,:]
        u = neck+(1-neck)*t
        # A broad terminal lobe, three to five variable side lobes,
        # deep sinuses and finer, nonuniform teeth at their margins.
        s = t+.032*w*cos(6*t+phase)
        width = .092+.19*t+.82*exp(-((s-.822)/.157)**2)
        veins = np.zeros_like(s)
        count = rng.integers(3,6)
        for j in range(count):
            centre = .097+.56*j/count+rng.uniform(-.029,.029)
            extent = rng.uniform(.36,.83)*(1+.17*w*sin(j*2+phase))
            width += extent*exp(-((s-centre)/(.236/count))**2)
            veins += exp(-((s-centre-.064*(1-abs(w)))/.018)**2)
        width *= np.clip((1-t)*12,0,1)**.57
        width *= 1+.05*sin(92*t+2*w+phase)+.04*cos(41*t+phase)
        x = W*w*width
        # The distal ends of each pair sweep toward the stem.
        v = u-.058*abs(w)**1.6*width*(1-t)
        dz = (.0033*w*w*width+.0013*w*sin(17*t+phase)*width
              +.0004*veins+.00028*exp(-85*w*w))
        color = green*(1+.12*sin(7*t+phase)+.08*w+.045*sin(57*t+4*w))[...,None]
        color = blend(color,rib,.39*veins*(1-abs(w))+.68*exp(-130*w*w)*(1-t))
        add('leaves',i,point(v,x,dz),color,loop=False)
