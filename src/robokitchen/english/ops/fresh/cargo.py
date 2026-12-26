"""09P. Cohesive rice ladled off a spoon and short irregular broccoli sprigs."""
import math
import numpy as np
from . import visual as v


def fit_buds(mesh,dims):
    # Author into one rigid piece's prescribed SI envelope after individual
    # grain/bud formation. This runs once at build time, before USD emission.
    # No per-frame or camera-dependent correction.
    pts=np.asarray(mesh.pts)
    lo=pts.min(axis=0)
    hi=pts.max(axis=0)
    mesh.pts=(((pts-lo)/(hi-lo)-.5)*np.asarray(dims)).tolist()


def rice(stage,obj,seed,dims=None):
    rng=np.random.default_rng(8101+seed)
    m=v.Surface()
    # A slightly compacted foot, broken grain edge and uneven steamed crown.
    phi=rng.uniform(0.,math.tau)
    profile=[(-.0155,.73),(-.0148,.87),(-.0118,.969),(-.0071,.998),(-.001,.99),
             (.0031,.958),(.0085,.825),(.0115,.692),(.014,.43),(.015,.197),(.0155,.006)]
    n=42
    def radius(angle):
        return .0187*(1.+.042*math.cos(3*angle+phi)+.037*math.cos(7*angle+phi))
    for j,(z,size) in enumerate(profile):
        for i in range(n):
            a=math.tau*i/n
            r=size*radius(a)*rng.uniform(.988,1.012)
            height=z+(.0006*math.sin(5*a+.27*j+phi) if j>3 else 0.)
            m.pts.append((r*math.cos(a),r*math.sin(a),height))
            tone=rng.uniform(.841,.967)
            m.colours.append((tone*.931,tone*.864,tone*.692))
            if j:
                x=j*n+i
                y=j*n+(i+1)%n
                m.faces.append((x-n,y-n,y,x))
    m.faces.append(tuple(reversed(range(n))))
    m.faces.append(tuple(range((len(profile)-1)*n,len(profile)*n)))
    # Fibonacci disk with index-specific jitter, broad distribution of azimuths,
    # lengths and translucency cues. No repeated lattice on the top or sides.
    for i in range(137):
        a=i*2.39996+phi+rng.uniform(-.081,.081)
        f=math.sqrt((i+.55)/137.)
        r=radius(a)*f
        z=np.interp(f,*tuple(np.array(profile[3:][::-1]).T[::-1]))
        z+=rng.uniform(-.0003,.0005)+.00046*math.cos(4*a+phi)
        g=rng.uniform(.854,1.04)
        m.lump((r*math.cos(a),r*math.sin(a),z),
            (rng.uniform(.0019,.0031),rng.uniform(.00082,.00121),rng.uniform(.0008,.0014)),
            (g,g*.953,g*.818),7,4,yaw=rng.uniform(-math.pi,math.pi),exponent=.77)
    for i in range(71):
        a=phi+i*2.39996
        z=rng.uniform(-.013,.002)
        r=radius(a)*np.interp(z,*tuple(np.array(profile).T))
        g=rng.uniform(.728,.919)
        m.lump((r*math.cos(a),r*math.sin(a),z),(.00111,.00236,.00172),
               (g,g*.93,g*.765),7,4,yaw=a+rng.uniform(-.45,.45))
    if dims is not None:fit_buds(m,dims)
    m.emit(stage,obj,'SteamedRice')


def sprig(stage,obj,seed,scale=1.,dims=None):
    rng=np.random.default_rng(5183+seed)
    m=v.Surface()
    k=rng.integers(6,10)
    hue=rng.uniform(.86,1.12)
    m.lump((0.,0.,-.0071),(.0072,.0063,.00986),(.183,.371,.064),14,11,exponent=.54,jitter=.071,seed=seed)
    for j in range(k+1):
        a=math.tau*(j+.09*rng.normal())/k+1.13*seed
        d=rng.uniform(.0061,.0118) if j<k else 0.
        x,y=d*math.cos(a),d*math.sin(a)
        z=rng.uniform(.003,.0096) if j<k else .0103
        r=rng.uniform(.0056,.00761)
        m.lump((x*.48,y*.48,.0),(.0063,.0048,.0094),(.128,.321,.027),13,8,yaw=a)
        m.lump((x,y,z),(r,.923*r,.937*r),(.032*hue,.113*hue,.014),11,9,yaw=a,jitter=.098,seed=seed+j)
        for i in range(26):
            angle=i*2.39996+seed
            off=math.sqrt((i+.5)/26)
            h=r*math.sqrt(1.-off**2)
            bud=rng.uniform(.00103,.00193)
            tone=rng.uniform(.75,1.56)*hue
            m.lump((x+r*off*math.cos(angle),y+r*off*math.sin(angle),z+h*.94),
                   (bud,bud*.962,bud*1.09),(.037*tone,.156*tone,.016*tone),7,4)
    if scale!=1.:m.pts=(np.asarray(m.pts)*scale).tolist()
    if dims is not None:fit_buds(m,dims)
    m.emit(stage,obj,'Sprig')
