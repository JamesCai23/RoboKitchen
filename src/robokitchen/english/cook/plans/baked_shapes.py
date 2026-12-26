"""Principal oven loads. The unresolved preparation and finishing gates remain explicit."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..bodies import Part
from . import stack,tray_surface


@dataclass(frozen=True)
class Shape:
    # Half widths and full height in mm, angular exponent, style, raw sRGB.
    a: float
    b: float
    h: float
    exponent: float
    style: str
    colour: str


S = Shape
SHAPES = {
    '01C3': S(98,98,29,.18,'brownie','623528'),
    '03C1': S(65,110,84,.26,'ridged_mash','ffe59d'),
    '03C5': S(98,98,44,.17,'crumble','e9bf84'),
    '04C1': S(26,26,34,1.,'batter_well','fae492'),
    '04C2': S(113,53,58,.24,'banana_loaf','d4ad62'),
    '05C4': S(121,72,97,.54,'wellington','edc078'),
    '06C2': S(34,34,30,1.,'mince_pie','e8c282'),
    '06C4': S(41,41,35,1.,'custard','ffea98'),
    '06C5': S(99,98,54,1.,'soda_loaf','c9a976'),
    '08C2': S(148,98,28,.2,'marbled_batter','eac778'),
    '08C5': S(91,78,116,.81,'roast_bird','e4b38e'),
    '09C2': S(21,21,20,.98,'cookie','daa371'),
    '09C5': S(96,96,43,1.,'meringue','f7e7cf'),
    '10C2': S(25,25,40,1.,'scone','f6d794'),
    '10C5': S(172,122,21,.17,'dimpled_bread','e8c37c'),
}

PENDING = {
    '01C3':'Batter starts preassembled. Flax hydration, chocolate split, cooling and cutting are unverified.',
    '03C1':'Both pies share a divided carrier. The mince reduction and cheese split are unmeasured.',
    '03C5':'20 cm square dish. Apple slicing, rubbing, oat dosing and cream service require upstream and finishing evidence.',
    '04C1':'Eight separate dough loads. Paired four-well tins and hot oil metering are absent.',
    '04C2':'Loaf bake only. Mixing, skewer residue, icing and cooling rack remain unmeasured.',
    '04C5':'Two separate fillets on a prepared potato and leek layer. The potato pre-roast and separate grill remain unresolved.',
    '05C1':'Eight loose dumplings on cohesive prepared stew. Liquid flow, stew history and dough expansion remain unresolved.',
    '05C4':'Whole pastry parcel. Beef sear, dry duxelles, seal and resting remain unmeasured.',
    '06C2':'Sixteen assembled pastries. Rim and vent response use a compliant surface field. Cutting, filling, airtightness, through-cuts, release and dusting are unresolved.',
    '06C4':'Four custard loads. Water bath, cooling and final surface torch are unresolved.',
    '06C5':'One preformed dough round. Cross depth is a compliant surface model. Acoustic tap, rack, towel and cutting are unresolved.',
    '07C5':'Knife scoring requires measured contacts. Depth stops, oil, crushed garlic and a mid-roast baste remain unresolved.',
    '08C2':'Full marbled slab. Rhubarb reduction, swirl construction, cooling and cutting remain unmeasured.',
    '08C5':'Compact trussed bird. Vegetable bed, gravy transfer and carving remain unmeasured.',
    '09C2':'Thirty portions share two panels of a coupled carrier. Dough preparation, sheet lining and cooling rack transfer are unresolved.',
    '09C5':'One meringue shell. Aeration, cooling and berry and cream loading are unresolved.',
    '10C2':'Eight dough rounds. Cutter, milk temperature, fold count and split garnish remain unmeasured.',
    '10C5':'One proofed dough in a 25 by 35 cm pan. A silicone tip presses it and a brush coats the top. Proofing, rosemary insertion, final oil and cutting remain unmeasured.',
}


def _slots(key):
    if key=='03C1':
        return [(-68.,0.),(68.,0.)]
    if key in ('04C1','10C2'):
        step = 33. if key=='04C1' else 29.
        return [(step*x,33.*y) for x in (-3,-1,1,3) for y in (-1,1)]
    if key=='06C4':
        # Centres spaced 86 mm. Four cylindrical wells fit inside radius 110 mm.
        return [(x,y) for x in (-43.,43.) for y in (-43.,43.)]
    if key=='06C2':
        return [(a*36.,b*36.) for a in (-3,-1,1,3) for b in (-3,-1,1,3)]
    if key=='09C2':
        return [(x*26.,y*26.) for x in (-5,-3,-1,1,3,5) for y in (-4,-2,0,2,4)]
    return [(0.,0.)]


def allocate(spec):
    key = spec['id']
    if key in stack.CASES:
        parts,slots=stack.layout(key)
        return parts,slots,[PENDING[key],'The lower cooked layer is cohesive. Upper portions are separate dynamic objects.']
    s = SHAPES[key]
    mass = spec['mass_g']
    if key=='10C5':
        mass-=44.  # 39 g reserved for the brush, 5 g rosemary absent.
    if key=='06C2':
        mass-=32.
    if key in ('05C4','10C2'):
        mass -= {'05C4':30.,'10C2':20.}[key]
    points = _slots(key)
    parts, offsets = [],[]
    for i,(x,y) in enumerate(points):
        # Area equivalent radius, used only by the lumped thermal operator.
        area = 4*s.a*s.b*math.gamma(1.+.5*s.exponent)**2/math.gamma(1.+s.exponent)
        p = Part('EN'+s.style.title().replace('_','')+str(i),mass/len(points),
                 math.sqrt(area/math.pi)*.001,s.h*.001,
                 tuple(v/255. for v in bytes.fromhex(s.colour)),s.style)
        parts.append(p)
        offsets.append((x*.001,y*.001,p.height/2+.0008))
    return parts,np.asarray(offsets),[PENDING[key],
        'Initial geometry represents the principal oven load. It does not prove prior preparation.']


def _deform(style,x,y,seed):
    """A height field across the crown in normalized body coordinates."""
    r = np.hypot(x,y)
    a = np.arctan2(y,x)
    ridge = np.sin(33.*x+11.*y+seed)*np.cos(42.*y-9.*x)
    if style=='ridged_mash':
        return .06*np.cos(x*36.+np.cos(y*3.))+.012*ridge
    if style=='crumble':
        return .04*ridge+.028*np.sin(36*x+41*y)+.034*np.cos(y*53-x*25)
    if style=='batter_well':
        return -.34*np.exp(-3.*r*r)+.04*np.sin(5.*a)*r
    if style=='banana_loaf':
        return .06*(1.-x*x)-.07*y*y-.06*np.exp(-100.*(y+.06*np.sin(7*x))**2)
    if style=='wellington':
        return -.12*y**2-.025*np.cos(23.*x+8.*y)
    if style=='mince_pie':
        return .021*np.sin(27.*a)*r**4-.064*r**2
    if style=='cookie':
        return -.23*r**2+.056*ridge+.04*np.cos(6*y+seed)*np.sin(13*x+seed)

    if style=='custard':
        return -.12*(1-r**8)
    if style=='soda_loaf':
        return .03-.23*r**2+.016*ridge
    if style=='potato':
        return -.21*r**2+.012*ridge
    if style=='roast_bird':
        legs = np.exp(-12*((abs(y)-.63)**2+(x-.52)**2))
        return .18*legs-.23*y*y-.12*x*x
    if style=='meringue':
        return -.45*np.exp(-3.*r*r)+.05*np.sin(10.*a+8.*r)*r+.07*r*np.cos(18.*a)
    if style=='scone':
        return .033*ridge-.055*r*r
    if style=='dimpled_bread':
        return .016*np.cos(12*x+y*6.)+.014*ridge
    return .015*ridge-.05*r*r


def mesh(spec,p,i):
    from robokitchen.english.cook.bridge.mesh import _surface
    if spec['id'] in stack.CASES:
        return stack.mesh(p,i)
    s = SHAPES[spec['id']]
    if p.group in tray_surface.STYLES:
        return tray_surface.surface(p,s,i)
    count = 224 if p.group in ('dimpled_bread','soda_loaf') else 96
    a = np.arange(count)*math.tau/count
    ux,uy = (np.sign(q)*abs(q)**s.exponent for q in (np.cos(a),np.sin(a)))
    base = [(.1,-.5),(.8,-.5),(.92,-.47),(.98,-.4),(1.,-.15),(1.,.18),(.99,.3)]
    if p.group=='mince_pie':
        base = [(.06,-.5),(.68,-.5),(.75,-.47),(.82,-.30),(.93,.16),(.96,.21),(1.,.27)]
    if p.group=='cookie':
        base = [(.06,-.5),(.83,-.5),(.93,-.44),(.99,-.29),(1.,-.13),(.99,.04),(.96,.15)]
    rings = []
    top = [(.955,.35)]
    top += [(r,.46) for r in np.linspace(.885,.01,80 if p.group in ('dimpled_bread','soda_loaf','crumble') else 36)]
    for j,(u,h) in enumerate(base+top):
        x,y = u*ux,u*uy
        if p.group=='mince_pie' and j>=6:
            k = 1.+.025*np.sin(a*27.)*u**5
            x,y = x*k,y*k
        if p.group=='cookie':
            k = .973+.015*np.cos(a*9.+i)+.012*np.sin(a*14.-i*2.)
            x,y = x*k,y*k
        if p.group=='roast_bird':
            y = y*(.8+.18*np.cos(4.8*x-2.))
        z = np.full_like(x,h)
        if j>=len(base):
            z = np.minimum(.5,z+_deform(p.group,x,y,i))
        rings.append(np.c_[x*s.a*.001,y*s.b*.001,z*p.height])
    v,f = _surface(np.asarray(rings))
    outer = np.array(rings)[[0,1,3,4,5,6,7,10,20,-1],::6].reshape(-1,3)
    return v,f,outer


def colours(spec,p,i):
    if spec['id'] in stack.CASES:
        return stack.colours(p,i)
    s = SHAPES[spec['id']]
    v = p.xyz
    x,y,z = v[:,0]*1000/s.a,v[:,1]*1000/s.b,v[:,2]/p.height
    layer = np.broadcast_to(p.rgb,(len(x),3)).copy()
    noise = np.random.default_rng(181+i).normal(size=len(x))
    grain = .965+.018*np.sin(50*x+70*y)+.02*np.cos(16*x-25*y)
    if p.group in ('soda_loaf','crumble','scone','cookie'):
        grain += .055*noise
    if p.group=='ridged_mash':
        layer[z<-.08] = [.41,.22,.12]
    if p.group=='crumble':
        layer[z<-.05] = [.91,.58,.16]
    if p.group=='marbled_batter':
        t = np.sin(6.*x+3.*np.sin(5*y)+y*3.)
        layer[t>.53] = [.71,.16,.26]
        layer[t<-.40] = [1.,.9,.61]
    if p.group in ('cookie','brownie'):
        for a,b in np.random.default_rng(91+i).uniform(-.73,.73,size=(9,2)):
            layer[(x-a)**2+(y-b)**2<.021] = [.24,.11,.05]
    if p.group=='mince_pie':
        grain+=.024*np.cos(90.*x-36.*y+i)
        grain += .042*noise
    if p.group=='dimpled_bread':
        grain += .03*noise+.08*np.cos(x*18.+y*8.)
    if p.group=='banana_loaf':
        grain *= 1.-.23*p.crack
        grain += .038*noise
        layer[noise>2.] = [.32,.16,.065]
    if p.group=='wellington':
        grain += .045*np.sin(25.*x+8.*y)
    dye = p.brown*np.clip(.72+.38*z+.11*np.sin(x*3+y*5),0.,1.)
    colour = (1.-dye[:,None])*layer+dye[:,None]*[.43,.20,.073]
    if p.group=='dimpled_bread':
        colour[(noise>2.35)&(z>.29)] *= .95
    return np.clip(colour*grain[:,None],0.,1.)**2.2
