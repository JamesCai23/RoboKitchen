"""Four fillets. Tool contact drives seasoning transfer and the flake probe."""
from __future__ import annotations

import math

import numpy as np

from ..bodies import vectors

BRUSH = 'ENBastingBrush'
FORK = 'ENTastingFork'
DOSE = np.array([14.,1.,.3])     # oil, salt, pepper in g in the brush
MASS = 150.                       # 30 mm skinless fillet, nominal mass
N = 4
X = np.array([-.064,-.022,.020,.063])
THICKNESS = .030
LENGTH_V1 = np.array([.144,.151,.152,.144])
LENGTH = np.array([.151,.144,.155,.146])
TOOLS = {BRUSH:(.058,[-1.722,-1.445,.924]),FORK:(.052,[-1.777,-1.668,.921])}


def setup_tool(stage,name,usd_only,start=None):
    from robokitchen.english.cook.bridge.mesh import _surface
    from robokitchen.english.cook.bridge.native import body
    from ..wet.geometry import configure
    from pxr import UsdGeom
    from scipy.spatial.transform import Rotation
    theta = np.linspace(0.,2.*math.pi,24,endpoint=False)
    x,y = [np.sign(z)*abs(z)**.6 for z in (np.cos(theta),np.sin(theta))]
    # Cross sections from the contact end to the handle. The mesh and hulls
    # share exactly the same metric profile, including each tine.
    def sections(profile,dx=0.):
        return np.asarray([np.c_[x*rx+dx,y*ry,z+0*x] for z,rx,ry in profile])
    lumps = []
    if name==BRUSH:
        profile = [(0.,.015,.006),(.028,.014,.006),(.031,.015,.007),(.042,.015,.007),
                   (.05,.008,.006),(.147,.007,.006),(.158,.008,.006),(.162,.004,.004)]
    else:
        profile = [(.029,.011,.002),(.036,.011,.003),(.05,.004,.002),(.075,.003,.002),
                   (.14,.007,.003),(.162,.008,.003),(.171,.004,.002)]
        for u in [-.009,-.003,.003,.009]:
            lumps.append(sections([(0.,.0006,.00055),(.007,.0011,.0008),(.030,.00155,.0014)],u))
    main = sections(profile)
    lumps.append(main)
    v,faces = [],[]
    for shape in lumps:
        vertices,f = _surface(shape)
        faces.extend(f+len(v))
        v.extend(vertices)
    v = np.asarray(v)
    clouds = [s.reshape(-1,3) for s in lumps[:-1]]+[main[:4].reshape(-1,3),main[3:].reshape(-1,3)]
    kg,xyz = TOOLS[name]
    if start is not None:
        xyz = start
    obj = body(stage,name,xyz,Rotation.from_rotvec([-math.pi/2,0.,0.]).as_matrix(),
               kg,clouds,(v,np.asarray(faces)))
    configure(obj,kg,(0.,0.,.078),(.00014,.00014,.000004),usd_only)
    if name==BRUSH:
        rgb = np.where((v[:,2]<.030)[:,None],[.61,.29,.07],[.35,.14,.054])
        rgb[(v[:,2]>=.03)&(v[:,2]<=.043)] = [.56,.62,.68]
    else:
        rgb = np.tile([.57,.62,.68],(len(v),1))
    UsdGeom.Mesh(obj.GetChild('surface')).CreateDisplayColorPrimvar('vertex').Set(vectors(rgb))


def tool_pass(t,name,all_ids):
    """Pick up one utensil from the worktop, contact the food, return it to rest."""
    from ..wet.utensil import Guide
    g = Guide(t,name,TOOLS[name][0],[0.,0.,.078],[.016,.014,.073],4.2)
    original,rot = g.pos.copy(),g.rot.copy()
    g.go(t,'lift_utensil',original+[0.,0.,.125])
    g.go(t,'orient_utensil',original+[0.,0.,.162],np.eye(3))
    for i in all_ids:
        p = t.plan.parts[i]
        center,orient = t.k.read(p.name)
        surface = center+orient[:,2]*.5*p.height
        # A short 16 mm stroke was taken up by actuator compliance before
        # the tines could slide. Allow a longer draw, retaining force bounds.
        stroke = .054 if name==BRUSH else .017
        depth = .0062 if name==BRUSH else .008
        target = surface+[0.,-stroke,-depth]
        endpoint = target+[0.,2.*stroke,0.]
        if name==BRUSH and getattr(t.plan,'visual_c',False):
            from .fillet_surface import belly
            # Follow the tapered belly. Limit the compensation near the thin end.
            for pt,y in ((target,-stroke),(endpoint,stroke)):
                pt[2] -= np.clip(.028-belly(i,y*2/LENGTH[i])[2],0.,.0035)
        g.go(t,'aim',target+[0.,0.,.090])
        g.go(t,'press',target,duration=.65)
        g.pause(t,'hold',.3)
        if name==BRUSH:
            g.go(t,'brush',endpoint,duration=2.12)
        else:
            # Follow measured slip. Reversing a draw can overcome static
            # friction while the contact gate remains unchanged.
            for goal in (endpoint,target,endpoint):
                g.go(t,'probe',goal,duration=1.35)
                g.pause(t,'hold',.28)
                if t.row['fillets']['seam_m'][i]>=.0021:
                    break
            endpoint = g.pos.copy()
        g.pause(t,'hold',.25)
        if getattr(t.plan,'visual_d',False) and i==2:
            pair='/'.join(sorted((p.name,name)))
            if t.row['contacts_Ns'].get(pair,0.)>.005:
                if name==BRUSH:
                    t.capture('brush-contact','prep')
                elif t.row['fillets']['seam_m'][i]>=.002:
                    t.capture('fork-contact','plate')
        g.go(t,'withdraw',endpoint+[0.,0.,.090])
    g.go(t,'return_tool',original+[0.,0.,.162])
    g.go(t,'rotate_tool',original+[0.,0.,.125],rot)
    g.go(t,'place_tool',original)
    t.wait(.55,'settle_tool')


def fillet(index):
    """Tapered loin with offset belly, myosepta and alternating muscle bands."""
    from robokitchen.english.cook.bridge.mesh import _surface
    theta = np.arange(68)*2.*math.pi/68.
    x,z = [np.sign(u)*abs(u)**.36 for u in (np.cos(theta),-np.sin(theta))]
    rings = []
    for t in np.linspace(-1.,1.,225):
        a = t*(-1.)**index
        margin = (.00034*np.sin(8.*a+index)+.00027*np.cos(13.*a-index))
        r = .0186+margin-.0011*a-.0036*max(a,0.)**2
        if index==3:
            r -= .0032*np.exp(-((a-.59)/.36)**2)
        ox = .0011*np.sin(3.6*t+index)-.00046*np.cos(7.*t-.8*index)
        end = 1.-.24*abs(t)**28
        top = (1.-.056*a*a-.12*max(0.,a)**4)
        h = THICKNESS*(.965+.035*x)*top
        # Muscle fibres and the cut face slope across the fillet. Keep a
        # broadly supported base, with the loading height near 30 mm.
        px = r*x*end+ox
        py = t*LENGTH[index]/2.+x*(.0022*(-1.)**index+.003*max(t,0.)**3)
        pz = h*(z*end+1.)*.5-THICKNESS*.5
        groove = .00028*np.sin(378.*py+450.*px+2.4*np.sin(95.*px+index))
        grain = .00012*np.cos(482.*px+660.*py+index)+.00010*np.sin(903.*py+2.*x)
        pz += (groove+grain)*np.clip(z,0.,1.)
        rings.append(np.c_[px,py,pz])
    rings = np.array(rings)
    v,f = _surface(rings)
    return v,f,rings[::8,::4,:].reshape(-1,3)


def colours(part,index):
    x,y,z = part.xyz.T
    u,v = x/.018,y/(LENGTH[index]*.5)
    # Sloping myosepta curve toward the belly. Wider bands are local to
    # the fatty side of each cut. No texture atlas or source pixels.
    sign = (-1.)**index
    topness = np.clip((z+.012)/.022,0.,1.)
    phase = ((5.1+.18*index)*v+1.22*sign*u+.52*u*u
             +.25*np.sin(4.5*v+u+index)+.21*np.sin(2.*u+1.7*v+.32*index)
             +.71*(topness-1.)*sign*u)
    fat = np.clip(.46+.26*sign*v+.21*u+.16*np.cos(3.*u+4.*v+index),.04,1.)
    marble = np.exp(-((phase-np.round(phase))/(.035+.086*fat))**2)
    raw = np.array([.98,.358,.18])
    flesh = np.tile(raw+part.opacity*(np.array([1.,.716,.553])-raw),(len(x),1))
    flesh *= (1.-.043*np.sin(6.28*phase+.31)-.073*(1.-topness))[:,None]
    flesh[:,1:] += (.093*fat+.023*np.cos(15.*u-7.*v))[:,None]*(1.-.5*part.opacity)
    fleck = np.array([1.,.892,.763])
    color = flesh+(fleck-flesh)*((.24+.64*fat)*marble*(1.-.46*part.opacity))[:,None]
    top = z>.006
    coated = top & (np.abs(v)<.93) & part.film[np.clip(((v+1.)*6).astype(int),0,11)]
    color[coated] *= [1.,.954,.912]
    rng = np.random.default_rng(91+index)
    color *= rng.normal(1.,.021,(len(x),1))
    dark = (rng.random(len(x))<.024)&coated
    salt = (rng.random(len(x))<.014)&coated
    color[dark] = [.126,.082,.032]
    color[salt] = [.98,.95,.9]
    color += part.brown*(np.array([.51,.254,.15])-color)
    return np.clip(color,0.,1.)**2.2


def update_surface(p,i):
    from pxr import UsdGeom
    from ..surface import upload
    original,faces = p.original
    x,y,z = original.T
    # A contact-loaded seam opens at the fork, with the displaced surface
    # constrained by stiffness and measured relative tool travel.
    if p.seam>0:
        v = original.copy()
        v[:,2] += p.seam*np.exp(-((y-.005)/.009)**2-(x/.013)**2)*np.clip((z+.014)/.027,0.,1.)
        p.xyz = v
        mesh = UsdGeom.Mesh(p.color.GetAttr().GetPrim())
        upload(mesh,p.xyz,faces,colours(p,i))
    else:
        p.color.Set(vectors(colours(p,i)))


class Treatment:
    def __init__(self,version=2):
        self.length = LENGTH if version==2 else LENGTH_V1
        self.films = np.zeros((4,12),dtype=bool)
        self.opaque = np.zeros(4)
        self.origin = np.full(4,np.nan)
        self.seam = np.zeros(4)
        self.peak = np.zeros(4)
        self.exposure = 0.
        self.peak_exposure = 0.

    def measure(self,row,meta):
        """Use world-frame contacts transformed to each moving fillet."""
        from scipy.spatial.transform import Rotation
        dt = .05 if row['t'] else 0.
        fork_force = 0.
        seated = row['oven']['tray_seated']
        cooked = 0
        for i,(item,part) in enumerate(zip(row['pieces'],meta,strict=True)):
            c = np.array(item['xyz'])
            self.opaque[i] += (1.-self.opaque[i])*(-math.expm1(-dt*.005*max(item['core_C']-46.,0.)))
            if seated and item['support']=='oven_tray':
                cooked += 1
            for tool in (BRUSH,FORK):
                pair = '/'.join(sorted((part['name'],tool)))
                force = row['contacts_Ns'].get(pair,0.)/.05
                if force<=.01:
                    if tool==FORK:
                        self.origin[i] = np.nan
                    continue
                rotation = Rotation.from_quat(item['quat']).as_matrix()
                touch = (np.array(row['contacts'][pair][1])-c)@rotation
                tip = (np.array(row['tools'][tool]['xyz_m'])-c)@rotation
                if touch[2]<.003 or abs(touch[0])>.021:
                    continue
                if tool==BRUSH:
                    s = (np.arange(12)+.5)/12.-.5
                    self.films[i] |= abs(s*self.length[i]-touch[1])<.012
                else:
                    if abs(touch[1])>.022:
                        continue
                    fork_force = max(fork_force,force)
                    self.peak[i] = max(self.peak[i],force)
                    if not np.isfinite(self.origin[i]):
                        self.origin[i] = tip[1]
                    travel = abs(tip[1]-self.origin[i])
                    stiffness = 32.+620.*(1.-self.opaque[i])**2
                    extension = min(.004,travel,max(0.,force-.075)/stiffness)
                    self.seam[i] = max(self.seam[i],extension*self.opaque[i])
        return fork_force,cooked

    def signals(self,row,parts):
        f,n = self.measure(row,parts)
        o = row['oven']
        coated = int(np.sum(self.films.sum(axis=1)>=8))
        supported = sum(p['support']=='oven_tray' for p in row['pieces'])
        served = supported if 'ENDish/ENMix' in o['tray_contacts'] else 0
        # Recipe branch uses uncovered, skinless portions. Geometry encodes both.
        return dict(oil_covered_fillets_count=coated,seasoned_fillets_count=coated,
                    skin_area_frac=0.,lid_cover_frac=0.,salmon_in_oven_count=n,
                    min_core_opaque_frac=float(self.opaque.min()),flake_displacement_mm=float(self.seam.min()*1000),
                    fork_contact_N=f,salmon_served_count=served,salmon_char_frac=max(p['brown'] for p in row['pieces']))
