"""Revision C. Shaped belly cuts with fibre-aligned, curved muscle septa.

The contact hull is sampled from the same metric loft as the visible mesh.
There are no camera-facing elements, reference pixels, or displaced food poses.
"""
import numpy as np
from scipy.spatial import cKDTree

from .salmon import LENGTH,THICKNESS
from ..bodies import vectors

X = np.array([-.077,-.025,.024,.074])
# Widths give a nominal 143 mL of flesh per 150 g portion.
W = np.array([.0184,.0192,.0182,.0204])
FLIP = np.array([1.,-1.,1.,1.])


def belly(i,v):
    """Return local half-width, offset from the centreline, and top height."""
    u = FLIP[i]*v
    neck = np.exp(-((u-.65)/.32)**2)
    width = W[i]*(1.-.051*u-.048*v*v)
    width -= [.0003,.0007,.0015,.0062][i]*neck
    width += .00039*np.cos(6.1*v+.61*i)+.00026*np.sin(15.6*v+i)
    offset = [.0014,-.0011,.0017,.0023][i]*np.sin(2.2*v+.75*i)
    offset += .00056*np.cos(6.1*v+.5*i)-(.0038 if i==3 else .00041)*neck
    taper = np.clip((u-.43)/.57,0.,1.)**1.45
    thick = THICKNESS*(.975-.031*v*v-.54*taper)
    thick += .00045*np.cos(6.2*v+i)+.00019*np.sin(v*18.5-.8*i)
    return width,offset,thick


def septa(i,x,y):
    """Curved white bands fan around the belly seam and thin across the loin.

    Work in millimetres. A curved family runs around the lower end, with a
    shorter family at the other end. Width and spacing vary along each cut.
    """
    x,y=x*1000.,y*1000.
    out = np.zeros_like(x)
    for side in (0,1):
        centre = ([-49.,-56.,-48.,-51.],[54.,46.,58.,47.])[side][i]
        strength = ([.97,.64,1.,.73],[.44,.91,.31,.8])[side][i]
        span = ([48.,23.,50.,21.],[23.,45.,15.,29.])[side][i]
        slope = ([.86,1.37,.74,1.34],[1.16,.83,1.07,.62])[side][i]
        space = ([11.,8.7,10.,7.5],[9.2,10.,8.4,14.])[side][i]
        shift = ((i+side)*.74)%1.
        direction = (-1.)**(side+i//3)
        d = y-centre-.096*x-.0085*x*x
        bend = np.sqrt(d*d+(2.2+.09*(x+18.))**2)*slope
        phi = (direction*x+bend*.89-.055*d+.007*x*d+.0026*d*d)/space+shift
        phi += .078*np.sin(.16*x+.073*y+.91*i)+.055*np.cos(.25*x-.091*d+side)
        n = np.rint(phi)
        width = .054+.021*np.sin(n*2.41+.15*x+.6*i)+.021*np.exp(-(d/17.)**2)
        near_end = np.exp(-((d-(.31 if not side else -.31)*span)/span)**2)
        local = np.clip(.9+.11*np.sin(.22*x-.08*y+n+i),.48,1.)
        out = np.maximum(out,strength*near_end*local*np.exp(-((phi-n)/width)**2))
    return out


def shape(i):
    from robokitchen.english.cook.bridge.mesh import _surface
    # Explicit cross-section gives almost uniform surface samples across the
    # cut. The top is planar with small roughness rather than a rounded dome.
    lower = np.array([[.995,.85],[1.,.42],[.991,.13],[.967,.04],[.87,0.],
                      [.53,0.],[.07,0.],[-.51,0.],[-.89,0.],[-.961,.03],
                      [-.986,.12],[-1.,.43],[-.997,.78]])
    x = np.linspace(-.979,.979,76)
    section = np.vstack((lower,np.c_[x,.996-.11*x**16]))
    s,h = section.T[:,None,:]
    t = np.linspace(-1.,1.,241)[:,None]
    width,offset,thick = belly(i,t)
    px = (1.-.092*np.abs(t)**27)*width*s+offset
    px += (.00024*np.cos(18.*t+8.*h+.51*i)+.00018*np.sin(37.*t-2.*s+i))*s
    bias = [.006,-.0025,.0028,.005][i]
    py = t*LENGTH[i]/2.+s*(bias*np.maximum(0.,-t)**6+.0021*np.maximum(0.,t)**4)
    py += np.abs(t)**12*(.00039*np.sin(11.*s+i)-.00044*np.cos(3.*s+i))
    z = h*thick*(1.-.034*s-.025*s**2-.087*abs(t)**19)
    muscle = septa(i,px,py)
    rough = .00008*np.sin(35.*t+20.*s+i)+.00010*np.sin(159.*t-5.*s+.44*i)
    rough += .00006*np.sin(245.*t+13.*s+i)+.00009*np.sin(67.*t+3.*s+i)
    z += np.clip((h-.55)/.4,0.,1.)*(rough-.00022*muscle)
    rings = np.stack((px,py,z-THICKNESS*.5),axis=2)
    v,f = _surface(rings)
    pick = np.r_[np.arange(len(lower)),np.arange(len(lower),len(section),7),len(section)-1]
    return v,f,rings[::8,pick,:].reshape(-1,3)


def prepare(stage,root,p,i):
    from pxr import Sdf,UsdShade as S
    surface = root.GetChild('surface')
    path = str(root.GetPath())+'/flesh'
    material = S.Material.Define(stage,path)
    shader = S.Shader.Define(stage,path+'/surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    reader = S.Shader.Define(stage,path+'/colour')
    reader.CreateIdAttr('UsdPrimvarReader_float3')
    T = Sdf.ValueTypeNames
    reader.CreateInput('varname',T.String).Set('displayColor')
    shader.CreateInput('diffuseColor',T.Color3f).ConnectToSource(reader.CreateOutput('result',T.Float3))
    shader.CreateInput('metallic',T.Float).Set(0.)
    shader.CreateInput('ior',T.Float).Set(1.35)
    p.roughness = shader.CreateInput('roughness',T.Float)
    p.coat = shader.CreateInput('clearcoat',T.Float)
    shader.CreateInput('clearcoatRoughness',T.Float).Set(.39)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    S.MaterialBindingAPI.Apply(surface).Bind(material)
    p.cached = None
    x,y,z = p.xyz.T
    v = y/(LENGTH[i]*.5)
    _,_,height = belly(i,v)
    up = np.clip(((z+.015)/height-.71)/.22,0.,1.)
    fat = septa(i,x,y)*up
    # Irregular translucent fibres and a narrow pale lower cut face.
    rng = np.random.default_rng(3335+i)
    mottling = .016*np.sin(215.*x+81.*y)+.012*np.cos(471.*x-88.*y+.76*i)
    mottling += .011*np.sin(422.*x+241.*y+i)+rng.normal(0.,.024,len(v))
    raw = np.tile([.974,.320,.126],(len(x),1))
    raw[:,1:] += np.clip(.072*up+.028*v+.014*np.sin(v*6+i),0.,.16)[:,None]
    raw += fat[:,None]*(np.array([1.,.896,.787])-raw)
    raw += np.clip((-.009-z)*61.,0.,.25)[:,None]*(np.array([.952,.662,.47])-raw)
    cooked = np.tile([.984,.704,.516],(len(x),1))
    cooked += (.45*fat+.18*up)[:,None]*([1.,.877,.747]-cooked)
    cooked[:,1:] -= ((1.-up)*.06)[:,None]
    p.raw = raw*(1.+mottling[:,None])
    p.hot = cooked*(1.+1.34*mottling[:,None])
    p.regions = np.clip(((v+1.)*6).astype(int),0,11)
    p.exposed = (up>.46)&(abs(v)<.93)
    spots = np.c_[rng.uniform(-.015,.015,147),rng.uniform(-.064,.064,147)]
    distance,nearest = cKDTree(spots).query(p.xyz[:,:2])
    p.pepper = distance<rng.uniform(.00024,.00077,len(spots))[nearest]
    p.salt = rng.random(len(x))<.009


def scorch(p,c):
    """Irreversible drying and pigment darkening on the cooked cut.

    Input is the integral over surface temperature above 120 C after
    evaporation. No condition, phase, target or timing signal is consulted.
    This appearance is a proxy for dry browning, not a chemical assay.
    """
    if p.brown<=.03:
        return c
    x,y,z=p.original[0].T
    fleck=(.09*np.sin(380*x+166*y)+.065*np.sin(1004*y+432*x)
           +.044*np.cos(718*x-214*y)+.045*np.sin(1291*x+1333*y))
    edge=np.clip((np.abs(x)-.011)/.007,0.,1.)
    skin=np.clip((z+.003)/.015,0.,1.)
    oxidation=np.clip((p.brown-.03)/.82,0.,1.)
    exposure=(.54+.32*skin+.23*edge+fleck)*oxidation
    crust=np.clip((exposure-.18)*1.9,0.,1.)[:,None]
    char=np.clip((exposure-.63)*2.9,0.,1.)[:,None]
    c+=crust*([.605,.281,.096]-c)
    c+=char*([.127,.063,.037]-c)
    c*=1.+.33*fleck[:,None]*oxidation
    return c


def paint(p):
    from ..surface import upload
    from pxr import UsdGeom
    state = (round(float(p.opacity),3),round(float(p.brown),3),round(float(p.seam),5),p.film.tobytes())
    if p.cached==state:
        return
    p.cached = state
    wetted = p.film[p.regions]&p.exposed
    c = (1.-p.opacity)*p.raw + p.opacity*p.hot
    c[wetted] *= [1.,.97,.93]
    c += p.brown*(np.array([.48,.19,.085])-c)
    c = scorch(p,c)
    c[wetted&p.pepper] = [.17,.096,.046]
    c[wetted&p.salt] = [.978,.935,.897]
    rgb = np.clip(c,0.,1.)**2.2
    glazed = float(p.film.mean())
    p.roughness.Set(float(.63-.13*glazed+.14*p.opacity))
    p.coat.Set(float(.008+.038*glazed*(1.-.71*p.opacity)))
    if p.seam>0:
        v,faces = p.original
        x,y,z = v.T
        p.xyz = v.copy()
        p.xyz[:,2] += p.seam*np.exp(-((y-.005)/.009)**2-(x/.013)**2)*np.clip((z+.014)/.027,0.,1.)
        upload(UsdGeom.Mesh(p.color.GetAttr().GetPrim()),p.xyz,faces,rgb)
    else:
        p.color.Set(vectors(rgb))
