"""Deterministic tissue maps in parent material space, generated before contact."""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from pxr import Sdf, UsdShade

TAU=2*np.pi


def field(rng,shape,sigma):
    n=gaussian_filter(rng.standard_normal(shape).astype('f'),sigma,mode='wrap')
    return n/max(1.e-6,n.std())


def peel(lot):
    rng=np.random.default_rng(2606+lot)
    shape=(768,1024)
    t,x=np.indices(shape,dtype='f')
    a=TAU*(1.-t/shape[0])
    x=x/shape[1]
    c=lambda s:field(rng,shape,s)
    cloud=c((13,39))
    grain=c((1.2,4.))
    wax=c((3,11))
    vein=(9+lot)*a+1.4*x+lot*1.37+.24*c((8,47))
    stripes=np.cos(vein)*.38+np.maximum(0,np.cos(vein*2.2+.12*c(6))-.52)*1.2
    # Chlorophyll mottling, longitudinal pale streaks and uneven lenticel halos.
    glow=np.clip(.31+.125*cloud+.09*wax+.085*grain+.25*stripes+.13*x,0.,1.)
    rgb=np.array([13.,48.,19.])+glow[...,None]*[70,105,35]
    bump=np.zeros(shape,'f')
    for _ in range(1100):
        i,j=rng.integers(0,shape)
        r=rng.uniform(.56,3.55)
        y,u=np.mgrid[-10:11,-10:11]
        dist=((y/r)**2+(u/(r*rng.uniform(.93,1.62)))**2)
        sel=(np.mod(y+i,shape[0]),np.mod(u+j,shape[1]))
        core=np.exp(-2.5*dist)
        ring=np.exp(-.36*dist)
        rgb[sel]+=(.68*core+.52*ring)[...,None]*rng.uniform(.3,1.)*[121,101,61]
        bump[sel]+=core*1.4+.65*ring
    rough=np.clip(.39-.10*glow+.067*wax+.04*grain+.06*bump,.12,.58)
    return rgb,rough,.027*grain+.053*wax+.19*bump


def cut(lot,x):
    """Matched vascular bundles and gelatinous tissue on both sides of a seam."""
    rng=np.random.default_rng(16700+1000*lot+round(x*1000))
    shape=(256,256)
    v,u=(np.indices(shape,dtype='f')-127.5)/108
    c=lambda s:field(rng,shape,s)
    phase=1.37*lot
    a=np.arctan2(-v,u)
    r=np.hypot(v,u)+.013*c(6)
    pale=c(6.5)
    fibre=c(1.25)
    cell=c(.52)
    radial=3*(a-.30-4.1*x-phase)+.17*c(9)
    vein=np.clip(np.sin(25*a+4.*np.sin(7*a)+.13*pale+7*r),0.,1.)**9
    vascular=np.zeros(shape)
    # Fine, irregular bundles at the outer pericarp.
    for theta in np.arange(16)*TAU/16+rng.uniform(-.09,.09,16):
        rr=rng.uniform(.72,.85)
        d=((u-rr*np.cos(theta))**2+(v+rr*np.sin(theta))**2)/rng.uniform(.00022,.00092)
        vascular+=np.exp(-d)-.22*np.exp(-d*.28)
    outer=np.clip((r-.68)/.32,0,1)**1.45
    core=np.clip((.529+.15*np.cos(radial)-r)*10,0.,1.)
    tone=4.8*pale+6.4*fibre+4.1*cell-12.*vein*np.clip(1.-abs(.775-r)*5.,0.,1.)
    rgb=np.array([217.,236.,167.])+tone[...,None]
    rgb-=outer[...,None]*[128.,63.,105.]+core[...,None]*[63,46,47]+vascular[...,None]*[47,39,19]
    # The centre has three irregular translucent lobes, fine longitudinal
    # vessels, a moist, pitted cut texture and pale wet septa.
    gel=np.array([161.,199.,114.])+(8*pale+11*fibre+5*cell)[...,None]
    gel+=np.clip((.24-r)*6.,0.,1.)[...,None]*[30,24,14]
    gel+=np.clip(fibre-.7,0.,1.)[...,None]*[21,18,16]
    return rgb,gel,np.clip(.22+.06*pale+.061*fibre,.08,.37),.048*fibre+.019*cell+.041*vascular


def medulla(i):
    rng=np.random.default_rng(26180+i)
    shape=(144,144)
    v,u=(np.indices(shape,dtype='f')-71.5)/62
    c=lambda s:field(rng,shape,s)
    cell=c(.8)
    fibres=c(3)
    a=np.arctan2(-v,u)
    r=np.hypot(u,v)+.013*fibres+.031*np.sin(5*a+i)
    bark=np.clip((r-.76)*5.,0.,1.)
    ring=np.exp(-((r-.64)**2)/.003)
    traces=np.exp(-((r-.68)**2)/.015)*np.clip(np.sin((9+i%4)*a+.34*fibres+i),0.,1.)**4
    rgb=np.array([226.,239.,174.])+(6*cell+4*fibres)[...,None]
    rgb-=bark[...,None]*[121,71,118]+ring[...,None]*[23,14,20]+traces[...,None]*[62,44,41]
    return rgb,np.clip(.26+.049*fibres+.076*cell,.125,.48),.045*cell+.064*traces


def stalk():
    rng=np.random.default_rng(2681)
    shape=(256,256)
    c=lambda s:field(rng,shape,s)
    ribs=c((1.6,24))
    vein=c((.6,8))
    z=c(12)
    shade=.13*np.arange(256)[None,:]/256+.1*ribs+.09*vein+.13*z
    rgb=np.array([139.,188.,77.])+shade[...,None]*[121.,89.,63.]
    return rgb,np.clip(.38+.06*vein+.03*z,.2,.57),.10*ribs+.06*vein


def atlas(items):
    return np.concatenate([np.concatenate(row,axis=1) for row in (items[:6],items[6:12],items[12:])],axis=0)


def maps(out,bounds):
    out=Path(out)
    out.mkdir()
    def put(name,rgb,rough,relief):
        def save(suffix,data):
            Image.fromarray(np.clip(data,0,255).astype('uint8')).save(out/(name+suffix+'.png'),compress_level=2)
        save('_color',rgb)
        save('_rough',rough*255)
        dy,dx=np.gradient(relief)
        normal=np.stack([-dx,dy,np.ones_like(dx)],axis=-1)
        normal/=np.linalg.norm(normal,axis=-1,keepdims=True)
        save('_normal',(normal+1.)*127.5)
    for i in (0,1):put('peel'+str(i),*peel(i))
    pulp,heart,rough,bump=map(atlas,zip(*(cut(i,x) for i in (0,1) for x in bounds[1:-1])))
    put('pulp',pulp,rough,bump)
    put('gel',heart,rough*.54,bump*1.75)
    put('medulla',*map(atlas,zip(*(medulla(i) for i in range(18)))))
    put('stem',*stalk())


def map_shader(stage,shader,base,path):
    """Bind standard USD Preview Surface inputs. Roughness and normals are linear."""
    T=Sdf.ValueTypeNames
    reader=UsdShade.Shader.Define(stage,base+'/UV')
    reader.CreateIdAttr('UsdPrimvarReader_float2')
    reader.CreateInput('varname',T.Token).Set('st')
    uv=reader.CreateOutput('result',T.Float2)
    for suffix,port,kind in (('color','diffuseColor',T.Color3f),('rough','roughness',T.Float),('normal','normal',T.Normal3f)):
        tx=UsdShade.Shader.Define(stage,base+'/'+suffix)
        tx.CreateIdAttr('UsdUVTexture')
        tx.CreateInput('file',T.Asset).Set(Sdf.AssetPath(str(path)+'_'+suffix+'.png'))
        tx.CreateInput('st',T.Float2).ConnectToSource(uv)
        tx.CreateInput('sourceColorSpace',T.Token).Set('sRGB' if suffix=='color' else 'raw')
        tx.CreateInput('wrapS',T.Token).Set('repeat')
        tx.CreateInput('wrapT',T.Token).Set('repeat')
        if suffix=='normal':
            tx.CreateInput('scale',T.Float4).Set((2.,2.,2.,1.))
            tx.CreateInput('bias',T.Float4).Set((-1.,-1.,-1.,0.))
        output=tx.CreateOutput('r',T.Float) if suffix=='rough' else tx.CreateOutput('rgb',T.Float3)
        shader.CreateInput(port,kind).ConnectToSource(output)


def tube_uv(surface,xs,n):
    # A separate per-corner v=1 on the wrap seam avoids a reverse stripe.
    i=np.arange(n)/n
    x=np.array(xs)
    a=np.repeat(x[:-1],n)
    b=np.repeat(x[1:],n)
    t=np.tile(i,len(xs)-1)
    surface.uv=np.stack([np.column_stack((a,t)),np.column_stack((a,t+1/n)),
                         np.column_stack((b,t+1/n)),np.column_stack((b,t))],axis=1).reshape(-1,2)
    surface.varying=True


def section_uv(surface,start,origin,u,v,radius,tile,span=.422):
    pts=np.array(surface.points[start:])-origin
    if not hasattr(surface,'uv'):surface.uv=[]
    st=np.column_stack((pts@u,pts@v))*span/radius+.5
    surface.uv.extend((st+np.array([tile%6,2-tile//6]))/[6.,3.])
