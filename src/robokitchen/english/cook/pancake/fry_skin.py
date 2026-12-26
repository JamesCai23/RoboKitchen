"""Distinct metric food solids. The heat field follows local material faces."""
import numpy as np
from .fry_model import PAD
from ..bodies import ring,vectors


def profile(d,i):
    from robokitchen.english.cook.bridge.mesh import _surface
    n=72
    a=np.arange(n)*(np.pi*2/n)
    xy=ring(n,1.)
    if d.kind=='toast':
        xy=xy/np.sum(abs(xy)**12,axis=1,keepdims=True)**(1./12.)
    if d.kind=='chicken':
        xy[:,0]*=(1.+.25*xy[:,1])
        xy[:,0]+=.085*(xy[:,1]**2-.5)
    side=np.r_[np.zeros(14),np.linspace(0.,1.,7),np.ones(14)]
    radii=np.r_[np.linspace(.025,.95,14),.986,1.,1.,1.,1.,1.,.986,np.linspace(.95,.025,14)]
    if d.kind=='chicken':
        radii=np.sqrt(radii)*(.92+.08*np.sin(side*np.pi))
    rng=np.random.default_rng(770+i)
    wav=.015*np.sin(6*a+i)+.012*np.cos(13*a+3*i)
    rough=rng.normal(0,.55,(len(side),n)).clip(-1.,1.)
    z=(side[:,None]-.5)*d.height
    z=z+(.0009 if d.kind!='chicken' else .00045)*rough
    if d.kind=='chicken':
        z=z*(.85+.14*np.sin(a)[None,:]+.12*(1.-radii[:,None]))
    xx=xy[None,:,:]*(radii[:,None]+.018*rough+wav[None,:])[:,:,None]*np.array(d.xy)
    v,f=_surface(np.dstack((xx,z)))
    cloud=np.vstack([np.c_[xy*d.xy,np.full(n,z0*d.height)] for z0 in (-.5,.5)])
    speck=rng.random(len(v))
    dye=np.tile(d.base,(len(v),1))
    if d.kind=='falafel':
        dye[speck<.105]=(.265,.354,.127)
        dye[speck>.932]=(.786,.390,.286)
    elif d.kind=='fishcake':
        dye[speck<.175]=(.966,.899,.685)
        dye[speck>.944]=(.391,.441,.159)
    elif d.kind=='toast':
        dye[np.abs(side.repeat(n)-.5)<.02]=(.623,.340,.118)
    else:
        dye*=.969+.040*np.cos(v[:,0,None]*576.+v[:,1,None]*211.+i)
    return v,f,cloud,dye*(1.+.084*rough.ravel()[:,None]),side.repeat(n),rough.ravel()


def food(stage,p,d,i,position,usd_only):
    from pxr import UsdGeom
    from robokitchen.english.cook.bridge.native import body
    v,f,hull,tint,side,rough=profile(d,i)
    obj=body(stage,p.name,position,np.eye(3),p.grams*.001,[hull],(v,f))
    p.xyz=v
    p.tint=tint
    p.side=side
    p.rough=rough
    if p.group=='chicken':
        from .fry_brush import skin
        skin(stage,p,f)
    p.color=UsdGeom.Mesh(obj.GetChild('surface')).CreateDisplayColorPrimvar('vertex')
    p.color.Set(vectors(np.clip(tint,0.,1.)**2.2))
    configure(obj,usd_only)


def configure(obj,usd_only):
    if usd_only:
        return
    from pxr import PhysxSchema as X
    X.PhysxContactReportAPI.Apply(obj).CreateThresholdAttr(0.)
    rb=X.PhysxRigidBodyAPI.Apply(obj)
    rb.CreateSleepThresholdAttr(0.)
    rb.CreateSolverPositionIterationCountAttr(20)
    rb.CreateSolverVelocityIterationCountAttr(6)
    rb.CreateMaxDepenetrationVelocityAttr(.13)
    rb.CreateAngularDampingAttr(2.1)
    X.PhysxCollisionAPI.Apply(obj.GetChild('shape_0')).CreateContactOffsetAttr(.0003)


def tool(stage,p,pos,usd_only):
    from .kitchen import loft,cylinder
    from robokitchen.english.cook.bridge.native import body
    from pxr import UsdGeom
    r=p.radius
    v,f=loft([(.35*r,-.0025),(.73*r,-.0025),(r,-.0022),
              (r,.0019),(.82*r,.0025),(.27*r,.0025)])
    o=body(stage,PAD,pos,np.eye(3),p.grams*.001,[cylinder(r,-.0025,.0025)],(v,f))
    p.xyz=v
    shade=np.tile([.044,.183,.171],(len(v),1))
    shade[np.linalg.norm(v[:,:2],axis=1)<.65*r]=(.49,.585,.574)
    UsdGeom.Mesh(o.GetChild('surface')).CreateDisplayColorPrimvar('vertex').Set(vectors(shade))
    configure(o,usd_only)
    if not usd_only:
        from pxr import UsdPhysics as P,UsdShade,PhysxSchema as X
        low=UsdShade.Material.Define(stage,'/World/ENFrySlip')
        m=P.MaterialAPI.Apply(low.GetPrim())
        m.CreateStaticFrictionAttr(.025)
        m.CreateDynamicFrictionAttr(.018)
        m.CreateRestitutionAttr(0.)
        X.PhysxMaterialAPI.Apply(low.GetPrim()).CreateFrictionCombineModeAttr('min')
        UsdShade.MaterialBindingAPI.Apply(o.GetChild('shape_0')).Bind(low,materialPurpose='physics')


def paint(parts,heat):
    for p,f in zip(parts,heat):
        a=p.side
        field=f.C[0]*(1.-a)+f.C[1]*a
        p.field=field
        browning=f.pigment[0]*(1.-a)+f.pigment[1]*a
        amount=np.clip(browning*(1.+.52*p.rough),0.,1.)[:,None]
        tint=p.tint
        if p.group=='toast':
            from .fry_dip import LIMIT
            fraction=((1.-a)*f.egg_g[0]+a*f.egg_g[1])[:,None]/LIMIT
            fraction*=np.minimum(1.,abs(a[:,None]-.5)*2.)
            tint=(1.-fraction*.48)*tint+fraction*.48*np.array([.965,.634,.135])
        if p.group=='chicken':
            white=np.clip((field[:,None]-44.)/31.,0.,1.)
            tint=(1.-white)*tint+white*np.array([.946,.865,.726])
            from .fry_brush import paint as sheen
            film=sheen(p,f.spots)
            if film is not None:
                tint=tint*(1.-film*.14)+np.array([.979,.684,.268])*(film*.14)
        surface=tint*(1.-amount)+amount*np.array([.458,.192,.069])
        p.color.Set(vectors(np.clip(surface,0.,1.)**2.2))
