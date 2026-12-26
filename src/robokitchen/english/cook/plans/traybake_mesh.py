"""04C5 native, metric meshes. All prepared pieces exist and collide at reset."""
from __future__ import annotations
import math
import numpy as np
from ..bodies import vectors
from . import fillet_f, tray_surface
from .roasting import rounded
from .traybake_physics import PH,LH


def potato(i):
    """A coupled pair of thick baby potato rounds, with separate cut and peel."""
    from robokitchen.english.cook.bridge.mesh import _surface
    rng=np.random.default_rng(6029+i)
    theta=np.arange(56)*math.tau/56.
    xyz=[];colors=[];faces=[]
    for j in range(2):
        c,s=np.cos(theta),np.sin(theta)
        phase=rng.uniform(0.,math.tau)
        r=.0188*(1.+.026*np.cos(3.*theta+phase)+.018*np.sin(7.*theta-2*phase))
        rings=[]
        shape=[(.12,-.5),(.85,-.5),(.96,-.47),(.985,-.28),(1.,.17),(.975,.39),(.924,.484)]
        shape+=[(x,.50) for x in np.linspace(.9,.016,17)]
        for k,z in shape:
            cut=.00012*np.sin(150.*k*s+3.*k*c+phase) if z>.485 else 0.
            rings.append(np.c_[k*r*c+.00052*(i%3-1),k*r*s+.0192*(2*j-1),PH*z+cut+0.*c])
        v,f=_surface(np.array(rings))
        x,y,z=v.T
        tissue=np.tile([.974,.873,.591],(len(v),1))
        peel=np.clip((.00698-z)/.00036,0.,1.)
        tissue+=peel[:,None]*([.77,.60,.276]-tissue)
        speckle=.045*np.sin(331.*y+35.*x)*np.cos(117.*x+27.*z)
        tissue*=(1.+speckle+rng.normal(0,.022,len(x)))[:,None]
        faces.append(f+sum(map(len,xyz)));xyz.append(v);colors.append(tissue)
    hull=np.vstack([rounded(.019,.0375,.015,z,5) for z in (-PH/2,PH/2)])
    return np.vstack(xyz),np.vstack(faces),hull,np.vstack(colors)


def leek(i):
    """Cohesive support and sliced leek annuli. No liquid flow is implied."""
    from robokitchen.english.cook.bridge.mesh import _surface
    rng=np.random.default_rng(6084+i)
    base=np.array([rounded(.040*u,.082*u,min(.013,.018*u),z,9) for u,z in
        ((.91,-LH/2),(.98,-LH*.45),(1.,.0015),(.986,.0040),(.93,.0043),(.1,.0043))])
    v,f=_surface(base)
    vertices=[v];triangles=[f];rgb=[np.tile([.968,.917,.724],(len(v),1))]
    count=len(v)
    for j in range(136):
        caper=j<12
        herb=12<=j<52
        x,y=rng.uniform([-.034,-.075],[.034,.075])
        if abs(y)>.067:x*=.81
        z=rng.uniform(.0041,.00465)
        radius=rng.uniform(.0032,.0043) if caper else (.00093 if herb else rng.uniform(.0031,.0078))
        a=rng.uniform(0.,math.tau)+np.linspace(0.,math.tau if caper or herb else rng.uniform(3.,6.25),20)
        rings=[]
        prof=((.7,-.001),(1.,-.0003),(.94,.0009),(.45,.00174),(.1,.00181)) if caper else (
            (1.,-.00051),(1.,.0012),(.93,.00155),(.61,.00154),(.6,-.00051),(1.,-.00051))
        for r,h in prof:
            rings.append(np.c_[x+radius*r*np.cos(a),y+radius*r*np.sin(a)*(.76 if not herb else 2.1),
                               z+h+.00022*np.sin(a*3.)])
        points,tri=_surface(np.array(rings))
        color=np.array([.31,.344,.129]) if caper else (np.array([.12,.44,.106]) if herb else
                  rng.uniform([.48,.64,.19],[.92,.92,.56]))
        c=np.tile(color,(len(points),1))
        c*=rng.uniform(.85,1.14,(len(c),1))
        triangles.append(tri+count);vertices.append(points);rgb.append(c);count+=len(points)
    hull=np.vstack([rounded(.0395,.081,.012,z,6) for z in (-LH/2,LH/2)])
    return np.vstack(vertices),np.vstack(triangles),hull,np.vstack(rgb)


def spawn(stage,p,i,at,usd_only):
    from pxr import UsdGeom
    from robokitchen.english.cook.bridge.native import body
    if i<10:
        v,f,h,p.tint=potato(i) if i<8 else leek(i)
    else:
        v,f,h=fillet_f.mesh(i-10)
    root=body(stage,p.name,at,np.eye(3),p.grams*.001,[h],(v,f))
    if not usd_only:
        from pxr import PhysxSchema as X
        X.PhysxContactReportAPI.Apply(root).CreateThresholdAttr(0.)
        rb=X.PhysxRigidBodyAPI.Apply(root)
        rb.CreateSleepThresholdAttr(0.)
        rb.CreateSolverPositionIterationCountAttr(24)
        rb.CreateSolverVelocityIterationCountAttr(8)
        rb.CreateAngularDampingAttr(2.)
        rb.CreateMaxDepenetrationVelocityAttr(.1)
        shape=X.PhysxCollisionAPI.Apply(root.GetChild('shape_0'))
        shape.CreateContactOffsetAttr(.00028)
        shape.CreateRestOffsetAttr(0.)
    p.color=UsdGeom.Mesh(root.GetChild('surface')).CreateDisplayColorPrimvar('vertex')
    p.xyz,p.original=v,(v,f)
    if i>=10:
        p.film=np.zeros(12,dtype=bool)
        p.opacity=p.seam=0.
        fillet_f.prepare(stage,root,p,i-10)
    else:
        p.previous_tint=None
        tray_surface.matte(stage,root,.56 if i<8 else .48)
    paint(p,i)


def paint(p,i):
    if i>=10:
        fillet_f.paint(p)
        return
    state=(round(float(p.set_frac),2),round(float(p.brown),3),round(float(p.vapor/p.grams),2))
    if p.previous_tint==state:return
    p.previous_tint=state
    x,y,z=p.xyz.T
    spot=.72+.19*np.sin(154*x-217*y+i)+.16*np.cos(327*y+24*x-324*z)
    brown=(spot*p.brown+.16*p.vapor/p.grams).clip(0.,1.)
    cooked=p.tint+(np.array([.97,.746,.319])-p.tint)*(.19*p.set_frac)
    rgb=cooked+brown[:,None]*(np.array([.47,.193,.048])-cooked)
    p.color.Set(vectors(np.clip(rgb,0.,1.)**2.2))
