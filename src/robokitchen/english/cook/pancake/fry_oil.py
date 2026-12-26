"""Finite oil capacity and a volume-conserving free-surface approximation.

The chicken probe transfers oil to the meat by brush contact. Toast
receives a measured bottle charge and carries part of its film to paper.
The fishcake and chickpea probes start with oil in the pan. No splashing.
"""
from math import pi,expm1
import numpy as np


class Oil:
    def __init__(self,d):
        self.d=d
        # The chicken recipe coats the meat rather than filling the vessel.
        # Its 14 g is transferred separately by the physical brush.
        self.wick_g=self.wick_J=self.wicked_J=0.
        self.wick_piece=None
        self.g=0. if d.kind in ('chicken','toast') else d.oil_g
        self.r={'falafel':.103,'fishcake':.104,'toast':.051,'chicken':.105}[d.kind]
        self.area=pi*self.r**2
        self.C=22.
        self.input=self.to_food=self.loss=0.
        self.bottom_J=self.draw_J=0.
        self.direct=[]
        self.touching=[]
        self.level=0.

    def open(self,T,dt):
        # Newly arrived small drops wet only part of the base. Bound
        # conductive exchange for a finite volume as g tends to zero.
        self.area_wet=min(self.area,self.g*.001/(920.*.00018))
        cap=self.g*1.92
        self.bottom_J=(cap*-expm1(-dt*1030.*self.area_wet/cap)*(T-self.C)
                       if cap and self.d.kind=='toast' else dt*1030.*self.area_wet*(T-self.C))
        self.input+=self.bottom_J
        self.draw_J=0.
        self.direct=[]
        self.touching=[]

    def contact(self,f,metal,j,contact,dt):
        fraction=0. if not self.g else .87 if self.d.kind=='toast' else .62
        source=metal*(1.-fraction)+fraction*self.C
        pre=f.C[j]
        q=f.advance(source,j,contact,dt)
        if contact:
            self.touching.append(f)
            h=f.conductance(j)
            draw=dt*self.d.area*h*fraction*(self.C-pre)
            self.draw_J+=draw
            self.direct.append(q-draw)
        else:
            self.direct.append(0.)
        return q

    def close(self,dt):
        if not self.g:
            return
        area=self.area-len(self.touching)*self.d.area
        if area<.0006:
            raise ValueError('overfilled frying vessel')
        # A film 120 microns deep remains under pressed food.
        self.level=(self.g*.001/920.-(self.area-area)*.00012)/area
        flow=dt*19.*min(area,self.area_wet)*(self.C-22.)
        self.loss+=flow
        self.to_food+=self.draw_J
        self.C+=(self.bottom_J-flow-self.draw_J)/(self.g*1.92)
        self.wick_g=self.wick_J=0.
        self.wick_piece=None
        if self.d.kind=='toast' and self.touching:
            f=self.touching[0]
            previous=getattr(f,'oil_uptake_g',0.)
            self.wick_g=min(max(0.,2.25-previous),dt*.0059 if self.C>90. else 0.)
            self.wick_piece=f
            f.oil_uptake_g=previous+self.wick_g
            self.g-=self.wick_g
            self.wick_J=1.92*self.wick_g*(self.C-22.)
            self.wicked_J+=self.wick_J
            self.level=(self.g*.001/920.-(self.area-area)*.00012)/area

    def residual(self):
        return self.input-self.loss-self.to_food-self.wicked_J-self.g*1.92*(self.C-22.)

    def snapshot(self):
        return dict(grams=self.g,temperature_C=self.C,depth_m=self.level,
                    metal_to_oil_J=self.bottom_J,oil_to_food_J=self.draw_J,
                    metal_to_food_J=self.direct,metal_debit_J=self.bottom_J+sum(self.direct),
                    residual_J=self.residual(),uptake_J=self.wicked_J,food_contact_count=len(self.touching))


def install(stage,d):
    if d.kind=='chicken':
        return None
    from pxr import UsdGeom,UsdShade,Sdf,Gf
    mesh=UsdGeom.Mesh.Define(stage,'/World/'+d.pan+'/ENFryingOil')
    mesh.CreateDoubleSidedAttr().Set(True)
    mesh.CreateSubdivisionSchemeAttr().Set('none')
    mat=UsdShade.Material.Define(stage,'/World/FryOil')
    shader=UsdShade.Shader.Define(stage,'/World/FryOil/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.167,.105,.025))
    for key,x in [('ior',1.464),('opacity',.35),('roughness',.076)]:
        shader.CreateInput(key,Sdf.ValueTypeNames.Float).Set(x)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    return mesh


def paint(mesh,t):
    from ..surface import upload
    from robokitchen.english.cook.bridge.mesh import _surface
    d=t.plan.dish
    film=t.plan.model.oil
    if mesh is None:
        return dict(meat_coating_g=sum(t.plan.model.wet.grams),brush_g=14.-sum(t.plan.model.wet.grams),
                    rendered_film_g=[p.film_g for p in t.plan.parts[1:]])
    if not film.g:
        mesh.MakeInvisible()
        return dict(pan_oil_g=0.,oil_C=None,oil_depth_mm=0.)
    if mesh.GetVisibilityAttr().Get()=='invisible':
        mesh.MakeVisible()
    a=np.arange(96)*(2*pi/96)
    r=np.linspace(.012,1.,31)[:,None]*film.r
    x,y=r*np.cos(a),r*np.sin(a)
    # Curvature is generated from measured contact locations and the
    # remaining surface moisture, with zero mean surface displacement.
    z=.00034*(r/film.r)**28+np.zeros_like(x)
    origin,R=t.k.read(d.pan)
    for i,f in enumerate(t.plan.model.food):
        if f not in film.touching:
            continue
        c=(np.asarray(t.row['pieces'][1+i]['xyz'])-origin)@R
        radial=np.hypot((x-c[0])/d.xy[0],(y-c[1])/d.xy[1])
        peak=np.exp(-((radial-1.)/.15)**2)
        j=int(t.row['pieces'][1+i]['nz']<0)
        rate=max(0.,min(1.,(film.C-99.)/31.))*(1.-f.vapor[j]/(f.m*d.water))
        z+=peak*(.00022+rate*.00027*np.sin(870*x+1120*y+106.*f.vapor[j]))
    z-=np.average(z,weights=np.broadcast_to(r,z.shape))
    v,f=_surface(np.stack((x[::-1],y[::-1],t.floor+film.level+z[::-1]),axis=2))
    # Retain only the top sheet. The vertices under a food body are hidden
    # by that body's surface. Thermal contact uses the separate thin film.
    f=f[:2*(len(r)-1)*len(a)]
    upload(mesh,v,f,np.tile([.167,.105,.025],(len(v),1)))
    return dict(pan_oil_g=film.g,oil_C=film.C,oil_depth_mm=film.level*1.e3)
