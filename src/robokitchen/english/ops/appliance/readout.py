"""Small native USD seven-segment readouts, visible in review cameras."""
from __future__ import annotations


class Meter:
    def __init__(self,stage,name,p,*,up=True,scale=.62,color=(1.,.54,.12),parent='/World',facing=1,suffix='C'):
        from ..services import bodies,thermometer
        from pxr import Gf,UsdGeom as G,UsdShade as S,Sdf
        path=parent+'/'+name
        root=G.Xform.Define(stage,path)
        root.AddTranslateOp().Set(Gf.Vec3d(*p))
        if facing==-1:
            root.AddRotateZOp().Set(180.)
        if up:
            root.AddRotateXOp().Set(-90.)
        root.AddScaleOp().Set(Gf.Vec3f(scale))
        bodies.shape(stage,root.GetPrim(),'Recess',(0,0,0),(.162,.005,.060),(.009,.014,.018),contact=False)
        mat=S.Material.Define(stage,path+'/Glow')
        sh=S.Shader.Define(stage,path+'/Glow/Surface')
        sh.CreateIdAttr('UsdPreviewSurface')
        sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        sh.CreateInput('emissiveColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
        self.segments={}
        self.suffix=suffix
        for name,x,z,w,h in thermometer.positions():
            part=bodies.shape(stage,root.GetPrim(),name,(x,-.0032,z),(w,.001,h),color,contact=False)
            S.MaterialBindingAPI.Apply(part.GetPrim()).Bind(mat)
            part.MakeInvisible()
            self.segments[name]=part
        if suffix=='%':
            for label,x,z,w,h in [('top',.049,.012,.008,.008),('bottom',.067,-.012,.008,.008),
                                  ('stroke',.058,0.,.004,.047)]:
                part=bodies.shape(stage,root.GetPrim(),'Percent_'+label,(x,-.0032,z),(w,.001,h),color,contact=False)
                if label=='stroke':
                    rotation=part.AddRotateYOp()
                    rotation.Set(27.)
                    offset,size,_=part.GetOrderedXformOps()
                    part.SetXformOpOrder([offset,rotation,size])
                S.MaterialBindingAPI.Apply(part.GetPrim()).Bind(mat)
        self.active=set()
        self.last=None
        self.publish(22.)

    def publish(self,value):
        from ..services import thermometer
        digit=thermometer.reading(value)
        if digit!=self.last:
            current=thermometer.visible(digit)
            if self.suffix=='%':
                current={n for n in current if not n.startswith('L3')}
            if self.suffix=='r':
                current={n for n in current if not n.startswith('L3')}|{'L3e','L3g'}
            for label in self.active-current:
                self.segments[label].MakeInvisible()
            for label in current-self.active:
                self.segments[label].MakeVisible()
            self.active=current
            self.last=digit
        return digit
