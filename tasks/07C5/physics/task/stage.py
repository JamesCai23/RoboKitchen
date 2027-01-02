"""Live USD session mesh adapter. There is no second scene or offline colour pass."""
import numpy as np
from pxr import Usd,UsdGeom as G,UsdLux,UsdShade as S,Gf,Vt,UsdPhysics as P
from geometry import *
from display import Display
import json
from pathlib import Path
ROOM=Path('../references/runtime/scenes/kitchen_07').resolve()
BASE='/World/Batch/'
def vec(a):
    return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a,'f'))
def unit(a):
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1.e-12)
def material(stage,name,rough,metal):
    path='/World/Looks/C5_'+name
    m=S.Material.Define(stage,path)
    from pxr import Sdf
    t=Sdf.ValueTypeNames
    s=S.Shader.Define(stage,path+'/PBR')
    s.CreateIdAttr('UsdPreviewSurface')
    s.CreateInput('roughness',t.Float).Set(rough)
    s.CreateInput('metallic',t.Float).Set(metal)
    s.CreateInput('ior',t.Float).Set(1.46)
    if name in ['film','oil','varnish','ceramic','water','wallOil']:
        s.CreateInput('clearcoat',t.Float).Set(
            {'film':.96,'oil':1.,'varnish':.13,'wallOil':.67}.get(name,.38))
        s.CreateInput('clearcoatRoughness',t.Float).Set(.078 if name in ('oil','film','wallOil') else .14)
    if name=='oil':
        s.CreateInput('opacity',t.Float).Set(.24)
    reader=S.Shader.Define(stage,path+'/Color')
    reader.CreateIdAttr('UsdPrimvarReader_float3')
    reader.CreateInput('varname',t.Token).Set('displayColor')
    reader.CreateInput('fallback',t.Float3).Set((.48,.30,.10))
    s.CreateInput('diffuseColor',t.Color3f).ConnectToSource(reader.CreateOutput('result',t.Float3))
    m.CreateSurfaceOutput().ConnectToSource(s.CreateOutput('surface',t.Token))
    return m

class Stage:
    def __init__(self,stage,batch):
        self.s=stage
        self.geom=Display(batch)
        self.authored={}
        self.bounds={}
        self.hidden=set()
        self.models={}
        self.materials={name:material(stage,name,r,m) for name,r,m in [
            ('steel',.198,.84),('aluminium',.325,.74),('wood',.41,0),('periderm',.54,0),('flesh',.41,0),('film',.147,0),
            ('oil',.104,0),('herb',.38,0),('linen',.82,0),('water',.09,.23),('ceramic',.22,0),('varnish',.49,0),('crystal',.245,0),('wallOil',.26,0)]}
        self.materials['butcher']=S.Material.Get(stage,'/World/Looks/wood')
        G.Xform.Define(stage,'/World/Batch')
        if not any(p.IsA(P.Scene) for p in stage.Traverse()):
            ps=P.Scene.Define(stage,'/World/physics')
            ps.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1));ps.CreateGravityMagnitudeAttr(9.81)
        self.drives={}
        for item in json.loads((ROOM/'interaction.json').read_text())['joints']:
            j=stage.GetPrimAtPath(item['joint'])
            linear=j.IsA(P.PrismaticJoint)
            d=P.DriveAPI.Apply(j,'linear' if linear else 'angular')
            d.CreateMaxForceAttr(float(item['force']))
            d.CreateTargetPositionAttr(0.)
            d.CreateTargetVelocityAttr(0.)
            d.CreateStiffnessAttr(460. if linear else 36.)
            d.CreateDampingAttr(34. if linear else 4.)
            self.drives[j.GetParent().GetName()]=d
        light=UsdLux.SphereLight.Define(stage,'/World/BakeLamp')
        light.CreateIntensityAttr(7200)
        light.CreateRadiusAttr(.041)
        light.CreateColorAttr(Gf.Vec3f(1.,.78,.49))
        light.AddTranslateOp().Set(Gf.Vec3d(-1.127,2.24,1.361))
        # Fixed narrow work light across tray and serving dish. Reflections
        # on the wetted facets move with their normals and the camera.
        strip=UsdLux.RectLight.Define(stage,'/World/CounterStrip')
        strip.CreateWidthAttr(.264)
        strip.CreateHeightAttr(.081)
        strip.CreateIntensityAttr(6400.)
        strip.CreateColorAttr(Gf.Vec3f(1.,.942,.859))
        strip.AddTranslateOp().Set(Gf.Vec3d(-1.337,-.028,1.671))
        self.camera=G.Camera.Define(stage,'/World/C5Camera')
        self.camera.CreateClippingRangeAttr(Gf.Vec2f(.003,50))
        self.camera.CreateHorizontalApertureAttr(36.)
        self.camera.CreateVerticalApertureAttr(20.25)
        self.eyeOp=self.camera.AddTransformOp()
        self.view(batch,'reset')
        self.sync(batch)
    def sync(self,b):
        D=self.geom.state(b)
        for key in self.models.keys()-D.keys()-self.hidden:
            self.models[key][0].MakeInvisible()
            self.hidden.add(key)
        self.apply(D)
        self.surfaces=D

    def apply(self,D):
        for key,(p,q,c,temp,mat) in D.items():
            if key in self.hidden:
                self.models[key][0].MakeVisible()
                self.hidden.remove(key)
            prior=self.authored.get(key)
            if prior is not None and prior[3]==mat:
                if prior[0] is p and prior[1] is q and prior[2] is c:
                    continue
                if (not key.startswith("Tuber") and np.array_equal(p,prior[0]) and
                        np.array_equal(q,prior[1]) and np.array_equal(c,prior[2])):
                    continue
            self.authored[key]=(p,q,c,mat)
            if key not in self.models:
                g=G.Mesh.Define(self.s,BASE+key)
                g.CreateSubdivisionSchemeAttr('none')
                g.CreateDoubleSidedAttr(True)
                prim=g.GetPrim()
                attr=g.CreateDisplayColorPrimvar(G.Tokens.vertex)
                if mat=='butcher':
                    from pxr import Sdf
                    st=G.PrimvarsAPI(g).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,G.Tokens.vertex)
                    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(p[:,:2]*2,'f')))
                self.models[key]=[g,attr,None,-1]
            rec=self.models[key]
            g,attr,old,count=rec
            if old!=mat:
                S.MaterialBindingAPI.Apply(g.GetPrim()).Bind(self.materials[mat])
                rec[2]=mat
            if count!=len(q) or prior is None or (prior[1] is not q and not np.array_equal(q,prior[1])):
                g.CreateFaceVertexCountsAttr(Vt.IntArray(len(q),4))
                g.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(q.ravel(),'i')))
                rec[3]=len(q)
            g.CreatePointsAttr().Set(vec(p))
            self.bounds[key]=np.array([[a.min() for a in p.T],[a.max() for a in p.T]])
            g.CreateExtentAttr().Set(vec(self.bounds[key]))
            attr.Set(vec(c))
            if key.endswith(('Skin','Film')):
                mesh=self.geom.meshes[int(key[5:7])]
                g.CreateNormalsAttr().Set(vec(mesh.normals))
                g.SetNormalsInterpolation('vertex')
    def view(self,b,name):
        t=tray+[0,0,.024]
        offset=[.108,-.489,.597]; width=.845
        if name=='reset':
            t=raw+[0,0,.025];offset=[.078,-.454,.626];width=.827
        elif name.startswith('wash'):
            t=tap+[0,0,.058]; offset=[.082,.322,.109];width=.417
        elif name.startswith('dry'):
            t=b.p[0]+[0,0,.023];offset=[.097,-.181,.141];width=.257
        elif name.startswith(('knife','brace')):
            t=board+[0,0,.027];offset=[.111,-.169,.1];width=.212
        elif name.startswith('fill') and name.endswith('Across'):
            i=int(name[4:-6])
            t=b.p[i]+[0,0,.019];offset=[.041,-.135,-.089];width=.179
        elif name=='grip':
            t=b.p[SPOON]+[0,-.056,.018];offset=[.166,-.123,.259];width=.296
        elif name=='oilLift':
            t=b.p[SPOON]+[0,0,.008];offset=[.109,-.118,.231];width=.168
        elif name=='oilPour':
            t=b.p[0]+[0,0,.075];offset=[.187,-.204,.057];width=.238
        elif name=='oilCup':
            t=b.p[0]+[-.019,0,.088];offset=[.119,-.235,.047];width=.283
        elif name.startswith('crush'):
            t=b.p[13]+[0,0,.01];offset=[.063,-.145,.044];width=.107
        elif name.startswith(('drizzle','rub','baste','salt')):
            t=b.p[0]+[0,0,.058];offset=[.154,-.289,.15];width=.349
            if name.startswith('rub'):offset=[.098,-.169,.081];width=.136;t=b.p[0]+[0,0,.034]
        elif name.startswith('dip'):
            t=b.p[POT]+pool+[0,0,.014];offset=[.119,-.054,.229];width=.18
        elif name.startswith(('insert','mid','withdraw','returnT')):
            t=A([-.923,1.908,1.17]);offset=[.48,-.925,.36];width=1.21
        elif name.startswith(('first','second')):
            t=rack+[0,.031,.021];offset=[.032,-.288,.183];width=.521
        elif name=='tray':
            t=b.p[POT]+[0,0,.033];offset=[.076,-.318,.638];width=.768
        elif name=='plateSprig':
            t=b.p[19]+[0,0,.004];offset=[.025,-.058,.20];width=.169
        elif name.startswith('plate'):
            t=b.p[0]+[0,0,.025];offset=[.201,-.286,.204];width=.346
        elif name=='release':
            t=plate+[0,0,.024];offset=[.132,-.56,.632];width=.827
        elif name=='sprig':
            t=b.p[19]+[0,0,.005];offset=[.031,-.029,.171];width=.111
        elif name=='clove':
            t=b.p[13]+[0,0,.007];offset=[.077,-.029,.113];width=.086
        elif name=='detail':
            t=plate+slot[0]+[0,0,.025];offset=[.128-.006*(23-b.local),-.122,.078+.009*(23-b.local)];width=.138
        eye=t+A(offset)
        f=unit(t-eye); r=unit(np.cross(f,A([0.,0.,1.])));up=np.cross(r,f)
        mat=Gf.Matrix4d(1.)
        for i,v in enumerate([r,up,-f,eye]):mat.SetRow(i,Gf.Vec4d(*map(float,v),float(i==3)))
        self.eyeOp.Set(mat)
        self.camera.CreateFocalLengthAttr().Set(36.*norm(t-eye)/width)
        self.calibration=self.calibrate()
    def calibrate(self):
        cam=self.camera
        m=np.array(cam.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        return dict(camera=str(cam.GetPath()),eye=m[3,:3],basis_RUF=m[:3,:3]*A([[1],[1],[-1]]),
                    fx_px=1152*cam.GetFocalLengthAttr().Get()/cam.GetHorizontalApertureAttr().Get(),
                    aperture_mm=[cam.GetHorizontalApertureAttr().Get(),cam.GetVerticalApertureAttr().Get()],principal_px=[576,324],sample_center_px=[2.5,2.5],stride=4)
