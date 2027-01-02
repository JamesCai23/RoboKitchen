from collections import defaultdict
from pathlib import Path
import math
import json
import numpy as np
from pxr import Gf,Sdf,Usd,UsdGeom as G,UsdPhysics as P,UsdShade as S,UsdLux,Vt
from .geometry import piece,leaf,spindle,noise
from .film import coating,substrate,seat
from concurrent.futures import ThreadPoolExecutor
from .support import ware
from .lanes import KitchenLane
from .prep import shape,DIE,FORK

from .solver import *
from pxr import UsdUtils

# The hot arrays here are packed numeric USD attributes. Compare bytes
# directly, without building a temporary boolean array or reducing all its
# entries. Signed zero changes may cause a harmless extra publication.
import ctypes
_match=ctypes.PyDLL(None).memcmp
_match.argtypes=(ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t)
_match.restype=ctypes.c_int
def same_values(a,b):
    if a is b:return True
    if a.shape!=b.shape or a.dtype!=b.dtype:return False
    if not (a.flags.c_contiguous and b.flags.c_contiguous):return np.array_equal(a,b)
    return _match(a.ctypes.data,b.ctypes.data,a.nbytes)==0

def vec(a): return Gf.Vec3d(*map(float,a))


class Scene:
    def __init__(self,stage,refs,k):
        u,v=np.meshgrid(np.linspace(-1,1,11),np.linspace(-1,1,5))
        a=np.arange(u.size).reshape(u.shape)
        self.shaving_grid=(u,v,np.stack((a[:-1,:-1],a[1:,:-1],a[1:,1:],a[:-1,1:]),-1).reshape(-1,4))
        self.lane=KitchenLane();self.kitchen_tick=0;self.pending_step=None
        self.layers=ThreadPoolExecutor(max_workers=4,thread_name_prefix='emulsion')
        self.textures={};self.k=k;self.transforms={};self.surfaces={};self.films={};self.cache={};self.drops={};self.cmd={}
        self.stage=stage; self.refs=refs
        self.records={}; self.groups={}; self.bonds=[]; self.meshes={}; self.cups={}
        self.ops={}; self.home={}; self.drives={}
        G.Xform.Define(stage,ROOT)
        scene=P.Scene.Define(stage,'/World/physics')
        scene.CreateGravityDirectionAttr((0,0,-1)); scene.CreateGravityMagnitudeAttr(9.81)

        for item in json.loads((refs/'runtime/scenes/kitchen_08/interaction.json').read_text())['loose']:
            prim=stage.GetPrimAtPath(item)
            P.RigidBodyAPI(prim).CreateKinematicEnabledAttr(True)
        board=stage.GetPrimAtPath('/World/BreadBoard')
        board.GetAttribute('xformOp:translate').Set(vec(BOARD-[0,0,.016]))
        for name in ['BakeDoor','BakeDial','RightGas']:
            d=P.DriveAPI.Apply(stage.GetPrimAtPath('/World/'+name+'/actuator'),'angular')
            d.CreateTypeAttr('force'); d.CreateMaxForceAttr(48 if name=='BakeDoor' else 7)
            d.CreateDampingAttr(3.); d.CreateStiffnessAttr(45.); d.CreateTargetPositionAttr(0.)
            self.drives[name]=d
        self.foodmat=S.Material.Define(stage,ROOT+'/FoodMaterial')
        sh=S.Shader.Define(stage,ROOT+'/FoodMaterial/Shader'); sh.CreateIdAttr('UsdPreviewSurface')
        reader=S.Shader.Define(stage,ROOT+'/FoodMaterial/Color'); reader.CreateIdAttr('UsdPrimvarReader_float3')
        reader.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('displayColor')
        reader.CreateOutput('result',Sdf.ValueTypeNames.Float3)
        sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(reader.ConnectableAPI(),'result')
        sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.42)
        self.foodmat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
        self.wet=S.Material.Define(stage,ROOT+'/CutMuscle')
        surface=S.Shader.Define(stage,ROOT+'/CutMuscle/PBR')
        surface.CreateIdAttr('UsdPreviewSurface')
        # Keep the primvar reader inside its own material network. An RTX
        # material graph cannot resolve a sibling material's primvar reader.
        fibre=S.Shader.Define(stage,ROOT+'/CutMuscle/Fibre')
        fibre.CreateIdAttr('UsdPrimvarReader_float3')
        fibre.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('displayColor')
        fibre.CreateOutput('result',Sdf.ValueTypeNames.Float3)
        diffuse=surface.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f)
        diffuse.Set((.86,.77,.64))
        diffuse.ConnectToSource(fibre.ConnectableAPI(),'result')
        surface.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.345)
        self.wet.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(),'surface')
        self.gloss=self.material('Emulsion',(.94,.846,.66),.172)
        shader=S.Shader.Get(stage,ROOT+'/Emulsion/PBR')
        read=S.Shader.Define(stage,ROOT+'/Emulsion/Layer')
        read.CreateIdAttr('UsdPrimvarReader_float3')
        read.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('displayColor')
        read.CreateOutput('result',Sdf.ValueTypeNames.Float3)
        coverage=S.Shader.Define(stage,ROOT+'/Emulsion/Transmission')
        coverage.CreateIdAttr('UsdPrimvarReader_float')
        coverage.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('displayOpacity')
        coverage.CreateInput('fallback',Sdf.ValueTypeNames.Float).Set(.43)
        coverage.CreateOutput('result',Sdf.ValueTypeNames.Float)
        shader.CreateInput('opacity',Sdf.ValueTypeNames.Float).ConnectToSource(coverage.ConnectableAPI(),'result')
        shader.GetInput('diffuseColor').ConnectToSource(read.ConnectableAPI(),'result')
        self.steel=self.material('Steel',(.42,.46,.49),.25,.86)
        self.glaze=self.material('Glaze',(.78,.81,.76),.2)
        self.teal=self.material('Enamel',(.043,.13,.12),.24,.25)
        self.wood=self.material('Walnut',(.19,.088,.029),.44)
        self.sheen=self.material('OilFilm',(.83,.69,.24),.155)
        S.Shader.Get(stage,ROOT+'/OilFilm/PBR').CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(.135)
        self.milk=self.material("Cream",(.89,.82,.68),.18);self.fixtures(); self.food(); self.tools()
        for n in ('WorkLight','Fill','BoardSoftbox'):
            l=UsdLux.SphereLight.Define(stage,ROOT+'/'+n)
            l.CreateRadiusAttr(.36); l.CreateIntensityAttr(620 if n=='WorkLight' else 195 if n=='BoardSoftbox' else 230)
            l.AddTranslateOp().Set(vec((.84,-2.8,2.05) if n=='WorkLight' else (-.09,-.15,1.42) if n=='BoardSoftbox' else (.0,-.48,1.78)))

    def material(self,name,c,rough,metal=0):
        m=S.Material.Define(self.stage,ROOT+'/'+name)
        s=S.Shader.Define(self.stage,ROOT+'/'+name+'/PBR'); s.CreateIdAttr('UsdPreviewSurface')
        for k,v,t in [('diffuseColor',c,Sdf.ValueTypeNames.Color3f),('roughness',rough,Sdf.ValueTypeNames.Float),('metallic',metal,Sdf.ValueTypeNames.Float)]:
            s.CreateInput(k,t).Set(v)
        m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(),'surface'); return m

    def bind(self,prim,material): S.MaterialBindingAPI.Apply(prim).Bind(material)

    def box(self,path,pos,size,mat=None,hit=True):
        g=G.Cube.Define(self.stage,path); g.CreateSizeAttr(1.)
        g.AddTranslateOp().Set(vec(pos)); g.AddScaleOp().Set(vec(size))

        if mat: self.bind(g.GetPrim(),mat)
        else: g.CreateVisibilityAttr('invisible')
        return g

    def mesh(self,path,geo,material=None):
        p,f,c=geo
        mesh=G.Mesh.Define(self.stage,path)
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromBuffer(np.ascontiguousarray(p,dtype='f').ravel()))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f),f.shape[1],dtype='i')))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(f.ravel(),dtype='i')))
        mesh.CreateSubdivisionSchemeAttr('none'); mesh.CreateDoubleSidedAttr(True)
        if c is not None:
            pv=mesh.CreateDisplayColorPrimvar('vertex'); pv.Set(Vt.Vec3fArray.FromBuffer(np.ascontiguousarray(c,dtype='f').ravel()))
        self.bind(mesh.GetPrim(),material or self.foodmat)
        return mesh

    def bowl(self,name,center,r,h,material):
        root=G.Xform.Define(self.stage,ROOT+'/'+name); root.AddTranslateOp().Set(vec(center))
        # Closed section includes foot, wall, rounded lip and true concave floor.
        profile=None
        if name=='DressingBowl' or name.startswith('Cup_'):
            profile=[(.0001,.0005),(.81*r,.0005),(.88*r,.004),(.96*r,.68*h),(r,.96*h),
                     (.985*r,h),(.942*r,h),(.92*r,.9*h),(.85*r,.008),(.81*r,.005),(.0001,.005)]
        if name=='DressingBowl':
            # A straight lower wall backs both fork strokes.
            profile=profile[:8]+[(.062,.025),(.062,.005),(.0001,.005)]
        self.mesh(str(root.GetPath())+'/Ware',ware(r,h,profile),material)
        return root

    def fixtures(self):
        # Stationary utensil rail on the butcher block supports the released tools.
        self.box(ROOT+'/ToolRail',[.59,-1.972,1.0145],[1.33,.054,.017],self.wood)
        for i,x in enumerate([.0,1.12]):
            self.box(ROOT+'/ToolFoot'+str(i),[x,-1.972,.963],[.033,.038,.098],self.steel)
        self.bowl('MixingBowl',SALAD,.189,.095,self.teal)
        self.bowl('DressingBowl',DRESS,.074,.044,self.glaze)
        for i,p in enumerate(PLATES): self.bowl('Plate'+str(i+1),p,.131,.023,self.glaze)
        path=self.frame('sheet')
        self.box(path+'/Pan', [0,0,0],[.315,.232,.005],self.steel)
        for axis,edge in enumerate([.155,.113]):
            for sign in (-1,1):
                p=[0,0,.009];p[axis]=sign*edge
                self.box(path+'/Lip%d%d'%(axis,sign+1),p,[.004,.232,.019] if axis==0 else [.315,.004,.019],self.steel)

        for n,p in CUPS.items():self.bowl('Cup_'+n,p,.056,.028,self.glaze)

    def frame(self,n):
        path=self.k.records[n][0]
        g=G.Xform.Define(self.stage,path)
        self.transforms[n]=g.AddTranslateOp(),g.AddOrientOp(),g
        return path
    def food(self):
        for n,geo in self.k.geo.items():
            path=self.frame(n)
            i=self.k.ix[n]
            if self.k.b[i,KIND] in (1,2):substrate(self,i)
            for region,data in geo.items():
                self.surfaces[n,region]=self.mesh(path+'/'+region,data,self.wet if n.startswith('breast') and region=='Inside' else None)
        for n in COL:
            for kind in ['Pool','Flow']:
                if kind=='Pool':
                    angles=np.arange(96)*np.pi/48
                    profile=[(.001,0),(1.,0),(1.,.88),(.99,1.016),(.94,1.),(.78,1.),(.4,1.),(.001,1.)]
                    p=np.concatenate([np.c_[r*np.cos(angles),r*np.sin(angles),np.full(96,z)] for r,z in profile])
                    index=np.arange(len(p)).reshape(-1,96)
                    f=np.stack((index[:-1],np.roll(index[:-1],-1,1),np.roll(index[1:],-1,1),index[1:]),-1).reshape(-1,4)
                    o=self.mesh(ROOT+'/Pool_'+n,(p,f,None),self.material('Stock_'+n,COL[n],.23))
                    self.drops[n]=(o,o.AddTranslateOp(),o.AddScaleOp())
                else:
                    points=G.Points.Define(self.stage,ROOT+'/Flow_'+n);points.CreateDisplayColorAttr([COL[n]])
                    self.drops['flow_'+n]=points
        for n in ['shaved','grated','parmesan']:
            o=G.Points.Define(self.stage,ROOT+'/Flow_'+n);o.CreateDisplayColorAttr([(.95,.82,.52)])
            self.drops['flow_'+n]=o
        self.fleckmat=self.material('ParmesanIvory',(.94,.82,.56),.47)
        self.pepper=self.material('GroundPepper',(.052,.028,.014),.7)
        self.oil=self.material("Oil",(.46,.30,.051),.12)
    def tools(self):
        for n in TOOLS:
            path=self.frame(n)
            if n=='spoon':
                self.mesh(path+'/Haft',spindle(.127,.017,.016,[.2,.1,.04],3)['Skin'],self.wood).AddTranslateOp().Set(vec([.144,0,.081]))
                shank=self.box(path+'/Shank',[.059,0,.051],[.080,.008,.005],self.steel)
                shank.AddRotateYOp().Set(-47.)
            elif n=='fork':
                length,span,pitch,r,t=FORK
                for j in range(4):
                    self.box(path+'/Tine'+str(j),[(j-1.5)*pitch,0,length/2],[2*r,2*t,length],self.steel)
                self.box(path+'/Neck',[0,0,.032],[2*span,.003,.005],self.steel)
                self.box(path+'/Stem',[0,0,.042],[.009,.003,.017],self.steel)
                self.box(path+'/Tang',[.030,0,.052],[.065,.006,.005],self.steel)
                self.mesh(path+'/Haft',spindle(.116,.017,.015,[.2,.1,.04],3)['Skin'],self.wood).AddTranslateOp().Set(vec([.108,0,.052]))
            elif n!='tongs':
                self.mesh(path+'/Haft',spindle(.118,.020,.021,[.2,.1,.04],3)['Skin'],self.wood).AddTranslateOp().Set(vec([.153 if n=='knife' else .107,0,.029]))
                self.box(path+'/Shank',[.101 if n=='knife' else .04,0,.022],[.051,.009,.006],self.steel)
            if n=='fork':continue
            if n=='crusher':
                span,width,pitch,r=DIE
                for j in range(-8,9):
                    self.box(path+'/Die'+str(j+8),[j*pitch,0,.0015],[2*r,width*2,.003],self.steel)
                for j in range(2):
                    self.box(path+'/Band'+str(j),[0,(2*j-1)*width,.004],[2*span,.003,.007],self.steel)
                    self.box(path+'/Arch'+str(j),[.029,(2*j-1)*.019,.013],[.008,.007,.021],self.steel)
                self.box(path+'/Axle',[.029,0,.021],[.008,.044,.007],self.steel)
            elif n=='grater':
                # Stamped stainless rasp with open slits and protruding lips.
                for j in range(2):self.box(path+'/Side'+str(j),[.003,(j-.5)*.053,.006],[.065,.003,.006],self.steel)
                for j in range(10):
                    self.box(path+'/Slat'+str(j),[.006*j-.026,0,.004],[.0042,.051,.0018],self.steel)
                    for l in range(6):
                        a=path+'/Tooth'+str(j)+'_'+str(l)
                        g=self.box(a,[.006*j-.025,(l-2.5)*.008+.001*(-1)**j,.002],[.003,.0057,.0013],self.steel)
                        g.AddRotateYOp().Set(46.)
                self.box(path+'/CrossBar',[.035,0,.013],[.009,.052,.021],self.steel)
            elif n=='knife':
                pts=np.array([[0,0,0],[.100,0,0],[.100,0,.034],[.025,0,.022]])
                taper=np.array([.00012,.00012,.0013,.00081])[:,None]*[0,1,0]
                pts=np.vstack((pts-taper,pts+taper))
                self.mesh(path+'/Edge',(pts,np.array([[0,1,2,3],[4,5,6,7],[1,5,6,2],[3,7,4,0],[0,1,5,4],[3,2,6,7]]),None),self.steel)
            elif n=='tongs':
                self.jaws=[]
                # Articulated kitchen tongs. A hinged neck clears the
                # pan wall, straightening during the lifted half-roll.
                end=G.Xform.Define(self.stage,path+'/Handle')
                self.handle=end.AddTranslateOp()
                self.box(path+'/Handle/Pivot',[0,0,0],[.016,.018,.012],self.steel)
                self.mesh(path+'/Handle/Grip',spindle(.095,.018,.016,[.2,.1,.04],4)['Skin'],self.wood).AddTranslateOp().Set(vec([.043,0,0]))
                for j in range(2):
                    joint=G.Xform.Define(self.stage,path+'/Jaw'+str(j))
                    sub=str(joint.GetPath())
                    sign=2*j-1
                    self.box(sub+'/Pad',[0,sign*.001,0],[.016,.002,.012],self.steel)
                    for v in range(4):
                        self.mesh(sub+'/Scallop'+str(v),spindle(.005,.003,.014,[.5,.5,.5],j)['Skin'],self.steel).AddTranslateOp().Set(vec([.004*(v-1.5),sign*.0016,0]))
                    neck=G.Xform.Define(self.stage,sub+'/Neck')
                    neck.AddTranslateOp().Set(vec([.005,sign*.0035,0]))
                    self.box(sub+'/Neck/Arm',[.0425,0,0],[.085,.004,.009],self.steel)
                    self.box(sub+'/Seat',[.005,sign*.0035,0],[.006,.006,.011],self.steel)
                    g=G.Xform.Define(self.stage,sub+'/Spring')
                    self.box(str(g.GetPath())+'/Shank',[.5,0,0],[1,.004,.009],self.steel)
                    self.jaws.append((joint.AddTranslateOp(),neck.AddRotateYOp(),g.AddTranslateOp(),g.AddRotateZOp(),g.AddScaleOp()))
            elif n=='whisk':
                for j in range(7):
                    t=np.linspace(0,2*np.pi,48)
                    p=np.stack((.006+.021*np.cos(t),.019*np.sin(t)*np.cos(.45*j),.019+.019*np.sin(t)*np.sin(.45*j)),axis=1)
                    g=G.BasisCurves.Define(self.stage,path+'/Wire'+str(j));g.CreateTypeAttr('linear')
                    g.CreateCurveVertexCountsAttr([len(p)]);g.CreatePointsAttr([Gf.Vec3f(*map(float,q)) for q in p]);g.CreateWidthsAttr([.0016]);g.SetWidthsInterpolation('constant');self.bind(g.GetPrim(),self.steel)
            elif n=='spoon':
                t,u=np.meshgrid(np.arange(36)*np.pi/18,np.linspace(.001,1,11))
                p=np.c_[.035*np.cos(t.ravel())*u.ravel(),.024*np.sin(t.ravel())*u.ravel(),.023*u.ravel()**2]
                idx=np.arange(len(p)).reshape(t.shape)
                f=np.stack((idx[:-1],np.roll(idx[:-1],-1,1),np.roll(idx[1:],-1,1),idx[1:]),-1).reshape(-1,4)
                self.mesh(path+'/Ladle',(p,f,None),self.steel)
                p[:,2]=.023+.00035*(u.ravel()**8)
                self.contents=self.mesh(path+'/Charge',(p,f,None),self.milk)
                self.contents_scale=self.contents.AddScaleOp()
            else:
                count=4 if n=='fork' else 2 if n=='peeler' else 10
                for j in range(count):
                    self.box(path+'/Teeth'+str(j),[0,(j-(count-1)/2)*.023/count,.003],[.036,.015/count,.006],self.steel)
                self.box(path+'/Collar',[.019,0,.013],[.01,.027,.022],self.steel)
                if n=='peeler':self.box(path+'/SteelEdge',[0,0,.001],[.004,.019,.0018],self.steel)
    def attach(self):
        from pxr import PhysxSchema
        api=PhysxSchema.PhysxSceneAPI.Apply(self.stage.GetPrimAtPath('/World/physics'))
        api.CreateEnableGPUDynamicsAttr(False)
        api.CreateBroadphaseTypeAttr('MBP');api.CreateSolverTypeAttr('TGS')
        import omni.physx
        self.sim=omni.physx.get_physx_simulation_interface()
        self.eng=omni.physx.get_physx_interface()
        self.sid=UsdUtils.StageCache.Get().Insert(self.stage).ToLongInt()
        self.sim.attach_stage(self.sid)
        self.sim.simulate(1e-6,0.);self.sim.fetch_results()
    def step(self):
        # The room sees only these three drives. Contacts, cookware heat and
        # loads are owned by the 240 Hz kernel. Queue at most one camera period
        # of independent kitchen work. No USD writer runs during readback.
        cam=self.k.sensor
        self.pending_step=self.lane.send(self.advance_room,self.k.tick,tuple(self.k.oven_drive.items()))
        if not cam.current:self.pending_step.result()

    def advance_room(self,tick,drives):
        start=time.monotonic()
        if tick!=self.kitchen_tick+1:raise RuntimeError(('room step order',self.kitchen_tick,tick))
        for n,target in drives:
            if self.cmd.get(n)!=target:
                self.cmd[n]=target
                self.drives[n].GetTargetPositionAttr().Set(float(target))
                if n=='RightGas':self.stage.GetPrimAtPath('/World/Burn1').GetAttribute('visibility').Set('inherited' if target>0 else 'invisible')
        for j in range(3):
            self.sim.simulate(1./60,(tick-1)*.05+j/60.)
            self.sim.fetch_results()
        self.kitchen_tick=tick
        return start,time.monotonic()
    def rest(self):
        # Only when the food assembly is in static equilibrium.
        for j in range(60):
            self.sim.simulate(1./60,self.k.tick*.05-1+j/60.)
            self.sim.fetch_results()
    def close(self):
        self.layers.shutdown(wait=True)
        self.sim.detach_stage()

    from .coloring import colours
    def prepare(self):
        # Numerical work on the current post-contact fields, including standalone
        # Vt values. No call into USD, PhysX, Kit or the camera from this lane.
        jobs=self.project_layers()
        # Standalone Gf values only. The Kit lane still owns every USD write.
        changes=[]
        q=self.k.q
        for n,(tr,ori,_) in self.transforms.items():
            i=self.k.ix[n]
            pos,quat=tuple(self.k.b[i,:3]),tuple(q[i])
            if pos!=self.cache.get(('translation',n)):
                changes.append((tr,vec(pos)))
                self.cache['translation',n]=pos
            if quat!=self.cache.get(('orientation',n)):
                changes.append((ori,Gf.Quatf(float(quat[3]),Gf.Vec3f(*map(float,quat[:3])))))
                self.cache['orientation',n]=quat
        if jobs is None:return (changes,[],[])
        additions,hidden,created=self.garnish(jobs)
        additions.extend(changes)
        return additions,hidden,created

    def sync(self,prepared=None):
        k=self.k
        changes,hidden,created=self.prepare() if prepared is None else prepared

        if hasattr(self,'eng'):self.eng.update_transformations(False,True,True)
        opening=k.link[5:7] if k.link[0]==2 else k.jaw_home
        bend=1.07*np.cos(k.b[k.ix['tongs'],R])
        end=.005+.085*np.cos(bend);rise=.085*np.sin(bend)
        grip=(bend,*opening)
        if grip!=self.cache.get('jaws'):
            self.cache['jaws']=grip
            self.handle.Set(vec([end+.048,0,rise]))
            for j,(loc,arm,tr,rz,scale) in enumerate(self.jaws):
                y=opening[j];off=(2*j-1)*.0035
                arm.Set(float(-np.degrees(bend)))
                loc.Set(vec([0,y,0]));tr.Set(vec([end,off,rise]))
                rz.Set(float(np.degrees(np.arctan2(-y-off,.048))))
                scale.Set(vec([np.hypot(.048,y+off),1,1]))
        load=sum(m/DENS[n] for n,m in k.spoon.items())
        if load!=self.cache.get('ladle'):
            self.cache['ladle']=load
            u=max(.00001,min(1.,load/(np.pi*.035*.024*.023*.5)))**.25
            self.contents_scale.Set(vec([u,u,u*u]))
            self.contents.CreateVisibilityAttr().Set('inherited' if load>1.e-10 else 'invisible')
        # Block notices only for already initialised attribute writes.
        # No new prim or attribute is defined inside this block.
        if not hasattr(self,'attrs'):
            self.attrs={key:(mesh.GetPointsAttr(),mesh.GetDisplayColorPrimvar()) for key,mesh in self.surfaces.items()}
        raw=k.b
        keys=np.round(np.column_stack((raw[:,LO:HI+1],raw[:,M],k.h[:,3:5],k.h[:,12:15])),5)
        bound=np.round(k.bound,6)
        for n,(tr,ori,root) in self.transforms.items():
            i=k.ix[n];d=k.b[i]
            if n not in k.geo:continue
            if n=='parmesan' and d[M]<1e-8 and not self.cache.get('depleted'):
                root.CreateVisibilityAttr().Set('invisible')
                self.cache['depleted']=True
            key=tuple(keys[i])
            squeeze=k.link[0]==2 and i==int(k.link[2])
            key+=(squeeze,tuple(opening) if squeeze else None,k.wear.get(n),tuple(bound[i]))
            if self.cache.get(n)==key:continue
            self.cache[n]=key
            shape_key=(squeeze,tuple(opening) if squeeze else None)
            # The static tissue coordinates change only at a jaw constraint.
            post_points=d[KIND] in (3,4,5) or (d[KIND]==2 and self.cache.get(('pressed',n))!=shape_key)
            self.cache['pressed',n]=shape_key
            for reg,(p,f,c) in k.geo[n].items():
                points,pigment=self.attrs[n,reg];pts=p.copy() if post_points else None
                if d[KIND]==3:
                    span=np.ptp(p[:,2]);scale=(d[LO]+d[HI])/span
                    # Retain rib relief in the unfolded, loaded leaf.
                    pts[:,2]*=scale
                if d[KIND]==4:pts[:,2]=(p[:,2]+d[LO])*d[M]/d[INITIAL]-d[LO]
                if d[KIND]==5:pts=shape(k,n,p)
                if post_points and squeeze:
                    weight=np.clip((.013-abs(pts[:,0]))/.005,0,1)*np.clip((.009-abs(pts[:,2]))/.003,0,1)
                    pts[:,1]+=weight*(np.clip(pts[:,1],*opening)-pts[:,1])
                if post_points:changes.append((points,Vt.Vec3fArray.FromBuffer(np.ascontiguousarray(pts,dtype='f').ravel())))
                if d[KIND] in (1,2):
                    self.publish_color(changes,n,reg,p,c,pigment)
        with Sdf.ChangeBlock():
            for attr,value in changes:attr.Set(value)
        for n,col in COL.items():
            obj,tr,sc=self.drops[n]
            pos=DRESS if n=='dressing' else CUPS[n]
            m=sum(k.pool.values()) if n=='dressing' else k.reserve[n]
            if self.cache.get(('cup',n))==m:continue
            self.cache['cup',n]=m
            r,h=k.vessel(n,m)
            tr.Set(vec(pos+[0,0,.005]));sc.Set(vec([r,r,max(.000001,h)]))
            obj.CreateVisibilityAttr().Set('inherited' if m>1.e-7 else 'invisible')
        for n in list(COL)+['parmesan','shaved','grated']:
            obj=self.drops['flow_'+n]
            parcels=[(p,m) for lot,m,p,*_ in k.flight if lot==n]
            run=tuple((*p,m) for p,m in parcels)
            if self.cache.get(('flow',n))==run:continue
            self.cache['flow',n]=run
            obj.CreatePointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*map(float,p)) for p,m in parcels]))
            obj.CreateWidthsAttr().Set([float(2*(m*.75/(np.pi*DENS.get(n,1140)))**(1/3)) for p,m in parcels])
        for obj in hidden:obj.CreateVisibilityAttr().Set('invisible')
        if created:self.add_deposits(created)

    def publish_color(self,changes,n,reg,p,c,pigment):
        col=self.colours(n,reg,p,c)
        key=('published',n,reg)
        if self.cache.get(key) is not col:
            # Distinct double inputs sometimes author identical USD float colors.
            src=np.ascontiguousarray(col,dtype='f')
            old=self.cache.get(('stage_color',n,reg))
            if old is None or not same_values(src,old):
                changes.append((pigment,Vt.Vec3fArray.FromBuffer(src.ravel())))
                self.cache['stage_color',n,reg]=src
            self.cache[key]=col

    def project_layers(self):
        # Build deposits in the receiving tissue's coordinates. A deposit cannot
        # follow the spoon after landing or change parent when the dish moves.
        k=self.k
        key=(len(k.film),len(k.chips),sum(map(len,k.captured.values())),k.stir,
             np.round(np.fromiter((q[2] for q in k.film),float,len(k.film)),7).tobytes(),tuple(k.h[1:33,15]>0),tuple(np.round(k.bound[1:17].ravel(),8)),k.link[0]==2,k.link[2] if k.link[0]==2 else None)
        if key==self.cache.get('layers'):return
        self.cache['layers']=key
        jobs=defaultdict(lambda:defaultdict(list))
        for i,n,m,local in k.film:
            if n=='dressing' and m>=1.e-8:
                sign=(1 if local[2]>=0 else -1) if k.b[i,KIND]==3 else 0
                jobs[i][sign].append((m,local))
        def coat(i,sides):
            return [coating(self,i,sign,sources) for sign,sources in sides.items()]
        # Both sides share a substrate. For leaves pigment is the immutable
        # blade color. Avoid dispatching a worker if the entire coat is stable.
        tasks={};pending=[]
        for i,sides in jobs.items():
            if k.b[i,KIND]==3:
                inputs=(k.b[i,LO],k.b[i,HI],tuple(k.bound[i]),tuple(k.coat_mass[i,0]),
                        tuple((sign,tuple((m,tuple(p)) for m,p in lot)) for sign,lot in sides.items()))
                slot=('blade',i)
                old=self.cache.get(slot)
                if old is None or old[0]!=inputs:
                    self.cache[slot]=inputs,self.layers.submit(coat,i,sides)
                tasks[i]=self.cache[slot][1],None
            else:
                tasks[i]=None
                pending.append((i,sides))
        # Several cells per dispatch reduce Python future and wakeup overhead.
        # Each task owns disjoint substrates. Always publish in source order.
        def packet(batch):
            return [coat(i,sides) for i,sides in batch]
        step=4 if len(pending)>=16 else 1
        for start in range(0,len(pending),step):
            batch=pending[start:start+step]
            job=self.layers.submit(packet,batch)
            for j,(i,_) in enumerate(batch):tasks[i]=job,j
        return tasks

    def particles(self):
        k=self.k
        chunks=defaultdict(list)
        # Salt, pepper and cheese collections change only at deposit or
        # pickup. Reuse their complete assembly only after oil absorption.
        if np.all(k.h[1:33,15]>0):
            token=(len(k.film),len(k.chips),tuple((n,len(v)) for n,v in k.captured.items()),
                   k.b[33:49,LO:HI+1].tobytes())
            if self.cache.get('dry_inputs')==token:return self.cache['dry_chunks']
        else:token=None
        # Work in the receiving material's local frame. Reuse a deposited
        # particle only when its seed, kind, mass, origin and substrate match.
        previous=self.cache.get('particles',{})
        particles={}
        def chip(parent,kind,m,center,seed,sign=1,vertices=None,scale=None):
            key=parent,kind,m,tuple(center),seed,sign,scale
            target=chunks[parent,'cheese' if kind in ('shaved','grated') else kind]
            if key in previous:
                particles[key]=previous[key]
                target.extend(previous[key])
                return
            left=len(target)
            build_chip(parent,kind,m,center,seed,sign,vertices)
            particles[key]=target[left:]
        def build_chip(parent,kind,m,center,seed,sign,vertices):
            rng=np.random.default_rng(seed)
            def anchor(dx,dy):
                target=center+[rng.uniform(-dx,dx),rng.uniform(-dy,dy),0.]
                if vertices is None:return target
                return vertices[seat(len(vertices),vertices,target[0],target[1],sign*.0012)]
            if kind in ('shaved','grated'):
                count=max(1,round(m/(.00042 if kind=='shaved' else .000056)))
                for j in range(count):
                    u,v,f=self.shaving_grid
                    r=(m/count/.00055)**.36
                    a=rng.uniform(-3.14,3.14)
                    x=r*.015*u*(1+.067*rng.normal(size=u.shape))
                    y=r*(.0058 if kind=='shaved' else .0018)*v*(1+.17*np.cos(7*u+seed))
                    # The centre vertex seats on the receiving skin. Both
                    # edges curl away from it in the local material frame.
                    z=sign*r*.005*(u**2+.17*v**2)
                    pts=np.c_[(x*np.cos(a)-y*np.sin(a)).ravel(),(x*np.sin(a)+y*np.cos(a)).ravel(),z.ravel()]
                    pts+=anchor(.023,.022)
                    chunks[parent,'cheese'].append((pts,f,np.zeros_like(pts)))
            else:
                wet=kind in ('dressing','olive_oil')
                r=min(.014,(m/(np.pi*1700))**(1/3))
                npts=1 if wet else 3
                for _ in range(npts):
                    a=rng.uniform(-3.14,3.14)
                    rx,ry,rz=(r*1.48,r*.8,r*.42) if wet else (.00074,.00061,.00043)
                    p,f,c=spindle(2*rx,2*ry,2*rz,[.83,.73,.54],seed)['Skin']
                    p[:,:2]=p[:,:2]@np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
                    p+=anchor(.006,.004 if wet else .025)+[0,0,sign*.28*rz]
                    chunks[parent,kind].append((p,f,c))
        oil=defaultdict(list)
        work={e['cell']:e['work_J'] for e in k.events if e['event']=='contact' and e['op']=='rub'}
        for j,(i,n,m,local) in enumerate(k.film):
            if m<1.e-8:continue
            if n=='olive_oil' and k.h[i,15]>0:continue  # spread and absorbed
            name=k.names[i];sign=1 if local[2]>=0 else -1
            if n=='olive_oil' and name in k.meat and work.get(name,0.)>0:
                oil[i].append((m,local))
                continue
            if n=='dressing':continue
            scale=k.b[i,LO]+k.b[i,HI] if k.b[i,KIND]==3 else None
            anchor_key=('cloud',i,scale)
            if anchor_key not in self.cache:
                a=np.concatenate([v[0] for v in k.geo[name].values()])
                if scale is not None:a[:,2]*=scale/np.ptp(a[:,2])
                self.cache[anchor_key]=np.ascontiguousarray(a)
            chip(k.records[name][0],n,m,local,j+1,sign,self.cache[anchor_key],scale)
        for i,sources in oil.items():
            name=k.names[i];reg='FaceA'
            p,f,c=k.geo[name][reg]
            p=p.copy()
            if k.link[0]==2 and i==int(k.link[2]):
                weight=np.clip((.013-abs(p[:,0]))/.005,0,1)*np.clip((.009-abs(p[:,2]))/.003,0,1)
                p[:,1]+=weight*(np.clip(p[:,1],*k.link[5:7])-p[:,1])
            a,b,c1,d=p[f].transpose(1,0,2)
            areas=.5*np.linalg.norm(np.cross(c1-a,d-b),axis=1)
            weights=np.bincount(f.ravel(),weights=np.repeat(areas*.25,4),minlength=len(p))
            sigma=.005+.035*(-np.expm1(-work[name]/.0025))
            height=np.zeros(len(p))
            for mass,loc in sources:
                radial=np.sum(((p-loc)/[.75,1.,.84])**2,axis=1)
                flux=np.exp(-.5*radial/sigma**2)
                height+=mass/DENS['olive_oil']*flux/max(1e-12,flux@weights)
            p[:,2]+=height
            chunks[k.records[name][0],'oil_film'].append((p,f,c))
        for j,(a,m,p) in enumerate(k.chips):chip(ROOT,'shaved',m,p,j+743)
        for lot in k.captured.values():
            for j,(n,m,p) in enumerate(lot):chip(ROOT,n,m,p,j+533)
        self.cache['particles']=particles
        self.cache['dry_inputs']=token
        self.cache['dry_chunks']=chunks
        return chunks

    def garnish(self,jobs):
        k=self.k
        # Prepare independently anchored flakes while fluid layers are in flight.
        chunks=self.particles().copy()
        changes=[]
        hidden=[];created=[]
        # Consume each ready cell directly. Pack USD buffers for the first
        # surfaces while the other cells are still in their native kernels.
        def groups():
            for key,items in chunks.items():yield key,items,()
            for i,(job,index) in jobs.items():
                patches=job.result()
                if index is not None:patches=patches[index]
                layers=[patch for patch in patches if patch is not None]
                if not layers:continue
                key=(k.records[k.names[i]][0],'dressing')
                chunks[key]=[patch[:3] for patch in layers]
                yield key,chunks[key],tuple(patch[3] for patch in layers)
        for key,items,opacity in groups():
            group=tuple(array for item in items for array in item)+opacity
            old=self.cache.get(('bound',key))
            if old is not None and len(old)==len(group) and all(a is b for a,b in zip(group,old)):continue
            self.cache['bound',key]=group
            parent,kind=key
            local=kind=='dressing' and parent!=ROOT
            if local and len(items)==1:
                p,f,colors,alpha=group
            else:
                p,f,colors=combine(items)
                if local:alpha=np.concatenate(opacity)
            # Retain material bindings, visibility, attributes and unchanged
            # topology even when a new fleck or a second lamella lands.
            arrays=(p,f,colors,alpha) if local else (p,f)
            slot=('mesh_arrays',key)
            prior=self.cache.get(slot)
            self.cache[slot]=arrays
            if old is not None:
                points,counts,indices,pigment,coverage=self.cache['handles',key]
                if f is not prior[1] and not same_values(f,prior[1]):
                    if len(f)!=len(prior[1]):
                        changes.append((counts,Vt.IntArray.FromNumpy(np.full(len(f),4,dtype='i'))))
                    changes.append((indices,Vt.IntArray.FromNumpy(np.ascontiguousarray(f.ravel(),dtype='i'))))
                for j,attr,typ in ((0,points,Vt.Vec3fArray),(2,pigment,Vt.Vec3fArray),(3,coverage,Vt.FloatArray)):
                    if attr is None or arrays[j] is prior[j]:continue
                    # Compare the actual USD precision. Vt values share buffers
                    # with the published stage until changed (copy on write).
                    src=np.ascontiguousarray(arrays[j],dtype='f')
                    memo=('usd_array',key,j)
                    published=self.cache.get(memo)
                    if published is None or not same_values(src,published):
                        changes.append((attr,typ.FromBuffer(src.ravel())))
                        self.cache[memo]=src
                continue
            created.append((key,local,p,f,colors,alpha if local else None))
        for key,obj in self.films.items():
            if key not in chunks and ('bound',key) in self.cache:
                hidden.append(obj)
                self.cache.pop(('bound',key),None)
        return changes,hidden,created

    def add_deposits(self,created):
        for key,local,p,f,colors,alpha in created:
            parent,kind=key
            mat={'oil_film':self.sheen,'dressing':self.milk,'cheese':self.fleckmat,'black_pepper':self.pepper,'olive_oil':self.oil,'salt':self.glaze}[kind]
            obj=self.mesh(parent+'/Deposit_'+kind,(p,f,colors if local else None),self.gloss if local else mat)
            if local:
                obj.CreateDisplayOpacityPrimvar('vertex').Set(Vt.FloatArray.FromNumpy(alpha))
            obj.CreateVisibilityAttr().Set('inherited')
            self.films[key]=obj
            self.cache['handles',key]=(obj.GetPointsAttr(),obj.GetFaceVertexCountsAttr(),
                obj.GetFaceVertexIndicesAttr(),obj.GetDisplayColorPrimvar() if local else None,
                obj.GetDisplayOpacityPrimvar() if local else None)
            for j in ((0,2,3) if local else (0,)):
                self.cache['usd_array',key,j]=np.ascontiguousarray(self.cache['mesh_arrays',key][j],dtype='f')
