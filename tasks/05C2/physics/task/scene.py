from .mechanics import *
from .forms import *
from pxr import Gf,Sdf,Usd,UsdGeom as U,UsdShade as Sh,UsdPhysics as P,Vt

T=Sdf.ValueTypeNames
BASE='/World/Salad'
import os
KITCHEN=Path(os.environ.get('EN26_TRIAL_ROOT',ROOT)).parent/'references/runtime/scenes/kitchen_05/scene.usda'
REPLACED=['chefKnife','prepBoard','turner']
GLASS=[.76,.88,.93]
METAL=[.54,.56,.55]
FOOD=np.array([[.74,.506,.682],[.137,.164,.042],[.308,.343,.067],[.94,.887,.675],[.55,.524,.048],[.835,.815,.557],[.043,.217,.013],[.798,.696,.237]])
def vec(x):return Gf.Vec3d(*[float(a) for a in x])
def points(x):return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(x,dtype=np.float32))
def index(x):return Vt.IntArray.FromNumpy(np.ascontiguousarray(x,dtype=np.int32).reshape(-1))
def actor(i):return BASE+'/A%02d'%i
def setvis(prim,visible):
    attr=U.Imageable(prim).GetVisibilityAttr()
    attr.Set('inherited' if visible else 'invisible')
def geometry(mesh,xyz,f=None,col=None):
    mesh.GetPointsAttr().Set(points(xyz))
    if f is not None:
        mesh.GetFaceVertexCountsAttr().Set(index(np.full(len(f),f.shape[1])))
        mesh.GetFaceVertexIndicesAttr().Set(index(f))
    if col is not None:
        mesh.GetDisplayColorPrimvar().Set(points(col))
    mesh.GetExtentAttr().Set(points(np.array([np.min(xyz,0),np.max(xyz,0)])))

class Scene:
    def __init__(self,stage,s):
        self.stage=stage
        self.temp={}
        self.shaders={}
        self.links={}
        self.food=[]
        self.cups=[]
        self.cup_cache={}
        self.dose_ready=None
        self.liquid_visibility={}
        self.spoon=[]
        self.rng=np.random.default_rng(1515)
        stage.GetRootLayer().subLayerPaths.append(str(KITCHEN))
        U.SetStageUpAxis(stage,U.Tokens.z)
        U.SetStageMetersPerUnit(stage,1)
        for name in REPLACED:
            stage.OverridePrim('/World/'+name).SetActive(False)
        U.Xform.Define(stage,BASE)
        self.fire=stage.GetPrimAtPath('/World/flame1')
        self.valve=P.DriveAPI.Apply(stage.GetPrimAtPath('/World/gas1/joint'),'angular')
        self.valve.CreateStiffnessAttr(.023)
        self.valve.CreateDampingAttr(.004)
        self.valve.CreateMaxForceAttr(.42)
        self.valve.CreateTargetPositionAttr(0.)
        self.lastpower=-1
        # Modal particles and tools. Mass and inertia are explicit. Boundary
        # tractions are resolved in mechanics.py, not duplicated with hulls.
        for i,p in enumerate(s.orig):
            obj=U.Xform.Define(stage,actor(i))
            obj.AddTranslateOp().Set(vec(p))
            prim=obj.GetPrim()
            P.RigidBodyAPI.Apply(prim).CreateRigidBodyEnabledAttr(True)
            mass=P.MassAPI.Apply(prim)
            mass.CreateMassAttr(float(s.mass[i]))
            mass.CreateCenterOfMassAttr(Gf.Vec3f(0.))
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(float(.00028*s.mass[i])))
            mass.CreatePrincipalAxesAttr(Gf.Quatf(1.))
            prim.CreateAttribute('salad:identity',T.String).Set(s.names[i])
            try:
                from pxr import PhysxSchema
            except ImportError:pass
            else:
                phy=PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
                phy.CreateDisableGravityAttr(True)
                phy.CreateLinearDampingAttr(0.)
                phy.CreateSleepThresholdAttr(0.)
                phy.CreateStabilizationThresholdAttr(0.)
        self.make_equipment(s)
        for i in range(N):
            fl=[]
            for j,(g,f,c) in enumerate(tuber(s.axes[i],s.sign[i],i//2)):
                p=actor(i)+('/skin' if j==0 else '/flesh')
                mesh=self.mesh(p,(g-s.offset[i],f,c),'dermis' if not j else 'starch')
                fl.append((mesh,g-s.offset[i],c))
            t=self.dynamic(actor(i)+'/relish','herbs')
            self.food.append((fl,t))
        self.camera=U.Camera.Define(stage,BASE+'/Witness')
        self.camera.CreateFocalLengthAttr(46.)
        self.camera.CreateHorizontalApertureAttr(36.)
        self.camera.CreateVerticalApertureAttr(20.25)
        self.camera.CreateClippingRangeAttr(Gf.Vec2f(.007,8.))
        self.camop=self.camera.AddTransformOp()
        self.view('reset')
        self.update(s)
    def material(self,name):
        if name in self.shaders:return self.shaders[name][0]
        preset={'steel':(.22,.86,1),'satin':(.32,.72,1),'glass':(.069,.075,.145),
                'water':(.08,.14,.39),'wet':(.154,.0,1),'oil':(.092,.03,.81),
                'dermis':(.54,0.,1),'starch':(.41,0.,1),'china':(.16,.04,1),
                'herbs':(.326,.01,1),'wood':(.47,.015,1)}
        rough,metal,alpha=preset[name]
        path=BASE+'/Finish/'+name
        mat=Sh.Material.Define(self.stage,path)
        surf=Sh.Shader.Define(self.stage,path+'/Surface')
        surf.CreateIdAttr('UsdPreviewSurface')
        reader=Sh.Shader.Define(self.stage,path+'/Pigment')
        reader.CreateIdAttr('UsdPrimvarReader_float3')
        reader.CreateInput('varname',T.Token).Set('displayColor')
        reader.CreateInput('fallback',T.Float3).Set(Gf.Vec3f(.57,.36,.12))
        surf.CreateInput('diffuseColor',T.Color3f).ConnectToSource(reader.CreateOutput('result',T.Float3))
        for k,v in [('roughness',rough),('metallic',metal),('opacity',alpha),('ior',1.48),('clearcoat',.14 if rough<.32 else .02),('clearcoatRoughness',.16)]:
            surf.CreateInput(k,T.Float).Set(float(v))
        mat.CreateSurfaceOutput().ConnectToSource(surf.CreateOutput('surface',T.Token))
        self.shaders[name]=(mat,surf)
        return mat
    def mesh(self,path,data,mat='steel',col=METAL,offset=(0.,0.,0.),turn=None,temp=19.):
        xyz,f=data[:2]
        if turn is not None:xyz=xyz@rot(turn).T
        mesh=U.Mesh.Define(self.stage,path)
        mesh.CreateSubdivisionSchemeAttr('none')
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateDisplayColorPrimvar('vertex' if len(data)==3 else 'constant')
        geometry(mesh,xyz+offset,f,data[2] if len(data)==3 else np.array([col]))
        Sh.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(self.material(mat))
        self.temp[path]=float(temp)
        return mesh
    def dynamic(self,path,mat):
        t=self.mesh(path,scatter(np.zeros((1,3)),[.001]*3,[1,1,1],751),mat)
        setvis(t,False)
        return t
    def make_equipment(self,s):
        make=self.mesh
        pan=BASE+'/pan'
        make(pan,revolve([(.001,-.006),(.116,-.006),(.132,-.003),(.138,.009),(.139,.092),(.141,.095),(.14,.097),(.135,.097),(.134,.011),(.129,.002),(.001,0)],128),'satin',[.29,.313,.331],POT)
        for k in (-1,1):
            make(BASE+'/grip'+str(k+1),revolve([(.004,-.006),(.039,-.006),(.042,0),(.041,.006),(.034,.006),(.033,-.005)],56,[.76,1,1]),'steel',METAL,POT+[.154*k,0,.068])
        basket=actor(BASKET)
        make(basket+'/lip',revolve([(.129,.045),(.132,.048),(.132,.051),(.128,.052),(.127,.049),(.129,.045)],112))
        # Perforated basket. Leave gaps between the wires rather than a filled cavity.
        wires=[]
        for j in range(42):
            x=(j-20.5)*.0061
            l=math.sqrt(.128**2-x*x)
            for axis in range(2):
                a,b=orb([.0014,l,.0014],8,9)
                a[:,0]+=x
                if axis:a=a[:,[1,0,2]]
                a[:,2]-=.001+axis*.001
                wires.append((a,b))
        for j in range(66):
            a,b=orb([.0017,.0017,.029])
            w=j*2*np.pi/66
            wires.append((a+[.129*math.cos(w),.129*math.sin(w),.024],b))
        self.combine(basket+'/wire',wires,'satin',METAL)
        self.water0,self.wf=revolve([(r,0) for r in np.linspace(.0001,.1336,32)],112)
        self.water=make(BASE+'/brine',(self.water0+POT,self.wf),'water',[.43,.49,.47])
        self.bubbles=self.dynamic(BASE+'/boiling','water')
        self.drips=self.dynamic(BASE+'/runoff','water')
        self.pool=self.dynamic(BASE+'/pool','wet')
        self.stream=self.dynamic(BASE+'/dispensing','wet')
        self.garnish=self.dynamic(BASE+'/sprinkle','herbs')
        make(BASE+'/board',wood(),'wood',offset=BOARD)
        block=U.Cube.Define(self.stage,BASE+'/plank')
        block.CreateSizeAttr(1.)
        block.AddTranslateOp().Set(vec(shift(BOARD,-.0122)))
        block.AddScaleOp().Set(Gf.Vec3f(.365,.29,.0237))
        block.CreateDisplayColorAttr().Set([(.41,.214,.086)])
        self.temp[BASE+'/plank']=19.
        make(actor(KNIFE)+'/steel',blade(),'satin',[.73,.759,.76])
        make(actor(KNIFE)+'/tang',orb([.011,.068,.015],17,46),'wood',[.081,.039,.017],[0,-.172,.029])
        for j in range(3):make(actor(KNIFE)+'/rivet'+str(j),orb([.0113,.0029,.0029]),'steel',METAL,[0,-.142-.03*j,.029])
        for center,path,r0,r1,H,mat,color in [(MIX,'mixing',.089,.131,.111,'glass',GLASS),(SERVE,'saladier',.049,.105,.055,'china',[.84,.823,.70]),(SIDE,'saucer',.051,.092,.047,'china',[.74,.792,.753])]:
            edge=[(.0001,-.007),(r0*.69,-.009),(r0*.78,-.009),(r0*.82,-.005),(r0,-.004),(r0+.009,.001),(r1+.004,H-.003),(r1+.004,H),(r1+.003,H+.001),(r1+.001,H+.001),(r1,H),(r0+.004,.005),(r0,.001),(r0*.94,0),(.0001,0)]
            make(BASE+'/'+path,revolve(edge,144),mat,color,center)
        for k,name in enumerate(CUPS):
            idx=actor(CUP+k)
            h=.055 if k==7 else .046
            r=.031 if k==7 else .036
            make(idx+'/glass',revolve([(.001,-.002),(r*.86,-.002),(r+.003,.007),(r+.005,h), (r+.004,h+.002),(r+.002,h+.002),(r,h-.001),(r-.002,.006),(.001,.003)]),'glass',GLASS)
            make(idx+'/valve',revolve([(.004,-.002),(.011,-.002),(.011,.001),(.005,.003),(.004,-.002)],32),'steel',METAL)
            if k==7:
                make(idx+'/loop',revolve([(.015,-.003),(.022,-.003),(.022,.003),(.015,.003)],48),'glass',GLASS,[-.042,0,.027],[1.571,0,0])
            self.cups.append(self.dynamic(idx+'/stock','herbs' if k in [0,1,2,6] else 'oil'))
        make(actor(STIR)+'/shaft',orb([.003,.003,.098],16,16),'steel',METAL,[0,0,.10])
        make(actor(STIR)+'/paddle',orb([.009,.004,.009]),'steel',METAL)
        head=revolve([(.001,-.002),(.024,.000),(.045,.004),(.053,.008),(.056,.011),(.056,.012),(.051,.011),(.044,.007),(.021,.002),(.001,0)],92,[1,.90,1])
        for name,(g,f),c in [('bowl',head,METAL),('handle',orb([.009,.112,.005],18,24),METAL)]:
            if name=='handle':g=g@rot([-.71,0,0]).T+[0,-.12,.077]
            self.spoon.append((make(actor(SPOON)+'/'+name,(g,f),'steel',c),g))
    def combine(self,path,pieces,mat,c):
        fs=[];gs=[];n=0
        for g,f in pieces:
            fs.append(f+n)
            gs.append(g)
            n+=len(g)
        self.mesh(path,(np.vstack(gs),np.vstack(fs)),mat,c)
    def view(self,key):
        aim=shift(MIX,.06)
        eye=[.212,.012,.494]
        if key in ('reset','immerse','boil','drain','cooled'):
            aim=shift(POT,.094 if key in ('reset','cooled') else .04)
            eye=[.287,.039,.583] if key!='drain' else [.493,.046,.268]
        elif key in ('board','slice','faces','open'):
            aim=shift(BOARD,.037)
            eye=[.31,.026,.667]
            if key=='slice':
                aim+=np.array([-.092,0,0])
                eye=[.268,.079,.351]
        elif key in ('jug','olive_oil','white_wine_vinegar'):
            aim=shift(RACK,.055)
            eye=[.22,.04,.335]
        elif key in ('pickup','throw','tumble','edge'):
            eye=[.43,.045,.407]
        elif key in ('tip','released','spoonful','pinch'):
            aim=shift(SERVE,.048)
            eye=[.351,.061,.171]
            if key!='released':
                aim[2]+=.062
                eye=[.443,.021,.409]
        elif key=='context':
            aim=[-.36,-1.677,1.0]
            eye=[1.26,.14,1.39]
        self.camop.Set(Gf.Matrix4d().SetLookAt(vec(np.array(aim)+eye),vec(aim),vec([0,0,1])).GetInverse())
    def temperature(self,mesh,val):
        self.temp[str(mesh.GetPath())]=float(val)
    def update(self,s):
        self.appearance(s)
        self.liquids(s)
    def appearance(self,s):
        for i,(layers,relish) in enumerate(self.food):
            turn=rot(s.angle[i])
            dressing=s.landed[i,3:6].sum()
            crush=s.crush[i]
            coat=min(1,dressing/(2.82*(s.rad[i]/.018)**2))
            pieces=[]
            for k,(mesh,g,c) in enumerate(layers):
                # Smooth variability in coating thickness follows relief and slip.
                u=g[:,0]*312+g[:,2]*227
                texture=.48+.18*np.cos(u)+.24*np.sin(388*g[:,1]+i)+.14*np.sin(g[:,2]*783+g[:,1]*228)
                film=np.clip((coat*(.85 if k==0 else 1.21)-.83*texture)*1.05,0.,.94)
                color=c*(1-.16*s.soft[i]*(1-k))+np.array([.065,.071,.037])*s.soft[i]
                color=color*(1-film[:,None])+np.array([.944,.904,.742])*film[:,None]
                a=g*(1+film*.048)[:,None]
                if not s.cut[i//2]:
                    a+=.5*(s.p[i^1]-s.p[i])+s.offset[i]
                xyz=a@turn.T
                xyz*=np.array([1+crush*.19,1+crush*.19,1-.57*crush])
                xyz[:,2]+=texture*crush*.003
                pieces.append(xyz)
                geometry(mesh,xyz,col=color)
                self.temperature(mesh,s.core[i] if k else s.skin[i])
            data=np.vstack(pieces)
            rg=np.random.default_rng(3191+i)
            grains=[];sizes=[];colors=[]
            for k,unit,dim in [(0,.081,[.0025,.0017,.00145]),(1,.37,[.004,.0039,.0035]),(2,.19,[.0037,.0024,.0026]),(6,.028,[.0037,.0021,.00067]),(3,.083,[.0033,.0026,.0016])]:
                count=min(96,int(round(s.landed[i,k]/unit)))
                if count:
                    ids=rg.integers(0,len(data),count)
                    here=data[ids]
                    grains.extend(here)
                    sizes.extend([dim]*count)
                    colors.extend(FOOD[k]*rg.uniform(.61,1.45,(count,1)))
                    if k==2:
                        grains.extend(here+[0,0,.002])
                        sizes.extend([[.0013,.00067,.00048]]*count)
                        colors.extend([[.79,.705,.322]]*count)
            setvis(relish,len(grains)>0)
            if grains:
                geometry(relish,*scatter(grains,sizes,colors,712+i))
                self.temperature(relish,19.+(s.skin[i]-19)*.54)
        self.shaders['dermis'][1].GetInput('roughness').Set(float(.54-.18*np.mean(s.soft)-.14*np.clip(s.wet.mean()*3,0,1)-.15*np.clip(s.landed[:,3:6].sum()/96,0,1)))
        self.shaders['starch'][1].GetInput('roughness').Set(float(.41-.24*np.clip(s.landed[:,3:6].sum()/96,0,1)))
        for spoon,xyz in self.spoon:geometry(spoon,xyz@rot([s.tilt,0,0]).T)
    def prepare_dose(self,s):
        # Pure array work on the just-solved tick. No USD access in workers.
        if self.dose_ready is not None:raise RuntimeError('unconsumed dose')
        def pack(xyz,faces,color):
            bounds=np.array([np.min(xyz,0),np.max(xyz,0)])
            return (points(xyz),index(np.full(len(faces),faces.shape[1],'i')),
                    index(faces),points(color),points(bounds))
        changed=[]
        for k in range(len(CUPS)):
            amount=s.left[k] if k!=7 else s.jug.sum()
            key=(amount,tuple(s.jug) if k==7 else None,s.emulsion if k==7 else None)
            if key==self.cup_cache.get(k):continue
            if amount<=.001:
                changed.append((k,key,None))
                continue
            base=FOOD[k]
            if k in [0,1,2,6]:
                gen=np.random.default_rng(k+27)
                count=max(1,int(amount/[.082,.42,.19,1,1,1,.03][k]))
                a=gen.random(count)*6.28
                r=np.sqrt(gen.random(count))*.031
                centers=np.column_stack((r*np.cos(a),r*np.sin(a),gen.random(count)*amount/GRAM[CUPS[k]]*.024+.006))
                size=[[.0031,.0027,.0018],[.004,.004,.0039],[.0038,.0031,.0027]][k] if k<3 else [.0034,.0024,.0009]
                data=pack(*scatter(centers,size,base,36+k))
            else:
                h=.004+amount*1.e-6/(np.pi*.031**2)
                r=.029 if k==7 else .033
                a,b=revolve([(.00001,.003),(r-.002,.004),(r,h),(r-.001,h+.001)]+[(r*t,h+(.003 if k==3 else 0)*(1-t)) for t in np.linspace(.94,.001,15)],64)
                if k==3:a[:,2]+=np.sin(6*np.arctan2(a[:,1],a[:,0])+np.linalg.norm(a[:,:2],axis=1)*464)*.00196
                if k==7:base=(FOOD[4]*s.jug[0]+FOOD[5]*s.jug[1])/amount*(1-s.emulsion)+FOOD[7]*s.emulsion
                data=pack(a,b,np.tile(base,(len(a),1)))
            changed.append((k,key,data))
        stream=None
        if s.air:
            xyz=np.asarray([r[0] for r in s.air])
            size=(np.maximum(.0001,[r[2].sum() for r in s.air])*.000001/(4*pi/3))**(1/3)
            stream=pack(*scatter(xyz,size[:,None]*np.array([.83,.82,1.32]),[FOOD[r[3]] for r in s.air],17))
        self.dose_ready=s.tick,changed,stream

    @staticmethod
    def write_dose(mesh,data):
        xyz,counts,indices,color,bounds=data
        mesh.GetPointsAttr().Set(xyz)
        mesh.GetFaceVertexCountsAttr().Set(counts)
        mesh.GetFaceVertexIndicesAttr().Set(indices)
        mesh.GetDisplayColorPrimvar().Set(color)
        mesh.GetExtentAttr().Set(bounds)

    def liquids(self,s):
        def show(mesh,visible):
            if self.liquid_visibility.get(mesh)!=visible:
                setvis(mesh,visible)
                self.liquid_visibility[mesh]=visible
        self.power(s)
        self.temp[BASE+'/pan']=s.pan
        self.temp[actor(BASKET)+'/wire']=float(s.skin.mean())
        self.temp[actor(BASKET)+'/lip']=float(s.skin.mean())
        self.temperature(self.water,s.pan)
        rg=np.random.default_rng(527+s.tick)
        turb=min(1.,s.sfx[3]*330+abs(s.v[BASKET,2])*.95)
        if turb or s.level!=getattr(self,'still_level',None):
            w=self.water0.copy()
            w[:,2]=s.level-POT[2]
            if turb:w[:,2]+=turb*(np.sin(261*w[:,0]+s.tick)*np.cos(160*w[:,1])*.002+rg.normal(0,.00053,len(w)))
            geometry(self.water,w+POT)
            self.still_level=None if turb else s.level
        n=int(turb*180)
        show(self.bubbles,n>0)
        if n:
            a=rg.random(n)*6.28
            r=.128*np.sqrt(rg.random(n))
            xyz=np.column_stack((r*np.cos(a)+POT[0],r*np.sin(a)+POT[1],s.level+rg.normal(0,.001,n)))
            geometry(self.bubbles,*scatter(xyz,rg.uniform(.00081,.0055,(n,1))*np.array([1,1,.86]),[.77,.85,.79],s.tick))
            self.temperature(self.bubbles,s.pan)
        h=s.p[BASKET,2]-s.level
        n=int(min(95,(s.drain+1)*15*max(0,s.v[BASKET,2]))) if h>.004 and s.wet.mean()>.02 else 0
        show(self.drips,n>0)
        if n:
            xyz=rg.uniform(-.084,.084,(n,3))
            xyz[:,:2]+=POT[:2]
            xyz[:,2]=s.level+h*rg.random(n)
            geometry(self.drips,*scatter(xyz,[.00125,.00122,.0045],[.69,.74,.75],s.tick))
            self.temperature(self.drips,s.skin.mean())
        if self.dose_ready is None:self.prepare_dose(s)
        tick,changed,stream=self.dose_ready
        if tick!=s.tick:raise RuntimeError(('dose tick mismatch',tick,s.tick))
        self.dose_ready=None
        for k,key,data in changed:
            self.cup_cache[k]=key
            show(self.cups[k],data is not None)
            if data is not None:self.write_dose(self.cups[k],data)
        show(self.stream,stream is not None)
        if stream is not None:self.write_dose(self.stream,stream)
        pool=s.pool[3:6].sum()
        show(self.pool,pool>.12)
        if pool>.12 and pool!=getattr(self,'last_pool',None):
            g,f=revolve([(.001,0),(.082,0),(.084,.0007+pool*.00005),(.001,.0006+pool*.00005)])
            geometry(self.pool,g+MIX,f,np.tile([.837,.735,.407],(len(g),1)))
            self.last_pool=pool
    def power(self,s):
        if self.lastpower!=s.power:
            self.valve.GetTargetPositionAttr().Set(108.*s.power/2200.)
            setvis(self.fire,s.power>0)
            self.lastpower=s.power
