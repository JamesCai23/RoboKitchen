import json
import numpy as np
from pxr import Gf,UsdGeom as G,UsdPhysics as P,UsdLux,PhysxSchema
from geometry import *
from tissue import Tissue

from stations import PREP,PAN,PLATE,SIDES,FOOD,DOSE,CARRIERS,TARE
from vessel import make_bowl, BOWL, DOSE_CUP
COL={'salt':(.9,.88,.77),'pepper':(.045,.023,.012),'flour':(.91,.83,.70),'oil':(.46,.35,.065),
     'butter':(.95,.76,.32),'lemon':(.69,.61,.21),'parsley':(.041,.18,.022),'sauce':(.43,.25,.049)}
class Kitchen:
    def __init__(self,stage,refs):
        self.stage=stage;self.refs=refs;self.home={};self.mass={};self.inertia={};self.half=[]
        self.tissues=[Tissue(-1),Tissue(1)]
        self.bean_names=[];self.tomato_names=[];self.stock_geometry={}
        mats={k:material(stage,k,c,r,m) for k,c,r,m in [
            ('steel',(.51,.53,.55),.21,.88),('silicone',(.19,.31,.059),.5,0),('paper',(.89,.86,.78),.94,0),
            ('plate',(.94,.65,.035),.23,0),('bean',(.082,.26,.035),.29,0),('stem',(.12,.22,.029),.5,0),
            ('glass',(.27,.37,.39),.18,.4),('rack',(.23,.17,.12),.49,0)]}
        for k,r in [('skin',.28),('muscle',.24),('section',.21)]:mats[k]=material(stage,k,(.8,.55,.47),r,vertex=True)
        for k,c in COL.items():mats[k]=material(stage,k,c,.17 if k in ('oil','lemon','sauce') else .51)
        self.m=mats
        for n in ('Oil','Carafe','OliveTurner'):
            stage.GetPrimAtPath('/World/'+n).SetActive(False)
        board=stage.GetPrimAtPath('/World/BreadBoard')
        board.GetAttribute('xformOp:translate').Set(vec(PREP-[0,0,.016]))
        P.RigidBodyAPI(board).CreateKinematicEnabledAttr(True)
        p=stage.GetPrimAtPath('/World/Saute')
        self.home['Saute']=PAN.copy();self.mass['Saute']=.924;self.inertia['Saute']=np.array([.006,.006,.009])
        for child in p.GetChildren():
            if child.HasAPI(P.CollisionAPI):PhysxSchema.PhysxCollisionAPI.Apply(child).CreateRestOffsetAttr(0.)
        xf(stage,'/World/YellowPlate',PLATE)
        profile(stage,'/World/YellowPlate/Porcelain',[(.001,0),(.102,0),(.132,.008),(.151,.017),(.155,.016),(.149,.011),(.102,-.004),(.078,-.006),(.001,-.006)],mats['plate'])
        g=G.Cylinder.Define(stage,'/World/YellowPlate/support');g.CreateRadiusAttr(.145);g.CreateHeightAttr(.005);g.AddTranslateOp().Set(vec([0,0,-.0025]));collider(g,True)
        for name,side,t in zip(FOOD,(-1,1),self.tissues):
            pos=PREP+[side*CENTER,0,.0132]
            path=self.add(name,pos,.175,[.00042,.00017,.00051])
            self.half.append(ThighMesh(stage,path,t,mats))
        for n in ('Knife','Fork','Tongs','Paper','Spoon'):
            j=('Knife','Fork','Tongs','Paper','Spoon','Sieve','Cup').index(n)
            home=PREP+[-.32+.102*j,.205,.117]
            path=self.add(n,home,.09,[.00039,.00036,.00023])
            # The carrier collides at the grip. The active tip has its own compliant tissue/film interface.
            grip={'Spoon':[0,.079,.072],'Knife':[0,-.146,.038], 'Tongs':[0,.025,.131]}.get(n,[0,.025,.046])
            g=box(stage,path+'/grip_contact',grip,[.006,.008,.006]);collider(g,True)
            if n=='Knife':
                # Full-scale study. Use its sharpened central bevel chain for
                # both tissue contact and rocking on the actual board plane.
                knife=reference(stage,path+'/ChefKnife','visual_studies/objects/blenderkit/d6*/parts/japan_knife/model.usda',refs,(-.0009899,-.094,.037502397),(0,0,90))
                mesh_prim=stage.GetPrimAtPath(path+'/ChefKnife/Cube_044')
                pts=np.asarray(G.Mesh(mesh_prim).GetPointsAttr().Get(),float)
                xf_blade=np.asarray(knife.GetLocalTransformation())
                vertices=pts@xf_blade[:3,:3]+xf_blade[3,:3]
                edge=vertices[(np.abs(vertices[:,0])<.000003)&(pts[:,0]>=.0183)&(pts[:,2]<-.0058)]
                self.edge=edge[edge[:,1].argsort()]
                if len(self.edge)<25:raise ValueError('Blade bevel unavailable')
                self.blade_vertices=vertices
            if n=='Fork':
                for i in range(4):
                    tube(stage,path+'/Tine'+str(i),[[.004*(i-1.5),0,0],[.004*(i-1.5),.001,.017],[.004*(i-1.5),.007,.029]],[.00045,.001,.0013],mats['steel'])
                tube(stage,path+'/Neck',[[0,.005,.029],[0,.024,.036],[0,.066,.049],[0,.108,.056]],[.009,.004,.003,.006],mats['steel'],14)
            if n=='Tongs':
                # Opposed swivel pads at the narrow ends. Leaves rise
                # above the pan rim before converging at the grip.
                self.jaws=[]
                for k,s in enumerate((-1,1)):
                    line=[[0,s*.060,.003],[0,s*.064,.050],[0,s*.048,.100],[0,.025,.131]]
                    leaf=tube(stage,path+'/Leaf'+str(k),line,[.004,.005,.004,.004],mats['steel'])
                    pad=ellipsoid(stage,path+'/Pad'+str(k),(0,s*.060,.004),(.010,.004,.007),mats['silicone'])
                    self.jaws.append((leaf,pad,np.asarray(leaf.GetPointsAttr().Get(),float),s*.060))
            if n=='Paper':
                from blot import REST,FACES
                mats['sheet']=material(stage,'sheet',(.89,.86,.78),.68,vertex=True)
                self.paper=mesh(stage,path+'/Fold',REST,FACES,mats['sheet'])
                self.paper_color=self.paper.CreateDisplayColorPrimvar(G.Tokens.vertex)
                self.paper_color.Set(arr(np.tile([.91,.88,.80],(len(REST),1))))
            if n=='Spoon':
                make_bowl(stage,path+'/Bowl',mats['steel'],True)
                tube(stage,path+'/Handle',[[0,.034,.013],[0,.041,.022],[0,.079,.072],
                     [0,.131,.117],[0,.173,.143]],[.004,.003,.0038,.005,.006],mats['steel'],16)
                self.bowl_fill=BOWL.build(stage,path+'/Contents',mats['sauce'])
                self.bowl_fill.MakeInvisible()
        # Support shelf where the utensil grips park behind the preparation board.
        g=box(stage,'/World/UtensilRail',PREP+[0,.23,.150],[.36,.018,.004],mats['rack']);collider(g)
        from pod import rest_shape
        self.pods={}
        rng=np.random.default_rng(85)
        for i in range(10):
            n='Bean%02d'%i;self.bean_names.append(n)
            pos=SIDES+[(i%5-2)*.013,(i//5)*.067-.036,.005]
            path=self.add(n,pos,.006,[.0000029,.00000012,.000003])
            t=np.linspace(-1,1,18);ph=rng.uniform(-2,2)
            line=np.c_[.0035*np.sin(2.3*t+ph),(.031+.002*(i%3))*t,.0018*(1-t*t)+.0008*np.sin(3*t+ph)]
            rad=(.0034+.00035*np.sin(13*t+ph))*(1-.53*np.abs(t)**4)
            pod=tube(stage,path+'/Pod',line,rad,mats['bean'],12)
            self.pods[n]=rest_shape(np.asarray(pod.GetPointsAttr().Get(),float))
            g=box(stage,path+'/support',[0,0,0],[.003,.030,.003]);collider(g,True)
        for i in range(4):
            n='Tomato%d'%i;self.tomato_names.append(n);r=[.017,.016,.018,.0168][i]
            pos=SIDES+[.07+(i%2)*.038,-.044+(i//2)*.044,r]
            path=self.add(n,pos,1030*4/3*np.pi*r**3,np.full(3,1.7e-6))
            g=G.Sphere.Define(stage,path+'/support');g.CreateRadiusAttr(r);collider(g,True)
            # Fit the complete photographed study, including its own local origin and up axis.
            model=reference(stage,path+'/Fruit','visual_studies/objects/extwin/Tomato_A/model.usda',refs)
            bbox=G.BBoxCache(0,[G.Tokens.default_,G.Tokens.render]).ComputeLocalBound(model.GetPrim()).ComputeAlignedRange()
            size=np.array(bbox.GetSize());mid=np.array(bbox.GetMidpoint())
            sc=2*r/max(size);api=G.XformCommonAPI(model);api.SetScale(Gf.Vec3f(sc,sc,sc))
            api.SetTranslate(vec(-mid*sc))
        # Each stock vessel is carried bodily, including its original charge.
        # Spring holders take the weight until the matching cup is lifted.
        box(stage,'/World/StockRail',PREP+[-.017,-.156,-.011],[.235,.031,.004],mats['rack'])
        for i,(k,mass) in enumerate(DOSE.items()):
            n=CARRIERS[k]
            xy=PREP+[-.215+.066*i,-.156,-.0065]
            path=self.add(n,xy,TARE[n]+mass,[.000026,.000026,.000048])
            g=box(stage,path+'/grip_contact',[0,-.024,.019],[.004,.002,.004]);collider(g,True)
            make_bowl(stage,path+'/Vessel',mats['steel'] if n=='Sieve' else mats['glass'],False)
            if k=='flour':
                for j,a in enumerate(np.linspace(-.017,.017,11)):
                    d=(.019**2-a*a)**.5
                    tube(stage,path+'/Wire'+str(j),[[a,-d,0],[a,d,0]],[.00045,.00045],mats['steel'],5)
            self.stock_geometry[k]=DOSE_CUP.build(stage,path+'/Lot',mats[k])
        # Large soft source on the cut side for wet specular relief.
        fill=UsdLux.SphereLight.Define(stage,'/World/ServiceLight')
        fill.CreateRadiusAttr(.21);fill.CreateIntensityAttr(2200.)
        fill.AddTranslateOp().Set(vec([1.11,-.17,1.51]))
        light=UsdLux.SphereLight.Define(stage,'/World/WorkLight')
        light.CreateRadiusAttr(.31);light.CreateIntensityAttr(1250.);light.AddTranslateOp().Set(vec([-.28,-.45,1.9]))
        scene=P.Scene.Define(stage,'/World/physics');scene.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1));scene.CreateGravityMagnitudeAttr(9.81)
        ps=PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim());ps.CreateEnableGPUDynamicsAttr(False);ps.CreateBroadphaseTypeAttr('MBP');ps.CreateSolverTypeAttr('TGS')

    def add(self,n,pos,mass,inertia):
        path='/World/T_'+n
        self.home[n]=np.array(pos,float);self.mass[n]=float(mass);self.inertia[n]=np.array(inertia)
        body(self.stage,path,pos,mass,inertia)
        return path
