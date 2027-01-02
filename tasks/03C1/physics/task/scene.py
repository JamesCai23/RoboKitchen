from .ribbons import BOARD,PILE_YAW
from .immersion import SHELL, N, PIVOT, BASE, SKIN, R
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom as G, UsdPhysics as P, UsdShade
from .geometry import (ORIGIN,PAN,BOWL,CURD,ALLIUM,ROOM,vec,material,mesh,lathe,
                       curd_surface,onion_surface,meat_surface,grid_faces,laminae,braise_ribbon)

LOTS = {'oil':(7.5,.92),'water':(150,1.),'sake':(15,.985),'sugar':(7.5,.60),'mentsuyu':(30,1.075)}
TOFU = [f'curd{i}' for i in range(8)]
ONION = [f'onion{i}' for i in range(12)]
BEEF = [f'beef{i}' for i in range(12)]
FOOD = TOFU+ONION+BEEF
ROOT = '/World/Dish_'
FIX = '/World/Cooking'
RESET_VIEW = ([.015,.115,.036],[.70,-.19,.63],32)


FLOOR=R
RIM=.145
SEAT=.045
# The upper 4 mm of wall end in a rolled ledge. Only flat bearing
# faces meet there. Keep the sloping convex hulls below the return.
ROLL=.004
LAND_R=.146
LAND_W=.003
LIP_R=.145
GUIDE_R=.14255
GUIDE_W=.0014
GUIDE_DEPTH=.0016
GUIDES=(4,8,16,20,28,32,40,44)
DOME=[(.0001,.027),(.073,.024),(.082,.023),(.108,.014),(.143,.00065)]
WASTE=np.array([-.202,-.249,.009])
# Point the handle along +Y on the stand and over the waste cup. A
# west-facing 156 mm handle would run into the plaster at local x=-.354.
REST_YAW=-np.pi/2
REST_AXIS=np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])

class Scene:
    def __init__(self, stage, refs):
        from pxr import PhysxSchema as X
        self.s=stage
        self.refs=refs
        self.mass={}; self.start={}; self.half={}; self.home={}; self.body_prim={}
        self.skins={}; self.links=[]; self.temp={}
        world=stage.GetPrimAtPath('/World')
        # Original pans and loose countertop stock are replaced at this station for the full batch.
        for name in ['CeramicPan','FryPan','Pad0','Pad1','Oil','Turner','Compote','Saucer']:
            p=stage.GetPrimAtPath('/World/'+name)
            if p:p.SetActive(False)
        self.mat={}
        for name,color,rough,metal in [
            ('curd',(.87,.8,.67),.29,0),('scales',(.79,.8,.53),.28,0),
            ('ribbon',(.38,.05,.07),.21,0),('ceramic',(.83,.77,.56),.19,0),
            ('teflon',(.043,.041,.039),.31,.28),('steel',(.55,.59,.62),.24,.88),
            ('rim',(.66,.55,.10),.31,.56),('wood',(.28,.115,.049),.37,0),
            ('paper',(.91,.89,.82),.82,0),('glass',(.32,.39,.33),.16,.21),
            ('broth',(.25,.105,.023),.095,0),('foam',(.76,.68,.50),.48,0)]:
            self.mat[name]=material(stage,name,color,rough,metal,name in ['curd','scales','ribbon','broth'])
        def film(name,opacity):
            sh=UsdShade.Shader.Get(stage,self.mat[name].GetPath().AppendChild('coat'))
            sh.GetInput('ior').Set(1.34)
            alpha=sh.CreateInput('opacity',Sdf.ValueTypeNames.Float)
            alpha.Set(opacity)
            return alpha,sh.GetInput('roughness')
        self.broth_opacity,_=film('broth',.56)
        self.onion_opacity,self.onion_rough=film('scales',.985)
        # Dry stainless bearing pads on the seated lid. Supply explicit
        # friction and zero bounce at the bare metal stop.
        self.bearing=UsdShade.Material.Define(stage,FIX+'/RolledRim')
        mat=P.MaterialAPI.Apply(self.bearing.GetPrim())
        mat.CreateStaticFrictionAttr(.74);mat.CreateDynamicFrictionAttr(.58)
        mat.CreateRestitutionAttr(0.)
        self.vessel('Pan',PAN,FLOOR,RIM,.044,'teflon',True)
        self.vessel('Bowl',BOWL,FLOOR,.141,.046,'ceramic',True)
        self.vessel('Waste',WASTE,.034,.046,.034,'ceramic',True)
        self.board()
        self.build_food()
        self.tools()
        # Fixed instrument rests support the actual tools at their idle height.
        for name,xy,size,underside in [
            ('knife',[0,0],[.104,.017],0),('paper',[0,0],[.082,.083],0),
            ('lid',[0,.145],[.065,.014],0),('lid',[0,-.145],[.065,.014],0),('skimmer',[0,0],[.034,.025],BASE-SKIN),
            ('stick0',[0,0],[.012,.012],-.0015),('stick1',[0,0],[.012,.012],-.0015),
            *((k,[0,0],[.046,.045],-.002) for k in LOTS)]:
            p=self.home[name]; top=p[2]+underside
            self.box(FIX+'/Rest_'+name+('_south' if xy[1]<0 else ''),ORIGIN+[p[0]+xy[0],p[1]+xy[1],top/2-.0002],
                     [*size,top], 'wood')

        scene=P.Scene.Define(stage,'/World/physics')
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1))
        scene.CreateGravityMagnitudeAttr(9.81)
        conf=X.PhysxSceneAPI.Apply(scene.GetPrim())
        conf.CreateEnableGPUDynamicsAttr(False); conf.CreateBroadphaseTypeAttr('MBP')
        conf.CreateSolverTypeAttr('TGS')
        self.camera=G.Camera.Define(stage,'/World/DishCamera')
        self.camera.CreateHorizontalApertureAttr(36.)
        self.camera.CreateVerticalApertureAttr(20.25)
        self.camera.CreateClippingRangeAttr((.009,30.))
        self.camera_op=self.camera.AddTransformOp()
        self.view(*RESET_VIEW)

    def root(self,path,p):
        x=G.Xform.Define(self.s,path); x.AddTranslateOp().Set(vec(p))
        return x

    def actor(self,name,p,kg,rad,locked=0):
        from pxr import PhysxSchema as X
        p=np.asarray(p,float)
        yaw=REST_YAW if name=='skimmer' else 0.
        if name in BEEF:yaw=BOARD[BEEF.index(name),2]
        x=self.root(ROOT+name,ORIGIN+p)
        x.AddOrientOp().Set(Gf.Quatf(float(np.cos(yaw/2)),0.,0.,float(np.sin(yaw/2))))
        obj=x.GetPrim()
        P.RigidBodyAPI.Apply(obj)
        mass=P.MassAPI.Apply(obj); mass.CreateMassAttr(float(kg))
        mass.CreateCenterOfMassAttr(Gf.Vec3f(0))
        inertia=kg*max(.00008,rad*rad*.42)
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(float(inertia)))
        conf=X.PhysxRigidBodyAPI.Apply(obj)
        if name=='lid':
            conf.CreateSolverPositionIterationCountAttr(48)
            conf.CreateSolverVelocityIterationCountAttr(14)
            conf.CreateMaxDepenetrationVelocityAttr(.035)
        if locked:conf.CreateLockedRotAxisAttr(locked)
        conf.CreateAngularDampingAttr(7. if name in FOOD else 1.6)
        if name!='lid':conf.CreateMaxDepenetrationVelocityAttr(.45)
        conf.CreateSleepThresholdAttr(0.)
        X.PhysxContactReportAPI.Apply(obj).CreateThresholdAttr(0.)
        self.start[name]=p.copy(); self.mass[name]=kg; self.home[name]=p.copy()
        self.body_prim[name]=obj
        self.temp[name]=ROOM
        return ROOT+name

    def collision(self,shape):
        from pxr import PhysxSchema as X
        p=shape.GetPrim(); P.CollisionAPI.Apply(p)
        a=X.PhysxCollisionAPI.Apply(p)
        name=p.GetName()
        land=name.startswith(('seat','lip','guide'))
        # Only the twelve feet bear at rest. A recessed span has 0.65 mm
        # clearance. Keep its search shell plus the seat shell below that,
        # retaining the full solid and zero rest offsets for every span.
        search=.00018
        if name.startswith('seat'):search=.00030
        if name.startswith('guide') or (name.startswith('lip') and int(name[3:])%4==0):
            search=.00058
        a.CreateContactOffsetAttr(search); a.CreateRestOffsetAttr(0.)
        if land:
            UsdShade.MaterialBindingAPI.Apply(p).Bind(self.bearing,materialPurpose='physics')
        return shape

    def box(self,path,center,size,mat=None,collision=True,yaw=0):
        g=G.Cube.Define(self.s,path); g.CreateSizeAttr(1.)
        g.AddTranslateOp().Set(vec(center))
        if yaw:g.AddRotateZOp().Set(float(yaw))
        g.AddScaleOp().Set(vec(size))
        if mat:UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(self.mat[mat])
        else:g.MakeInvisible()
        if collision:self.collision(g)
        return g

    def tube(self,path,a,b,r,mat,collision=False,r2=None):
        a,b=np.asarray(a),np.asarray(b)
        d=b-a; t=d/np.linalg.norm(d)
        u=np.cross(t,[0,1,0] if abs(t[1])<.85 else [1,0,0]); u/=np.linalg.norm(u)
        v=np.cross(t,u)
        angle=np.linspace(0,2*np.pi,25)
        circle=np.cos(angle[:,None])*u+np.sin(angle[:,None])*v
        p=np.vstack((a+.00001*circle,a+r*circle,b+(r if r2 is None else r2)*circle,b+.00001*circle))
        g=mesh(self.s,path,p,grid_faces(4,25,True),self.mat[mat])
        if collision:
            self.collision(g); P.MeshCollisionAPI.Apply(g.GetPrim()).CreateApproximationAttr('convexHull')
        return g

    def vessel(self,name,center,floor,rim,height,mat,static):
        from pxr import PhysxSchema as X
        path=FIX+'/'+name
        vessel=self.root(path,ORIGIN+center)
        if name=='Pan':
            # A real one-axis trunnion at the low foot. The loaded pan rests
            # against its zero stop. Torque can lift it only after service.
            vessel.AddOrientOp().Set(Gf.Quatf(1))
            body=vessel.GetPrim()
            P.RigidBodyAPI.Apply(body)
            mass=P.MassAPI.Apply(body)
            mass.CreateMassAttr(.46)
            mass.CreateCenterOfMassAttr(Gf.Vec3f(0))
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(.0027,.0036,.0054))
            conf=X.PhysxRigidBodyAPI.Apply(body)
            conf.CreateSleepThresholdAttr(0.)
            conf.CreateAngularDampingAttr(1.5)
            conf.CreateSolverPositionIterationCountAttr(24)
            conf.CreateSolverVelocityIterationCountAttr(6)
            hinge=P.RevoluteJoint.Define(self.s,FIX+'/servingHinge')
            hinge.CreateBody1Rel().SetTargets([body.GetPath()])
            hinge.CreateAxisAttr('Y')
            hinge.CreateLocalPos0Attr(Gf.Vec3f(*map(float,ORIGIN+center+[PIVOT,0,0])))
            hinge.CreateLocalPos1Attr(Gf.Vec3f(PIVOT,0,0))
            # Measure twist in quadrature. At the old zero stop, sub-mrad
            # motion barely changes the scalar part of a float quaternion.
            # Rotating frame 1 *about* the shaft adds 90 deg to joint angle,
            # leaving both anchors, world axis and physical 0..14 deg intact.
            q=float(np.sqrt(.5))
            hinge.CreateLocalRot1Attr(Gf.Quatf(q,0.,q,0.))
            hinge.CreateLowerLimitAttr(90.)
            hinge.CreateUpperLimitAttr(104.)
        profile=[(.00001,0),(floor,0),(floor+.004,.002),(rim-.005,height*.82),
                 (rim,height),(rim+.002,height+.001),(rim+.003,height-.001),
                 (rim-.001,height*.80),(floor+.003,-.004),(.00001,-.004)]
        mesh(self.s,path+'/glaze',*lathe(profile),self.mat[mat])
        g=G.Cylinder.Define(self.s,path+'/foot'); g.CreateRadiusAttr(floor+.003)
        g.CreateHeightAttr(.004);g.AddTranslateOp().Set(vec([0,0,-.002]));g.MakeInvisible();self.collision(g)
        if name!='Pan':
            wall=mesh(self.s,path+'/innerWall',*lathe(profile[1:5],64))
            wall.MakeInvisible(); self.collision(wall);P.MeshCollisionAPI.Apply(wall.GetPrim()).CreateApproximationAttr('none')
        else:
            # Convex wall sectors keep the rigid vessel hollow when hinged.
            def trim(a,b):
                z=SEAT-ROLL
                return (a[0]+(b[0]-a[0])*(z-a[1])/(b[1]-a[1]),z)
            lower=profile[1:4]+[trim(profile[3],profile[4]),trim(profile[7],profile[6])]+profile[7:9]
            vertices,_=lathe(lower,48)
            for j in range(48):
                pts=vertices.reshape(len(lower),49,3)[:,j:j+2,:].reshape(-1,3)
                wall=mesh(self.s,path+'/sector'+str(j),pts,grid_faces(len(lower),2))
                wall.MakeInvisible(); self.collision(wall)
                P.MeshCollisionAPI.Apply(wall.GetPrim()).CreateApproximationAttr('convexHull')
        if name=='Pan':
            # Collision band at the rolled edge, level with the top of the glaze.
            # The thin sloping triangle mesh alone provides no horizontal seat.
            for j in range(48):
                a=j*np.pi/24
                self.box(path+'/seat'+str(j),[LAND_R*np.cos(a),LAND_R*np.sin(a),SEAT-ROLL/2],
                         [LAND_W,.01915,ROLL],yaw=np.degrees(a))
            self.tube(path+'/rivet',[rim-.009,0,.031],[rim+.049,0,.046],.009,'steel')
            self.tube(path+'/handle',[rim+.033,0,.045],[rim+.145,0,.073],.014,'teflon',r2=.010)
        self.temp[path]=ROOM

    def board(self):
        path=FIX+'/Board'
        self.root(path,ORIGIN+[0,0,.0008])
        self.box(path+'/support',[0,0,.0081],[.395,.253,.0162])
        study=next(self.refs.glob('visual_studies/objects/blenderkit/*/chopping_board.usda'))
        outer=self.root(path+'/wood',[-.008,-.177,.0004])
        outer.AddScaleOp().Set(vec([1.15,1.05,2.15]))
        ref=G.Xform.Define(self.s,path+'/wood/board')
        ref.GetPrim().GetReferences().AddReference(str(study))
        self.visual_only(ref.GetPrim())

    def visual_only(self,prim):
        for p in Usd.PrimRange(prim):
            if p.HasAPI(P.RigidBodyAPI):p.RemoveAPI(P.RigidBodyAPI)
            if p.HasAPI(P.CollisionAPI):p.RemoveAPI(P.CollisionAPI)

    def build_food(self):
        for i,n in enumerate(TOFU):
            c,edge,p,f,col=curd_surface(i)
            path=self.actor(n,CURD+c,.3/8,.029)
            self.half[n]=edge/2
            self.skins[n]=(mesh(self.s,path+'/pores',p,f,self.mat['curd'],col),p,col,None)
            self.box(path+'/support',[0,0,0],edge-[.00035,.00035,.00032])
            if i%2:self.links.append((TOFU[i-1],n,0))
            if i>=2:self.links.append((TOFU[i-2],n,1))
        weights=np.array([1-(((i-5.5)*.007)/.0421)**2 for i in range(12)])
        for i,n in enumerate(ONION):
            x,p,f,col=onion_surface(i)
            z=p[:,2].max()/2
            p[:,2]-=z
            path=self.actor(n,ALLIUM+[x,0,z],.1*weights[i]/weights.sum(),.032)
            fresh,faces,colors,soft=laminae(i)
            fresh[:,2]-=z;soft[:,2]-=z
            self.skins[n]=(mesh(self.s,path+'/laminae',fresh,faces,self.mat['scales'],colors),fresh,colors,soft)
            self.half[n]=np.array([.0035,max(abs(p[:,1])),z])
            # Dome collision follows five section profiles; actual flat cut base contacts the board.
            from scipy.spatial import ConvexHull
            hull=ConvexHull(p[::5]); pts=p[::5]
            g=mesh(self.s,path+'/shell',pts,hull.simplices)
            g.MakeInvisible();self.collision(g);P.MeshCollisionAPI.Apply(g.GetPrim()).CreateApproximationAttr('convexHull')
            # Retain the flat cut base even when the convex cooker decimates the arc.
            self.box(path+'/sole',[0,0,-z+.0006],[.00688,self.half[n][1]*1.45,.0012])
            if i:self.links.append((ONION[i-1],n,0))
        for i,n in enumerate(BEEF):
            p,f,col,fat=meat_surface(i)
            z=(p[:,2].max()+p[:,2].min())/2;p[:,2]-=z
            # Preserve the original cut-specific contact area for the heat solver.
            angle=PILE_YAW[i]
            p[:,:2]=p[:,:2]@np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])
            half=np.ptp(p,axis=0)/2
            pos=[*BOARD[i,:2],.018+half[2]]
            path=self.actor(n,pos,.15/12,.032)
            self.half[n]=half
            p,f,col,fat=braise_ribbon(i,half[2])
            self.skins[n]=(mesh(self.s,path+'/muscleAndFat',p,f,self.mat['ribbon'],col),p,col,fat)
            self.box(path+'/support',[0,0,0],[.049,.027,2*half[2]-.0005])

    def tools(self):
        k=self.actor('knife',[.263,.060,.118],.18,.10,3)
        outer=self.root(k+'/mount',[-.045,0,.027]);outer.AddScaleOp().Set(vec([.85,.85,.85]))
        ref=G.Xform.Define(self.s,k+'/mount/blade')
        ref.GetPrim().GetReferences().AddReference(str(next(self.refs.glob('visual_studies/objects/blenderkit/*/parts/japan_knife/model.usda'))))
        self.visual_only(ref.GetPrim())
        # Small heel bears on the board; swept edge/food cutting traction is integrated in dynamics.py.
        self.box(k+'/heel',[-.041,0,.0025],[.006,.0008,.005])
        self.box(k+'/toe',[.041,0,.0025],[.006,.0008,.005])
        p=self.actor('paper',[.257,-.062,.102],.004,.052,7)
        x,y=np.meshgrid(np.linspace(-.05,.05,37),np.linspace(-.061,.061,43),indexing='ij')
        z=.00025*np.sin(x*330+y*170)+.00015*np.sin(y*900)
        mesh(self.s,p+'/emboss',np.column_stack((x.ravel(),y.ravel(),z.ravel())),grid_faces(37,43),self.mat['paper'])
        self.box(p+'/pad',[0,0,.0004],[.094,.113,.0008])
        for i in range(2):
            k=self.actor('stick'+str(i),[.226+i*.026,-.171,.117],.009,.065,7)
            self.tube(k+'/bamboo',[0,0,0],[.104,.006,.155],.00165,'wood',True,.0034)
        k=self.actor('lid',[-.150,.493,.148],.185,.12,7)
        # Clearance over the tall onion scales. The centre sight glass
        # terminates inside the crimp, as in the source lid.
        glass=DOME[:3]+[(.082,.026),(.073,.027),(.0001,.030)]
        profile=DOME[2:]+[(.147,.00065),(.147,.006),(.144,.007),(.142,.006),
                         (.139,.0075),(.137,.007),(.134,.009),(.131,.0085),
                         (.11,.018),(.085,.027),(.0815,.027),(.0815,.023)]
        mesh(self.s,k+'/domedCover',*lathe(profile),self.mat['rim'])
        UsdShade.Shader.Get(self.s,self.mat['glass'].GetPath().AppendChild('coat')).CreateInput(
            'opacity',Sdf.ValueTypeNames.Float).Set(.31)
        mesh(self.s,k+'/window',*lathe(glass),self.mat['glass'])
        self.tube(k+'/knob',[0,0,.029],[0,0,.051],.014,'teflon',r2=.022)
        # Twelve flat lands bear on independent flat sectors. Recess the
        # rest of the rolled lip by 0.65 mm. Short inboard locating tabs
        # limit sliding, clear the stand, and carry no load when centred.
        for j in range(48):
            ang=j*np.pi/24
            def ring_box(name,r,z,size,mat=None,collision=True):
                self.box(k+'/'+name+str(j),[r*np.cos(ang),r*np.sin(ang),z],size,mat,collision,yaw=np.degrees(ang))
            if j%4==0:
                ring_box('pad',LIP_R,.000325,[.004,.014,.00065],'rim',False)
                ring_box('lip',LIP_R,.003,[.004,.014,.006])
            else:
                ring_box('lip',LIP_R,.003325,[.004,.0189,.00535])
            if j in GUIDES:
                ring_box('guide',GUIDE_R,(.0015-GUIDE_DEPTH)/2,
                         [GUIDE_W,.009,.0015+GUIDE_DEPTH],'steel')
        for i,(n,(ml,density)) in enumerate(LOTS.items()):
            p=[-.271+(i//3)*.089,.160+(i%3)*.073,.072]
            r=.035 if n=='water' else .023
            k=self.actor(n,p,.054+ml*density/1000,r)
            prof=[(.00001,0),(r*.84,0),(r,.052),(r+.0016,.052),(r*.84+.002,-.002),(.00001,-.002)]
            mesh(self.s,k+'/cup',*lathe(prof,48),self.mat['ceramic' if n!='water' else 'steel'])
            self.box(k+'/base',[0,0,-.001],[r,r,.002])
        k=self.actor('skimmer',[-.226,-.117,.105],.046,.055)
        self.tube(k+'/neck',[-.034,0,.002],[-.043,0,.061],.0027,'steel',True,.0037)
        self.tube(k+'/handle',[-.043,0,.061],[-.156,0,.107],.0037,'steel',True,.005)
        rings=SHELL.reshape(-1,N,3)
        pts=np.concatenate((rings,rings[:,:1]),axis=1)
        scoop=mesh(self.s,k+'/scoop',pts.reshape(-1,3),grid_faces(len(rings),N+1),self.mat['steel'])
        self.collision(scoop)
        P.MeshCollisionAPI.Apply(scoop.GetPrim()).CreateApproximationAttr('convexHull')

    def view(self,target,delta,focal):
        target=ORIGIN+np.array(target); eye=target+np.array(delta)
        m=Gf.Matrix4d().SetLookAt(vec(eye),vec(target),vec([0,0,1])).GetInverse()
        self.camera_op.Set(m)
        self.camera.CreateFocalLengthAttr(float(focal))
        return np.asarray(m),eye
