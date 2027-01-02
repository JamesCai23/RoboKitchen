import math
from pathlib import Path
import numpy as np
from pxr import Gf, Sdf, UsdGeom as G, UsdShade as Sh, UsdPhysics as P, PhysxSchema as X, PhysicsSchemaTools, Vt
from .design import *
from .bowl_mesh import BowlView
from .display import Display, integers
from . import hydro,cups
from .initial import RestPose

def vec(a): return Gf.Vec3f(*map(float,a))
def vtd(a): return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a,np.float32).reshape(-1,3))

class Body(RestPose):
    def __init__(self,world,name):
        super().__init__(name)
        self.world=world
        self.path='/World/Recipe/'+name
        mass,inertia=self.mass,self.inertia
        x=G.Xform.Define(world.stage,self.path)
        x.AddTranslateOp().Set(Gf.Vec3d(*self.p));x.AddOrientOp().Set(Gf.Quatf(1))
        prim=x.GetPrim()
        P.RigidBodyAPI.Apply(prim)
        m=P.MassAPI.Apply(prim)
        m.CreateMassAttr(mass);m.CreateCenterOfMassAttr(vec((0,0,0)))
        m.CreateDiagonalInertiaAttr(vec((inertia,inertia,inertia)))
        ph=X.PhysxRigidBodyAPI.Apply(prim)
        # A captive scale plunger has a single translation DOF. All other
        # tools keep the original pitch hinge.
        ph.CreateLockedRotAxisAttr(7 if name=='Bowl' else 5)
        if name=='Bowl':ph.CreateLockedPosAxisAttr(3)
        if name in LOTS and name!='Eggs':
            ph.CreateEnableSpeculativeCCDAttr(True)
        ph.CreateSleepThresholdAttr(0.)
        self.key=PhysicsSchemaTools.sdfPathToInt(self.path)
        self.lastforce=np.zeros(3); self.lasttorque=self.work=0.
        self.started=False

    def read(self,dt):
        data=self.world.eng.get_rigidbody_transformation(self.path)
        if not data.get('ret_val'): raise RuntimeError('unattached '+self.path)
        xyz=data['position']
        # Some native 3-vectors support indexing but iteration raises a
        # C++ bounds error to signal the end of the sequence. Infer the
        # exact native scalar dtype once for each body at attachment.
        if self.started:
            p=np.array((xyz[0],xyz[1],xyz[2]),dtype=self._pose_type)
        else:
            p=np.array(xyz)
            self._pose_type=p.dtype
        q=data['rotation']
        a=2*math.atan2(q[1],q[3])
        if self.started:
            self.v=(p-self.p)/dt; self.w=math.remainder(a-self.a,2*math.pi)/dt
        self.started=True;self.p=p;self.a=math.remainder(a,2*math.pi)

    def force(self,f,where=None):
        import carb
        self.world.sim.apply_force_at_pos(self.world.sid,self.key,carb.Float3(*map(float,f)),
            carb.Float3(*map(float,self.p if where is None else where)),'Force')


class Kitchen:
    def __init__(self,host):
        self.app=host.app
        self.stage=s=host.stage
        self.sid=host.sid
        self.sim=host.sim
        self.eng=host.eng
        if G.GetStageMetersPerUnit(s)!=1.0 or G.GetStageUpAxis(s)!=G.Tokens.z:
            raise RuntimeError('07C1 requires Z-up kitchen 07 in metres')
        if s.GetPrimAtPath('/World/Recipe'):
            raise RuntimeError('Start from the assigned base room, not a static task overlay')
        for name in ('Crepe','OffsetTurner','ParingKnife','Saucier'):
            prim=s.GetPrimAtPath('/World/'+name)
            if prim and prim.IsActive():prim.SetActive(False)
        self.root='/World/Recipe';G.Xform.Define(s,self.root)
        self.mats={}
        finishes=[(label,c,.77 if label in ('powder','brine') else .125 if label=='milk' else .28,0.)
                  for label,c in cups.PIGMENTS.items()]
        for name,c,r,m in finishes+[('steel',(.47,.50,.52),.25,.87),('black',(.023,.025,.027),.35,.07),
            ('pan',(.035,.039,.042),.37,.24),('ceramic',(.82,.83,.77),.17,.02),
            ('bowl',(.55,.67,.68),.19,.06),('paper',(.85,.83,.75),.77,0),
            ('flour',(.83,.76,.60),.87,0),('egg',(.98,.275,.009),.155,0),('albumen',(.81,.74,.49),.095,0),
            ('liquid',(.84,.72,.49),.24,0),('oil',(.64,.44,.08),.13,.02),
            ('film',(.045,.041,.027),.14,.28),('salt',(.94,.93,.89),.73,0),('food',(.8,.63,.39),.46,0)]:
            mat=Sh.Material.Define(s,self.root+'/Looks/'+name)
            sh=Sh.Shader.Define(s,str(mat.GetPath())+'/Surface');sh.CreateIdAttr('UsdPreviewSurface')
            sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(vec(c))
            sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(r)
            sh.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(m)
            mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
            if name in ('food','liquid','paper'):
                read=Sh.Shader.Define(s,str(mat.GetPath())+'/Color')
                read.CreateIdAttr('UsdPrimvarReader_float3')
                read.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('displayColor')
                sh.GetInput('diffuseColor').ConnectToSource(read.ConnectableAPI(),'result')
            if name=='food':
                rw=Sh.Shader.Define(s,str(mat.GetPath())+'/Wet')
                rw.CreateIdAttr('UsdPrimvarReader_float')
                rw.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('skinRoughness')
                rw.CreateInput('fallback',Sdf.ValueTypeNames.Float).Set(.34)
                sh.GetInput('roughness').ConnectToSource(rw.ConnectableAPI(),'result')
            if name=='albumen':
                sh.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(.50)
                sh.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(1.35)
            self.mats[name]=mat
        self.bodies={};self.fills={};self.flows={};self.colors={}
        self.fill_levels={}
        self.display=Display()
        self.add_assets()

    def mesh(self,path,pts,faces,mat):
        m=G.Mesh.Define(self.stage,path)
        m.CreatePointsAttr(vtd(pts));m.CreateFaceVertexCountsAttr([len(x) for x in faces])
        m.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
        m.CreateSubdivisionSchemeAttr('none');m.CreateDoubleSidedAttr(True)
        Sh.MaterialBindingAPI.Apply(m.GetPrim()).Bind(self.mats[mat])
        return m

    def lathe(self,path,profile,mat,seg=72,shift=(0,0,0)):
        th=np.arange(seg)*2*np.pi/seg
        pts=np.vstack([np.c_[r*np.cos(th),r*np.sin(th),np.full(seg,z)] for r,z in profile])+shift
        faces=[(j*seg+i,j*seg+(i+1)%seg,(j+1)*seg+(i+1)%seg,(j+1)*seg+i)
                     for j in range(len(profile)-1) for i in range(seg)]
        return self.mesh(path,pts,faces,mat)

    def tube(self,path,points,r,mat,n=12):
        p=np.asarray(points);t=np.gradient(p,axis=0);t/=np.linalg.norm(t,axis=1)[:,None]
        b=np.cross(t,np.broadcast_to([0.,1.,0.],t.shape))
        b[np.linalg.norm(b,axis=1)<.01]=[1,0,0];b/=np.linalg.norm(b,axis=1)[:,None]
        b2=np.cross(t,b);ang=np.arange(n)*2*np.pi/n
        v=p[:,None,:]+r*(b[:,None,:]*np.cos(ang)[None,:,None]+b2[:,None,:]*np.sin(ang)[None,:,None])
        f=[(j*n+i,j*n+(i+1)%n,(j+1)*n+(i+1)%n,(j+1)*n+i) for j in range(len(p)-1) for i in range(n)]
        return self.mesh(path,v.reshape(-1,3),f,mat)

    def collider(self,body,shape,size,offset=(0,0,0),tag='Contact'):
        path=body.path+'/'+tag
        if shape=='cyl':
            g=G.Cylinder.Define(self.stage,path);g.CreateRadiusAttr(size[0]);g.CreateHeightAttr(size[1])
        else:
            g=G.Cube.Define(self.stage,path);g.CreateSizeAttr(1)
        g.AddTranslateOp().Set(Gf.Vec3d(*offset))
        if shape!='cyl':g.AddScaleOp().Set(vec(size))
        g.CreateVisibilityAttr('invisible');P.CollisionAPI.Apply(g.GetPrim())
        co=X.PhysxCollisionAPI.Apply(g.GetPrim());co.CreateContactOffsetAttr(.0006);co.CreateRestOffsetAttr(0.)

    def body(self,name):
        o=Body(self,name);self.bodies[name]=o
        return o
    def fill(self,name,path,mat):
        n=80
        mesh=self.lathe(path,[(.00001,0),(.04,0)],mat,n)
        self.fills[name]=mesh
        return mesh

    def add_assets(self):
        b=self.body('Bowl')
        z=np.linspace(.003,.093,28)
        radii=np.sqrt(.026**2+.118*z)
        self.lathe(b.path+'/Stoneware',[(.00001,0),(.025,0)]+list(zip(radii+.002,z))+[(radii[-1]+.001,.095),(radii[-1]-.001,.094)]+list(zip(radii[::-1],z[::-1]))+[(.00001,.003)],'bowl')
        self.collider(b,'cyl',(.026,.003),(0,0,.0015))
        # The original weigh cell is a spring along Z. Its housing rests on
        # the counter. The centre plunger follows the loaded bowl passively.
        self.lathe(self.root+'/WeighCell',[(.024,0),(.064,0),(.068,.0015),(.068,.004),
                   (.063,.007),(.023,.007),(.023,0)],'black',72,(BOWL[0],BOWL[1],COUNTER))
        self.lathe(b.path+'/WeighPlunger',[(.021,-.012),(.021,-.003),(.026,-.002),
                   (.026,0),(.0001,0)],'steel')
        for i,(name,(g,rho,r)) in enumerate(LOTS.items()):
            b=self.body(name)
            if name=='Eggs':
                # Two side rails support the original shell grips. An open
                # centre lets the fractured shell discharge under gravity.
                for j,x in enumerate((-.021,.021)):
                    self.collider(b,'box',(.008,.092,.010),(x,0,.005),'Foot%d'%j)
                    self.tube(b.path+'/FootBar%d'%j,[(x,-.046,.005),(x,.046,.005)],.005,'black',16)
                    self.tube(b.path+'/FootStrut%d'%j,[(x,0,.005),(0,0,.016)],.0028,'steel')
                continue
            h=HEIGHT[name]
            self.lathe(b.path+'/Cup',[(.0001,0),(r*.87,0),(r+.0015,.008),(r+.002,h),
                (r+.001,h+.0015),(r,h),(r,.008),(r*.88,.004),(.0001,.004)],cups.GLAZE[name])
            self.collider(b,'cyl',(r,.005),(0,0,.0025))
            mat={'Flour':'powder','Salt':'brine','Milk':'milk'}.get(name,'oil')
            cups.mount(self,b,name)
            self.fills[name]=self.mesh(b.path+'/Contents',cups.profile(name,g),
                                gridfaces(cups.RINGS,cups.ANGLES,wrap=True),mat)
            self.fill_levels[name]=g
            self.flows[name]=self.lathe(self.root+'/Flow'+name,[(.00001,0),(.00001,.001)],mat,16)
        self.bowl_view=BowlView(self)
        b=self.body('Pan')
        self.lathe(b.path+'/CookingSurface',[(.00001,0),(.105,0),(.113,.003),(.128,.018),
            (.129,.021),(.128,.022),(.126,.020),(.109,.004),(.00001,.004)],'pan',128)
        self.lathe(b.path+'/RolledRim',[(.128,.018),(.1293,.019),(.1293,.0205),(.128,.0218)],'steel',128)
        self.tube(b.path+'/Tang',[(0.,-.113,.013),(0.,-.15,.027),(0.,-.171,.031)],.008,'steel')
        self.tube(b.path+'/StayCool',[(0.,-.155,.029),(0.,-.176,.036),(0.,-.285,.05),(0.,-.31,.051)],.013,'black',28)
        self.collider(b,'cyl',(.106,.004),(0,0,.002))
        self.oilfilm=self.mesh(b.path+'/OilFilm',np.zeros((3,3)),[(0,1,2)],'film')
        # The plate profile is also the strip solver's support boundary.
        plate=G.Xform.Define(self.stage,self.root+'/Plate');plate.AddTranslateOp().Set(Gf.Vec3d(*PLATE))
        self.lathe(str(plate.GetPath())+'/Glaze',[(.0001,.002),(.066,.002),(.068,0),(.073,0),(.075,.003),
            (.107,.003),(.142,.017),(.144,.019),(.143,.0205),(.139,.019),(.107,.005),(.0001,.005)],'ceramic',128)
        b=self.body('Whisk')
        for i,wire in enumerate(wires()):
            self.tube(b.path+'/Wire'+str(i),wire,.00082,'steel',8)
        self.tube(b.path+'/Grip',[(0.,0.,.084),(0.,0.,.091),(0.,0.,.215)],.009,'steel',24)
        self.collider(b,'cyl',(.014,.007),(0,0,.0035))
        b=self.body('Ladle')
        rr=np.linspace(.0001,.042,21);zz=.031*(rr/.042)**2
        self.lathe(b.path+'/Cup',list(zip(rr,zz))+list(zip(rr[::-1],zz[::-1]+.0012)),'black')
        self.tube(b.path+'/Stem',STEM,STEM_R,'black')
        self.collider(b,'cyl',(.013,.003),(0,0,.0015))
        self.fill('Ladle',b.path+'/Portion','liquid')
        self.inlet=self.mesh(b.path+'/OverLip',np.zeros((16*65,3)),gridfaces(16,65),'liquid')
        self.inlet.CreateDisplayColorAttr().Set([vec((.86,.77,.52))])
        self.flows['Ladle']=self.lathe(self.root+'/FlowLadle',[(.00001,0),(.00001,.001)],'liquid',16)
        b=self.body('Paper')
        xx,yy=np.meshgrid(np.linspace(-PAPER_X,PAPER_X,22),np.linspace(-PAPER_Y,PAPER_Y,17))
        top=.0042+.0012*np.cos(178*xx+115*yy)+.00065*np.sin(451*xx-124*yy)
        coords=np.stack([xx,yy,top],axis=-1).reshape(-1,3)
        # Close the folds down to the real collision sole at local z=0.
        under=coords.copy()
        under[:,2]=0.
        n=len(coords)
        idx=np.arange(n).reshape(xx.shape)
        edge=np.r_[idx[0,:-1],idx[:-1,-1],idx[-1,:0:-1],idx[:0:-1,0]]
        faces=gridfaces(*xx.shape)
        fac=[f[::-1] for f in faces]+[tuple(n+i for i in f) for f in faces]
        fac.extend((int(i),int(i+n),int(j+n),int(j)) for i,j in zip(edge,np.roll(edge,-1)))
        self.paper=self.mesh(b.path+'/Fold',np.vstack([coords,under]),fac,'paper')
        self.collider(b,'box',(2*PAPER_X,2*PAPER_Y,.002),(0,0,.001))
        b=self.body('Turner')
        # Closed metal sections with a tapered nose and a continuous
        # underside. No transverse tubes protrude above the contact plane.
        def leaf(label,xs,width,centre=0.):
            points=[]
            for x,w in zip(xs,width):
                for dy,dz in ((-w,0),(w,0),(w,1),(-w,1)):
                    points.append((x,centre+dy,dz*GAUGE*min(1.,.24+(TIP-x)/.004)))
            last=len(points)-4
            faces=[(0,3,2,1),tuple(range(last,last+4))]
            for q in range(0,last,4):
                for i in range(4):
                    j=(i+1)%4
                    faces.append((q+i,q+j,q+4+j,q+4+i))
            self.mesh(b.path+'/'+label,points,faces,'steel')
        leaf('Heel',[HEEL,-.113,-.083,-.075],[.009,.019,.030,.030])
        for i in range(5):
            leaf('Tine'+str(i),[-.075,-.070,.030,.034],[.0058,.0044,.0042,.0058],(i-2)*.012)
        leaf('Nose',[.034,.040,.045,TIP],[.030,.028,.022,.010])
        # Recessed suction ports fill the role of the film's finger fixture.
        for i in range(5):
            for j in range(6):
                self.lathe(b.path+'/Port_%d_%d'%(i,j),[(.0019,GAUGE+.000012),(.00078,GAUGE+.000012)],
                    'black',14,(-.049+.016*j,.012*(i-2),0.))
        self.tube(b.path+'/Stem',[(HEEL+.002,0.,.0044),(-.141,0.,.012),(-.174,0.,.024)],.0044,'steel')
        self.tube(b.path+'/Grip',[(-.169,0.,.022),(-.185,0.,.026),(-.295,0.,.035)],.010,'black',22)
        self.collider(b,'box',(TIP-HEEL,.056,GAUGE),((HEEL+TIP)*.5,0.,GAUGE*.5))
        self.faces=[];self.rim=None
        cells=np.asarray(gridfaces(181,161),dtype=np.int32)
        self.face_index=[Vt.IntArray.FromNumpy(np.ascontiguousarray(cells[:,::-1] if i==0 else cells).ravel()) for i in range(2)]
        self.face_counts=Vt.IntArray.FromNumpy(np.full(len(cells),4,dtype=np.int32))

    def visual(self,model):
        draw=self.display
        for name,(issued,rho,r) in LOTS.items():
            if name=='Eggs':continue
            g=model.left[name]
            if g==self.fill_levels.get(name):continue
            mesh=self.fills[name]
            draw.show(mesh,g>1e-5)
            if g>1e-5:draw.geometry(mesh,cups.profile(name,g))
            self.fill_levels[name]=g
        self.bowl_view.draw(model)
        for k,m in self.flows.items():
            packets=[p for p in model.flight if p[0]==k]
            if not packets:draw.show(m,False);continue
            packets.sort(key=lambda p:p[2][2],reverse=True)
            coords=[p[2] for p in packets];coords.insert(0,model.outlet(k)[0])
            radii=np.clip(np.sqrt(np.asarray([p[1] for p in packets])*1e-6/(np.pi*.018)),.0008,.012)
            draw.flow(m,coords,np.r_[radii[0],radii])
            if k in ('Eggs','Milk','Ladle'):draw.tint(m,(.86,.75,.47) if k!='Milk' else (.9,.9,.82))
        incoming=hydro.inlet(model,hydro.head(model)) if model.pick_step else None
        draw.show(self.inlet,incoming is not None)
        if incoming is not None:draw.geometry(self.inlet,incoming)
        portion=self.fills['Ladle']
        draw.show(portion,bool(model.ladle))
        if model.ladle:
            draw.geometry(portion,hydro.drawcup(model))
            draw.tint(portion,(.86,.77,.52))
        draw.show(self.oilfilm,bool(model.oil>1.e-8))
        if model.oil>1.e-8:
            xyz,tri=model.film.surface()
            draw.geometry(self.oilfilm,xyz)
            draw.put(self.oilfilm,'counts',self.oilfilm.GetFaceVertexCountsAttr(),integers(np.full(len(tri),3,dtype=np.int32)))
            draw.put(self.oilfilm,'indices',self.oilfilm.GetFaceVertexIndicesAttr(),integers(tri))
        if getattr(self,'_paper_color_oil',None)!=model.paper_oil:
            self.paper.CreateDisplayColorAttr().Set([vec((.86-.02*model.paper_oil,.84-.023*model.paper_oil,.78-.04*model.paper_oil))])
            self._paper_color_oil=model.paper_oil
        sh=model.sheet
        if not sh.mass_in:return
        self.skin=sh.skin()
        geom=[row[0] for row in self.skin]
        if not self.faces:
            for i,g in enumerate(geom):
                face=G.Mesh.Define(self.stage,self.root+'/Face'+str(i))
                face.CreatePointsAttr()
                face.CreateFaceVertexCountsAttr(self.face_counts)
                face.CreateFaceVertexIndicesAttr(self.face_index[i])
                face.CreateSubdivisionSchemeAttr('none')
                face.CreateDoubleSidedAttr(True)
                Sh.MaterialBindingAPI.Apply(face.GetPrim()).Bind(self.mats['food'])
                self.faces.append(face)
            boundary=np.arange(sh.nu*sh.nv).reshape(sh.nu,sh.nv)
            self.edgeidx=np.r_[boundary[:,0],boundary[-1,1:],boundary[-2::-1,-1],boundary[0,-2:0:-1]]
            n=len(self.edgeidx)
            self.rim=self.mesh(self.root+'/SetEdge',np.zeros((2*n,3)),[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)],'food')
            self.rim_rough=G.PrimvarsAPI(self.rim.GetPrim()).CreatePrimvar('skinRoughness',Sdf.ValueTypeNames.FloatArray,G.Tokens.vertex)
            self.rough=[G.PrimvarsAPI(face.GetPrim()).CreatePrimvar('skinRoughness',Sdf.ValueTypeNames.FloatArray,G.Tokens.vertex) for face in self.faces]
        for i,(face,g) in enumerate(zip(self.faces,geom)):
            draw.geometry(face,g)
            col,rough=self.skin[i][1:3]
            draw.roughness(face,self.rough[i],rough)
            draw.color(face,col)
        draw.geometry(self.rim,np.vstack([g.reshape(-1,3)[self.edgeidx] for g in geom]))
        side=np.vstack([data[1].reshape(-1,3)[self.edgeidx] for data in self.skin])
        draw.color(self.rim,side)
        wet=np.hstack([data[2].ravel()[self.edgeidx] for data in self.skin])
        draw.roughness(self.rim,self.rim_rough,wet)

def gridfaces(n,m,wrap=False):
    if wrap:
        return [(i*m+j,(i+1)*m+j,(i+1)*m+(j+1)%m,i*m+(j+1)%m) for i in range(n-1) for j in range(m)]
    return [(i*m+j,(i+1)*m+j,(i+1)*m+j+1,i*m+j+1) for i in range(n-1) for j in range(m-1)]
