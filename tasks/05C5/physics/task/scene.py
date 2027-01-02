"""Kitchen 05, hollow vessels, individually meshed food surfaces and driven tools."""
import math,os
from pathlib import Path
import numpy as np
from pxr import Gf, UsdGeom as G, UsdShade as S, UsdPhysics as P, Sdf, Vt
from .material import *
from . import height

ROOT = '/World/M05'
from .service import GLASS_R,BOWL_R,CUP_R,radius,depth,mousse
from .surfaces import glass_geometry,update,ribbon
from concurrent.futures import ThreadPoolExecutor
from .wet import whites,emulsion,wet_wires,smear

def vec(p): return Gf.Vec3d(*map(float,p))

def tr(s,path,xyz):
    o=G.Xform.Define(s,path)
    o.AddTranslateOp().Set(vec(xyz))
    return o

def mesh(s,path,points,faces,mat=None):
    g=G.Mesh.Define(s,path)
    g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(points,np.float32)))
    g.CreateFaceVertexCountsAttr([len(f) for f in faces])
    g.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    g.CreateSubdivisionSchemeAttr('none')
    g.CreateDoubleSidedAttr(True)
    if mat: S.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat)
    return g

def rings(s,path,sections,mat,n=72):
    angles=np.arange(n)*2*np.pi/n
    points=[(rx*np.cos(a),ry*np.sin(a),z) for rx,ry,z in sections for a in angles]
    faces=[(j*n+i,j*n+(i+1)%n,(j+1)*n+(i+1)%n,(j+1)*n+i)
           for j in range(len(sections)-1) for i in range(n)]
    return mesh(s,path,points,faces,mat)

def tube(s,path,points,width,mat):
    g=G.BasisCurves.Define(s,path)
    g.CreateTypeAttr('linear')
    g.CreateCurveVertexCountsAttr([len(points)])
    g.CreatePointsAttr([Gf.Vec3f(*map(float,p)) for p in points])
    g.CreateWidthsAttr([width])
    g.SetWidthsInterpolation('constant')
    S.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat)
    return g

def box(s,path,xyz,size,mat=None,collide=False,visible=True):
    o=G.Cube.Define(s,path)
    o.CreateSizeAttr(1.)
    o.AddTranslateOp().Set(vec(xyz))
    o.AddScaleOp().Set(Gf.Vec3f(*map(float,size)))
    if mat: S.MaterialBindingAPI.Apply(o.GetPrim()).Bind(mat)
    if collide: collider(o)
    if not visible: o.MakeInvisible()
    return o

def collider(o):
    from pxr import PhysxSchema as X
    P.CollisionAPI.Apply(o.GetPrim())
    col=X.PhysxCollisionAPI.Apply(o.GetPrim())
    col.CreateContactOffsetAttr(.0008)
    col.CreateRestOffsetAttr(0.)

def material(s,name,color,rough,metal=0.,opacity=1.):
    path='/World/MousseLooks/'+name
    mat=S.Material.Define(s,path)
    shader=S.Shader.Define(s,path+'/PBR')
    shader.CreateIdAttr('UsdPreviewSurface')
    for key,typ,val in [('diffuseColor',Sdf.ValueTypeNames.Color3f,Gf.Vec3f(*color)),
                        ('roughness',Sdf.ValueTypeNames.Float,rough),('metallic',Sdf.ValueTypeNames.Float,metal),
                        ('opacity',Sdf.ValueTypeNames.Float,opacity),('ior',Sdf.ValueTypeNames.Float,1.49)]:
        shader.CreateInput(key,typ).Set(val)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    return mat,shader

def local_worker():
    cores=os.getenv('MOUSSE_COMPUTE')
    if cores:os.sched_setaffinity(0,set(map(int,cores.split(','))))

class Edits:
    """Resolve USD handles first. Only writes happen in the change block."""
    def __init__(self):
        self.changes=[]

    def set(self,attr,value):
        self.changes.append((attr.Set,value))

    def show(self,prim,visible):
        self.set(prim.GetVisibilityAttr(),'inherited' if visible else 'invisible')

    def flush(self):
        with Sdf.ChangeBlock():
            for write,value in self.changes:
                if not write(value):raise RuntimeError('scene update failed')


class Surface:
    def __init__(self,scene,root,name,shape,seed):
        self.sc,self.name,self.shape=scene,name,shape
        rng=np.random.default_rng(seed)
        self.n,self.nr=(320,114) if name.startswith("glass") else (244,93) if name.startswith(('glass','mix','white')) else (96,24)
        a=np.arange(self.n)*2*np.pi/self.n
        self.u=np.repeat(np.linspace(.0005,1,self.nr+1),self.n)
        self.a=np.tile(a,self.nr+1)
        self.cos,self.sin=np.cos(self.a),np.sin(self.a)
        self.meniscus=.0016*self.u**18
        self.edge=np.clip((1-self.u)*6,0.,1.)
        self.last_shader=None
        self.phase=rng.uniform(-np.pi,np.pi,4)
        self.noise=rng.normal(0,1,self.u.size)
        self.pores=np.maximum(0.,-self.noise-1.02)**1.3
        self.side_count=56 if name.startswith('glass') else 2
        self.p=np.zeros((self.u.size+self.side_count*self.n,3),np.float32)
        n=self.n
        faces=[(j*n+i,(j+1)*n+i,(j+1)*n+(i+1)%n,j*n+(i+1)%n)
               for j in range(self.nr) for i in range(n)]
        for j in range(self.nr,self.nr+self.side_count):
            faces.extend((j*n+i,(j+1)*n+i,(j+1)*n+(i+1)%n,j*n+(i+1)%n) for i in range(n))
        mat,self.shader=material(scene.s,'Food_'+name,(.12,.045,.018),.27)
        self.geo=mesh(scene.s,root+'/Food_'+name,self.p,faces,mat)
        self.attr=self.geo.GetPointsAttr()
        self.bands=[]
        if name=='mix':
            # Partition the same connected free surface by local film coverage.
            # Every facet is drawn once, including along moving streak boundaries.
            self.facets=np.array(faces,np.int32)
            self.bands.append((self.geo,self.shader))
            for j in range(1,11):
                mat,shade=material(scene.s,'Film'+str(j),(.91,.88,.79),.34)
                part=mesh(scene.s,root+'/Food_mix_film'+str(j),self.p,faces[:1],mat)
                part.MakeInvisible()
                self.bands.append((part,shade))
        self.visible=True
        self.last=None
        self.mesh_visible=False
        self.last_points=None
        self.band_keys={}
        self.band_topology={}
        self.band_sources={}
        self.band_points={}
        self.remap=np.empty(len(self.p),np.int32)
        self.band_tint=None
        self.mix_key=None
        self.grid_radius=None
        self.peak_key=None
        self.den=np.sum(self.edge*self.u)

    def prepare(self,v,b):
        spin=b.spin
        tint=None
        air=v.phi
        n=self.n
        h=depth(v.ml,self.shape)
        r=radius(h,self.shape)-.00035
        u,a=self.u,self.a
        theta=self.phase[0]
        if self.grid_radius!=r:
            self.grid_radius=r
            self.xy=r*u*self.cos,r*u*self.sin
        x,y=self.xy
        peak=0.
        if v.peak and self.name not in ('white','spoon'):
            if self.peak_key!=(r,air,v.peak):
                cx,cy=r*.30*np.cos(theta),r*.30*np.sin(theta)
                d=((x-cx)**2+(y-cy)**2)/max(.00001,r*r)
                self.peak_grid=v.peak*np.exp(-d/(.07+.10*(1-air)))*(1-u**4)
                self.peak_key=(r,air,v.peak)
            peak=self.peak_grid
        if self.name not in ('mix','white','spoon'):
            gloss_waves=(.001+v.ripple*.003)*np.sin(12*u+2*a+spin*.1)*u*(1-u)
            fold=(.0004+.004*air)*np.sin(14*u+2.2*np.sin(a+self.phase[1])+3*a)*u*(1-u)
            pit=v.indent*np.exp(-((x-.008)**2+(y+.003)**2)/.00012)
            z=h+.004+.0013*u**14+peak+fold+gloss_waves-pit+self.noise*.00024*air-self.pores*.0013*air
        sides=[(radius(h*.38,self.shape)-.00035,.004+h*.38),(self.shape[0]-.00035,.004)]
        aspect=1.
        tint=None
        if self.name=='mix' and v.films.revision and height.lib:
            layer=v.films
            if not hasattr(self,'mix_fields'):self.mix_fields=np.empty((8,len(x)))
            params=np.array([*b.chips.forward,b.chips.roll,*b.chips.wake,air,theta,layer.r])
            # Both wake coordinates affect the spatial basis. Roll is a
            # live amplitude applied after that basis in height.cpp.
            key=(r,*b.chips.forward,*b.chips.wake,theta,layer.r,layer.cover.shape,
                 layer.thickness.tobytes(),layer.cover.tobytes())
            height.lib.mix(len(x),x,y,params,self.noise,self.pores,*layer.cover.shape,
                           np.ascontiguousarray(layer.thickness),np.ascontiguousarray(layer.cover),self.mix_fields,int(key==self.mix_key))
            self.mix_key=key
            dz,film,grit,mound,tint=self.mix_fields[:5]
            dz+=.31*peak+v.ripple*.0015*film
            w=self.edge
            den=self.den
            z=h+.004+self.meniscus+w*(dz-np.sum(dz*w*u)/den)
            mound=mound*w
            z+=mound-w*np.sum(mound*u)/den
            z+=w*tint*(.0017*film+.001*grit)
        elif self.name in ('mix','white'):
            # Corrugated foam and bent ridges at the scale of a lifted spatula.
            w=self.edge
            # The passive melt has zero wake, ripple, air and folded film.
            # Recompute its actual volume and meniscus even in this case.
            film=0.
            if self.name=='mix' and (v.ripple or v.films.revision):
                film=np.cos(144*x+2.*np.sin(81*y+theta)+.6*np.sin(90*x-42*y))
            if self.name=='white':
                dz=whites(x,y,u,r,v,b,self)
                dz+=air*(self.noise*.000085-self.pores*.00029)
            else:
                dz=emulsion(x,y,v,b) if air or b.chips.roll else 0.
                if air:dz+=air*(self.noise*.00025-self.pores*.00123)
                dz=dz+(.31*peak+v.ripple*.0015*film)
            z=h+.004+self.meniscus
            if not np.isscalar(dz) or dz:
                z+=w*(dz-np.sum(dz*w*u)/self.den)
            if v.films and v.films.revision:
                grit=np.sin(682*x+np.cos(319*y))*np.sin(743*y+np.cos(314*x))
                layer=v.films
                t=layer.sample(layer.thickness,x,y)
                tint=layer.sample(layer.cover,x,y)
                mound=.038*np.tanh(t/.045)*w
                # Equal positive and negative displacement around the mean depth.
                z+=mound-w*np.sum(mound*u)/self.den
                z+=w*tint*(.0017*film+.001*grit)
        if self.name=='spoon':
            h=SH*(v.ml/BRIM_ML)**(1/(1+2*SP))
            r=SX*(h/SH)**SP
            aspect=SY/SX
            x,y=r*u*np.cos(a),r*aspect*u*np.sin(a)
            z=SB+h+np.minimum(.0012,h*.12)*(1-u*u)*(.65+np.sin(7*u+a)*.35)
            sides=[(r*.42**SP,SB+h*.42),(.0001,SB)]
        top=self.p[:-self.side_count*n]
        top[:,0]=x
        top[:,1]=y
        np.maximum(.0015,z,out=top[:,2])
        for j,(rr,zz) in enumerate(sides):
            side=self.p[-(2-j)*n:len(self.p)-(1-j)*n]
            side[:,0]=rr*self.cos[:n]
            side[:,1]=rr*aspect*self.sin[:n]
            side[:,2]=zz
        return tint

    def draw(self,v,b,edits,prepared=False,future=None):
        spin=b.spin
        visible=v.ml>.035
        if visible!=self.visible:
            edits.show(self.geo,visible)
            self.visible=visible
        if not visible:
            if self.mesh_visible:
                for part,_ in self.bands[1:]:edits.show(part,False)
                self.mesh_visible=False
            return
        self.mesh_visible=True
        # Local cells and folds persist in material coordinates. Motion displaces the
        # meniscus and the probed patch retains an elastic indentation after release.
        key=(v.ml,v.phi,v.peak,v.ripple,v.set,v.indent,v.mixed,v.g[CREAM],v.sag,v.films.revision if v.films else 0,spin if v.ripple>.01 else 0.)
        if self.name=='white':
            r=b.shafts
            key+=(r.blocks.tobytes(),r.centres.tobytes(),r.pull.tobytes(),r.lift,r.stretch,
                  r.motion,r.contact,r.omega)
        if self.name=='mix':
            key+=(*b.chips.wake,*b.chips.forward,b.chips.roll)
        if key==self.last and not prepared:
            if future is not None:future.result()
            return
        self.last=key
        air=v.phi
        n=self.n
        tint=None if prepared else self.prepare(v,b) if future is None else future.result()
        f=v.g/max(.001,v.g.sum())
        c=(np.array([.157,.046,.023])*(1+.45*air) if f[CACAO]>.04 else
           np.array([.90,.85,.70]) if f[CREAM]>.1 else
           np.array([.81,.61,.30]) if f[SUGAR]>.8 else
           np.array([.42,.38,.19])*(1-air)+np.array([1.,1.,.96])*air)
        if self.bands and tint is not None:
            # Skin and interior differ as air is progressively incorporated.
            base=np.array([.085,.019,.009])*(1.+1.80*air*max(.0,v.mixed))
            # Heat exchange advances the film revision even when coverage
            # stays identical. Repartition only on actual coverage changes.
            repartition=self.band_tint is None or not height.identical(tint,self.band_tint)
            if repartition:
                self.band_tint=tint.copy()
                shade=np.r_[tint,np.zeros(2*n)]
                a,b1,c1,d=self.facets.T
                bins=np.rint((shade[a]+shade[b1]+shade[c1]+shade[d])*.25*10.).astype(int)
                order=np.argsort(bins,kind='stable')
                self.partition=self.facets[order],np.searchsorted(bins[order],np.arange(12))
            sorted_facets,bounds=self.partition
            moved=self.last_points is None or not height.identical(self.p,self.last_points)
            if moved:self.last_points=self.p.copy()
            for k,(part,sh) in enumerate(self.bands):
                subset=sorted_facets[bounds[k]:bounds[k+1]]
                old=self.band_topology.get(k)
                if not len(subset):
                    if old is not None or (not k and self.visible):edits.show(part,False)
                    self.band_topology.pop(k,None)
                    continue
                if old is None:edits.show(part,True)
                # Each band formerly uploaded the ENTIRE bowl, including
                # vertices outside its face list. Reindex only the referenced
                # vertices. Face order, winding, seams and coordinates stay exact.
                changed=old is None or (repartition and not height.identical(old,subset))
                if changed:
                    source=np.flatnonzero(np.bincount(subset.ravel()))
                    self.band_sources[k]=source
                    self.remap[source]=np.arange(len(source),dtype=np.int32)
                    indices=self.remap[subset.ravel()]
                    edits.set(part.GetFaceVertexIndicesAttr(),Vt.IntArray.FromNumpy(indices))
                    self.band_topology[k]=subset
                    if old is None or len(old)!=len(subset):
                        edits.set(part.GetFaceVertexCountsAttr(),Vt.IntArray.FromNumpy(np.full(len(subset),4,np.int32)))
                if moved or changed:
                    xyz=np.take(self.p,self.band_sources[k],axis=0)
                    if old is None or not height.identical(self.band_points.get(k),xyz):
                        edits.set(part.GetPointsAttr(),height.vectors(xyz))
                        self.band_points[k]=xyz
                f=(k/10.)**1.55
                color=base*(1.-f)+np.array([.97,.95,.88])*f
                signature=tuple(np.float32([*color,.119+.058*air+.16*f]))
                previous=self.band_keys.get(k)
                if previous is None or previous[:3]!=signature[:3]:
                    edits.set(sh.GetInput('diffuseColor'),Gf.Vec3f(*map(float,color)))
                if previous is None or previous[3]!=signature[3]:
                    edits.set(sh.GetInput('roughness'),float(.119+.058*air+.16*f))
                self.band_keys[k]=signature
            return
        if not prepared and not height.identical(self.last_points,self.p):
            packed=height.vectors(self.p)
            edits.set(self.attr,packed)
            self.last_points=np.asarray(packed)
        signature=tuple(np.float32([*c,.14+.165*air+.325*v.set,.54+min(.46,air) if self.name=='white' else 1.]))
        if self.last_shader==signature:return
        old=self.last_shader
        self.last_shader=signature
        if old is None or old[:3]!=signature[:3]:
            edits.set(self.shader.GetInput('diffuseColor'),Gf.Vec3f(*map(float,c)))
        if old is None or old[3]!=signature[3]:
            edits.set(self.shader.GetInput('roughness'),float(signature[3]))
        if old is None or old[4]!=signature[4]:
            edits.set(self.shader.GetInput('opacity'),float(signature[4]))


class Scene:
    def __init__(self,s,refs):
        from pxr import PhysxSchema as X
        self.s=s
        self.mesh_pool=ThreadPoolExecutor(max_workers=4,initializer=local_worker,thread_name_prefix='mousse-glass')
        self.static={}
        self.chip_count=[0]*4
        self.m={}
        self.bodies={}
        self.surfaces={}
        self.temp={}
        for n,c,r,m,o in [
            ('glass',(.95,.98,.99),.035,0.,.020),('rim',(.72,.86,.89),.042,.14,.31),
            ('steel',(.58,.59,.58),.19,.91,1.),('brush',(.32,.34,.34),.35,.82,1.),
            ('ivory',(.82,.76,.60),.27,.05,1.),('wood',(.37,.16,.058),.35,0.,1.),
            ('rubber',(.22,.24,.225),.42,0.,1.),('flake',(.115,.035,.014),.48,0.,1.),
            ('cream',(.93,.87,.72),.30,0.,1.),('dark',(.025,.032,.032),.31,.40,1.)]:
            self.m[n]=material(s,n,c,r,m,o)[0]
        self.clear=[]
        # Shelf at 1.6035 m is used for the load. Keep the remaining kitchen intact.
        for prim in list(s.GetPrimAtPath('/World').GetChildren()):
            if prim.GetName().startswith('coldStock'):
                xyz=prim.GetAttribute('xformOp:translate').Get()
                if xyz and xyz[2]>1.58:
                    self.clear.append(str(prim.GetPath())); prim.SetActive(False)
        P.Scene.Define(s,'/World/physics').CreateGravityMagnitudeAttr(9.81)
        self.doors=[]
        for n in ('leftDoor','rightDoor'):
            p=s.GetPrimAtPath('/World/'+n+'/joint')
            drive=P.DriveAPI.Apply(p,'angular')
            drive.CreateStiffnessAttr(12000.); drive.CreateDampingAttr(900.);drive.CreateMaxForceAttr(65.)
            self.doors.append(drive.CreateTargetPositionAttr(0.))
        for n,pos,mass,inertia in [('Bowl',BPOS,.31,.0013),('Tray',TRAY,1.30,.008),
                                  ('Gate',GATE_OPEN,.21,.0009),
                                  ('Whisk',PARK['Whisk'],.16,.00018),('Blade',PARK['Blade'],.085,.00012),
                                  ('Spoon',PARK['Spoon'],.12,.00020),('Grater',PARK['Grater'],.12,.00013),('Bar',PARK['Grater']+[0,0,.008],.016,.0000045)]:
            root=tr(s,ROOT+n,pos)
            root.AddOrientOp().Set(Gf.Quatf(1.))
            p=root.GetPrim()
            P.RigidBodyAPI.Apply(p).CreateRigidBodyEnabledAttr(True)
            ma=P.MassAPI.Apply(p);ma.CreateMassAttr(mass);ma.CreateCenterOfMassAttr(Gf.Vec3f(0))
            ma.CreateDiagonalInertiaAttr(Gf.Vec3f(inertia))
            rb=X.PhysxRigidBodyAPI.Apply(p);rb.CreateSleepThresholdAttr(.00005)
            rb.CreateAngularDampingAttr(.02)
            rb.CreateSolverPositionIterationCountAttr(16)
            rb.CreateSolverVelocityIterationCountAttr(4)
            if n=='Whisk':
                rb.CreateMaxAngularVelocityAttr(5200.)  # USD degrees/s, above the 78 rad/s drive
            self.bodies[n]=(mass,inertia)
        self.vessel('White',WPOS,'white',BOWL_R)
        self.vessel('Bowl',None,'mix',BOWL_R)
        self.vessel('Sugar',SUG,'sugar',CUP_R)
        self.vessel('Cream',CRM,'cream',CUP_R)
        box(s,ROOT+'Tray/board',(0,0,0),(.224,.223,.014),self.m['wood'],True)
        for i,off in enumerate(OFF):
            name='glass'+str(i)
            self.vessel('Tray/G'+str(i),off,name,GLASS_R)
        box(s,ROOT+'Bowl/base',(0,0,.002),(.056,.056,.004),None,True,False)
        self.blocks=[]
        files=sorted((refs/'runtime/assets').glob('dark_chocolate_*/model.usdc'))
        for i,file in enumerate(files):
            ring=i//7
            a=(i%7)*2*np.pi/7+ring*.32
            r=.042 if i<7 else .025 if i<14 else 0.
            xyz=(r*np.cos(a),r*np.sin(a),.014+ring*.013)
            o=tr(s,ROOT+'Bowl/Block'+str(i),xyz)
            o.AddRotateZOp().Set(float(i*47%90))
            scale=o.AddScaleOp()
            g=s.DefinePrim(str(o.GetPath())+'/surface','Mesh')
            g.GetReferences().AddReference(str(file),'/Asset/surface')
            S.MaterialBindingAPI.Apply(g).Bind(self.m['flake'],bindingStrength='strongerThanDescendants')
            self.blocks.append((o,*o.GetOrderedXformOps()))
        self.appliances()
        self.tools()
        self.toppings=[]
        for i in range(4):
            root=ROOT+'Tray/G'+str(i)
            cap=rings(s,root+'/Food_cap'+str(i),[(.0001,.0001,.004)]*73,self.m['cream'],104)
            curl=mesh(s,root+'/Food_curls'+str(i),[(0.,0.,0.)]*4,[(0,1,2,3)],self.m['flake'])
            cap.MakeInvisible()
            curl.MakeInvisible()
            self.toppings.append((cap,curl))
        coating,self.flow_shader=material(s,'Flow',(.18,.045,.02),.24)
        self.stream=mesh(s,ROOT+'Ribbon',[(0.,0.,0.)]*4,[(0,1,2,3)],coating)
        self.stream.MakeInvisible()

    def vessel(self,id,xyz,name,shape):
        path=ROOT+id
        if xyz is not None: tr(self.s,path,xyz)
        r,R,h=shape
        zz=np.linspace(0,h,20)
        outer=[(radius(z,shape)+.002,radius(z,shape)+.002,z+.003) for z in zz]
        inner=[(radius(z,shape),radius(z,shape),z+.004) for z in zz[::-1]]
        rings(self.s,path+'/Wall',[(.0001,.0001,0),(r,r,0)]+outer+inner+[(.0001,.0001,.004)],self.m['glass'])
        rim=[(R+.001+.00125*np.cos(a),R+.001+.00125*np.cos(a),h+.003+.00125*np.sin(a)) for a in np.linspace(0,2*np.pi,10)]
        rings(self.s,path+'/Lip',rim,self.m['rim'])
        self.surfaces[name]=Surface(self,path,name,shape,len(self.surfaces)+51)

    def appliances(self):
        s=self.s
        root=ROOT+'Micro'
        tr(s,root,MW)
        for n,pos,size in [('base',(0,.003,-.008),(.308,.292,.016)),('back',(0,.141,.110),(.308,.008,.236)),
                           ('roof',(0,0,.225),(.308,.29,.012)),('hinge',(-.151,0,.108),(.008,.29,.226)),
                           ('control',(.154,0,.108),(.023,.29,.226))]:
            box(s,root+'/'+n,pos,size,self.m['brush'],True)
        gate=ROOT+'Gate'
        box(s,root+'/sill',(0,-.152,-.0055),(.308,.020,.016),self.m['brush'],True)
        box(s,gate+'/glass',(0,0,0),(.292,.005,.218),self.m['glass'],True)
        for n,x in enumerate([-.145,.145]):
            box(s,gate+'/jamb'+str(n),(x,0,0),(.010,.011,.223),self.m['dark'])
        box(s,gate+'/pull',(0,-.010,.100),(.292,.018,.015),self.m['steel'])
        self.lamp=box(s,root+'/indicator',(.154,-.149,.162),(.015,.005,.022),self.m['ivory'])
        self.stock=tr(s,ROOT+'Bar/Stock',(0,0,0))
        self.stockscale=self.stock.AddScaleOp()
        rings(s,str(self.stock.GetPath())+'/chocolate',[(.0001,.0001,0),(.0076,.0096,0),(.008,.010,.0005),(.008,.010,.0256),(.0076,.0096,.0261),(.0001,.0001,.0261)],self.m['flake'],12)

    def tools(self):
        s=self.s;m=self.m
        path=ROOT+'Whisk'
        self.beaters=[]
        foam=material(s,'WhiskFoam',(.966,.934,.84),.255)[0]
        for b in (-1,1):
            sub=tr(s,path+('/BeaterL' if b<0 else '/BeaterR'),(.014*b,0,0))
            p=str(sub.GetPath())
            rotor=sub.AddRotateZOp()
            paths=[]
            sleeves=[]
            bulb=rings(s,p+'/Food_wire_web',[(0.,0.,0.)]*45,foam,56)
            bulb.MakeInvisible()
            self.beaters.append((rotor,bulb,sleeves,paths))
            for i in range(5):
                a=i*np.pi/5
                t=np.linspace(0,2*np.pi,51)
                w=.011*np.sin(t)*(1-.12*np.cos(t))
                arc=np.column_stack((w*np.cos(a),w*np.sin(a),.024*(1+np.cos(t))))
                paths.append(arc)
                tube(s,p+'/wire'+str(i),arc,.00135,m['steel'])
                sleeve=tube(s,p+'/Food_wire_'+str(i),arc,.00136,foam)
                sleeve.SetWidthsInterpolation("vertex")
                sleeve.MakeInvisible()
                sleeves.append(sleeve)
            tube(s,p+'/shaft',[(0,0,.046),(0,0,.093)],.0035,m['steel'])
        rings(s,path+'/motor',[(.025,.016,.083),(.034,.023,.088),(.037,.026,.115),(.034,.024,.148),(.021,.017,.162),(.001,.001,.164)],m['ivory'])
        tube(s,path+'/grip',[(.018,0,.152),(.042,0,.170),(.047,0,.144),(.031,0,.120)],.013,m['ivory'])
        path=ROOT+'Blade'
        coat,self.smear_shader=material(s,'WetCocoa',(.15,.036,.015),.134)
        self.smear=rings(s,path+'/Food_smear',[(0.,0.,0.)]*38,coat,96)
        self.smear.MakeInvisible()
        rings(s,path+'/silicone',[(.009,.004,0),(.023,.005,.004),(.026,.006,.029),(.021,.005,.040),(.006,.004,.054)],m['rubber'],34)
        tube(s,path+'/handle',[(0,0,.040),(.008,.009,.164),(.011,.012,.179)],.012,m['wood'])
        path=ROOT+'Spoon'
        u=np.linspace(.0001,1.,38)**1.5
        outer=[(SX*t**SP+.0008,SY*t**SP+.0008,SH*t+.00045) for t in u]
        inner=[(SX*t**SP,SY*t**SP,SH*t+SB) for t in u[::-1]]
        rings(s,path+'/bowl',outer+[(SX+.00055,SY+.00055,SH+SB)]+inner,m['steel'],96)
        tube(s,path+'/neck',[(0,.025,.031),(0,.043,.071),(0,.052,.095)],.005,m['steel'])
        tube(s,path+'/handle',[(0,.050,.089),(0,.088,.150),(0,.095,.160)],.010,m['wood'])
        self.surfaces['spoon']=Surface(self,path,'spoon',(.0001,SX,SH),726)
        path=ROOT+'Grater'
        # Open punched sheet with bent cutting lips, continuous rails and a riveted tang.
        pts=[];faces=[]
        a=np.arange(16)*np.pi/8
        for j in range(36):
            x,y=((j%9)-4)*.007,((j//9)-1.5)*.007
            k=len(pts)
            for cut in (False,True):
                r=.00225 if cut else .0035/np.maximum(abs(np.cos(a)),abs(np.sin(a)))
                pts.extend(zip(x+r*np.cos(a),y+r*np.sin(a),.0046+cut*.0019*np.maximum(0.,np.cos(a))**2))
            for l in range(16):
                q=(l+1)%16
                faces.append((k+l,k+q,k+16+q,k+16+l))
        mesh(s,path+'/rasp',pts,faces,m['steel'])
        for sign in (-1,1):
            tube(s,path+('/left' if sign<0 else '/right'),[(-.033,.015*sign,.004),(.031,.015*sign,.004),(.045,0,.007)],.003,m['steel'])
        tube(s,path+'/end',[(-.033,-.015,.004),(-.033,.015,.004)],.003,m['steel'])
        tube(s,path+'/handle',[(.041,0,.007),(.13,0,.020)],.014,m['wood'])
        box(s,path+'/sheet_contact',(0.,0.,.0038),(.066,.03,.0016),None,True,False)
        for sign,label in [(-1,'front'),(1,'back')]:
            box(s,path+'/'+label+'_foot',(0.,sign*.0145,.00155),(.064,.003,.0031),m['rubber'],True)
        box(s,ROOT+'Bar/contact',(0.,0.,.001),(.013,.017,.002),None,True,False)
        self.grip=tr(s,ROOT+'Bar/Pusher',(0.,0.,.0261))
        rings(s,str(self.grip.GetPath())+'/grip',[(.009,.012,0),(.010,.013,.003),(.009,.012,.012),(.006,.009,.014),(.0001,.0001,.014)],m['wood'],28)
        # Flat support patches at the visible lower edges. No single-point
        # sphere under the grater or underneath the pusher.
        for name,size,base in [('Spoon',(.012,.009,.001),.00045),
                               ('Blade',(.018,.008,.002),0.),('Whisk',(.030,.009,.002),-.00065)]:
            box(s,ROOT+name+'/contact',(0.,0.,base+size[2]/2),size,None,True,False)

    def prepare_glass(self,i,top,v):
        # Each worker exclusively owns one cup until draw joins its future.
        # No stage or USD attribute is accessed off the Kit thread.
        surface=self.surfaces[f'glass{i}']
        cream,shavings=glass_geometry(surface,top,v)
        def pack(xyz,previous):
            if xyz is None or height.identical(previous,xyz):return None
            return height.vectors(xyz)
        base=pack(surface.p,surface.last_points)
        # Retain the immutable Vt buffer via its NumPy view. The next
        # exposure writes only the independent scratch points.
        if base is not None:surface.last_points=np.asarray(base)
        cap=pack(cream,getattr(surface,'last_cap',None))
        if cap is not None:surface.last_cap=cream
        xyz,faces=shavings if shavings is not None else (None,None)
        flakes=pack(xyz,getattr(surface,'last_curls',None))
        if flakes is not None:surface.last_curls=np.asarray(flakes).reshape(xyz.shape)
        return base,cap,flakes,faces,len(xyz) if xyz is not None else 0

    def prepare(self,b):
        # Advance every glass to the same physical time and wait for all its
        # arrays before publishing to the current native render product.
        jobs={}
        for i,top in enumerate(b.tops):
            name=f'glass{i}'
            if b.v[name].ml>.035:
                jobs[i]=self.mesh_pool.submit(Scene.prepare_glass,self,i,top,b.v[name])
        for name in ('mix','white'):
            if b.v[name].ml>.035:
                jobs[name]=self.mesh_pool.submit(self.surfaces[name].prepare,b.v[name],b)
        return jobs

    def draw(self,b,pos,vel,jobs=None):
        if jobs is None:jobs=self.prepare(b)
        edits=Edits()
        for name,surface in self.surfaces.items():
            if name not in jobs and not (name.startswith('glass') and int(name[-1]) in jobs):
                surface.draw(b.v[name],b,edits)
        key=(b.shafts.angle,b.v['wire'].ml,b.v['wire'].peak,b.wet_height['wire'])
        if self.static.get('rotor')!=key:
            for j,(op,bulb,sleeves,wires) in enumerate(self.beaters):
                edits.set(op,float(np.degrees(b.shafts.angle*(2*j-1))%360.))
                wet_wires(b,j,bulb,sleeves,wires,edits)
            self.static['rotor']=key
        key=(b.v['smear'].ml,b.v['smear'].phi,b.wet_height['smear'])
        if self.static.get('blade')!=key:
            smear(b,self.smear,self.smear_shader,edits)
            self.static['blade']=key
        for i,(o,translate,rotation,scale) in enumerate(self.blocks):
            key=(*b.chips.xy[i],b.chips.z[i],b.chips.yaw[i],b.solid[i])
            old=self.static.get(i)
            if old==key:continue
            self.static[i]=key
            if old is None or old[:3]!=key[:3]:edits.set(translate,vec(key[:3]))
            if old is None or old[3]!=key[3]:edits.set(rotation,float(key[3]))
            if old is None or old[4]!=key[4]:
                f=max(.000001,b.solid[i]/10.)**(1/3)
                edits.set(scale,Gf.Vec3f(float(f)))
                if b.solid[i]<.001:edits.show(o,False)
        if self.static.get('stock')!=b.shaving:
            edits.set(self.stockscale,Gf.Vec3f(1,1,float(max(.0001,b.shaving/8))))
            edits.set(self.grip.GetOrderedXformOps()[0],vec((0.,0.,.0261*max(0.,b.shaving/8))))
            if b.shaving<1.e-8:edits.show(self.stock,False)
            self.static['stock']=b.shaving
        for name in ('mix','white'):
            if name in jobs:self.surfaces[name].draw(b.v[name],b,edits,future=jobs.pop(name))
        for i,future in jobs.items():
            name=f'glass{i}'
            base,cream,flakes,faces,count=future.result()
            surface=self.surfaces[name]
            if base is not None:edits.set(surface.attr,base)
            surface.draw(b.v[name],b,edits,prepared=True)
            cap,curl=self.toppings[i]
            if cream is not None:update(cap,cream,edits)
            if flakes is not None:
                update(curl,flakes,edits,faces if count!=self.chip_count[i] else None)
                self.chip_count[i]=count
        if b.parcels or self.static.get('flow'):
            ribbon(self.stream,b,self.flow_shader,edits,self.static)
        self.static['flow']=bool(b.parcels)
        edits.flush()
