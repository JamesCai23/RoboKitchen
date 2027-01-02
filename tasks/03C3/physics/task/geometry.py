"""Procedural metric surfaces for the mechanical fixture and persistent food lots."""
import numpy as np
from pxr import Usd, UsdGeom as G, UsdPhysics as P, UsdShade as S, Sdf, Gf, Vt
from plan import *
from food import DX,N,smooth_mass
from film import film_block,leaf_support,lattice
from concurrent.futures import ThreadPoolExecutor
from surface_math import smooth,cubic_basis
from crust import loaf,N_THETA
from garnish import leaf_shape
from containment import parcel_surface,cavity
from parcels import assemble

def rings(r,z,n=64):
    a=np.arange(n)*2*np.pi/n; r=np.asarray(r)[:,None];z=np.asarray(z)[:,None]
    points=np.stack(np.broadcast_arrays(r*np.cos(a),r*np.sin(a),z),axis=-1)
    return points,faces(len(r),n)
def faces(k,n,wrap=True):
    i,j=np.meshgrid(np.arange(k-1),np.arange(n if wrap else n-1),indexing='ij')
    a=i*n+j;b=i*n+(j+1)%n
    return np.stack([a,b,b+n,a+n],-1).reshape(-1,4)
def colorize(rgb,k):return np.clip(np.asarray(rgb)*np.asarray(k)[...,None],0,1)
def unchanged(last,data):
    if last is None or data is None or last.shape!=data.shape or last.dtype!=data.dtype:return False
    if last is data:return True
    # A mismatch can terminate immediately. Full comparisons remain mandatory
    # for reuse. No threshold on normals, colour, vertex or topology changes.
    if last.size>=256 and last.flags.c_contiguous and data.flags.c_contiguous:
        a,b=last.reshape(-1),data.reshape(-1)
        if a[0]!=b[0] or a[len(a)//2]!=b[len(b)//2] or a[-1]!=b[-1]:return False
        if not np.array_equal(a[::257],b[::257]):return False
    return np.array_equal(last,data)

def packed(key,data):
    # Only owned values cross the handoff. No stage or Sdf access here.
    if key in ('counts','indices'):return Vt.IntArray.FromNumpy(data.ravel())
    if key=='alpha':return Vt.FloatArray.FromNumpy(data.ravel())
    return Vt.Vec3fArray.FromNumpy(data.ravel())
def v3(p):return Gf.Vec3d(*map(float,p))
def fit(p):return np.ascontiguousarray(p,np.float32).reshape(-1,3)
class Mesh:
    def __init__(self,stage,path,material,offset=None):
        self.mesh=G.Mesh.Define(stage,path);self.path=path
        self.mesh.CreateSubdivisionSchemeAttr('none');self.mesh.CreateDoubleSidedAttr(True)
        # Interpolation metadata belongs to each primvar, not to UsdGeom.Mesh.
        self.color = G.Primvar(self.mesh.CreateDisplayColorAttr())
        self.opacity = G.Primvar(self.mesh.CreateDisplayOpacityAttr())
        for pv in (self.color, self.opacity):
            pv.SetInterpolation(G.Tokens.vertex)
            if pv.GetInterpolation() != G.Tokens.vertex:
                raise RuntimeError(f"Missing vertex interpolation on {pv.GetAttr().GetPath()}")
        S.MaterialBindingAPI.Apply(self.mesh.GetPrim()).Bind(material)
        if offset is not None:self.mesh.AddTranslateOp().Set(v3(offset))
        self.positions=np.empty((0,3));self.temperature=None;self.count=-1
        self.mesh.SetNormalsInterpolation(G.Tokens.vertex)
        self.last_color=None;self.last_indices=None;self.batch=None
        self.last_bounds=None;self.last_normals=None;self.reductions=None
        # The stage edit target is the kitchen session layer. Create specs
        # before any change block; inside it use Sdf only, never read USD.
        layer=stage.GetEditTarget().GetLayer()
        attrs=(self.mesh.CreateFaceVertexCountsAttr(),self.mesh.CreateFaceVertexIndicesAttr(),
               self.mesh.CreatePointsAttr(),self.mesh.CreateExtentAttr(),self.mesh.CreateNormalsAttr(),
               self.color.GetAttr(),self.opacity.GetAttr())
        (self.counts,self.indices,self.points,self.extent,self.normals,
         self.rgb,self.alpha)=(layer.GetAttributeAtPath(a.GetPath()) for a in attrs)
    def transient(self):
        # Some Hydra delegates keep the last non-empty geometry of a mesh
        # after a zero-length points update. Empty support means no surface
        # to intercept light; mark it explicitly until a real quad exists.
        attr=self.mesh.CreateVisibilityAttr()
        attr.Set(G.Tokens.invisible)
        self.visibility=self.mesh.GetPrim().GetStage().GetEditTarget().GetLayer().GetAttributeAtPath(attr.GetPath())

    def put(self,p,f,c=None,opacity=None,t=None,topology=False):
        if p is not self.positions:p=fit(p)
        # Surfaces are immutable per exposure. Compare exact USD values
        # and keep previous buffers attached only if they are identical.
        indices=(self.last_indices if not topology and self.count==len(f)
                 else np.ascontiguousarray(f,np.int32).reshape(-1,4))
        changed=self.count!=len(f) or (topology and not unchanged(indices,self.last_indices))
        updates=[]
        if changed:
            if hasattr(self,'visibility') and (self.count>0)!=bool(len(f)):
                updates.append(('visibility',G.Tokens.inherited if len(f) else G.Tokens.invisible))
            if self.count!=len(f):updates.append(('counts',np.full(len(f),4,np.int32)))
            updates.append(('indices',indices.ravel()))
            self.last_indices=indices
            self.count=len(f)
        if changed or (p is not self.positions and not unchanged(self.positions,p)):
            self.positions=p
            updates.append(('points',p))
            if len(p):
                if self.reductions is not None and len(p)>=12000:
                    self.reductions.append((self,updates,self.pool.submit(smooth,p,indices)))
                else:self.add_normals(updates,*smooth(p,indices))
        if c is not None:
            new=np.ascontiguousarray(np.broadcast_to(c,p.shape),np.float32)
            if self.last_color is None or not unchanged(self.last_color,new):
                updates.append(('rgb',new));self.last_color=new
        if opacity is not None:
            updates.append(('alpha',np.ascontiguousarray(opacity,np.float32).reshape(len(p))))
        self.temperature=t
        if updates:
            # Pack while the film and normal jobs are in flight, before
            # the main thread's publication fence. Static meshes use the
            # same conversion during construction.
            for i,(key,data) in enumerate(updates):
                if key!='visibility':updates[i]=(key,packed(key,data))
            if self.batch is None:self.write(updates)
            else:self.batch.append((self,updates))

    def add_normals(self,updates,normal,bounds):
        if not np.array_equal(bounds,self.last_bounds):
            updates.append(('extent',bounds));self.last_bounds=bounds
        if self.count and not unchanged(self.last_normals,normal):
            updates.append(('normals',normal));self.last_normals=normal

    def write(self,updates):
        for key,value in updates:getattr(self,key).default=value

class Scene:
    def __init__(self,s,food):
        from pxr import PhysxSchema as X
        self.physics=X
        self.s=s;self.f=food;self.mats={};self.home={};self.mass={};self.inertia={};self.dynamic={};self.surfaces={}
        self.food_render=[];self.blobs={};self.shell_panels=[]
        # The undersized loose pans and trivet at the assigned range are cleared before reset.
        for obj in ('FryPan','CeramicPan','Pad0','Pad1'):
            p=s.GetPrimAtPath('/World/'+obj)
            if p:p.SetActive(False)
        for p in s.Traverse():
            if p.GetTypeName()=='PhysicsScene':self.physics_path=str(p.GetPath());break
        else:self.physics_path='/World/physics'
        scene=P.Scene.Define(s,self.physics_path)
        scene.CreateGravityDirectionAttr((0,0,-1));scene.CreateGravityMagnitudeAttr(9.81)
        api=X.PhysxSceneAPI.Apply(scene.GetPrim());api.CreateEnableGPUDynamicsAttr(False);api.CreateBroadphaseTypeAttr('MBP');api.CreateSolverTypeAttr('TGS')
        self.fixed='/World/Cookstation'
        G.Xform.Define(s,self.fixed).AddTranslateOp().Set(v3(ORIGIN))
        self.fixtures()
        self.tools()
        self.particles()
    def material(self,key,rough=.43,metal=0.,transparent=False):
        if key in self.mats:return self.mats[key]
        path='/World/CookMaterials/'+key; m=S.Material.Define(self.s,path)
        sh=S.Shader.Define(self.s,path+'/pbr');sh.CreateIdAttr('UsdPreviewSurface')
        color=S.Shader.Define(self.s,path+'/albedo');color.CreateIdAttr('UsdPrimvarReader_float3')
        color.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('displayColor')
        sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(color.ConnectableAPI(),'result')
        sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(rough);sh.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(metal)
        if transparent:
            # Optical transmission in RTX. Keep a constant, low-opacity
            # preview fallback for consumers without an MDL render context.
            sh.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(.10)
            sh.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(1.47)
            glass=S.Shader.Define(self.s,path+'/optical')
            glass.CreateImplementationSourceAttr(S.Tokens.sourceAsset)
            glass.SetSourceAsset(Sdf.AssetPath('OmniGlass.mdl'),'mdl')
            glass.SetSourceAssetSubIdentifier('OmniGlass','mdl')
            glass.CreateInput('glass_color',Sdf.ValueTypeNames.Color3f).Set((.982,.997,.991))
            glass.CreateInput('glass_ior',Sdf.ValueTypeNames.Float).Set(1.47)
            glass.CreateInput('thin_walled',Sdf.ValueTypeNames.Bool).Set(True)
            glass.CreateInput('frosting_roughness',Sdf.ValueTypeNames.Float).Set(.018)
            port=glass.CreateOutput('out',Sdf.ValueTypeNames.Token)
            m.CreateSurfaceOutput('mdl').ConnectToSource(port)
        m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface');self.mats[key]=m;return m
    def obj(self,path,p,f,c,mat='ceramic',opacity=None):
        m=Mesh(self.s,path,self.material(mat));m.put(p,f,c,opacity);return m
    def lathe(self,root,name,r,z,color,mat='ceramic',at=(0,0,0),n=72):
        p,f=rings(r,z,n);return self.obj(root+'/'+name,p+at,f,color,mat)
    def body(self,name,at,mass,rad):
        path='/World/Action_'+name;node=G.Xform.Define(self.s,path);node.AddTranslateOp().Set(v3(ORIGIN+at))
        P.RigidBodyAPI.Apply(node.GetPrim());api=P.MassAPI.Apply(node.GetPrim())
        api.CreateMassAttr(mass);api.CreateCenterOfMassAttr((0,0,0));moment=mass*rad**2*.45
        api.CreateDiagonalInertiaAttr((moment,moment,moment));api.CreatePrincipalAxesAttr(Gf.Quatf(1))
        rigid=self.physics.PhysxRigidBodyAPI.Apply(node.GetPrim());rigid.CreateAngularDampingAttr(2.);rigid.CreateMaxDepenetrationVelocityAttr(.5)
        self.home[name]=np.array(at,float);self.mass[name]=mass;self.inertia[name]=moment
        return path
    def collider(self,root,name,at,size,yaw=0):
        cube=G.Cube.Define(self.s,root+'/'+name);cube.CreateSizeAttr(1.)
        cube.AddTranslateOp().Set(v3(at))
        if yaw:cube.AddRotateZOp().Set(float(yaw))
        cube.AddScaleOp().Set(v3(size));cube.MakeInvisible()
        P.CollisionAPI.Apply(cube.GetPrim());cx=self.physics.PhysxCollisionAPI.Apply(cube.GetPrim());cx.CreateContactOffsetAttr(.00045);cx.CreateRestOffsetAttr(.00005)
    def fixtures(self):
        root=self.fixed
        for name,r,m in [('iron',.35,.63),('steel',.24,.90),('wood',.40,0),('bread',.75,0),('shell',.48,0),('sauce',.165,0),('white',.239,0),('yolk',.145,0),('glass',.018,0),('leaf',.42,0),('skin',.125,0)]:
            self.material(name,r,m,name=='glass')
        # Independent work board extends the real hob surface to the adjacent service plates.
        # A cutout exposes the assigned induction zone and the underside of the pan.
        a=np.arange(144)*2*np.pi/144;cs=np.cos(a);sn=np.sin(a)
        outer=np.minimum(np.where(cs>=0,.511,.309)/np.maximum(abs(cs),1e-8),
                         np.where(sn>=0,.724,.421)/np.maximum(abs(sn),1e-8))
        radius=np.stack([np.full_like(a,.159),outer,outer,np.full_like(a,.159),np.full_like(a,.159)])
        p=np.stack(np.broadcast_arrays(radius*cs,radius*sn,np.array([-.006,-.006,-.018,-.018,-.006])[:,None]),axis=-1)
        grain=.9+.06*np.sin(p[...,0]*230+np.sin(36*p[...,1]))+.04*np.sin(p[...,0]*650+p[...,1]*11)
        self.obj(root+'/Board',p,faces(len(p),len(a)),colorize([.255,.141,.069],grain.ravel()),'wood')
        for i,(x,y,sx,sy) in enumerate([(.335,.15,.350,1.14),(-.235,.15,.15,1.14),(0,-.290,.32,.26),(0,.441,.32,.564)]):
            self.collider(root,'BoardSupport'+str(i),[x,y,-.013],[sx,sy,.014])
        self.lathe(root,'Pan',[.00001,.117,.134,.148,.152,.153,.150,.144,.127,.00001],[-.005,-.005,-.001,.019,.054,.059,.061,.055,.001,.001],[.041,.039,.037],'iron')
        self.collider(root,'PanFloor',[0,0,-.002],[.245,.245,.006])
        for j in range(36):
            a=j*2*np.pi/36;self.collider(root,'Rim%02d'%j,[.149*np.cos(a),.149*np.sin(a),.0315],[.005,.027,.059],np.degrees(a))
        p,f=rings([.008,.012,.015,.010,.006],[0,.012,.10,.16,.168],32);p=p[:,:,[0,2,1]]*[1,1,.54]+[0,.144,.045]
        self.obj(root+'/Handle',p,f,[.095,.096,.091],'iron')
        for i,c in enumerate(PLATES):
            self.lathe(root,'Plate'+str(i),[.0001,.095,.119,.123,.121,.113,.104,.0001],[-.006,-.006,.010,.016,.017,.012,.006,.006],[.76,.75,.71],at=xyz(c,0))
            self.collider(root,'DishFloor'+str(i),xyz(c,.0005),[.199,.161,.011])
    def tools(self):
        for name,(x,y,r,h,lots) in CUPS.items():
            root=self.body(name,[x,y,-.004],.065+sum(l[1] for l in lots)/1000,r)
            if name.startswith('Can'):
                rad=[.0001,r*.97,r,r*.99,r,r*1.018,r*1.015,r*.95,r*.95,.0001];z=[0,0,.003,.009,h-.005,h-.002,h,h,.004,.004]
                self.lathe(root,'Tin',rad,z,[.45,.46,.47],'steel')
                for j in range(5):self.lathe(root,'Bead'+str(j),[r*.997,r*1.007,r*.997],np.array([-.001,0,.001])+(.2+j*.13)*h,[.45,.46,.47],'steel')
            else:self.lathe(root,'Bowl',[.0001,r*.59,r*.78,r,r*1.018,r*.94,r*.65,.0001],[0,0,h*.22,h*.95,h,h,.006,.005],[.68,.67,.60])
            self.collider(root,'Contact',[0,0,.003],[r*.72,r*.72,.006])
        for i,xy in enumerate(EGGS):
            for side in (0,1):
                sg=(-1,1)[side];root=self.body(f'Shell{i}{side}',xyz(xy+[0,sg*.01],.025),SHELL_G[i]*.0005,.023)
                a=np.arange(64)*np.pi/32;v=np.linspace(0,1,19)[:,None]
                seam=.035*np.sin(13*a+i)+.027*np.sin(21*a-i)+.017*np.sin(29*a)
                phi=(np.pi/2+sg*seam)*(1-v)+.002*v
                # Both shell halves share the same jagged boundary at zero displacement.
                yy=sg*.029*np.cos(phi);rr=np.sin(phi)*(1-.12*yy/.029)
                shell=np.stack([.021*rr*np.cos(a),yy-sg*.01,.022*rr*np.sin(a)],-1)
                inn=shell.copy();inn[...,0]*=.982;inn[...,2]*=.982;inn[...,1]=(inn[...,1]+sg*.01)*.986-sg*.01
                surface=np.concatenate([shell[::-1],inn]); shade=.965+.02*np.sin(a*23+v*43)+.018*np.sin(a*39+v*71+i)
                c=np.concatenate([colorize(np.array([.73,.49,.31])*(.85+.043*i),shade[::-1]),colorize([.85,.77,.66],shade)])
                ff=faces(len(surface),64)
                panel=self.obj(root+'/Calcite',surface,ff,c.reshape(-1,3),'shell')
                # The bonded edge stretches with the measured separation
                # until fracture work opens the two matching jagged faces.
                weight=np.clip(1-(np.abs(yy)-.0025)/.013,0,1)
                self.shell_panels.append((i,sg,panel,surface,ff,np.concatenate([weight[::-1],weight])))
                self.collider(root,'Foot',[0,sg*.001,-.016],[.015,.012,.010])
        root=self.body('Spoon',SPOON,.120,.045)
        p,f=rings(np.linspace(.0001,1,25),np.zeros(25),64)
        p[:,:,:2]*=[SX,SY]
        p[:,:,2]=bowl_height(p[:,:,0],p[:,:,1])
        bottom=p.copy();bottom[:,:,2]-=.0035-.002*np.minimum(0,p[:,:,0]/SX)
        shell=np.concatenate([bottom,p[::-1]],axis=0);grain=.88+.12*np.sin(shell[:,:,0]*1600+np.sin(shell[:,:,1]*120))
        self.obj(root+'/Bowl',shell,faces(len(shell),64),colorize([.44,.245,.092],grain.ravel()),'wood')
        a,f=rings([.005,.008,.007,.010,.007],[0,.022,.087,.16,.17],28);a=a[:,:,[2,0,1]]+[.046,0,.009];a[:,:,2]+=(a[:,:,0]-.046)*.66
        self.obj(root+'/Handle',a,f,colorize([.41,.21,.083],.86+.14*np.cos(a[:,:,1].ravel()*1200)),'wood')
        self.collider(root,'Sole',[0,0,-.0016],[.043,.022,.0032])
        self.collider(root,'Lip',[-.051,0,.0002],[.006,.014,.0015])
        root=self.body('Lid',LID,.40,.12)
        p,f=rings([.0001,.04,.09,.13,.147],[.037,.035,.029,.016,.0008],96)
        self.obj(root+'/Window',p,f[:,::-1],[.94,.99,.97],'glass')
        self.lathe(root,'Rim',[.142,.149,.151,.15,.147],[.001,-.001,.002,.004,.005],[.44,.45,.46],'steel')
        self.lathe(root,'Knob',[.019,.015,.011,.024,.022,.001],[.035,.040,.051,.055,.064,.065],[.029,.028,.025],'iron')
        for k in range(8):
            a=k*np.pi/4;self.collider(root,'Rest'+str(k),[.148*np.cos(a),.148*np.sin(a),.001],[.009,.009,.004])
        self.soles=[]
        for i,c in enumerate(BREAD):
            root=self.body('Bread'+str(i),xyz(c,.011),BREAD_G[i]*.001,.040)
            self.bread(root,i);self.collider(root,'Base',[0,0,-.006],[.044,.031,.006])
    def bread(self,root,i):
        p,c,sole=loaf(i)
        self.soles.append(sole.reshape(-1,3))
        self.obj(root+'/CrumbAndCrust',p,faces(len(p),N_THETA)[:,::-1],c.reshape(-1,3),'bread')
        if i==0:
            self.wet_mesh=Mesh(self.s,'/World/Food/CrumbFilm',self.material('yolk'),ORIGIN)
    def particles(self):
        f=self.f
        from renderer import pin_helper
        # Static lattice only. No parcel state, camera frame or heat values.
        cubic_basis(N);lattice()
        self.build=ThreadPoolExecutor(max_workers=3,thread_name_prefix="film",initializer=pin_helper)
        self.build.submit(lambda:None).result()
        for name in np.unique(f.kind):
            indices=np.flatnonzero(f.kind==name)
            for sub in (range(4) if name in ('white','yolk') else [-1]):
                ix=indices if sub<0 else indices[f.egg[indices]==sub]
                key=name+(str(sub) if sub>=0 else '');mat='white' if name=='white' else 'yolk' if name=='yolk' else 'leaf' if name=='leaf' else 'sauce'
                if name.startswith('tomato'):mat='skin'
                m=Mesh(self.s,'/World/Food/'+key,self.material(mat),ORIGIN)
                if name=='leaf':
                    p,veins=leaf_shape(f.theta[ix])
                    ff=faces(*p.shape[1:3])[:,::-1]
                    ff=(ff+np.arange(len(ix))[:,None,None]*np.prod(p.shape[1:3])).reshape(-1,4)
                    self.herbs=(ix,m,p,np.ascontiguousarray(ff,np.int32),veins)
                    continue
                p=parcel_surface(f,name,ix)
                tri=faces(*p.shape[1:3]);stride=p.shape[1]*p.shape[2]
                ff=(tri+np.arange(len(ix))[:,None,None]*stride).reshape(-1,4)
                self.food_render.append((name,ix,m,np.ascontiguousarray(p),np.ascontiguousarray(ff,np.int32)))
        self.blobs['sauce']=Mesh(self.s,'/World/Food/PanReduction',self.material('sauce'),ORIGIN)
        for i in range(4):
            self.blobs['white'+str(i)]=Mesh(self.s,'/World/Food/AlbumenFilm'+str(i),self.material('white'),ORIGIN)
        for film in (*self.blobs.values(),self.wet_mesh):
            film.transient()
            self.surfaces[film.path]=film

    def renew_empty_films(self,refresh):
        # At a released trial boundary Hydra may retain the old triangles
        # even after visibility and a zero-quad update. Drop the populated
        # surface prim itself, flush the removal to RTX, then recreate its
        # empty owner at the same path. No rigid body or actor is changed.
        targets=[]
        for key,film in [*self.blobs.items(),('crumb',self.wet_mesh)]:
            if film.count>0:
                targets.append((key,film.path))
        if not targets:return
        for key,path in targets:
            if not self.s.RemovePrim(path) or self.s.GetPrimAtPath(path):
                raise RuntimeError(('old film still authored',path))
            self.surfaces.pop(path,None)
        for _ in range(5):refresh()
        for key,path in targets:
            mat='yolk' if key=='crumb' else ('sauce' if key=='sauce' else 'white')
            film=Mesh(self.s,path,self.material(mat),ORIGIN)
            film.transient()
            if key=='crumb':self.wet_mesh=film
            else:self.blobs[key]=film
            self.surfaces[path]=film
        if hasattr(self,'animated'):del self.animated
        return targets

    def draw(self):
        self.commit(self.prepare())

    def prepare(self):
        # No layer reads or writes. Replaced arrays stay alive in the
        # earlier exposure's radiometry snapshot as long as necessary.
        if not hasattr(self,'animated'):
            self.animated=([p[2] for p in self.shell_panels]+[p[2] for p in self.food_render]
                           +list(self.blobs.values())+[self.herbs[1],self.wet_mesh])
        batch=[];reductions=[]
        for mesh in self.animated:
            mesh.batch=batch;mesh.reductions=reductions;mesh.pool=self.build
        try:
            self._draw()
            for mesh,updates,job in reductions:
                fields=[]
                mesh.add_normals(fields,*job.result())
                updates.extend((key,packed(key,data)) for key,data in fields)
        finally:
            for mesh in self.animated:mesh.batch=mesh.reductions=None
        return batch

    def commit(self,batch):
        with Sdf.ChangeBlock():
            for mesh,updates in batch:mesh.write(updates)

    def _draw(self):
        f=self.f
        self.clearance={}
        # The controller is stationary while readers assemble this single
        # exposure. Only the Kit owner publishes stage attributes.
        pending=self.prepare_films()
        for i,sg,panel,rest,ff,weight in self.shell_panels:
            gap=0. if f.opened[i] else f.gap[i]
            if gap==getattr(panel,'last_gap',0.):continue
            surface=rest.copy()
            surface[...,1]-=.5*sg*gap*weight
            panel.put(surface,ff)
            panel.last_gap=gap
        palette={'white':[.63,.65,.47],'yolk':[.96,.315,.017],'oil':[.52,.41,.071],'garlic':[.78,.72,.48],'chilli':[.55,.021,.007],
            'stalk':[.16,.32,.039],'leaf':[.045,.253,.028],'salt':[.87,.86,.82],'sugar':[.81,.79,.7],'pepper':[.053,.039,.021]}
        for name,ix,m,p,ff in self.food_render:
            if not hasattr(m,'texture'):
                a=f.theta[ix,None,None]
                crease=fleck=scar=extra=None
                if name.startswith('tomato'):
                    crease=np.sin(14*p[...,0]+4*p[...,1]+a+.85*np.cos(8*p[...,1]-a))
                    fleck=np.sin(23*p[...,1]+7*p[...,0]+a+2*np.cos(12*p[...,0]))
                    scar=np.exp(-16*((p[...,0]-.28*np.sin(a))**2+(p[...,1]-.22)**2))
                    extra=.00113*crease+.00069*fleck-.0016*scar
                elif name=='yolk':
                    extra=np.exp(-6*(p[...,0]**2+p[...,1]**2))*p[...,2]
                color=np.array(palette.get(name,[.48,.027,.011] if name.startswith(('tomato','juice')) else [.49,.195,.34]))
                shade=.85+.11*p[...,2]+.10*np.sin(3.2*p[...,0]+2.3*p[...,1]+a)
                if name.startswith('onion'):shade+=.26*np.cos(p[...,0]*8+a)**4
                c=colorize(color,shade)
                cooked=None
                if name=='white':
                    cooked=colorize([.73,.664,.51],.94+.05*p[...,2]+.038*np.cos(7*p[...,1]+a))
                if name.startswith('tomato'):
                    cooked=colorize([.43,.016,.003],(.86+.26*np.sin(a)+.24*crease+.105*fleck)*shade)
                    cooked+=colorize([.18,.041,.002],scar+.13*fleck**4)
                if name.startswith(('onion','garlic','stalk')):
                    cooked=colorize([.39,.038,.009],shade)
                m.texture=(extra,c,cooked)
            q,c,temp=assemble(self,name,ix,m,p)
            m.put(q,ff,c,t=temp)
            self.surfaces[m.path]=m
        self.publish_films(pending)
        self.drape_leaves()
        if f.dip_load:
            # A wet meniscus follows the pores on the same bread edge that
            # strained the yolk skin. The film has its own material temperature.
            bp,rot,_=f.last_bp
            centre=np.average(f.wet_origin,axis=0,weights=f.wick)
            amount=(f.dip_load/.00055)**(1/3)
            a=np.linspace(-.57,.57,36)+np.pi
            x,y=crumb_outline(0,a)
            w=np.exp(-((y-centre[1])/(.010*amount))**2)
            v=np.linspace(0,1,13)[:,None]
            x=x-.0016*amount*w*np.sin(v*3.6+.46)
            z=crumb_bottom(x)-.001*amount*w+v*w*amount*(.015+.002*np.cos(y*910))
            q=np.stack(np.broadcast_arrays(x,y,z),-1)
            c=colorize([.94,.33,.022],.94+.04*np.cos(q[...,1]*1350))
            film=self.wet_mesh
            film.put(bp+q@rot.T,faces(len(v),len(a),False),c.reshape(-1,3),
                     t=np.full(q.shape[0]*q.shape[1],np.average(f.wickT,weights=f.wick)))
            self.surfaces[film.path]=film
        elif self.wet_mesh.count>0:
            self.wet_mesh.put(np.empty((0,3)),np.empty((0,4),int),t=np.empty(0),topology=True)

    def in_cup(self,name,ix,q):
        f=self.f
        bound=f.bound[ix]
        if not bound.any():return
        if not hasattr(self,'cup_cache'):self.cup_cache={}
        for cup in np.unique(f.vessel[ix[bound]]):
            mask=bound&(f.vessel[ix]==cup)
            key=cup+'/'+name
            offset=f.off[ix[mask]]
            rot=f.packing.rot[cup]
            cached=self.cup_cache.get(key)
            # A bound leaf has its unbent blade in cup coordinates. Clearance
            # depends on the exact local displacements, not the world pose.
            regular=not f.caught[ix[mask]].any()
            same=regular and cached is not None and np.array_equal(mask,cached[0])
            if same and np.array_equal(offset,cached[1]):
                clearance=cached[2]
            else:
                pts=q[mask]+offset[:,None,None,:]
                z=pts[...,2]
                gap=cavity(cup,z)-np.hypot(pts[...,0],pts[...,1])
                clearance=dict(min_radial_m=gap.min(),min_bottom_m=z.min()-(.004 if cup.startswith('Can') else .006))
            self.clearance[key]=clearance
            rotated=cached[4] if same and np.array_equal(rot,cached[3]) else q[mask]@rot.T
            if regular:self.cup_cache[key]=(mask,offset,clearance,rot.copy(),rotated)
            q[mask]=rotated

    def drape_leaves(self):
        # A leaf has little bending stiffness. Sample the upper envelope of
        # actual hot meshes under the resting blade, including pieces of tomato
        # projecting above the reconstructed surface. Free leaves retain curl.
        f=self.f
        ix,m,p,ff,veins=self.herbs
        if not hasattr(m,'lamina'):
            a=f.theta[ix,None,None];r=f.leaf_radius[ix,None,None]
            x=p[...,0]*r*1.07;y=p[...,1]*r*1.05
            fold=p[...,2]*.0046
            rest=np.stack([np.cos(a)*x-np.sin(a)*y,np.sin(a)*x+np.cos(a)*y,fold],-1)
            shade=.72+.21*np.cos(a*3)+.17*np.sin(5*p[...,0]+a)+.12*p[...,1]+.24*veins
            color=colorize([.039,.200,.012],shade)+colorize([.053,.056,.009],veins)
            m.lamina=rest,fold,.53*np.hypot(x,y)
            m.vein_color=fit(color)
        rest,fold,offset=m.lamina
        if f.bound[ix].all() and not f.caught[ix].any() and (f.support[ix]==4).all():
            # Reuse only when every input to the blade world coordinates,
            # cavity tests and hub readings is identical. Heat is independent.
            current=(f.p[ix],f.off[ix],np.stack([f.packing.rot[c] for c in np.unique(f.vessel[ix])]))
            prev=getattr(m,'packed_leaves',None)
            if prev is not None and all(np.array_equal(u,v) for u,v in zip(current,prev[0])):
                self.clearance.update(prev[1])
                m.temperature=np.repeat(f.T[ix],p.shape[1]*p.shape[2])
                return
        else:current=None
        q=rest.copy()
        held=f.caught[ix]
        if held.any():q[held]=q[held]@f.last_spoon[1].T
        self.in_cup("leaf",ix,q)
        m.packed_leaves=None if current is None else (current,{k:v for k,v in self.clearance.items() if k.endswith('/leaf')})
        q+=f.p[ix,None,None,:]
        jobs=[]
        if np.any((f.support[ix]>=0)&(f.support[ix]<=2)):
            from film import raster_inputs
            inputs=raster_inputs(self)
        for j,c in enumerate(([0.,0.],*PLATES)):
            on=f.support[ix]==j
            if not on.any():continue
            jobs.append((on,self.build.submit(leaf_support,inputs,j,c,q[on],fold[on],offset[on],f.p[ix[on],2])))
        for on,job in jobs:q[on]=job.result()
        m.put(q,ff,m.vein_color if m.last_color is None else None,t=np.repeat(f.T[ix],p.shape[1]*p.shape[2]))
        self.surfaces[m.path]=m
        self.leaf_hubs=q[:,0].mean(1)

    def prepare_films(self):
        f=self.f
        pending={name:[] for name in self.blobs}
        for j in (0,1,2,5):
            on=f.support==j
            if not on.any():continue
            if j==5:
                origin,rot=f.last_spoon
                local=f.spoonlocal
            else:
                origin=np.zeros(3) if not j else np.r_[PLATES[j-1],0.]
                rot=np.eye(3)
                local=f.p-origin
            sauce=f.base&on
            if not (sauce.any() or np.any(on&f.white)):continue
            base=smooth_mass(local[sauce],f.mass[sauce],2.8)
            for name in pending:
                red=name=='sauce'
                ix=sauce if red else f.white&on&(f.egg==int(name[-1]))
                if not ix.any():continue
                pending[name].append(self.build.submit(film_block,red,j,origin,rot,
                    local[ix],f.mass[ix],f.T[ix],(f.soft if red else f.phase)[ix],
                    (f.tom|f.juice)[ix] if red else None,base))
        return pending

    def publish_films(self,pending):
        for key,m in self.blobs.items():
            blocks=[];offset=0
            for job in pending[key]:
                block=job.result()
                if block is None:continue
                pts,ff,c,t=block
                if offset:ff+=offset
                blocks.append((pts,ff,c,t))
                offset+=len(pts)
            if blocks:
                pts,ff,c,t=blocks[0] if len(blocks)==1 else map(np.concatenate,zip(*blocks))
                m.put(pts,ff,c,t=t,topology=True)
                self.surfaces[m.path]=m
            elif m.count>0:
                m.put(np.empty((0,3)),np.empty((0,4),int),t=np.empty(0),topology=True)
