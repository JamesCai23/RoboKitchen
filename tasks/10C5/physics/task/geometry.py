import ctypes
from math import pi,sin,cos
from pathlib import Path
import numpy as np
from pxr import Gf, UsdGeom as G, UsdShade as S, UsdPhysics as P, Sdf, Vt, UsdLux
from .model import *
from .physics import rotate_x
from . import crystals, pour_mesh, tissue
from concurrent.futures import ThreadPoolExecutor

ROOTPATH='/World/Recipe'
def vec(t):return Gf.Vec3d(*map(float,t))
def vf(t):
    a=np.ascontiguousarray(t,dtype=np.float32)
    # A fresh, privately constructed value only. Never fill an attribute,
    # a borrowed buffer or a value retained from an earlier publication.
    if a.ndim!=2 or a.shape[1]!=3 or len(a)<512:
        return Vt.Vec3fArray.FromNumpy(a)
    dst=Vt.Vec3fArray(len(a))
    dst[0]=Gf.Vec3f(1.,2.,3.)  # force unique storage before obtaining its address
    view=np.asarray(dst)
    if (view.dtype!=a.dtype or view.shape!=a.shape or view.strides!=a.strides
            or getattr(view.base,"obj",None) is not dst or tuple(view[0])!=(1.,2.,3.)):
        return Vt.Vec3fArray.FromBuffer(a.ravel())
    ctypes.memmove(view.ctypes.data,a.ctypes.data,a.nbytes)
    return dst
def grid_faces(n,m,closed=False):
    return [[i*m+j,i*m+(j+1)%m,(i+1)*m+(j+1)%m,(i+1)*m+j] for i in range(n-1) for j in range(m if closed else m-1)]
def rgb(a):return np.clip(a,.002,.99)

class Art:
    def __init__(self,stage,k,refs):
        self.s,self.k,self.refs=stage,k,refs
        G.Xform.Define(stage,ROOTPATH)
        self.pose={};self.obj={};self.lookup={}; self.fields={}
        self.parts=[];self.sheets=[];self.specks=[]
        self.rotations={};self.poses={};self.visibility={};self.grain_meshes={}
        self.scalars={};self.sheen_state=None;self.glaze_state=None
        self.make_looks()
        self.board=self.reference('board','runtime/assets/board/model.usdc',BOARD-[0,0,.032])
        self.reference('skillet','runtime/assets/skillet/model.usdc',HOB-[0,0,.004])
        stage.GetPrimAtPath('/World/CrescentPan').SetActive(False)
        plate=next(refs.glob('visual_studies/objects/**/plate.usda'))
        self.reference('plate',plate,PLATE-[0,0,.00236],(2.07,2.04,.62))
        for key in ('knife','peeler','tongs','bowl','film','spoon','chopsticks','strainer'):
            self.frame(key)
        self.reference('knife/steel','runtime/assets/knife/model.usdc',(0,-.155,.037),(1,.87,.92))
        self.rod('peeler/handle',[.008,0,.012],[.121,0,.023],.0078,'wood')
        self.box('peeler/blade',[0,0,.00035],[.004,.015,.0007],'steel')
        for side in (-1,1):
            self.rod('peeler/cheek'+str(side+1),[.014,0,.013],[0,.0075*side,.001],.0016,'steel')
        self.vessel('bowl/bowl',.107,.056,'glass')
        self.vessel('strainer/mesh',.098,.047,'steel',holes=True)
        for side in (-1,1):
            self.rod('strainer/lug'+str(side+1),[0,side*.091,.046],[0,side*.109,.049],.002,'steel')
        self.vessel('film/vented_film',.111,.002,'film',film=True)
        pour_mesh.make(self)
        for side in (-1,1):
            for name in ('tongs','chopsticks'):
                root=name+'/jaw'+str(side+1)
                self.frame(root)
                if name=='tongs':
                    self.rod(root+'/arm',[0,0,.003],[.087,-side*.011,.129],.0033,'steel')
                    self.rod(root+'/hinge',[.087,-side*.011,.129],[.11,-side*.014,.163],.0045,'silicone')
                    # Shallow, scalloped silicone paddles with a thin web.
                    for i in range(6):
                        x=(i-2.5)*.0046
                        self.rod(root+'/rib'+str(i),[x,0,-.005+.0004*abs(i-2.5)],[x+.003,0,.010],.0025,'silicone')
                    self.rod(root+'/spine',[-.012,0,.008],[.016,0,.008],.0027,'silicone')
                else:
                    self.rod(root+'/stick',[-.009,0,0],[.156,side*.012,.075],.0026,'wood')
        self.rod('knife/grip',[0,-.164,.042],[0,-.098,.043],.010,'wood')
        # Open-front microwave housing and glass turntable; the counter is the support.
        for name,delta,size in [('sole',(0,0,-.008),(.275,.216,.017)),('left',(-.133,0,.084),(.010,.216,.170)),
                    ('right',(.133,0,.084),(.010,.216,.170)),('back',(0,-.105,.083),(.265,.008,.166)),
                    ('roof',(0,0,.168),(.275,.216,.009))]:
            self.box('microwave_'+name,OVEN+delta,size,'enamel')
        self.vessel('turntable',.101,.001,'glass',center=OVEN-Z*.001,film=True)
        for i in crystals.DRY:
            self.vessel('cup_'+DOSES[i],.025,.027,'glass',center=stock(i))
        self.puddles=[]
        rng=np.random.default_rng(204)
        for n in range(63):
            theta=rng.uniform(0,2*pi);rho=.094*np.sqrt(rng.uniform())
            center=HOB+[rho*cos(theta),rho*sin(theta),.00011]
            phi=np.linspace(0,2*pi,33)[:-1]
            radius=(.006+.012*rng.uniform())*(1+.125*np.sin(phi*3+n)+.074*np.cos(phi*5+n))
            width=rng.uniform(.39,.86)
            profile=[(.002,.97),(.64,.96),(.82,.94),(.912,.88),(.96,.703),(.988,.39),(1.,0.)]
            xyz=np.vstack([np.c_[radius*np.cos(phi)*a,radius*np.sin(phi)*width*a,np.full(32,b)] for a,b in profile])
            name=f'drop{n}';self.frame(name)
            self.mesh(name+'/fluid',xyz,grid_faces(len(profile),32,True),'glaze')
            self.puddles.append((name,center-HOB,57.3*theta))
        self.water=self.vessel('bowl/water',.078,.006,'water',film=True)
        self.outlets=[]
        for j in range(7):
            name='drip'+str(j);self.frame(name)
            self.rod(name+'/thread',[0,0,0],[0,0,-1],.00088,'water')
            self.outlets.append(name)
        from .produce import specimens
        specimens(self)
        self.wedge_bounds={name:(float(pts[:,0].max() if i%2==0 else pts[:,0].min()),float(pts[:,2].max()))
                           for i,name,pts,_ in self.parts if 8<=i<16}
        self.last_vectors={}
        self.veg_state=None
        self.drop_state=None
        from .loin import Sheet
        self.sheets=[Sheet(self,j) for j in range(8)]
        for j in range(4):
            name=f'peel_waste_{j}'
            self.mesh(name,np.zeros((240,3)),grid_faces(60,4),'green')
        self.pool=ThreadPoolExecutor(4,thread_name_prefix='sheet')
        self.deformation={}
        self.slots={int(idx):(j,b) for j,row in enumerate(IDS) for b,idx in enumerate(row)}
        for sheet in self.sheets:
            tissue.prepare(sheet)
            for i,suffix in ((6,'salt'),(7,'pepper')):
                name=k.names[sheet.j]+'/'+suffix
                obj=self.mesh(name,np.zeros((3,3)),[[0,1,2]],'food',np.zeros((3,3)))
                obj.GetVisibilityAttr().Set('invisible')
                sheet.deposit_objects[i]=obj
        self.make_lights()
        self.update()
    def make_lights(self):
        for key,power,pos in [('key',3400,(1.4,-2.47,2.0)),('stove_fill',2200,(1.0,-.25,1.95))]:
            light=UsdLux.SphereLight.Define(self.s,ROOTPATH+'/'+key)
            light.CreateRadiusAttr(.22);light.CreateIntensityAttr(power)
            light.AddTranslateOp().Set(vec(pos))

        # Finite overhead strips reflected in the curved wet surface.
        for key,at,offset,size,power in [
            ('window',PLATE,[.38,-.29,.43],(.35,.079),3450),
            ('counter',BOARD,[-.15,-.28,.43],(.33,.054),2100),
            ('hobEdge',HOB,[-.19,.245,.39],(.28,.062),2750)]:
            light=UsdLux.RectLight.Define(self.s,ROOTPATH+'/'+key)
            light.CreateWidthAttr(size[0]);light.CreateHeightAttr(size[1])
            light.CreateIntensityAttr(power)
            light.CreateColorAttr(Gf.Vec3f(1.,.968,.918))
            light.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(vec(at+offset),vec(at),vec(Z)).GetInverse())
    def make_looks(self):
        self.mats={};self.coats={};self.water_sheen={}
        loin=[('loin'+str(j),(.71,.22,.19),.345,0,1) for j in range(8)]
        for name,color,rough,metal,opacity in loin+[('food',(.7,.5,.5),.268,0,1),('shoot',(.12,.30,.018),.34,0,1),('cortex',(.86,.14,.015),.385,0,1),('cut',(.7,.5,.5),.255,0,1),('steel',(.66,.67,.69),.26,.87,1),
           ('glass',(.85,.93,.98),.14,.08,.20),('film',(.92,.95,.98),.21,.03,.19),
           ('water',(.52,.65,.71),.12,.16,.40),('glaze',(.105,.025,.005),.115,0,.88),
           ('seasoning',(.18,.055,.01),.132,0,1),('sap',(.77,.82,.46),.17,0,.085),
           ('wood',(.26,.095,.026),.42,0,1),('silicone',(.72,.49,.035),.50,0,1),
           ('enamel',(.27,.29,.31),.27,.60,1),('green',(.18,.29,.036),.53,0,1)]:
            path=ROOTPATH+'/looks/'+name
            mat=S.Material.Define(self.s,path);sh=S.Shader.Define(self.s,path+'/pbr')
            sh.CreateIdAttr('UsdPreviewSurface')
            c=sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f);c.Set(Gf.Vec3f(*color))
            if name in ('seasoning','food','cortex','shoot','cut','sap') or name.startswith('loin'):
                read=S.Shader.Define(self.s,path+'/tissue');read.CreateIdAttr('UsdPrimvarReader_float3')
                read.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('displayColor')
                c.ConnectToSource(read.ConnectableAPI(),'result')
            for key,value in [('roughness',rough),('metallic',metal),('opacity',opacity)]:
                sh.CreateInput(key,Sdf.ValueTypeNames.Float).Set(value)
            if name in ('sap','glaze','seasoning'):
                sh.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(1.35 if name=='sap' else 1.42)
                sh.CreateInput('clearcoat',Sdf.ValueTypeNames.Float).Set(.69)
                sh.CreateInput('clearcoatRoughness',Sdf.ValueTypeNames.Float).Set(.112)
                if name=='sap':self.sap=sh.GetInput('opacity')
            if name.startswith('loin') or name in ('shoot','cortex','cut'):
                inputs=(sh.GetInput('roughness'),sh.CreateInput('clearcoat',Sdf.ValueTypeNames.Float),
                        sh.CreateInput('clearcoatRoughness',Sdf.ValueTypeNames.Float))
                inputs[1].Set(.0);inputs[2].Set(.23)
                if name.startswith('loin'):self.coats[int(name[4:])]=inputs
                else:self.water_sheen[name]=(rough,inputs)
            if name=='glaze':self.tint=c;self.clarity=sh.GetInput('opacity')
            mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface');self.mats[name]=mat
    def frame(self,name):
        f=G.Xform.Define(self.s,ROOTPATH+'/'+name);self.pose[name]=f.AddTransformOp();return f
    def visible(self,name,on):
        on=bool(on)
        if self.visibility.get(name)==on:return
        self.s.GetPrimAtPath(ROOTPATH+'/'+name).GetAttribute('visibility').Set('inherited' if on else 'invisible')
        self.visibility[name]=on
    def transform(self,name,pos,rx=0,rz=0,scale=(1,1,1)):
        state=(*pos,rx,rz,*scale)
        if self.poses.get(name)==state:return
        self.poses[name]=state
        m=Gf.Matrix4d(1)
        m.SetScale(vec(scale))
        cached=self.rotations.get(name)
        if cached is not None and cached[:2]==(rx,rz):
            rot=cached[2]
        else:
            rot=Gf.Matrix4d(1)
            rot.SetRotate(Gf.Rotation(vec((1,0,0)),rx)*Gf.Rotation(vec((0,0,1)),rz))
            self.rotations[name]=(rx,rz,rot)
        m=m*rot;m.SetTranslateOnly(vec(pos));self.pose[name].Set(m)
    def reference(self,name,rel,p,scale=(1,1,1)):
        self.frame(name);root=G.Xform.Define(self.s,ROOTPATH+'/'+name+'/asset').GetPrim()
        root.GetReferences().AddReference(str((self.refs/rel).resolve()))
        for prim in list(__import__('pxr.Usd',fromlist=['PrimRange']).PrimRange(root)):
            if prim.HasAPI(P.RigidBodyAPI):P.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Set(False)
            if prim.HasAPI(P.CollisionAPI):P.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)
        self.transform(name,p,scale=scale)
        return root
    def mesh(self,name,points,faces,mat,color=None):
        obj=G.Mesh.Define(self.s,ROOTPATH+'/'+name)
        obj.CreatePointsAttr(vf(points));obj.CreateFaceVertexCountsAttr([len(f) for f in faces])
        obj.CreateFaceVertexIndicesAttr([v for face in faces for v in face])
        obj.CreateDoubleSidedAttr(True);obj.CreateSubdivisionSchemeAttr('none')
        S.MaterialBindingAPI.Apply(obj.GetPrim()).Bind(self.mats[mat])
        if color is not None:obj.CreateDisplayColorPrimvar(G.Tokens.vertex).Set(vf(color))
        self.obj[name]=obj
        return obj
    def box(self,name,center,size,mat):
        cube=G.Cube.Define(self.s,ROOTPATH+'/'+name);cube.CreateSizeAttr(1.)
        cube.AddTranslateOp().Set(vec(center));cube.AddScaleOp().Set(vec(size));S.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(self.mats[mat])
    def vessel(self,name,r,h,mat,center=(0,0,0),film=False,holes=False):
        phi=np.arange(96)*2*pi/96; p=[]; faces=[]
        profile=[(.001,.98),(.45,1.1),(.84,.97),(1,.91)] if film else [(.001,.02),(.65,.02),(.78,.16),(.93,.63),(1,1),(.98,1.015),(.90,.63),(.75,.16),(.64,.075),(.001,.075)]
        if 'strainer' in name or 'bowl/bowl' in name:
            profile=[(.002,.02),(.86,.02),(.94,.11),(.97,.66),(1,1),(.98,1.01),(.947,.64),(.922,.14),(.86,.065),(.002,.065)]
            if holes:
                profile=[(r,.065) for r in np.linspace(.002,.86,26)]+profile[2:8]+[(r,.082) for r in np.linspace(.86,.002,26)]
        for radius,z in profile:
            rad=r*radius*(1+(.013*np.sin(9*phi+.4) if name.startswith('film') else 0))
            wave=(.00075*np.sin(phi*12+radius*5)*radius if name.startswith('film') else 0)
            p.extend(np.stack([rad*np.cos(phi),rad*np.sin(phi),np.broadcast_to(h*z+wave,phi.shape)],axis=1)+center)
        faces=grid_faces(len(profile),96,True)
        if holes:faces=[f for i,f in enumerate(faces) if i%3==0 or i//96%3==0 or i//96 in (28,29,30)]
        arr=np.array(p); obj=self.mesh(name,arr,faces,mat,np.tile([.37,.20,.064],(len(p),1)) if mat=='food' else None)
        return obj
    def rod(self,name,a,b,r,mat):
        a,b=np.asarray(a),np.asarray(b);axis=(b-a)/np.linalg.norm(b-a)
        v=np.cross(axis,[0,0,1] if abs(axis[2])<.95 else [1,0,0]);v/=np.linalg.norm(v); w=np.cross(axis,v)
        phi=np.arange(16)*2*pi/16
        cloud=[a+(b-a)*t+r*s*(np.cos(phi)[:,None]*v+np.sin(phi)[:,None]*w) for t,s in [(0,.12),(.025,.93),(.06,1),(.92,.88),(1,.22)]]
        return self.mesh(name,np.vstack(cloud),grid_faces(5,16,True),mat)
    def vectors(self,key,attr,data):
        # Compare final USD float values. Keep the previous immutable Vt buffer,
        # not a second NumPy copy or a fresh read from the composed stage.
        data=np.ascontiguousarray(data,dtype=np.float32)
        prev=self.last_vectors.get(key)
        if prev is not None and np.array_equal(prev,data):return
        published=vf(data)
        attr.Set(published)
        self.last_vectors[key]=np.asarray(published)
    def update(self,jobs=None):
        if jobs is None:jobs=tissue.dispatch(self)
        if not hasattr(self,'skin'):
            self.apply(jobs)
        else:
            with Sdf.ChangeBlock():
                self.apply(jobs)
        if any(x is None for s in self.sheets for x in s.scratch):
            self.spare=self.pool.submit(tissue.reserve,self.sheets)
    def apply(self,jobs):
        k=self.k;n=k.action.name if k.action else ''
        # The damp cut and epidermis respond to the common bath, then cooling.
        moisture=np.clip((k.vegetable.mean()-AMBIENT)/32.,0.,1.)
        moisture=max(moisture,min(1.,k.water/12.))
        if self.sheen_state!=moisture:
            self.sheen_state=moisture
            self.set_scalar(self.sap,.072+.092*moisture)
            for mat,(dry,(spec,coat,width)) in self.water_sheen.items():
                self.set_scalar(spec,max(.161,dry-.052-.137*moisture))
                self.set_scalar(coat,.201+.51*moisture)
                self.set_scalar(width,.19-.076*moisture)
        for i in range(8,36):
            veg=i<32
            roll,slot=self.slots[i] if veg else (0,0)
            angle=k.angle[roll] if veg and k.attached[roll,slot] else 0.
            self.transform(k.names[i],k.p[i],rx=np.degrees(angle))
            self.lookup[ROOTPATH+'/'+k.names[i]]=float(k.vegetable[i-8] if veg else AMBIENT)
        # Mesh-local deformation depends on the cut interfaces and peel.
        # Re-evaluate throughout a loaded wedge and once upon withdrawal.
        loaded=n=='halve' and k.contactN>0
        veg_state=k.breakpoints.tobytes(),k.peeled.tobytes(),loaded
        parts=self.parts if loaded or self.veg_state!=veg_state else ()
        self.veg_state=veg_state
        for i,name,pts,c in parts:
            if name.endswith('_sap') and i<16:
                joint=int(i%2 or 'section1' in name)
                self.visible(name,k.breakpoints[joint]>.99)
            if name in self.relax:
                row,col=divmod(i-16,4)
                free=min(k.breakpoints[1+col] if col else 1,k.breakpoints[2+col] if col<3 else 1,
                         k.breakpoints[4+row] if row else 1,k.breakpoints[5+row] if row<3 else 1)
                if free>0 and self.deformation.get(name)!=free:
                    self.deformation[name]=free
                    self.obj[name].GetPointsAttr().Set(vf(pts+free*self.relax[name]))
            if 8<=i<16:
                # Blade wedge opens the two pre-existing faces together
                # through the measured penetration and damaged interface.
                active=n=='halve' and k.contactN>0
                if active:
                    sign=1 if i%2 else -1
                    x_edge,z_high=self.wedge_bounds[name]
                    active=(k.p[i,2]+z_high>k.p[KNIFE,2] and
                            sign*(k.p[i,0]+x_edge-k.p[KNIFE,0])<.00091)
                state=(k.peeled[(i-8)//2] if i%2==0 else 0,active)
                if not state[1] and self.deformation.get(name)==state:continue
                self.deformation[name]=state
                deformed=pts
                if active:
                    x=k.p[i,0]+pts[:,0]-k.p[KNIFE,0]
                    depth=np.clip((k.p[i,2]+pts[:,2]-k.p[KNIFE,2])/.003,0,1)
                    wedge=depth*np.maximum(0.,.00091-sign*x)*min(1.,k.contactN/6.)
                    deformed=pts+sign*wedge[:,None]*X
                j=(i-8)//2
                if i%2==0 and k.peeled[j]:
                    # A shallow chord is shaved away under the travelling blade.
                    cached=self.deformation.get(('peel',name))
                    if cached is None or cached[0]!=k.peeled[j]:
                        window=np.clip(((k.peeled[j]-.5)*.092-pts[:,0])/.003,0,1)
                        loss=np.maximum(0,pts[:,2]-RADII[j]+.00082)*window
                        cached=(k.peeled[j],loss[:,None]*Z)
                        self.deformation['peel',name]=cached
                        self.obj[name].GetDisplayColorPrimvar().Set(vf(rgb(c+np.clip(loss/.00051,0,1)[:,None]*[.18,.18,.034])))
                    deformed=deformed-cached[1]
                self.vectors(name,self.obj[name].GetPointsAttr(),deformed)
        # Continue with the independent tools, valve and skillet as the four
        # workers finish the cooked sheets. USD stays on this thread.
        for tool in (KNIFE,PEEL,TONG,DISH,FILM,SPOON,STICKS,SIEVE):
            name=k.names[tool];rx=rz=0.
            if tool==KNIFE:rz=90. if k.tool_rot else 0.;rx=90. if k.tool_rot==2 else 0.
            if tool==SPOON:rx=np.degrees(k.spoon_tilt)
            self.transform(name,k.p[tool],rx,rz)
            self.lookup[ROOTPATH+'/'+name]=AMBIENT
            if tool in (TONG,STICKS):
                for side in (-1,1):
                    self.transform(name+'/jaw'+str(side+1),[0,side*(k.jaws[tool]+.00242),0])
        self.lookup[ROOTPATH+'/skillet']=float(k.panC)
        self.lookup[ROOTPATH+'/board']=AMBIENT;self.lookup[ROOTPATH+'/plate']=AMBIENT
        self.lookup[ROOTPATH+'/bowl']=float(np.mean(k.vegetable)) if k.water>0 else AMBIENT
        self.lookup[ROOTPATH+'/strainer']=float(np.mean(k.vegetable[k.onboard])) if k.onboard.any() else AMBIENT
        crystals.draw(self)
        pour_mesh.draw(self)
        self.lookup[ROOTPATH+'/bowl/water']=float(k.liquid.water_C)
        self.visible('bowl/water',k.water>.02 or k.drained>.05)
        for i,key in enumerate(self.outlets):
            self.visible(key,n=='drain' and k.flow>0)
            self.lookup[ROOTPATH+'/'+key]=float(k.liquid.water_C)
            self.transform(key,k.p[SIEVE]+[.032*cos(i*2),.038*sin(i*2),.003],scale=(1,1,max(.001,k.p[SIEVE,2]-k.p[DISH,2]-.004)))
        self.coating()
        for j in range(4):
            key='peel_waste_'+str(j)
            obj=self.obj[key];f=k.peeled[j]
            self.lookup[ROOTPATH+'/'+key]=AMBIENT
            if self.deformation.get(key)==f:continue
            self.deformation[key]=f
            obj.GetVisibilityAttr().Set('inherited' if f>.005 else 'invisible')
            if f>.005:
                s,t=np.meshgrid(np.linspace(0,1,60),np.linspace(-1,1,4),indexing='ij')
                path=np.stack([-.045+.088*s*f,.0085+.0018*sin(4*j)*np.sin(4*s)+.0025*t,
                               -.0059+.001*np.cos(8*s)+.00045*t*t+.004*s**9],2)
                obj.GetPointsAttr().Set(vf(path.reshape(-1,3)+k.reset[8+2*j]))
        self.skin=[]
        for sheet,job in zip(self.sheets,jobs):
            tissue.commit(self,sheet,job.result() if job is not None else sheet.last_output)
    def set_scalar(self,prop,value):
        key=id(prop)
        f=np.float32(value)
        if self.scalars.get(key)!=f:
            prop.Set(float(f))
            self.scalars[key]=f
    def coating(self):
        k=self.k
        soy=k.dry[0,3]/max(.001,k.sauce)
        color=min(1,soy*9)
        if self.glaze_state!=color:
            self.glaze_state=color
            tint=Gf.Vec3f(*map(float,np.array([.68,.41,.055])*(1-color)+[.103*color,.019*color,.003*color]))
            if getattr(self,'published_tint',None)!=tint:
                self.tint.Set(tint)
                self.published_tint=tint
        self.set_scalar(self.clarity,min(.89,.105+.16*k.syrup+.65*color))
        # Oil spreads clear. Sauce raises the wetted footprint and retreats as water leaves.
        z=k.oil+k.sauce
        spread=min(1,k.oil_area*.78+k.sauce/17)
        threshold=min(63,13+7*z) if z>.001 else 0
        state=threshold,spread,k.sauce,k.boil,k.clock_s if k.boil else None
        changed=state!=self.drop_state
        self.drop_state=state
        C=float(k.pool_C if k.sauce>.02 else k.panC)
        radius=.33+spread*(.48+min(.96,k.sauce/27))
        scale=.23+.77*spread
        base=.00017+.000031*k.sauce
        ripple=.00034*k.boil
        for i,(name,offset,rz) in enumerate(self.puddles):
            on=i<threshold
            if on:self.lookup[ROOTPATH+'/'+name]=C
            if not changed:continue
            self.visible(name,on)
            if on:
                height=base+ripple*(1+sin(k.clock_s*27+i))
                self.transform(name,HOB+offset*scale,rz=rz,scale=(radius,radius,height))
