"""The meshes are built in metres from the same section functions as the mechanics."""
from .model import *
from pxr import Gf, Sdf, UsdGeom as U, UsdShade as S, UsdPhysics as P, Vt
from PIL import Image
from scipy.spatial import cKDTree

def vec(x):return Gf.Vec3d(*map(float,x))
def arr(x):return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(x,dtype='f').reshape(-1,3))
def grid(p,reverse=False):
    h,w,_=p.shape
    a=np.arange(h*w).reshape(h,w)[:-1,:-1].ravel()
    f=np.column_stack((a,a+1,a+w+1,a+w))
    return p.reshape(-1,3), f[:,::-1] if reverse else f
def merge(items):
    pts=[]; faces=[]; n=0
    for p,f in items:
        pts.append(p);faces.append(f+n);n+=len(p)
    return np.vstack(pts),np.vstack(faces)
def spun(profile,n=112):
    a=np.linspace(0,2*PI,n+1)[None,:]
    r,z=np.array(profile).T[:,:,None]
    return grid(np.stack(np.broadcast_arrays(r*np.cos(a),r*np.sin(a),z),-1))
def tube(points,r,n=16):
    p=np.asarray(points,float)
    d=np.gradient(p,axis=0);d/=np.linalg.norm(d,axis=1)[:,None]
    axis=np.eye(3)[np.argmin(abs(d[0]))]
    v=np.cross(d,axis);v/=np.linalg.norm(v,axis=1)[:,None]
    w=np.cross(d,v)
    a=np.linspace(0,2*PI,n+1)[None,:,None]
    return grid(p[:,None,:]+np.broadcast_to(r,len(p))[:,None,None]*(v[:,None,:]*np.cos(a)+w[:,None,:]*np.sin(a)))
def beads(c,r,n=9):
    u=np.linspace(-PI/2,PI/2,7)
    p,f=spun(np.column_stack((np.cos(u),np.sin(u))),n)
    return ((p[None]*np.asarray(r)[:,None]+np.asarray(c)[:,None]).reshape(-1,3),
           (f[None]+np.arange(len(c))[:,None,None]*len(p)).reshape(-1,4))
def cylinder(r,z):return [(.00001,0),(r-.002,0),(r,.002),(r,z-.002),(r-.001,z),(.00001,z)]
def shifted(pair,xyz):return pair[0]+xyz,pair[1]
def textured(root,name,base,seed,shape=(512,512)):
    rng=np.random.default_rng(seed)
    h,w=shape
    v,u=np.indices(shape)/np.array(shape)[:,None,None]
    def noise(hh,ww):
        return np.asarray(Image.fromarray(rng.normal(size=(hh,ww)).astype('f')).resize((w,h),Image.Resampling.BICUBIC))
    if name.startswith('skin'):
        stain=noise(43,6)*.6+noise(95,11)*.35+noise(9,6)*.8+noise(h,w)*.17
        col=base+stain[...,None]*[8,3,9]+(u<.205)[...,None]*[9,6,3]
        col+=np.maximum(noise(450,440)-2.64,0)[...,None]*[50,40,42]
    elif name.startswith('cut'):
        y=(u-.5)*.072;z=(.5-v)*.072
        rho=np.hypot(y,z)/.027
        a=np.arctan2(z,y)+seed*.14
        fibre=noise(113,91)*.45+noise(17,17)*.55+noise(h,w)*.72
        plac=np.exp(-((rho-.48-.126*np.sin(3*a))/.143)**2)
        rim=np.clip((rho-.69)*4,0,1)
        col=base+fibre[...,None]*[8,8,9]+rim[...,None]*[-41,-18,-51]+plac[...,None]*[-32,-34,-44]
        col-=np.maximum(0,noise(219,224)-1.14)[...,None]*[27,26,36]
        col+=(noise(7,7)*4)[...,None]
    elif name=='cotton':
        # Absorption / fibre albedo lookup on the deforming cloth itself.
        col=base-u[...,None]*[104,94,109]+(v-.5)[...,None]*[42,40,36]
    else:
        t=(v+noise(4,7)*.006+.003*np.sin(u*21+v*41))
        grain=np.sin(370*t+noise(7,17))*.5+noise(231,5)+noise(h,w)*.26+noise(36,2)
        col=base+grain[...,None]*[10,10,9]
    file=root/(name+'.png')
    Image.fromarray(np.clip(col,1,255).astype('uint8')).save(file)
    return file

class Scene:
    def __init__(self,st,s,root,refs):
        self.st=st;self.s=s;self.root=root;self.refs=refs;self.rng=np.random.default_rng(SEED)
        self.mat={};self.parts={};self.dynamic=[];self.clouds={};self.trees={};self.sheets={}
        for name in ['prepBoard','turner','chefKnife']:
            prim=st.GetPrimAtPath('/World/'+name)
            if prim:prim.SetActive(False)
        for p in list(st.GetPrimAtPath('/World').GetChildren()):
            if p.GetName().startswith('robot_') or p.GetName() in ('actuators','robot_collisions'):p.SetActive(False)
        self.space='/World/Lot'
        o=U.Xform.Define(st,self.space);o.AddTranslateOp().Set(vec(ORIGIN));o.AddRotateZOp().Set(90.)
        for name,color,rough,metal in [
          ('seed',(.6,.405,.169),.44,0),('kernel',(.82,.652,.35),.35,0),('green',(.088,.136,.018),.49,0),
          ('stem',(.132,.172,.037),.48,0),('brass',(.56,.31,.089),.27,.84),
          ('steel',(.48,.51,.55),.24,.94),('blade',(.49,.52,.55),.32,.86),('sharp',(.73,.75,.77),.13,.9),
          ('carbon',(.018,.011,.008),.41,.02),('glaze',(.695,.752,.701),.21,0),('porcelain',(.79,.74,.645),.24,0),
          ('indigo',(.012,.094,.116),.19,0),('sea',(.083,.263,.257),.18,0),('salt',(.94,.945,.876),.33,0),
          ('water',(.33,.461,.397),.065,.23),('brine',(.559,.57,.335),.075,.16),('wet',(.233,.291,.253),.44,0)]:
            self.material(name,color,rough,metal)
        for name,col,r in [('board',[182,124,75],.47),('skin0',[55,17,66],.211),('skin1',[47,15,57],.192),('cotton',[224,222,208],.72)]:
            self.material(name,col,r,0,textured(root,name,col,305+len(self.mat)))
        self.dishes()
        for i in range(20):self.fruit(i)
        self.implements()
        # Store only immutable attribute handles. Numerical preparation runs
        # on the paused post-fetch pose while Kit renders its preceding pose.
        self.channels={};self.previous_arrays={};self.visibility={}
        self.rest_normals={};self.plate_state={};self.smooth_pose={}
        self.cloud_shapes={};self.crystal_sites={}
        for i,g,p,smooth in self.dynamic:
            self.channels[id(g)]=(g.GetPointsAttr(),g.GetNormalsAttr())
            if smooth:
                local=p.copy();local[:,0]=0
                self.rest_normals[id(g)]=local/np.maximum(.00001,np.linalg.norm(local,axis=1)[:,None])
        for g in self.clouds.values():
            self.channels[id(g)]=(g.GetPointsAttr(),g.GetFaceVertexCountsAttr(),g.GetFaceVertexIndicesAttr(),
                                   g.GetVisibilityAttr(),str(g.GetPath()))
        self.update()
    def stage_field(self,key,attr,data):
        old=self.previous_arrays.get(key)
        value=np.ascontiguousarray(data,dtype='f')
        if old is not None and np.array_equal(old,value):return
        self.previous_arrays[key]=value
        self.pending.append((attr,'vec',value))
    def stage_visibility(self,g,on):
        if self.visibility.get(id(g))==on:return
        self.visibility[id(g)]=on
        self.pending.append((self.channels[id(g)][3],'token','inherited' if on else 'invisible'))
    def stage_cloud(self,g,p,f):
        points,counts,indices,visibility,path=self.channels[id(g)]
        if path not in self.topology or not np.array_equal(self.topology[path],f):
            self.pending.append((counts,'index',np.full(len(f),f.shape[1],dtype='i')))
            self.pending.append((indices,'index',np.ascontiguousarray(f.ravel(),dtype='i')))
            self.topology[path]=f.copy()
        self.stage_field((id(g),'points'),points,p)
    def publish(self,edits):
        with Sdf.ChangeBlock():
            for attr,kind,data in edits:
                if kind=='vec':data=arr(data)
                elif kind=='index':data=Vt.IntArray.FromNumpy(data)
                elif kind=='uv':data=Vt.Vec2fArray.FromNumpy(data)
                if not attr.Set(data):raise RuntimeError(('unable to author camera field',attr))
    def update(self):
        self.publish(self.prepare())
    def material(self,key,col,r,metal,tex=None):
        path='/World/BatchLooks/'+key
        mat=S.Material.Define(self.st,path)
        sh=S.Shader.Define(self.st,path+'/PBR')
        sh.CreateIdAttr('UsdPreviewSurface')
        ty=Sdf.ValueTypeNames
        c=sh.CreateInput('diffuseColor',ty.Color3f)
        if tex:
            reader=S.Shader.Define(self.st,path+'/Read')
            reader.CreateIdAttr('UsdPrimvarReader_float2')
            reader.CreateInput('varname',ty.Token).Set('st')
            t=S.Shader.Define(self.st,path+'/Albedo')
            t.CreateIdAttr('UsdUVTexture')
            t.CreateInput('file',ty.Asset).Set(Sdf.AssetPath(str(tex.resolve())))
            t.CreateInput('sourceColorSpace',ty.Token).Set('sRGB')
            t.CreateInput('st',ty.Float2).ConnectToSource(reader.CreateOutput('result',ty.Float2))
            c.ConnectToSource(t.CreateOutput('rgb',ty.Float3))
        else:c.Set(Gf.Vec3f(*col))
        sh.CreateInput('roughness',ty.Float).Set(float(r));sh.CreateInput('metallic',ty.Float).Set(float(metal))
        mat.CreateSurfaceOutput().ConnectToSource(sh.CreateOutput('surface',ty.Token))
        self.mat[key]=mat
    def mesh(self,name,pair,material,actor=None,uv=None,stand=None,smooth=False):
        parent=self.space if stand is None else '/World/Scale%d'%stand
        path=parent+'/'+name
        g=U.Mesh.Define(self.st,path)
        g.CreateSubdivisionSchemeAttr('none');g.CreateDoubleSidedAttr(True)
        S.MaterialBindingAPI.Apply(g.GetPrim()).Bind(self.mat[material])
        self.parts[path]=(actor,stand,name)
        if pair is not None:
            p,f=pair
            self.write(g,p,f)
            if uv is not None:
                u=U.PrimvarsAPI(g).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,U.Tokens.vertex)
                u.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv,dtype='f').reshape(-1,2)))
            if actor is not None:self.dynamic.append((actor,g,p,smooth))
            if smooth:
                normal=p.copy();normal[:,0]=0
                normal/=np.maximum(.00001,np.linalg.norm(normal,axis=1)[:,None])
                g.CreateNormalsAttr(arr(normal));g.SetNormalsInterpolation('vertex')
        return g
    def write(self,g,p,f):
        # Reuse identical mesh topology while vertices follow live surfaces.
        path=str(g.GetPath())
        cached=getattr(self,'topology',{})
        if path not in cached or not np.array_equal(cached[path],f):
            g.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f),f.shape[1],dtype='i')))
            g.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(f.ravel(),dtype='i')))
            cached[path]=f.copy()
        g.CreatePointsAttr(arr(p))
    def dishes(self):
        for n,(xy,mass) in enumerate(zip(CENTRES,TARE)):
            base='/World/Scale%d'%n
            root=U.Xform.Define(self.st,base)
            root.AddTranslateOp().Set(vec(world([*xy,0.])))
            root.AddRotateZOp().Set(90.)
            P.RigidBodyAPI.Apply(root.GetPrim());P.MassAPI.Apply(root.GetPrim()).CreateMassAttr(float(mass))
            size=[.351,.397,.023] if n==0 else ([.197,.197,.005] if n==1 else [.16,.16,.006])
            proxy=U.Cube.Define(self.st,base+'/Foot')
            proxy.CreateSizeAttr(1.);proxy.AddTranslateOp().Set(vec([0,0,size[2]/2]));proxy.AddScaleOp().Set(vec(size))
            proxy.CreateVisibilityAttr('invisible');P.CollisionAPI.Apply(proxy.GetPrim())
        a=np.linspace(0,2*PI,81)
        rings=[]
        for z,r in [(0,.004),(.002,.001),(.004,0),(.021,0),(.024,.001),(.025,.003),(.025,.019),(.025,.125),(.025,.17795)]:
            x,y=np.cos(a),np.sin(a)
            rings.append(np.stack(((.182-r)*np.sign(x)*abs(x)**.19,(.206-r)*np.sign(y)*abs(y)**.19,np.full_like(x,z)),1))
        # close the centre of the broad wooden work face
        rings.append(np.array(rings[-1])*[.0001,.0001,1])
        p,f=grid(np.array(rings))
        self.mesh('Maple',(p,f),'board',uv=p[:,:2]/.442+.5,stand=0)
        def spin(n,name,pr,mat):self.mesh(name,spun(pr,160),mat,stand=n)
        for n in (2,3):
            spin(n,'Plate',[(.0001,.003),(.081,.003),(.082,0),(.089,0),(.091,.003),(.123,.004),(.14,.01),(.149,.017),(.1485,.019),(.147,.020),(.146,.0203),(.14,.018),(.134,.013),(.127,.0098),(.122,.009),(.0001,.009)],'glaze' if n==2 else 'porcelain')
            for j,r in enumerate([.147,.144,.128]):
                a=np.linspace(0,2*PI,159)
                h=[.020,.01935,.01021][j]
                line=np.stack([r*np.cos(a),r*np.sin(a),np.full_like(a,h)],1)
                self.mesh('Pinstripe%d'%j,tube(line,[.001,.0004,.00032][j],10),'indigo' if n==2 else 'sea',stand=n)
        spin(1,'Catch',[(.00001,0),(.146,0),(.158,.003),(.173,.014),(.185,.038),(.194,.056),(.194,.059),(.192,.061),(.188,.059),(.178,.038),(.165,.017),(.152,.007),(.145,.006),(.00001,.006)],'sea')
        spin(1,'Lip',[(.191,.059),(.195,.058),(.196,.06),(.195,.062),(.191,.062),(.19,.061),(.191,.059)],'glaze')
        spin(1,'Strainer',[(.19,.062),(.193,.062),(.195,.077),(.194,.079),(.19,.079),(.189,.078),(.186,.071),(.186,.069),(.19,.069),(.19,.062)],'steel')
        wires=[]
        for t in np.arange(-23,24)*.008:
            end=m.sqrt(.187**2-t*t)
            wires+=[tube([[t,-end,.0695],[t,end,.0695]],.0005,7),tube([[-end,t,.0705],[end,t,.0705]],.0005,7)]
        self.mesh('Woven',merge(wires),'steel',stand=1)
    def fruit(self,i):
        b,j=divmod(i,10); lo,hi=EDGES[b,j:j+2]; mid=(lo+hi)/2
        a=np.linspace(0,2*PI,89)
        u=np.linspace(lo,hi,19 if j in (0,9) else 7)[:,None]
        y,z=section(b,u,a)
        p,f=grid(np.stack(np.broadcast_arrays(u-mid,y,z),-1))
        uv=np.stack(np.broadcast_arrays((u+.095)/.179,a/(2*PI)),-1)
        self.mesh('Body%02d'%i,(p,f),'skin%d'%b,i,uv,smooth=True)
        for side,x in enumerate((lo,hi)):
            cut=j+side
            y,z=section(b,x,a)
            t=np.linspace(.0001,1,29)[:,None]
            Y=t*y;Z=t*z
            offset=.000113*np.sin(Y*928+cut)*np.cos(Z*1036)*(1-t**4)
            if cut in (0,10):offset*=0
            p,f=grid(np.stack((x-mid+offset,Y,Z),-1),bool(side))
            if cut in (0,10):
                self.mesh('Tip%d'%i,(p,f),'green' if not cut else 'skin%d'%b,i,
                          p[:,1:]*2+.6);continue
            key='cut%d_%d'%(b,cut)
            if key not in self.mat:
                self.material(key,None,.42,0,textured(self.root,key,[223,220,168],b*50+cut,(320,320)))
            self.mesh('Face%d_%d'%(i,side),(p,f),key,i,p[:,1:]/.072+.5)
            # Seed cross-sections share material coordinates across the paired faces.
            rng=np.random.default_rng(1519+cut+90*b)
            for group in range(2):
                C=[];sizes=[]
                for k in range(3):
                    n=rng.integers(5,12) if cut>2 else rng.integers(2,5)
                    for w in range(n):
                        angle=k*2*PI/3+.38*b+cut*.079+rng.normal(0,.355)
                        radius=rng.uniform(.009,.016)+.003*np.cos(angle*3)
                        yy=radius*m.cos(angle);zz=radius*m.sin(angle)
                        C.append([x-mid+(-1+2*side)*.000085,yy,zz])
                        sizes.append([.000106,rng.uniform(.00034,.00082),rng.uniform(.00043,.0011)])
                self.mesh('Seed%d_%d_%d'%(i,side,group),beads(C,sizes,7),['seed','kernel'][group],i)
        if j==0:
            stalk=np.array([[lo-mid+.007,0,0],[lo-mid,-.001,.0006],[lo-mid-.008,-.0015,.003],[lo-mid-.016,.001,.007],[lo-mid-.017,.001,.007]])
            self.mesh('Pedicel%d'%b,tube(stalk,[.0061,.0054,.0048,.0043,.0001],21),'stem',i)
            leaves=[]
            for k in range(7):
                t=np.linspace(0,1,16)[:,None]
                a=k*2*PI/7+b+.14*t+np.linspace(-.5,.5,9)*(1-t**1.3)
                u=lo+t*(.023+.007*m.cos(k*4.3))
                y,z=section(b,u,a)
                h=.00048+.00058*t*np.cos(a*7)
                leaves.append(grid(np.stack(np.broadcast_arrays(u-mid,y+h*np.cos(a),z+h*np.sin(a)),-1)))
            self.mesh('Sepals%d'%b,merge(leaves),'green',i)
    def implements(self):
        # High spine nakiri, separate hollow-ground bevel and full tang.
        sections=[]
        for y,t in [(-.056,.68),(-.054,1),(.044,1),(.053,.972),(.058,.90),(.061,.72),(.0612,.01)]:
            sections.append([[0,y,.00005],[-.00072*t,y,.009],[-.0011*t,y,.079*t],[-.0006*t,y,.081*t],
                [.0006*t,y,.081*t],[.0011*t,y,.079*t],[.00072*t,y,.009],[0,y,.00005]])
        self.mesh('Cleaver',grid(np.array(sections)),'blade',KN)
        self.mesh('Bevel',grid(np.array(sections)[:,:2]*[1.04,1,1]),'sharp',KN)
        self.mesh('Ferrule',tube([[0,-.053,.071],[0,-.071,.071]],.0094,29),'steel',KN)
        self.mesh('Walnut',tube([[0,y,.071+.002*m.cos(y*48)] for y in [-.069,-.072,-.089,-.146,-.16,-.165,-.166]],
                                [.009,.011,.0102,.011,.012,.011,.0001],31),'carbon',KN)
        self.mesh('Rivets',merge([tube([[-.011,y,.071],[.011,y,.071]],.002,16) for y in [-.088,-.119,-.146]]),'brass',KN)
        self.mesh('Dredge',spun(cylinder(.024,.078)),'porcelain',SH)
        self.mesh('Collar',spun([(.0235,.002),(.025,.002),(.025,.014),(.0235,.015)]),'steel',SH)
        self.mesh('Button',spun([(.022,.077),(.022,.08),(.016,.082),(.002,.083),(.0001,.083)]),'indigo',SH)
        self.mesh('Flutes',merge([tube([(.0239*m.cos(a),.0239*m.sin(a),z) for z in [.016,.073]],.00076,7)
                                    for a in np.linspace(0,2*PI,51,endpoint=False)]),'porcelain',SH)
        for i in (22,23):
            y,x=np.mgrid[-.065:.065:105j,-.132:.132:213j]
            z=.00015*np.cos(x*163+y*67)+.00007*np.sin(y*2342+x*750)
            z+=.00076*(abs(x)/.132)**9+.00068*(abs(y)/.065)**13
            top=np.stack([x+.00056*np.sin(95*y),y+.00032*np.cos(75*x),z+.0028],2)
            low=top.copy();low[:,:,2]=np.maximum(z,0)
            sides=[grid(np.stack((a,b))) for a,b in [(top[0],low[0]),(low[-1],top[-1]),(low[:,0],top[:,0]),(top[:,-1],low[:,-1])]]
            p,f=merge([grid(top),grid(low,True),*sides])
            x,y=p[:,:2].T
            fibre=.48+.19*np.sin(x*1915+y*113+i)*np.cos(y*1603-i)+self.rng.normal(0,.135,len(x))
            uv=np.stack((np.full(len(x),.006),np.clip(fibre,.04,.96)),1)
            g=self.mesh('Towel%d'%i,(p,f),'cotton',i,uv)
            self.sheets[i]=(U.PrimvarsAPI(g).GetPrimvar('st'),uv)
        for name,key in [('FallingSalt','salt'),('Crystals','salt'),('Dew','brine'),('Suspended','water'),('Drops','water'),
                         ('Pool','water'),('Residue','salt'),('PlateFilm','water')]:
            self.clouds[name]=self.mesh(name,None,key)
        self.lastq=np.full_like(self.s.q,np.inf)
        self.prev_active=-1
        self.prev_compression=np.zeros(20)
        self.prev_paper=None
        self.prev_plate=None
        self.prev_face={}
        self.topology={}
    def paper_field(self,i,xy):
        # Follow actual uptake centroids in fibre coordinates. Lateral imbibition
        # depends on collected volume, grain direction and local porosity.
        s=self.s;l=i-22
        dens=np.zeros(len(xy));delta=np.zeros_like(dens)
        x,y=xy.T
        texture=.11*np.sin(447*x+113*y+i)*np.sin(354*y-2*i)+.061*np.cos(1321*x-659*y+i)
        for n,j in zip(*np.where(s.paper[l,:,:,0]>1.e-6)):
            w,solute=s.paper[l,n,j]
            cx,cy=s.wick_xy[l,n,j]
            seed=33*l+7*n+1.67*j
            rad=.0158*m.sqrt(w/.028)
            keep=(abs(x-cx)<rad*1.65)&(abs(y-cy)<rad*1.65)
            u,v=(x[keep]-cx)/rad,(y[keep]-cy)/rad
            a=np.arctan2(v,u)
            r=np.hypot(.91*u+.095*v,1.1*v)
            r*=1+.12*np.sin(3*a+seed)+.075*np.cos(5*a-seed)+texture[keep]
            q=np.clip((1.2-r)*2.25,0,1)*(.52+.42*np.exp(-2*r*r)+texture[keep])
            dens[keep]+=q*(1+min(.14,.45*solute/w))
            delta[keep]+=q*(s.paperT[l,n,j]-s.toolT[i-20])
        return np.clip(dens,.006,.985),s.toolT[i-20]+delta/np.maximum(1,dens)
    def drape(self,i,pts,p):
        s=self.s
        if s.active==i and .074<s.q[i,2]<.093:
            ids,d=s.sheet_patch(s.q[i])
            # Continue each loaded patch into the free span between edges.
            # Follow the same lobed cut perimeter as the fruit mesh.
            rise=np.zeros(len(pts));squeeze=np.zeros_like(rise)
            for l,depth in zip(ids,d):
                if not depth:continue
                delta=pts[:,:2]-s.q[l,:2]
                near=(abs(delta)<.041).all(1)
                b,j=divmod(int(l),10)
                yy,zz=section(b,EDGES[b,j+1],np.linspace(0,2*PI,89))
                angles=np.unwrap(np.arctan2(yy,-zz))
                u,v=delta[near].T
                edge=np.interp(np.arctan2(v,u),angles,np.hypot(yy,zz),period=2*PI)
                span=np.clip((edge+.007-np.hypot(u,v))/.005,0,1)
                weight=span*span*(3-2*span)
                force=PATCH_K*depth
                rise[near]=np.maximum(rise[near],weight*(depth-force*FLESH_C))
                squeeze[near]=np.maximum(squeeze[near],weight*force*PAPER_C)
            upper=p[:,2]>.00165
            pts[:,2]+=rise
            pts[upper,2]-=squeeze[upper]
            seated=(rise>0)&~upper
            pts[seated,2]-=p[seated,2]*np.clip(rise[seated]/.00013,0,1)
        attr,uv=self.sheets[i]
        uv[:,0]=self.paper_field(i,p[:,:2])[0]
        self.pending.append((attr,'uv',np.array(uv,order='C',dtype='f',copy=True)))
    def water_mesh(self,key,pairs,centres,temperatures):
        g=self.clouds[key];path=self.channels[id(g)][4]
        if not pairs:
            self.stage_visibility(g,False)
            self.trees.pop(path,None)
            return
        self.stage_cloud(g,*merge(pairs))
        self.stage_visibility(g,True)
        self.trees[path]=(cKDTree(centres),np.asarray(temperatures))
    def plate_water(self):
        # A pinned irregular contact line around a thin parabolic wet lens.
        # Normalize using the projected polygon area and the actual mass.
        s=self.s
        patches=[];centres=[];temps=[]
        self.wet_surfaces=defaultdict(list)
        a=np.linspace(0,2*PI,49)
        u=np.linspace(.00001,1,12)[:,None]
        for i,j in zip(*np.where(s.plate_g>0)):
            z=s.plate_id[i];xy=s.plate_xy[i,j]
            t=(j+.5)*HALF+.25*m.cos(i*5)
            shape=1+.127*np.cos(3*a+5*i+j)+.082*np.sin(5*a-3*j+i)+.048*np.cos(9*a+i+2*j)
            unit=shape[:,None]*np.stack((1.31*np.cos(a),.78*np.sin(a)),1)
            unit=unit@np.array([[m.cos(t),m.sin(t)],[-m.sin(t),m.cos(t)]])
            area=abs(np.sum(unit[:-1,0]*unit[1:,1]-unit[1:,0]*unit[:-1,1]))/2
            height=min(FILM_H,(s.plate_g[i,j]*1.e-6)**(1/3)*.24)
            outline=unit*m.sqrt(2*s.plate_g[i,j]*1.e-6/(height*area))
            gridxy=xy+u[:,:,None]*outline
            h=s.plate_z(z,gridxy)+(1-u*u)*height
            patches.append(grid(np.dstack((gridxy,h)),True))
            centres.append([*xy,s.plate_z(z,xy)]);temps.append(s.plate_C[i,j])
            self.wet_surfaces[i].append((xy,outline,height))
        self.water_mesh('PlateFilm',patches,centres,temps)
    def wet_support(self,i,pts):
        # Bottom sponge conforms to the glaze and expresses a thin capillary
        # pocket above each puddle. Leave the wet edge visible outside the rind.
        s=self.s;z=s.plate_id[i]
        if z not in (2,3):return
        floor=s.plate_z(z,pts[:,:2])
        low=pts[:,2]<floor+.0004
        if not low.any():return
        cap=np.zeros(low.sum())
        bottom=pts[low,:2]
        for xy,edge,h in self.wet_surfaces[i]:
            x,y=(bottom-xy).T
            radii=np.linalg.norm(edge,axis=1)
            # The interpolation is a convex combination of its two knots.
            # Outside the maximum radius the old cap is already >= the field.
            rr=x*x+y*y
            inside=rr<=np.nextafter(radii.max()**2,np.inf)
            if not inside.any():continue
            a=np.arctan2(edge[:,1],edge[:,0])
            radius=np.interp(np.arctan2(y[inside],x[inside]),a,radii,period=2*PI)
            cap[inside]=np.maximum(cap[inside],h*(1-rr[inside]/radius**2))
        pts[low,2]=np.maximum(pts[low,2],floor[low]+cap)
    def cloud(self,name,centers,sizes,temps):
        g=self.clouds[name];path=self.channels[id(g)][4]
        if not len(centers):
            self.stage_visibility(g,False)
            self.trees.pop(path,None)
            return
        # Allocate only the numerical unit and reusable connectivity.
        # Publish exactly the current particle count, size and centres.
        n=8 if name!='Pool' else 14
        if n not in self.cloud_shapes:
            u=np.linspace(-PI/2,PI/2,7)
            unit,top=spun(np.column_stack((np.cos(u),np.sin(u))),n)
            self.cloud_shapes[n]=[unit,top,np.empty((0,4),dtype=top.dtype)]
        unit,top,table=self.cloud_shapes[n]
        count=len(centers)
        if len(table)<count*len(top):
            capacity=max(count,2*(len(table)//len(top)))
            table=(top[None]+np.arange(capacity)[:,None,None]*len(unit)).reshape(-1,4)
            self.cloud_shapes[n][2]=table
        p=(unit[None]*np.asarray(sizes)[:,None]+np.asarray(centers)[:,None]).reshape(-1,3)
        self.stage_cloud(g,p,table[:count*len(top)])
        self.stage_visibility(g,True)
        self.trees[path]=(cKDTree(centers),np.asarray(temps))
    def prepare(self):
        self.pending=[]
        s=self.s
        self.plate_water()
        compression=np.zeros(20)
        if s.active>=22:
            ids,d=s.sheet_patch(s.q[s.active])
            compression[ids]=PATCH_K*d*FLESH_C
        changed=np.max(np.abs(self.lastq-s.q),axis=1)>1e-8
        blade=s.q[KN]; active=(s.active==KN)
        # A piece on the board is deformed only by a blade inside
        # the local cut neighborhood. A plated piece also responds to
        # every change of foot pose and wet contact. Keep those live.
        dirty=changed.copy()
        dirty[:20] |= compression!=self.prev_compression
        # Any actual change of the plate plane, film or position invalidates
        # every affected lower surface, including sub-micrometre deflection.
        for i in np.flatnonzero(s.plate_id[:20]>=2):
            z=s.plate_id[i]
            state=(int(z),s.floor[z],s.slope[z].tobytes(),s.q[i].tobytes(),
                   s.plate_xy[i].tobytes(),s.plate_g[i].tobytes())
            if self.plate_state.get(i)!=state:dirty[i]=True
            self.plate_state[i]=state
        for edge,is_cut in ((blade,active),(self.lastq[KN],self.prev_active==KN)):
            if is_cut:
                dirty[:20] |= (abs(s.q[:20,1]-edge[1])<.048)&(abs(s.q[:20,0]-edge[0])<.055)
        for i in (22,23):
            dirty[i] |= self.prev_active==i or s.active==i or self.prev_paper is None or not np.array_equal(s.paper[i-22],self.prev_paper[i-22])
        self.prev_paper=s.paper.copy()
        self.prev_active=s.active
        self.prev_compression=compression
        for i,g,p,smooth in self.dynamic:
            if not dirty[i]:continue
            x,y,z,a=s.q[i]; c,d=m.cos(a),m.sin(a)
            rot=np.array([[c,0,d],[0,1,0],[-d,0,c]])
            pts=p@rot+[x,y,z]
            if i<20 and a<.01 and active and abs(y-blade[1])<.048:
                dx=pts[:,0]-blade[0]
                contact=np.clip((pts[:,2]-blade[2])/.012,0,1)*np.clip(1-np.abs(dx)/.007,0,1)
                pts[:,0]+=np.sign(x-blade[0])*.00112*contact
            if i<20 and a>1.56:
                if compression[i]:
                    pts[:,2]-=compression[i]*np.clip(.5+p[:,0]/TH[i],0,1)
                    pts[:,2]=np.minimum(pts[:,2],z+TH[i]/2-compression[i])
                self.wet_support(i,pts)
            if i>=22:self.drape(i,pts,p)
            points,normals=self.channels[id(g)]
            self.stage_field((id(g),'points'),points,pts)
            if smooth and self.smooth_pose.get(id(g))!=a:
                self.stage_field((id(g),'normals'),normals,self.rest_normals[id(g)]@rot)
                self.smooth_pose[id(g)]=a
        self.lastq=s.q.copy()
        q=defaultdict(lambda:[[],[],[]])
        def add(name,c,size,T):
            a,b,d=q[name];a.append(c);b.append(size);d.append(T)
        for g in s.grains:add('FallingSalt',g[:3],[.00059]*3,21.)
        for xy in s.runoff:add('Residue',[*xy,s.floor[1]-.0646],[.00054]*3,s.temp[1])
        for drop in s.fall:add('Drops',drop[:3],[.00154,.00154,.0021],drop[5])
        for xy in s.film:add('Pool',[*xy,s.floor[1]-.0649],[.0051,.0045,.00051],s.bowlT)
        pendants=[];centres=[];temps=[]
        for i in R:
            if s.q[i,3]<1.56:continue
            for j in range(4):
                xy=s.spot(i,j)
                top=s.q[i,2]+TH[i]/2-compression[i]
                T=s.T[i,j,0]
                # Keep each patch inside the actual visible cut, including neck slices.
                # For this fan triangulation, an inscribed disk bounds every azimuth.
                if not hasattr(self,'footprints'):
                    self.footprints={}
                if i not in self.footprints:
                    root,seg=divmod(int(i),10)
                    ys,zs=section(root,EDGES[root,seg+1],np.linspace(0,2*PI,89))
                    edge=np.column_stack((ys,zs))
                    u=edge[:-1];delta=edge[1:]-u
                    t=np.clip(-(u*delta).sum(1)/(delta*delta).sum(1),0,1)
                    self.footprints[i]=np.linalg.norm(u+t[:,None]*delta,axis=1).min()-.00030
                def on_face(v,reach):
                    c=s.q[i,:2]
                    return c+(v-c)*min(1.,(self.footprints[i]-reach)/max(1e-9,np.linalg.norm(v-c)))
                # Cached geometric sites are valid only at this exact face
                # centre. Dissolution still changes the count every step.
                count=round(s.salt[i,j]/.0015)
                if count:
                    key=(int(i),j)
                    centre=tuple(s.q[i,:2])
                    if key not in self.crystal_sites or self.crystal_sites[key][0]!=centre:
                        self.crystal_sites[key]=(centre,[])
                    sites=self.crystal_sites[key][1]
                    for n in range(len(sites),count):
                        p=n*2.399+i*3.15+j
                        v=xy+.0022*m.sqrt(n+1)*np.array([m.cos(p),m.sin(p)])
                        sites.append(on_face(v,.00060))
                    for position in sites[:count]:
                        add('Crystals',[*position,top+.00044],[.0006,.00052,.00052],T)
                w=s.bead[i,j]
                if w>.00018 and not compression[i]:
                    for n in range(5):
                        p=n*2.399+i+j; v=xy+.0037*m.sqrt(n)*np.array([m.cos(p),m.sin(p)])
                        r=(w*.000001/(5*2.35))**(1/3)
                        add('Dew',[*on_face(v,r*1.21),top+.00008],[r*1.21,r,.53*r],T)
                if s.sump[i,j]>0:
                    bottom=s.q[i,2]-TH[i]/2
                    r,h=pendant(s.bridge_g[i,j] or s.sump[i,j])
                    depth=h
                    if s.bridge_g[i,j]:depth=min(h,max(0.,bottom-s.plate_z(s.plate_id[i],xy)))
                    if depth<=0:continue
                    # The remaining segment meets the wet plane at a finite radius.
                    u=np.linspace(m.asin(depth/h),0,10)
                    pendants.append(shifted(spun(np.stack([r*np.cos(u),-h*np.sin(u)],1),18),[*xy,bottom]))
                    centres.append([*xy,bottom-depth/2]);temps.append(s.T[i,j,3])
        self.water_mesh('Suspended',pendants,centres,temps)
        for key in self.clouds:
            if key not in ('Suspended','PlateFilm'):self.cloud(key,*q[key])
        return self.pending
    def sample(self,path,pts):
        s=self.s
        if path in self.trees:
            tree,temps=self.trees[path]
            return temps[tree.query(pts)[1]]
        if path not in self.parts:
            return np.full(len(pts),21. if path.startswith('/World/') else np.nan)
        i,n,name=self.parts[path]
        if n is not None:return np.full(len(pts),s.temp[n])
        if i is None:return np.full(len(pts),np.nan)
        if i>=22:return self.paper_field(i,pts[:,:2]-s.q[i,:2])[1]
        if i>=20:return np.full(len(pts),s.toolT[i-20])
        x,y,z,a=s.q[i];d=pts-[x,y,z]
        # +axial is the salted face, with the same quadrants before and after rolling.
        ux=m.cos(a)*d[:,0]+m.sin(a)*d[:,2]
        cross=m.sin(a)*d[:,0]-m.cos(a)*d[:,2]
        j=((np.arctan2(d[:,1],cross)-.25*m.cos(i*5))%(2*PI)/HALF).astype(int)%4
        depth=np.clip((.5-ux/TH[i])*3,0,3)
        k=depth.astype(int);mix=depth-k
        return s.T[i,j,k]*(1-mix)+s.T[i,j,np.minimum(3,k+1)]*mix
