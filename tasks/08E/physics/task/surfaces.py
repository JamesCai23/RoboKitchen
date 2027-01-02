"""Board surfaces, film and falling water. Coordinates are attached to the rigid boards."""
import numpy as np
from pxr import UsdGeom as G, UsdPhysics as P, Gf, Sdf, UsdShade, Vt
from station import BRUSHES,BOARDS,PATH,TIPS,FLOOR

Y=np.array([-.044,-.015,.015,.044])
XY=np.stack(np.meshgrid(np.linspace(-.088,.088,8),Y),axis=-1).reshape(-1,2)
GROOVE=np.abs(XY[:,1])>.04
BOARD_Y=np.unique(np.r_[np.linspace(-.0665,.0665,39),[-.065,-.062,.062,.065,-.044,.044]])
CAP_R=np.array([.38,.72,1.])
CAP_N=20
def relief(y):
    return .007-.00165*np.exp(-((np.abs(y)-.044)/.0031)**2)

def mesh(s,path,points,faces,mat):
    m=G.Mesh.Define(s,path)
    m.CreateSubdivisionSchemeAttr('none')
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(points,np.float32)))
    m.CreateFaceVertexCountsAttr([len(f) for f in faces])
    m.CreateFaceVertexIndicesAttr([int(i) for f in faces for i in f])
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    return m

def surface(s,name,color,rough,metal=0,coat=0,opacity=1,ior=1.5):
    m=UsdShade.Material.Define(s,'/World/'+name)
    sh=UsdShade.Shader.Define(s,str(m.GetPath())+'/Shader')
    sh.CreateIdAttr('UsdPreviewSurface')
    for n,t,v in [('diffuseColor','Color3f',color),('roughness','Float',rough),('metallic','Float',metal),('clearcoat','Float',coat),('clearcoatRoughness','Float',rough),('opacity','Float',opacity),('ior','Float',ior)]:
        sh.CreateInput(n,getattr(Sdf.ValueTypeNames,t)).Set(v)
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface');return m

def wood_material(stage,refs,index):
    from pathlib import Path
    ref=Path(refs)/'visual_studies/objects/blenderkit/b1544eef-6e2b-48c4-bae6-c265e9ccb423/textures'
    mat=surface(stage,'BoardWood'+str(index),(.34,.23,.11),.4)
    shader=UsdShade.Shader.Get(stage,str(mat.GetPath())+'/Shader')
    uv=UsdShade.Shader.Define(stage,str(mat.GetPath())+'/UV')
    uv.CreateIdAttr('UsdPrimvarReader_float2')
    uv.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
    st=uv.CreateOutput('result',Sdf.ValueTypeNames.Float2)
    for name,file,chan,t in [('diffuseColor','Diffuse','rgb','Float3'),('normal','normal','rgb','Float3')]:
        tex=UsdShade.Shader.Define(stage,str(mat.GetPath())+'/'+file)
        tex.CreateIdAttr('UsdUVTexture')
        tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(str((ref/('Carvalho-Munique_'+file+'.jpg')).resolve()))
        tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(st)
        tex.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB' if name=='diffuseColor' else 'raw')
        if name=='normal':
            tex.CreateInput('scale',Sdf.ValueTypeNames.Float4).Set((2,2,2,1))
            tex.CreateInput('bias',Sdf.ValueTypeNames.Float4).Set((-1,-1,-1,0))
        elif index:
            tex.CreateInput('scale',Sdf.ValueTypeNames.Float4).Set((.75,.83,.87,1))
        for axis in ('wrapS','wrapT'):tex.CreateInput(axis,Sdf.ValueTypeNames.Token).Set('repeat')
        shader.CreateInput(name,getattr(Sdf.ValueTypeNames,'Color3f' if name=='diffuseColor' else 'Normal3f')).ConnectToSource(tex.CreateOutput(chan,getattr(Sdf.ValueTypeNames,t)))
    return mat

def bristles(stage,k,j,nylon):
    root=PATH[k];rng=np.random.default_rng(803+j);points=[];faces=[]
    # The centre row enters the 6 mm channel. Each bank has an independent native collider.
    P.CollisionAPI(stage.GetPrimAtPath(root+'/bristles')).CreateCollisionEnabledAttr(False)
    for name,cy,width,bottom in [('ChannelTips',0.,.0025,-.0119),
                                 ('TuftBankA',-.0081,.0125,-.010),
                                 ('TuftBankB',.0081,.0125,-.010)]:
        bank=G.Cube.Define(stage,root+'/'+name);bank.CreateSizeAttr(1.)
        bank.AddTranslateOp().Set((0,cy,(.010+bottom)/2))
        bank.AddScaleOp().Set((.0475,width,.010-bottom))
        bank.CreateVisibilityAttr('invisible');P.CollisionAPI.Apply(bank.GetPrim())

    for tuft in list(stage.GetPrimAtPath(root).GetChildren()):
        if not tuft.GetName().startswith('t') or not tuft.IsA(G.Cylinder):continue
        cx,cy,_=tuft.GetAttribute('xformOp:translate').Get()
        tuft.SetActive(False)
        for n in range(8):
            angle=n*2.39996+rng.uniform(-.1,.1)
            radius=.0012*np.sqrt((n+.5)/8)
            x=cx+radius*np.cos(angle);y=cy+radius*np.sin(angle)
            lean=rng.uniform(-.0008,.0008,2)
            end=(-.0119 if abs(cy)<.001 else -.010)+rng.uniform(-.00016,.00028)
            begin=len(points)
            for u,z in ((0,.0115),(.53,.001),(1,end)):
                rr=.00032*(1-.13*u);a=np.arange(5)*2*np.pi/5+angle
                xx=x+u*lean[0]+rr*np.cos(a);yy=y+u*lean[1]+rr*np.sin(a)
                points.extend(zip(xx,yy,np.full(5,z)))
            for band in range(2):
                for h in range(5):
                    q=begin+5*band;faces.append([q+h,q+5+h,q+5+(h+1)%5,q+(h+1)%5])
            faces.append([begin+10+n for n in reversed(range(5))])
    mesh(stage,root+'/NylonTufts',points,faces,nylon)

def body_surface(s,k,index,mat):
    root=PATH[k];board=s.GetPrimAtPath(root)
    for p in list(board.GetChildren()):
        if p.GetName()=='core':
            p.SetActive(False)
        elif p.GetName().startswith(('Bamboo','Rapeseed','LongFibre','mark')):
            p.SetActive(False)
    ys=BOARD_Y
    pts=[];faces=[];uv=[]
    nx=19;ny=len(ys)
    for side in (1,-1):
        for y in ys:
            corner=max(0.,abs(y)-.0565)
            half=.1045+np.sqrt(max(0.,.01**2-corner**2))
            for x in np.linspace(-half,half,nx):
                dz=.00075*max(0.,1-min((half-abs(x))/.001,(.0665-abs(y))/.001))
                pts.append([x,y,side*(relief(y)-dz)])
                uv.append([x*3.9+.5+index*.31,y*5.2+.5+side*.16])
        base=(0 if side==1 else nx*ny)
        for j in range(ny-1):
            for i in range(nx-1):
                n=base+j*nx+i;q=[n,n+1,n+1+nx,n+nx];faces.append(q if side==1 else q[::-1])
    ring=list(range(nx))+[j*nx+nx-1 for j in range(1,ny)]+list(range(nx*ny-2,nx*(ny-1)-1,-1))+[j*nx for j in range(ny-2,0,-1)]
    for a,b in zip(ring,ring[1:]+ring[:1]):faces.append([b,a,a+nx*ny,b+nx*ny])
    m=mesh(s,root+'/GroovedWood',pts,faces,mat)
    G.PrimvarsAPI(m).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'vertex').Set(uv)
    edges=[-.0665,-.047,-.041,.041,.047,.0665]
    for j,(lo,hi) in enumerate(zip(edges,edges[1:])):
        c=G.Cube.Define(s,root+f'/Support{j}');c.CreateSizeAttr(1)
        c.AddTranslateOp().Set((0,(lo+hi)/2,0))
        c.AddScaleOp().Set((.224,hi-lo,2*relief((lo+hi)*.5)))
        c.CreateVisibilityAttr('invisible');P.CollisionAPI.Apply(c.GetPrim())
    for side in range(2):
        for layer in ('Wet',):
            coat=UsdShade.Material.Get(s,f'/World/{layer}Coat{index}')
            nf=1+len(CAP_R)*CAP_N
            faces=[]
            for i in range(len(XY)):
                base=i*nf
                for j in range(CAP_N):
                    a=base+1+j;b=base+1+(j+1)%CAP_N
                    faces.append([base,a,b])
                    for ring in range(len(CAP_R)-1):
                        faces.extend(([a,a+CAP_N,b+CAP_N],[a,b+CAP_N,b]))
                        a+=CAP_N;b+=CAP_N
            if side:faces=[tri[::-1] for tri in faces]
            film=mesh(s,root+f'/{layer}{side}',np.zeros((nf*len(XY),3)),faces,coat)
            G.PrimvarsAPI(film).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'vertex')

def build(s,refs):
    water=surface(s,'WashFilm',(.53,.69,.71),.035,.0,1,.105,1.333)
    from runoff import define
    define(s,water)
    for i,k in enumerate(BOARDS):
        wood=wood_material(s,refs,i)
        for layer,ior,opacity,rough in [('Wet',1.333,.22,.065)]:
            # Keep the underlying grain registered through the thin dielectric layer.
            coat=UsdShade.Material.Define(s,f'/World/{layer}Coat{i}')
            coat.GetPrim().GetReferences().AddInternalReference(wood.GetPath())
            shader=UsdShade.Shader.Get(s,str(coat.GetPath())+'/Shader')
            shader.GetInput('normal').DisconnectSource()
            for name,value in [('roughness',rough),('clearcoat',1.),('clearcoatRoughness',rough),('ior',ior),('opacity',opacity)]:
                shader.GetInput(name).Set(value)
        body_surface(s,k,i,wood)
    nylon=surface(s,'Nylon',(.71,.65,.52),.39,0,.20)
    for i,k in enumerate(BRUSHES):bristles(s,k,i,nylon)
    from grease import define as define_oil
    define_oil(s)
    for j,tip in enumerate(TIPS):
        n=13;count=14
        faces=[[z*n+i,z*n+(i+1)%n,(z+1)*n+(i+1)%n,(z+1)*n+i] for z in range(count-1) for i in range(n)]
        mesh(s,f'/World/Jet{j}',np.zeros((n*count,3)),faces,water)
    # Filled by the same ballistic parcels used for wetting and removal.
    for name in ('Splash','Deposits'):
        inst=G.PointInstancer.Define(s,'/World/'+name)
        ball=G.Sphere.Define(s,'/World/'+name+'/Drop')
        ball.CreateRadiusAttr(1.)
        UsdShade.MaterialBindingAPI.Apply(ball.GetPrim()).Bind(water)
        inst.CreatePrototypesRel().SetTargets([ball.GetPath()])
        inst.CreateProtoIndicesAttr([]);inst.CreatePositionsAttr([]);inst.CreateScalesAttr([])

class SurfaceView:
    def __init__(self,stage):
        self.stage=stage;self.attrs={};self.uvs={}
        self.rng=np.random.default_rng(3808)
        self.centres=XY[None,None,:,:]+self.rng.uniform(-1,1,(2,2,len(XY),2))*[.006,.0006]
        self.centres[:,:,:,1]+=self.rng.uniform(-.004,.004,(2,2,len(XY)))*(~GROOVE)
        self.length=self.rng.uniform(.010,.020,(2,2,len(XY)))
        self.width=self.rng.uniform(.004,.010,(2,2,len(XY)))
        self.length[:,:,GROOVE]*=1.23
        self.width[:,:,GROOVE]*=.42
        self.axes=self.rng.uniform(-.27,.27,(2,2,len(XY)))*(~GROOVE)
        self.angle=np.arange(CAP_N)*2*np.pi/CAP_N
        self.scallop=self.rng.uniform(.80,1.16,(2,2,len(XY),CAP_N))
        # Integrate the piecewise-linear cap height over its concentric triangles.
        self.cap_height=np.r_[1.,np.repeat(1-CAP_R**2,CAP_N)]
        rings=np.r_[0.,CAP_R];height=1-rings**2
        self.cap_mean=sum((b-a)*((b+2*a)*ha+(2*b+a)*hb)/3
                          for a,b,ha,hb in zip(rings,rings[1:],height,height[1:]))
        self.cache={}
        self.nylon=G.Mesh.Get(stage,PATH['AmberBrush']+'/NylonTufts').GetPointsAttr()
        self.unbent=np.asarray(self.nylon.Get(),dtype='f').copy()
        from grease import TransferView
        self.grease=TransferView(stage,self.unbent)
        self.tipweight=((.0115-self.unbent[:,2])/.0215).clip(0,1)**2
        self.lastbend=np.zeros(3);self.lasttips=np.array([-.0119,-.010,-.010])
        y=self.unbent[:,1]
        self.bank=np.where(np.abs(y)<.00215,0,np.where(y<0,1,2))
        self.nominal_tips=np.array([-.0119,-.010,-.010])
        for i,k in enumerate(BOARDS):
            for side in range(2):
                for layer in ('Wet',):
                    mesh=G.Mesh.Get(stage,PATH[k]+f'/{layer}{side}')
                    self.attrs[i,side,layer]=mesh.GetPointsAttr()
                    self.uvs[i,side,layer]=G.PrimvarsAPI(mesh).GetPrimvar('st')
        self.jets=[G.Mesh.Get(stage,f'/World/Jet{i}') for i in range(2)]
        self.drops=G.PointInstancer.Get(stage,'/World/Splash')
        self.deposits=G.PointInstancer.Get(stage,'/World/Deposits')
        from runoff import Runoff
        self.runoff=Runoff(stage)
        self.droplets=np.empty((0,11));self.stream_packets=self.droplets
        self.closed=[False,False];self.drop_count=-1;self.deposit_version=-1
    def sync(self,plant):
        m=plant.material
        bend=m.bend
        moved=np.linalg.norm(bend-self.lastbend)>.00003 or np.max(np.abs(m.tip_z-self.lasttips))>.00003
        if moved:
            points=self.unbent.copy()
            points[:,:2]+=self.tipweight[:,None]*bend[:2]
            axial=(m.tip_z-self.nominal_tips).clip(-.00065,.0012)
            points[:,2]+=self.tipweight*axial[self.bank]
            self.nylon.Set(Vt.Vec3fArray.FromNumpy(points))
            self.lastbend=bend.copy();self.lasttips=m.tip_z.copy()
        self.grease.sync(self,m,moved)
        for (i,f,layer),attr in self.attrs.items():
            quantity=m.wet[i,f]
            key=(i,f,layer)
            if key in self.cache and np.array_equal(quantity,self.cache[key]):continue
            self.cache[key]=quantity.copy()
            radius=np.sqrt(np.maximum(0.,quantity) / .22).clip(0,1.4)[:,None]
            u,v=self.centres[i,f].T
            along=radius*self.scallop[i,f]*np.cos(self.angle)*self.length[i,f,:,None]
            across=radius*self.scallop[i,f]*np.sin(self.angle)*self.width[i,f,:,None]
            angle=self.axes[i,f,:,None]
            dx=along*np.cos(angle)-across*np.sin(angle);dy=along*np.sin(angle)+across*np.cos(angle)
            area=.5*np.abs(np.sum(dx*np.roll(dy,-1,axis=1)-dy*np.roll(dx,-1,axis=1),axis=1))
            x=np.concatenate([u[:,None],(u[:,None,None]+dx[:,None,:]*CAP_R[None,:,None]).reshape(len(XY),-1)],axis=1)
            y=np.concatenate([v[:,None],(v[:,None,None]+dy[:,None,:]*CAP_R[None,:,None]).reshape(len(XY),-1)],axis=1)
            volume=quantity*1.e-6
            crest=np.divide(volume,area*self.cap_mean,out=np.zeros_like(area),where=area>0)
            wood=np.interp(y,BOARD_Y,relief(BOARD_Y))
            z=(1-2*f)*(wood+.000008+crest[:,None]*self.cap_height)
            attr.Set(Vt.Vec3fArray.FromNumpy(np.stack([x,y,z],axis=-1).reshape(-1,3).astype('f')))
            uv=np.stack([x*3.9+.5+i*.31,y*5.2+.5+(1-2*f)*.16],axis=-1)
            self.uvs[key].Set(Vt.Vec2fArray.FromNumpy(uv.reshape(-1,2).astype('f')))
        for j,(tip,q) in enumerate(zip(TIPS,plant.flow())):
            if q==0 and self.closed[j]:continue
            self.closed[j]=q==0
            z=np.linspace(tip[2],m.impact_z[j],14)[:,None]
            a=np.arange(13)*2*np.pi/13
            speed=np.sqrt(1.15**2+19.62*(tip[2]-z))
            r=np.sqrt(q*1.e-6/(np.pi*speed))*(1+.035*np.sin(5*a+130*z-35*plant.time))
            xyz=np.stack([tip[0]+r*np.cos(a),tip[1]+r*np.sin(a),np.broadcast_to(z,r.shape)],axis=-1)
            self.jets[j].GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(xyz.reshape(-1,3).astype('f')))
        from station import H
        connected=self.runoff.sync(m.flights,H)
        self.stream_packets=m.flights[connected];self.droplets=m.flights[~connected]
        p=np.ascontiguousarray(self.droplets[:,:3],np.float32)
        r=np.cbrt(self.droplets[:,6]*.000001*3/(4*np.pi)).astype(np.float32)
        if len(p) or self.drop_count!=0:
            self.drops.GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(p))
            self.drops.GetScalesAttr().Set(Vt.Vec3fArray.FromNumpy(np.repeat(r[:,None],3,axis=1)))
        if len(p)!=self.drop_count:
            self.drops.GetProtoIndicesAttr().Set(Vt.IntArray.FromNumpy(np.zeros(len(p),np.int32)))
            self.drop_count=len(p)
        if m.deposit_version==self.deposit_version:return
        self.deposit_version=m.deposit_version
        spots=list(m.deposits.values())
        xyz=np.array([item[0] for item in spots],np.float32).reshape(-1,3)
        # Flatten retained film into spherical caps; 4/3 pi a*b*c equals landed volume.
        c=np.array([min(.0014,.00022+item[1]*.00015) for item in spots],np.float32)
        a=np.sqrt(np.array([item[1] for item in spots],np.float32)*1.e-6/(4*np.pi*c/3))
        self.deposits.GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(xyz))
        self.deposits.GetScalesAttr().Set(Vt.Vec3fArray.FromNumpy(np.stack([a*1.12,a/1.12,c],axis=1)))
        self.deposits.GetProtoIndicesAttr().Set(Vt.IntArray.FromNumpy(np.zeros(len(xyz),np.int32)))
