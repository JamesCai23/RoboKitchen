"""Procedural culinary meshes and live solved surfaces. Measurements in metres."""
from pxr import Usd, UsdGeom, UsdShade, UsdLux, Sdf, Gf, Vt
import ctypes as C, math, numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter,zoom
from .drive import cart, names, bread_xy
ROOT='/World/Scramble'
VEC=lambda v:Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(v,dtype=np.float32))
INT=lambda v:Vt.IntArray.FromNumpy(np.ascontiguousarray(v,dtype=np.int32).ravel())
from .register import normals,sample_fields
def grid(x,y,z,rev=False,wrap=True):
    p=np.stack(np.broadcast_arrays(x,y,z),axis=-1);r,w=p.shape[:2]
    a=np.arange(r*w).reshape(r,w)[:-1];b=np.roll(a,-1,axis=1)
    if not wrap:a,b=a[:,:-1],b[:,:-1]
    f=np.stack((a,b,b+w,b+w,a+w,a),axis=-1).reshape(-1,3)
    if rev:f=f[:,::-1]
    return p.reshape(-1,3),f
def lathe(profile,n=100,shift=(0,0,0)):
    a=np.arange(n)*(2*np.pi/n);r,z=np.asarray(profile).T[:,:,None]
    v,f=grid(r*np.cos(a),r*np.sin(a),z)
    return v+shift,f
def tube(curve,radius,n=10,up=(0.,1.,0.)):
    p=np.asarray(curve,dtype=float)
    d=np.gradient(p,axis=0);d/=np.maximum(np.linalg.norm(d,axis=1)[:,None],1e-12)
    t=np.cross(d,up);t/=np.maximum(np.linalg.norm(t,axis=1)[:,None],1e-12)
    b=np.cross(d,t);a=2*np.pi*np.arange(n)/n
    scale=np.ones((len(p),1))*np.array(radius).reshape(-1,1)
    off=t[:,None,:]*np.cos(a)[None,:,None]+b[:,None,:]*np.sin(a)[None,:,None]
    return grid(*(p[:,None,:]+off*scale[:,:,None]).transpose(2,0,1))
def merge(parts):
    v=[];f=[];k=0
    for a,b in parts:v.append(a);f.append(b+k);k+=len(a)
    return np.vstack(v),np.vstack(f)
def ellips(centers,scale,nt=8,nz=6,seed=75,variation=0):
    r=np.random.default_rng(seed);centers=np.array(centers).reshape(-1,3)
    z=np.linspace(-1.569,1.569,nz)[:,None];a=np.arange(nt)*2*np.pi/nt
    v,f=grid(np.cos(a)*np.cos(z),np.sin(a)*np.cos(z),np.sin(z))
    offsets=(1+variation*r.normal(size=(len(centers),len(v),1)))*v[None,:,:]*np.broadcast_to(scale,(len(centers),3))[:,None,:]
    return (centers[:,None,:]+offsets).reshape(-1,3),(f[None,:,:]+np.arange(len(centers))[:,None,None]*len(v)).reshape(-1,3)
def organic_noise(p):
    x,y,z=p.T
    return .55*np.sin(737*x+175*y+np.sin(165*z-209*y)*3)+.3*np.cos(440*x-545*y+1421*z)+.2*np.sin(2100*x-1345*z+433*y)
def material(stage,name,rough,metal,opacity,coat,film=False):
    m=UsdShade.Material.Define(stage,ROOT+'/Looks/'+name)
    shader=UsdShade.Shader.Define(stage,str(m.GetPath())+'/surface');shader.CreateIdAttr('UsdPreviewSurface')
    color=UsdShade.Shader.Define(stage,str(m.GetPath())+'/albedo');color.CreateIdAttr('UsdPrimvarReader_float3')
    color.CreateInput('varname',Sdf.ValueTypeNames.String).Set('displayColor')
    shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(color.ConnectableAPI(),'result')
    for key,val in [('roughness',rough),('metallic',metal),('opacity',opacity),('clearcoat',coat),('clearcoatRoughness',.072 if film else .17)]:
        shader.CreateInput(key,Sdf.ValueTypeNames.Float).Set(float(val))
    if film:
        shader.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(1.46)
        reader=UsdShade.Shader.Define(stage,str(m.GetPath())+'/film');reader.CreateIdAttr('UsdPrimvarReader_float')
        reader.CreateInput('varname',Sdf.ValueTypeNames.String).Set('filmRoughness')
        reader.CreateInput('fallback',Sdf.ValueTypeNames.Float).Set(.115)
        shader.GetInput('roughness').ConnectToSource(reader.ConnectableAPI(),'result')
        shader.GetInput('clearcoatRoughness').ConnectToSource(reader.ConnectableAPI(),'result')
    m.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    return m
class Scene:
 def __init__(self,stage,r):
    self.stage=stage;self.r=r;self.data={};self.roots=[];self.mats={};self.rng=np.random.default_rng(205)
    self.builder=SurfaceBuilder()
    root=UsdGeom.Xform.Define(stage,ROOT);root.AddTranslateOp().Set(Gf.Vec3d(*cart))
    for name in names+['fixtures','food']:
        self.roots.append(UsdGeom.Xform.Define(stage,ROOT+'/'+name).MakeMatrixXform())
    self.hardware(); self.egg();self.bread()
    for idx,(x,y,z,w,h,intensity) in enumerate([(.09,.187,.44,.148,.071,2700),(.325,.109,.48,.15,.057,3250),(.68,.308,.41,.165,.083,2600),
                                               (-.092,.216,.309,.123,.024,97500),(.318,.101,.319,.132,.028,109000),
                                               (.572,-.015,.263,.039,.017,134000),(.172,.083,.306,.048,.018,113000)]):
        light=UsdLux.RectLight.Define(stage,ROOT+'/Diffuser'+str(idx))
        light.AddTranslateOp().Set(Gf.Vec3d(x,y,z))
        if idx>=3:light.AddRotateXOp().Set(-38.)
        light.CreateWidthAttr(w);light.CreateHeightAttr(h);light.CreateIntensityAttr(intensity)
        light.CreateColorAttr((1.,.983,.963));light.CreateDiffuseAttr(.16 if idx<3 else .004)
    self.update(r,self.prepare(r))
 def mesh(self,j,name,shape,col,rough=.42,metal=0,opacity=1,coat=0,temp=22.,film=None,bump=None,prepared=None):
    v,f=shape
    key=names[j]+'_'+name if j<13 else name
    if key not in self.data:
        mesh=UsdGeom.Mesh.Define(self.stage,ROOT+'/'+(names+['fixtures','food'])[j]+'/'+name)
        mesh.CreateSubdivisionSchemeAttr('none');mesh.CreateDoubleSidedAttr(True)
        mesh.SetNormalsInterpolation('vertex')
        mesh.GetDisplayColorPrimvar().SetInterpolation('vertex')
        mk=(rough,metal,opacity,coat,film is not None)
        if mk not in self.mats:self.mats[mk]=material(self.stage,'p'+str(len(self.mats)),*mk)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(self.mats[mk])
    else:mesh=self.data[key][0]
    mesh.GetVisibilityAttr().Set('inherited')
    f=np.ascontiguousarray(f,dtype='i');v=np.ascontiguousarray(v,dtype='f')
    if len(v)==0:
        mesh.GetVisibilityAttr().Set('invisible');self.data[key]=(mesh,j,v,np.empty(0));return
    mesh.GetPointsAttr().Set(VEC(v));mesh.GetFaceVertexIndicesAttr().Set(INT(f));mesh.GetFaceVertexCountsAttr().Set(INT(np.full(len(f),3)))
    bounds,n=prepared if prepared is not None else geometry(v,f,bump)
    mesh.GetExtentAttr().Set(VEC(bounds))
    mesh.GetNormalsAttr().Set(VEC(n))
    C0=np.broadcast_to(col,v.shape).clip(.001,1.)
    mesh.GetDisplayColorPrimvar().Set(VEC(C0))
    if film is not None:
        pv=UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar('filmRoughness',Sdf.ValueTypeNames.FloatArray,UsdGeom.Tokens.vertex)
        pv.Set(Vt.FloatArray.FromNumpy(np.ascontiguousarray(film,dtype=np.float32).ravel()))
    self.data[key]=(mesh,j,v,np.broadcast_to(temp,(len(v),)))
 def egg(self):
    for i in range(2):
        n=256;u=np.arange(n)[None,:]*2*np.pi/n
        jag=.0013*self.rng.normal(size=(1,n))+.0016*np.sin(11*u)+.0007*np.cos(33*u+1)
        for k in range(2):
            sign=2*k-1
            a=np.linspace(.002,np.pi*.5,56)[:,None]
            for wall in range(2):
                x=sign*(.0318+.00065*i-.00042*wall)*np.cos(a)+jag*np.sin(a)**14
                r=(.0227+.00025*i-.00042*wall)*np.sin(a)*(1-.073*sign*np.cos(a))*(1+.003*np.sin(7*u+i))
                v,f=grid(x,r*np.cos(u),r*np.sin(u),bool(k)^bool(wall))
                if not wall:
                    end=v[-n:].copy();c0=np.array([[.53,.257,.12],[.45,.178,.07]])[i]
                    c=c0*(1+.07*organic_noise(v)+self.rng.normal(0,.052,len(v)))[:,None]
                    c[self.rng.random(len(c))<.014]*=.39
                else:c=[.93,.861,.69]
                self.mesh(6+i+2*k,'lining' if wall else 'cuticle',(v,f),c,.53 if not wall else .25,temp=14)
                if wall:
                    p=np.stack([v[-n:],end]);self.mesh(6+i+2*k,'fracture',grid(*p.transpose(2,0,1)),[.81,.686,.492],.48,temp=14)
 def hardware(self):
    crock=[.844,.835,.79];steel=[.46,.446,.40];black=[.012,.013,.016]
    # Narrow wooden cart with a thick bullnose and four legs.
    x=np.linspace(.21,1.115,378);y=np.linspace(-.323,.316,242)[:,None]
    v,f=grid(x,y,0.,False,False)
    xx,yy,_=v.T
    grain=.92+.075*np.sin(730*yy+3*np.sin(xx*12+yy*16))+.08*np.sin(92*yy+np.cos(xx*8))+.03*self.rng.normal(size=len(v))
    self.mesh(13,'cart',(v,f),np.array([.34,.191,.094])*grain[:,None],.42)
    def slab(name,center,scale,col):
        p=np.array([[i,j,k] for k in (-1,1) for i,j in [(-1,-1),(1,-1),(1,1),(-1,1)]])
        f=np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7]]+sum(([[a,(a+1)%4,a+4],[(a+1)%4,4+(a+1)%4,a+4]] for a in range(4)),[]))
        self.mesh(13,name,(p*scale+center,f),col)
    slab('endgrain',[.6625,-.0035,-.017],[.4525,.3195,.0169],[.25,.122,.05])
    for i in range(4):slab('post'+str(i),[.242+.84*(i%2),-.291+.58*(i//2),-.5],[.018,.018,.466],steel)
    # Rolled rim pan and brushed fasteners.
    profile=[(.001,.000),(.076,0),(.08,.001),(.084,.004),(.102,.029),(.1065,.039),(.107,.045),(.106,.047),(.104,.047),(.103,.045),(.101,.040),(.097,.033),(.087,.017),(.081,.011),(.078,.0085)]
    profile.extend((r,.008) for r in np.linspace(.075,.0001,27))
    v,f=lathe(profile,192)
    self.mesh(0,'enamel',(v,f),np.array([.015,.016,.019])*(1+self.rng.normal(0,.18,len(v)))[:,None],.32,.26,coat=.19)
    self.mesh(0,'lip',lathe([(.1069,.0438),(.1071,.046),(.1065,.0469),(.105,.04726),(.1038,.0468)],176),steel,.27,.86)
    self.mesh(0,'tang',tube([[-.098,0,.032],[-.117,0,.041],[-.14,0,.05]],[.011,.008,.011],32),steel,.28,.87)
    t=np.linspace(0,1,53)
    self.mesh(0,'grip',tube(np.stack([-.132-.14*t,.0*t,.05+.029*t],1),.011+.003*np.sin(t*3.14)-.01*t**32,48),[.084,.064,.048],.4)
    self.mesh(0,'rivets',ellips([[-.095,-.018,.034],[-.095,.018,.034]],[.004,.005,.005],22,16),steel,.22,.91)
    self.mesh(1,'graduated',lathe([(.001,0),(.046,0),(.048,.002),(.048,.110),(.049,.111),(.048,.113),(.046,.112),(.046,.004),(.001,.003)],144),[.89,.925,.93],.39,0,.26,.115)
    # Molded pour guide, in the projected flow direction.
    a=np.linspace(-.31,.31,44)[None,:];h=np.linspace(0,1,19)[:,None]
    rr=.048+.010*(1-abs(a)/.31)*h*h
    self.mesh(1,'spout',grid(-rr*np.cos(a),rr*np.sin(a),.090+h*.022,True,False),[.801,.832,.791],.206,0,.38,.36)
    self.mesh(1,'strap',tube([[.046,0,.100],[.067,0,.096],[.076,0,.090],[.077,0,.034],[.074,0,.029],[.046,0,.024]],.005,22),crock,.22,0,.58,.28)
    ticks=[]
    for i in range(1,14):
        t=np.linspace(-1.71,-1.08 if i%2==0 else -1.39,30);xyz=np.stack([np.cos(t)*.0483,np.sin(t)*.0483,.003+0*t+.00752*i],1)
        ticks.append(tube(xyz,.00048 if i%2==0 else .00034,7,(0,0,1)))
    self.mesh(1,'graduations',merge(ticks),[.52,.016,.012],.4)
    for j in (2,3,4,5):
        a,h=(.032,.05) if j==2 else (.021,.022) if j==3 else (.016,.017)
        t=np.linspace(0,1,42);rr=a+.23*t*h
        v,f=lathe([(.0001,0),(.96*a,0)]+list(zip(rr+.002,t*(h-.001)+.001))+[(rr[-1]+.001,h+.0008)]+list(zip(rr[::-1],t[::-1]*(h-.003)+.003))+[(.001,.003)],144)
        c=np.tile(crock,(len(v),1));u=np.arctan2(v[:,1],v[:,0]);r=np.linalg.norm(v[:,:2],axis=1)
        if j==2:c[(r>a+.001+v[:,2]*.22)&(np.cos(u*48)>.44)]=[.021,.048,.24]
        if j==3:c[(r>a+.001+v[:,2]*.22)&(np.cos(u*14+v[:,2]*525)>.45)]=[.11,.4,.18]
        self.mesh(j,'porcelain',(v,f),c,.181,coat=.61)
    t=np.arange(200)*np.pi/100
    wires=[]
    for i in range(6):
        a=i*np.pi/6;z=(1+np.cos(t))*.0525;R=.028*np.sign(np.sin(t))*np.maximum(0,np.sin(np.pi*(z/.105)**.72))**.68
        wires.append(tube(np.stack([R*np.cos(a),R*np.sin(a),z],1),.00086,9,[-np.sin(a),np.cos(a),0]))
    self.mesh(10,'wires',merge(wires),steel,.21,.93)
    self.mesh(10,'grip',lathe([(.001,.104),(.008,.104),(.010,.108),(.011,.196),(.010,.222),(.008,.225),(.001,.226)],48),[.39,.407,.419],.31,.84)
    # A small ceramic rest keeps each vertical utensil out of the food until lifted.
    self.mesh(13,'stand',lathe([(.001,0),(.034,0),(.036,.006),(.034,.068),(.031,.068),(.031,.001),(.001,.0001)],88,(.97,.052,0)),crock,.26,coat=.23)
    self.mesh(13,'caddy',lathe([(.001,0),(.039,0),(.040,.006),(.04,.056),(.037,.057),(.036,.003),(.001,.003)],88,(.273,.167,0)),[.241,.318,.261],.28,coat=.29)
    # Thin oval blade with an arched, grained face.
    h=np.linspace(0,.21,113)[:,None];a=np.arange(54)*np.pi/27
    w=np.interp(h[:,0],[0,.002,.015,.028,.04,.055,.066,.08,.193,.204,.208,.21],[.015,.020,.024,.024,.022,.013,.008,.006,.009,.008,.006,.0003])[:,None]
    u=np.sin(a)*w;d=np.cos(a)*(.0025+.003*np.minimum(1,h/.07))
    v,f=grid(-.25*h+d+.0017*(u/(w+.0001))**2,u,h)
    x,y,z=v.T;grain=1+.11*np.sin(2843*y+7*np.sin(15*z)+130*x)+.09*np.sin(850*y+14*np.sin(8*z+13*x))+.05*self.rng.normal(size=len(v))
    self.mesh(11,'maple',(v,f),[.388,.165,.055]*grain[:,None],.37,coat=.16)
    prof=[(.001,.003),(.072,.003),(.076,0),(.079,.0001),(.095,.004),(.117,.011),(.127,.019),(.1275,.021),(.126,.022)]
    prof.extend((r,.009+.013*np.clip((r-.102)/.025,0,1)**1.35+.00024*np.cos(r*1900)*(r>.095)) for r in np.linspace(.125,.001,112))
    self.mesh(13,'plate',lathe(prof,160,[.425,-.155,0]),[.81,.83,.804],.18,coat=.47)
 def bread(self):
    g=self.rng
    a=np.linspace(-1,1,202);x,y=np.meshgrid(a,a)
    xx,yy=bread_xy(x,y)
    z0=.016+.00062*np.sin(yy*(6/.056)+xx*(2/.061))
    rough=g.normal(size=x.shape);pore=gaussian_filter(rough,1.76); pore=np.clip((-pore-.121)*5,0,1)
    crumb=gaussian_filter(rough,5.1)
    z=z0-.0021*pore+.00022*rough
    brown=np.maximum(abs(x),abs(y));crust=np.clip((brown-.901)*12,0,1)
    color=(np.array([.59,.327,.108])*(1-crust[...,None])+np.array([.256,.084,.017])*crust[...,None])
    color*=np.clip(1.06+crumb*3.8+.13*rough-.67*pore,.19,1.46)[...,None]
    self.mesh(12,'crumb',grid(xx,yy,z,False,False),color.reshape(-1,3),.69)
    contour=lambda a:np.r_[a[0,:-1],a[:-1,-1],a[-1,::-1],a[-2:0:-1,0]]
    t=np.linspace(0,1,26)[:,None];f=1+.005*np.sin(np.pi*t)
    v,tri=grid(contour(xx)*f,contour(yy)*f,contour(z)*t)
    self.mesh(12,'crust',(v,tri),[.321,.127,.03]*(.91+.24*organic_noise(v)+g.normal(0,.116,len(v)))[:,None],.61)
    self.mesh(12,'lower',grid(xx,yy,np.zeros_like(x),True,False),[.32,.127,.035],.67)
 def prepare(self,r):
    # The single producer uses only frozen solver arrays and private skin buffers.
    # No USD stage or camera call occurs outside the Kit thread.
    return self.builder.prepare(r)
 def surfaces(self):
    # mesh() replaces arrays on every refresh, never editing a published surface in place.
    return {k:(j,v,t) for k,(_,j,v,t) in self.data.items()}
 def update(self,r,prepared):
    self.r=r
    for j,b in enumerate(self.r.b):
        m=Gf.Matrix4d(1).SetRotate(Gf.Rotation(Gf.Vec3d(0,1,0),np.rad2deg(b[6])));m.SetTranslateOnly(Gf.Vec3d(*b[:3]));self.roots[j].Set(m)
    for args,kwargs in prepared:
        self.mesh(*args,**kwargs)
    flame=self.stage.GetPrimAtPath('/World/flame_2')
    if flame:UsdGeom.Imageable(flame).GetVisibilityAttr().Set('inherited' if self.r.gas[self.r.tick]>.04 else 'invisible')

def geometry(v,f,bump):
    # Only immutable plain arrays pass between the surface worker and Kit.
    n=normals(v,f)
    if bump is not None:
        n-=bump-n*np.sum(bump*n,axis=1)[:,None]
        n/=np.maximum(1e-12,np.linalg.norm(n,axis=1)[:,None])
    return (v.min(axis=0),v.max(axis=0)),n

class SurfaceBuilder:
 def __init__(self):
    self.verts=np.empty((200000,3),'f');self.faces=np.empty((440000,3),'i')
    self.data=set()
 def mesh(self,*args,**kwargs):
    self.data.add(args[1])
    v,f=args[2]
    if len(v):
        v=np.ascontiguousarray(v,dtype=np.float32)
        f=np.ascontiguousarray(f,dtype=np.int32)
        kwargs['prepared']=geometry(v,f,kwargs.pop('bump',None))
        args=(*args[:2],(v,f),*args[3:])
    self.pending.append((args,kwargs))
 def skin(self,p,H):
    origin=np.floor((p[:,:3].min(0)-.019)/H)*H
    dim=np.ceil((p[:,:3].max(0)+.019-origin)/H).astype(int)
    if np.prod(dim)>10000000:return self.skin(p,H*1.6)
    nf=C.c_int();addr=lambda a:C.c_void_p(a.ctypes.data)
    p=np.ascontiguousarray(p[:,:20],dtype=float)
    n=self.r.lib.skin(addr(p),len(p),addr(origin),*map(int,dim),C.c_double(H),addr(self.verts),addr(self.faces),C.byref(nf))
    assert n>=0
    return self.verts[:n].copy(),self.faces[:nf.value].copy()
 def prepare(self,r):
    self.r=r;self.pending=[]
    p=r.p
    empty=(np.empty((0,3)),np.empty((0,3),'i'))
    # Reconstruct in co-moving domains. Sheared yolk and albumen share a continuous surface.
    q=np.column_stack((p,self.r.gel))[(p[:,9]<4)&(p[:,10]<6)&(p[:,10]!=-7)];sac=q[:,12]>.965
    liquid=q[q[:,9]<3]
    fat=q[q[:,9]==3]
    wet=(np.count_nonzero(liquid[:,10]==0)>=25 or (len(fat) and np.all(fat[:,6]>38) and not np.all(fat[:,10]==0)))
    bulk=liquid[liquid[:,12]<=.965]
    if wet:bulk=np.concatenate((bulk,fat));fat=fat[:0]
    if 'froth' in self.data:self.mesh(14,'froth',empty,[1,1,1])
    for label,mix in [('yolk',q[sac]),('mass',bulk),('butter',fat)]:
        if not len(mix):
            if label in self.data:self.mesh(14,label,empty,[1,1,1])
            continue
        if label=='butter' and mix[:,6].mean()>35 and np.all(mix[:,10]==0) and np.count_nonzero(liquid[:,10]==0)<25:
            self.melt(mix);continue

        pieces=[mix]
        if np.ptp(mix[:,0])>.28:
            x=np.sort(mix[:,0]);i=np.argmax(np.diff(x));
            if x[i+1]-x[i]>.055:pieces=[mix[mix[:,0]<=x[i]],mix[mix[:,0]>x[i]]]
        v,f=merge([self.skin(u,.00083 if np.max(u[:,11])>.12 else (.00155 if len(u)>200 else .00108)) for u in pieces])
        if not len(v):continue
        axes=base=None
        if label=='mass' and np.any(mix[:,22]):
            # Fit all domain rotations in one batch, retaining the original
            # 16 mm neighbourhood, material reference and handedness.
            xyz=mix[:,:3];ref=mix[:,24:27];domain=mix[:,22]
            tree=cKDTree(xyz)
            pairs=tree.sparse_distance_matrix(tree,.016,output_type='coo_matrix')
            i,j=pairs.row,pairs.col
            use=(domain[i]!=0)&(domain[i]==domain[j])
            i,j=i[use],j[use]
            before=ref[j]-ref[i];now=xyz[j]-xyz[i]
            wt=np.exp(-np.sum(before**2+now**2,axis=1)/.00022)
            rot=np.tile(np.eye(3),(len(xyz),1,1))
            fit=np.bincount(i,minlength=len(xyz))>=3
            if fit.any():
                cov=rot*1e-6
                np.add.at(cov,i,now[:,:,None]*(before*wt[:,None])[:,None,:])
                u,sv,vh=np.linalg.svd(cov[fit])
                u[np.linalg.det(u@vh)<0,:,2]*=-1
                rot[fit]=u@vh
            theta=domain*2.39996
            cs=np.cos(theta);sn=np.sin(theta);zero=np.zeros_like(cs)
            frame=np.array([[cs,-sn,zero],[sn,cs,zero],[zero,zero,zero+1]]).transpose(2,0,1)
            base=np.einsum('ij,ijk->ik',ref,frame)
            axes=rot@frame
        result=sample_fields(v,mix,label,axes,base)
        bump=None
        if axes is not None:
            n=normals(v,f)
            v+=n*(result['height']*np.clip(.87+n[:,2],0,1))[:,None]
            bump=result['bump']
        film=result['film'] if label=='mass' else None
        self.mesh(14,label,(v,f),result['color'],.16 if label!='yolk' else .143,0,1,
                  .97 if film is not None else .58,result['temperature'],film=film,bump=bump)
    for kind,key in [(4,'crystal'),(5,'pepper')]:
        a=p[(p[:,9]==kind)&(p[:,10]!=-6)]
        if not len(a):
            if key in self.data:self.mesh(14,key,empty,[1,1,1])
            continue
        grain=np.random.default_rng(242+kind)
        sz=grain.uniform(.00056,.00115,(len(a),3))
        v,f=ellips(a[:,:3],sz,6,5,8,.23)
        col=np.array([.065,.029,.007]) if kind==5 else np.array([.889,.853,.747])
        self.mesh(14,key,(v,f),col*grain.uniform(.23,1.68,(len(v),1)),.52 if kind==5 else .274,0,1 if kind==5 else .75,temp=np.repeat(a[:,6],30))
    return self.pending
 def melt(self,p):
    # A shallow Gaussian spreading film. Integral of each deposited column is its measured mass / density.
    b=self.r.b[0];h=.0012;axis=np.arange(-.080,.0801,h)
    X,Y=np.meshgrid(axis,axis);th=np.zeros_like(X);tc=np.zeros_like(X)
    for row in p:
        sigma=.005+.0034*np.sqrt(row[18])
        wt=row[7]/910/(2*np.pi*sigma**2)*np.exp(-.5*((X-row[0]+b[0])**2+(Y-row[1]+b[1])**2)/sigma**2)
        th+=wt;tc+=wt*row[6]
    temp=tc/(th+1e-15)
    z=.0081+th+np.maximum(0,np.hypot(X,Y)-.078)*1.49
    v,f=grid(X+b[0],Y+b[1],z+b[2],False,False)
    f=f[(th.ravel()[f].min(1)>.000046)]
    u,k=np.unique(f,return_inverse=True);f=k.reshape(-1,3)
    temperature=temp.ravel()[u]
    self.mesh(14,'butter',(v[u],f),np.array([.299,.216,.079])*np.clip((th.ravel()[u]*430+.46),.18,.98)[:,None],.139,0,.67,.72,temperature)
    if not len(u):return
    g=np.random.default_rng(622);id0=g.choice(u,size=2800,replace=True)
    rate=np.clip((temp.ravel()[id0]-72.)/30,0,1)
    ids=id0[g.random(len(id0))<rate]
    if len(ids):
        radius=g.uniform(.00023,.00156,len(ids));sz=radius[:,None]*[1,1,.68]
        centers=v[ids];centers[:,:2]+=g.normal(0,.00043,(len(centers),2))
        self.mesh(14,'froth',ellips(centers,sz,6,5),[.875,.728,.464],.145,0,.59,.37,np.repeat(temp.ravel()[ids],30))
