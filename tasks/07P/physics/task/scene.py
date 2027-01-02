"""Private kitchen_07 layer. Metres, Z up. Geometry evaluated in solver material coordinates."""
from pathlib import Path
import numpy as np
from functools import lru_cache
from math import pi
from pxr import Usd,UsdGeom,UsdShade,Gf,Sdf,Vt,UsdPhysics
from .solver import *
from PIL import Image
W=1152;HEIGHT=648
KITCHEN=Path(__file__).resolve().parents[3]/'references/runtime/scenes/kitchen_07/scene.usda'
STEEL=(.427,.469,.49);WHITE=(.757,.79,.762);DARK=(.045,.056,.055)
def band(c,r,z,n=45):
    t=np.linspace(0,TAU,n)
    return np.column_stack([c[0]+r*np.cos(t),c[1]+r*np.sin(t),np.zeros(n)+z])
def fillet(cx,cy,w,h,r,z,n=11):
    sections=[]
    for i,(x,y) in enumerate([(1,1),(-1,1),(-1,-1),(1,-1)]):
        t=np.linspace(i*pi*.5,(i+1)*pi*.5,n)
        sections.append(np.column_stack([cx+x*(w/2-r)+r*np.cos(t),cy+y*(h/2-r)+r*np.sin(t),np.full(n,z)]))
    return np.concatenate(sections+[sections[0][:1]])
@lru_cache(maxsize=128)
def rounded(x,y,z,w,d,h,r,b=.0012):
    b=min(b,h*.45,r*.7);c=[]
    for scale,zz in [(.001,0),(.80,0)]:
        c.append(fillet(x,y,w*scale,d*scale,r*scale,z))
    for theta in np.linspace(-pi/2,0,5):
        a=b*(1-np.cos(theta));c.append(fillet(x,y,w-2*a,d-2*a,r-a,z+b+b*np.sin(theta)))
    for theta in np.linspace(0,pi/2,5):
        a=b*(1-np.cos(theta));c.append(fillet(x,y,w-2*a,d-2*a,r-a,z+h-b+b*np.sin(theta)))
    for scale in (.8,.001):
        c.append(fillet(x,y,w*scale,d*scale,r*scale,z+h))
    return np.array(c)
def shell(x,y,z,w,d,r,h):
    return np.stack([fillet(x,y,w+2*e,d+2*e,r+e,z+b) for e,b in [
        (0,0),(.002,.001),(.006,h-.006),(.008,h-.004),(.008,h-.001),(.006,h),(.003,h),(.001,h-.002),(-.001,.006),(-.003,.001),(0,0)]])
def tube(a,b,r,n=16):
    return _tube(tuple(a),tuple(b),r,n)
@lru_cache(maxsize=256)
def _tube(a,b,r,n):
    a=np.array(a);b=np.array(b)
    d=b-a;d=d/np.linalg.norm(d)
    ax=np.cross(d,[0,1,0] if abs(d[1])<.8 else [1,0,0]);ax/=np.linalg.norm(ax)
    t=np.linspace(0,TAU,n)[:,None]
    ring=r*(ax*np.cos(t)+np.cross(d,ax)*np.sin(t))
    return np.stack([a+.001*ring,a+ring,b+ring,b+.001*ring])
@lru_cache(maxsize=128)
def disk(center,outer,inner,depth):
    x,y,z=center
    return np.stack([band([x,z],r,y+d,73)[:,[0,2,1]] for r,d in [
        (inner,0),(outer-.001,0),(outer,.001),(outer,depth-.001),(outer-.001,depth),
        (inner+.001,depth),(inner,depth-.001),(inner,0)]])
def asmesh(grids):
    pp=[];ff=[];n=0
    for p in grids:
        a,b=p.shape[:2]
        idx=np.arange(a*b).reshape(a,b)[:-1,:-1].ravel()+n
        ff.append(idx[:,None]+[0,1,b+1,b]);n+=a*b
        pp.append(p.reshape(-1,3))
    return np.concatenate(pp),np.concatenate(ff).astype('i')
def arr(a):return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a,dtype=np.float32))
def vect(a):return Vt.IntArray.FromNumpy(np.ascontiguousarray(a,dtype=np.int32).ravel())
def texture(path,im):
    Image.fromarray(np.clip(255*np.power(np.maximum(im,.0001),1/2.2),0,255).astype('uint8')).save(path)
def atlas(base):
    uv=[];x=y=3;mx=0;size=1536
    tex=np.full((size,size,3),.17,np.float32)
    for j,(i,kind) in enumerate(zip(ORIGIN,KINDS)):
        st=[]
        for p,c in surface(i,kind,(j-20)%8):
            h,w=c.shape[:2]
            if x+w+4>size:y+=mx+6;mx=0;x=3
            mx=max(mx,h)
            tex[y-2:y+h+2,x-2:x+w+2]=np.pad(c,((2,2),(2,2),(0,0)),mode='edge')
            vv,uu=np.indices((h,w))
            st.append(np.column_stack([(x+.5+uu.ravel())/size,1-(y+.5+vv.ravel())/size]))
            x+=w+6
        uv.append(np.concatenate(st))
    texture(base/'harvest.png',tex)
    return uv
def wood(base):
    rng=np.random.default_rng(2707)
    y,x=np.indices((896,1536))
    a=y+.021*x+6*np.sin(y*.024+x*.002)+rng.standard_normal(y.shape)*.29
    u=a+.003*y*np.sin(.003*x+1.6)+.9*np.sin(a*.162)
    layer=rng.uniform(.79,1.1,20)[y//56]
    grain=(1+.052*np.cos(u*2.3)+.051*np.sin(a*.35)+.027*rng.normal(size=a.shape))*layer
    grain[y%56==0]*=.73
    texture(base/'sycamore.png',rgb([.59,.344,.163],grain))

class Surface:
    def __init__(self,s,name,p,f,mat,uv=None):
        self.path='/World/Bench/'+name
        self.mesh=UsdGeom.Mesh.Define(s,self.path)
        self.mesh.CreateSubdivisionSchemeAttr('none')
        self.mesh.CreateDoubleSidedAttr(True)
        self.mesh.CreateOrientationAttr('rightHanded')
        self.face_count=0
        self.update(p,f)
        if uv is not None:
            u=UsdGeom.PrimvarsAPI(self.mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,UsdGeom.Tokens.vertex)
            u.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv,np.float32)))
        UsdShade.MaterialBindingAPI.Apply(self.mesh.GetPrim()).Bind(mat)
    def update(self,p,f=None):
        # Compare actual float32 USD coordinates. Geometric identity does not
        # imply thermal identity, so the sensor fields are still updated.
        points=np.ascontiguousarray(p,np.float32)
        if getattr(self,'last_points',None) is None or not np.array_equal(points,self.last_points):
            self.mesh.GetPointsAttr().Set(arr(points))
            x,y,z=points.T
            self.mesh.GetExtentAttr().Set(arr([[x.min(),y.min(),z.min()],[x.max(),y.max(),z.max()]]))
            self.last_points=points.copy()
        if f is not None and self.face_count!=len(f):
            self.mesh.GetFaceVertexCountsAttr().Set(vect(np.full(len(f),4)))
            self.mesh.GetFaceVertexIndicesAttr().Set(vect(f))
            self.face_count=len(f)
    def show(self,enabled):self.mesh.GetVisibilityAttr().Set('inherited' if enabled else 'invisible')

@lru_cache(maxsize=1)
def droplet_renderer():
    import ctypes, subprocess
    src=Path(__file__).with_name('droplet.cpp')
    lib=Path.cwd()/'kit_runtime/droplet.so'
    subprocess.run(['g++','-std=c++17','-O3','-fno-math-errno','-ffp-contract=off','-fPIC','-shared',
                    str(src),'-o',str(lib)],check=True)
    fn=ctypes.CDLL(str(lib)).emit_droplets
    fn.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*5
    fn.restype=None
    return fn

class Kitchen:
    def material(self,name,col,rough=.35,metal=0.,tex=None,alpha=1.):
        path='/World/Bench/Looks/'+name
        m=UsdShade.Material.Define(self.stage,path)
        sh=UsdShade.Shader.Define(self.stage,path+'/Surface')
        sh.CreateIdAttr('UsdPreviewSurface')
        v=Sdf.ValueTypeNames
        dc=sh.CreateInput('diffuseColor',v.Color3f)
        dc.Set(Gf.Vec3f(*col))
        sh.CreateInput('roughness',v.Float).Set(rough)
        sh.CreateInput('metallic',v.Float).Set(metal)
        if alpha!=1.:
            sh.CreateInput('opacity',v.Float).Set(alpha)
            sh.CreateInput('ior',v.Float).Set(1.333)
            sh.CreateInput('clearcoat',v.Float).Set(.93)
            sh.CreateInput('clearcoatRoughness',v.Float).Set(.042)
        if tex:
            node=UsdShade.Shader.Define(self.stage,path+'/Map')
            node.CreateIdAttr('UsdUVTexture')
            node.CreateInput('file',v.Asset).Set(Sdf.AssetPath(str(self.base/tex)))
            node.CreateInput('sourceColorSpace',v.Token).Set('sRGB')
            reader=UsdShade.Shader.Define(self.stage,path+'/Read')
            reader.CreateIdAttr('UsdPrimvarReader_float2')
            reader.CreateInput('varname',v.String).Set('st')
            node.CreateInput('st',v.Float2).ConnectToSource(reader.CreateOutput('result',v.Float2))
            dc.ConnectToSource(node.CreateOutput('rgb',v.Float3))
        m.CreateSurfaceOutput().ConnectToSource(sh.CreateOutput('surface',v.Token))
        self.mats[name]=m
    def static(self,key,grids,mat,wooden=False):
        p,f=asmesh(grids)
        uv=None
        if wooden:uv=(p[:,:2]-[.108,-.262])/[.961,.377]
        self.fix[key]=Surface(self.stage,key,p,f,self.mats[mat],uv)
    def tool(self,i,key,grids,mat):
        p,f=asmesh(grids)
        if i==54:p[:,1]-=.017
        self.tools.append((i,p,Surface(self.stage,key,p+self.b.p[i],f,self.mats[mat])))
    def rig(self,b):
        # Bench-mounted bearings. Slender rails leave the working faces unobstructed.
        self.static('GuidePosts',[tube([.119,y,ZR],[.119,y,1.316],.008) for y in [-.241,.092]]+
                    [tube([.119,-.241,z],[.119,.092,z],.006) for z in [1.254,1.281,1.308]],'satin')
        for g in range(2):
            x=X[g]+.056
            self.static('RearBracket'+str(g),[rounded(x,.100,ZR,.054,.021,.006,.004),
                rounded(x,.102,ZR+.006,.020,.015,FEED_Z-ZR-.018,.004),
                rounded(x,.102,FEED_Z-.015,.035,.016,.030,.006)],'satin')
            self.static('RearBearing'+str(g),[disk((x,.093,FEED_Z),.016,.013,.007)],'resin')
        self.moving={}
        self.update_rig(b)
    def update_rig(self,b):
        key=tuple(b.p[52:].ravel())+tuple(b.pin_y)+tuple(b.seat_z.ravel())+tuple(b.chuck_pts(0).ravel())+tuple(b.chuck_pts(1).ravel())
        if getattr(self,'rig_config',None)==key:return
        self.rig_config=key
        def guides(name,parts,mat):
            if name not in self.moving:
                p,f=asmesh(parts)
                self.moving[name]=Surface(self.stage,name,p,f,self.mats[mat])
            else:self.moving[name].update(np.concatenate([v.reshape(-1,3) for v in parts]))
        for k,(x,y,z) in enumerate(b.p[52:]):
            # Telescoping tool drive connects to the riveted cap or upper grip.
            top=[1.254,1.281,1.308][k]
            base=z+(.061 if k==0 else .042)
            x+=.037 if k==0 else .034
            y+=[0.,.015,-.002][k]
            guides('Drive'+str(k),[tube([x,y,base],[x,y,top],.0042),
                   tube([.119,y,top],[x,y,top],.005),
                   tube([x,y,top-.054],[x,y,top],.0064)],'satin')
            guides('Clamps'+str(k),[rounded(x,y,base-.002,.015,.012,.009,.004),
                   rounded(.119,y,top-.010,.020,.026,.020,.005)],'resin')
        stems=[]; pads=[]; shoes=[]; risers=[]; arms=[]; cups=[]
        for g in range(2):
            for x,y,z in pin_tips(g,b.pin_y[g]):
                stems.append(tube([x,y+.002,z],[x,.095,z],.00159))
                pads.append(tube([x,y-.00013,z],[x,y+.002,z],.00234))
            x=X[g]+.056
            for y,z in zip(b.seats,b.seat_z[g]):
                shoes.append(rounded(x,y,z-.004,.022,.009,.004,.002))
                risers.append(tube([x,y,ZR-.006],[x,y,z-.004],.0034))
            ranks=np.argsort(np.argsort(np.sin(PINS)))
            for k,(cx,cy,cz) in enumerate(b.chuck_pts(g)):
                sy=-.202-.006*ranks[k]
                arms.extend([tube([cx,sy,ZR-.013],[cx,sy,cz],.0019),
                             tube([cx,sy,cz],[cx,cy-.002,cz],.0016)])
                cups.append(disk((cx,cy-.003,cz),.0032,.00085,.00313))
        guides('StopPins',stems,'satin')
        guides('EndPads',pads,'resin')
        guides('LiftShoes',shoes,'resin')
        guides('LiftRams',risers,'satin')
        guides('PickupSlides',arms,'satin')
        guides('PickupCups',cups,'resin')
    def __init__(self,stage,b,base):
        self.stage=stage;self.base=base;self.b=b
        self.mats={};self.fix={};self.tools=[];self.living=[];self.last={}
        UsdGeom.Xform.Define(stage,'/World/Bench')
        wood(base);uv=atlas(base)
        for spec in [('maple',(.5,.35,.21),.46,0,'sycamore.png'),('satin',STEEL,.255,.80),
                     ('glaze',WHITE,.23),('resin',(.043,.154,.147),.29),
                     ('edge',(.563,.616,.659),.17,.92),('handle',(.071,.035,.019),.34),
                     ('skin',(.36,.23,.098),.39,0,'harvest.png'),('cut',(.78,.25,.039),.31,0,'harvest.png'),
                     ('droplet',(.88,.948,.96),.037,0.,None,.18),
                     ('soil',(.077,.041,.017),.82),('measure',(.164,.077,.031),.56)]:
            self.material(*spec)
        self.static('Board',[rounded(.587,-.074,.927,.96,.372,.026,.019,.004)],'maple',True)
        self.static('Gauges',[rounded(x,-.078+i*.005,ZR,.010 if i%2==0 else .006,.00061,.00012,.00028,.00003)
            for x in [.323,.697,1.046] for i in range(-24,25)],'measure')
        for g,x in enumerate(X):
            name='Basket'+str(g)
            self.static(name+'Rim',[shell(x,YB,.934,.342,.235,.020,.048)],'resin')
            self.static(name+'Foot',[rounded(x,YB,.927,.344,.236,.006,.018),
                shell(x,YB,.928,.337,.235,.017,.009)],'glaze')
            self.static(name+'Rails',[rounded(x,YB+d,.938,.335,.006,.01,.0028) for d in np.arange(-.104,.106,.010)]+
                [rounded(x+e,YB,.934,.005,.22,.004,.002) for e in [-.153,0,.153]],'satin')
            self.static(name+'Guide',[rounded(x,YB+d,ZB,.327,.002,.001,.0008) for d in (-.094,.094)],'resin')
        self.static('Offcuts',[rounded(1.188,-.236,.927,.214,.632,.013,.032,.004),shell(1.188,-.236,.934,.211,.629,.032,.051)],'glaze')
        self.static('Rack',[tube([.441,y,.949],[.99,y,.949],.004) for y in np.linspace(.274,.536,14)]+
                    [tube([x,.19,.938],[x,.619,.938],.007) for x in [.449,.982]]+
                    [rounded(x,y,.927,.032,.033,.006,.007) for x in [.449,.982] for y in [.191,.615]],'satin')
        self.static('Sprayer',[tube([.453,.403,1.208],[.972,.403,1.208],.009),
                    tube([.765,.403,1.206],[.765,.403,1.224],.012)]+
                    [tube([x,.403,1.193],[x,.403,1.207],.0045) for x in XR],'satin')
        self.tool(52,'KnifeEdge',[np.stack([fillet(0,0,.11,.00023,.00006,0),fillet(0,0,.111,.00195,.00093,.006),fillet(0,0,.114,.0022,.001,.032)]),
                      rounded(0,0,.031,.117,.01,.006,.0045)],'edge')
        self.tool(52,'KnifeScales',[rounded(0,0,.037,.10,.023,.024,.011,.004)],'handle')
        self.tool(52,'KnifeRivets',[tube([x,-.012,.049],[x,.012,.049],.0027) for x in [-.036,0,.036]],'satin')
        for idx,label in [(53,'Peeler'),(54,'Splitter')]:
            self.tool(idx,label+'Housing',[disk((0,.009,0),.034,.028,.013),
                tube([-.042,.015,0],[-.032,.015,0],.005),tube([.032,.015,0],[.042,.015,0],.005)],'satin')
            self.tool(idx,label+'Grip',[tube([x,.015,-.017],[x,.015,.018],.0075,23) for x in [-.043,.043]]+
                [tube([-.041,.015,-.038],[.041,.015,-.038],.005),
                 tube([-.041,.015,.038],[.041,.015,.038],.005)]+
                 [tube([x,.015,-.038],[x,.015,.038],.004) for x in [-.043,.043]],'resin')
        blades=[]
        for j in range(4):
            # Leading bevel at local y=0 after the housing offset in tool().
            blade=np.stack([fillet(0,.012,.061,.010,.00017,0),
                            fillet(0,.011,.061,.008,.00027,.00037),
                            fillet(0,.011,.061,.008,.00027,-.00037),
                            fillet(0,.012,.061,.010,.00017,0)])
            blades.append(orient(blade.reshape(-1,3),angle(j)).reshape(blade.shape))
        self.tool(54,'SplitterEdges',blades,'edge')
        self.ring=Surface(stage,'PeelerEdge',*self.peeler(b),self.mats['edge'])
        self.rig(b)
        for j,(p,c,f) in enumerate(b.geom):
            self.living.append(Surface(stage,b.names[j],p+b.p[j],f,self.mats['cut' if 20<=j<36 else 'skin'],uv[j]))
        self.drops={}; self.wet_sites=[]
        self.grit_local={(i,k):xyz(i,np.asarray(((k+.45)/12-.5)*L[i]),np.asarray(1.57+.65*np.sin(2*i+k)))
                         for i in range(8) for k in range(12)}
        self.droplets=droplet_renderer()
        rng=np.random.default_rng(71016)
        for j,kind in enumerate(KINDS):
            nr=67 if kind in ('baton','peel','spear') else 20
            na=10 if j>=20 else 57
            n=int(rng.integers(9,16) if j<8 else rng.integers(3,7))
            axial=rng.choice(np.arange(1,nr-1),size=n,replace=False)
            az=rng.integers(1,na-1,n) if j>=20 else rng.integers(3,27,n)
            s=rng.uniform(.34,1.,n)
            self.wet_sites.append((axial*na+az,s[:,None]*rng.uniform([.74,1.,.58],[1.,1.47,.9],(n,3))))
        for key in ['Jets','Runoff','Film','Grit','Pool']:
            p,f=asmesh([tube([0.,0.,0.],[0.,0.,.001],.0005)])
            self.drops[key]=Surface(stage,key,p,f,self.mats['soil' if key=='Grit' else 'droplet'])
            self.drops[key].show(False)
        self.update(b)
    def peeler(self,b):
        x,y,z=b.p[53];g=int(x>.7);j=8+g
        t=np.linspace(0,TAU,73)
        u=np.full_like(t,np.clip(y-YS,-L[j]/2,L[j]/2))
        a,h,r=profile(j,u,t)
        edge=xyz(j,u,t);edge[:,1]=0
        m=band([0,0],.030,.012,73)[:,[0,2,1]]
        return asmesh([np.stack([edge,edge+[0,.001,0],m,m+[0,.001,0],edge])+[x,y,z]])
    def beads(self,name,pos,radii,field,owners):
        geo=self.drops[name]
        if len(pos)==0:
            geo.show(False);return
        pos=np.asarray(pos);rad=np.asarray(radii)
        if not hasattr(self,'sphere'):
            a,b=grid(np.linspace(-pi/2,pi/2,9),np.linspace(0,TAU,15))
            g=np.stack([np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)],-1)
            v,f=asmesh([g]);self.sphere=(v,f)
        v,f=self.sphere
        pos=np.ascontiguousarray(pos,dtype=np.float64)
        rad=np.ascontiguousarray(rad,dtype=np.float64)
        v=np.ascontiguousarray(v,dtype=np.float64)
        assert pos.shape==rad.shape==(len(pos),3) and np.all(rad>0)
        p=np.empty((len(pos)*len(v),3),np.float32);normal=np.empty_like(p)
        self.droplets(len(pos),len(v),v.ctypes.data,pos.ctypes.data,rad.ctypes.data,p.ctypes.data,normal.ctypes.data)
        faces=None
        if geo.face_count!=len(pos)*len(f):
            faces=(f[None]+np.arange(len(pos))[:,None,None]*len(v)).reshape(-1,4)
        geo.update(p,faces);geo.show(True)
        geo.mesh.GetNormalsAttr().Set(arr(normal))
        geo.mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        self.fields[name]=(pos,rad,np.array(field),np.array(owners))
    def update(self,b):
        self.b=b;self.fields={}
        self.update_rig(b)
        for i,p,geo in self.tools:geo.update(p+b.p[i])
        self.ring.update(self.peeler(b)[0])
        centers=[];sizes=[];temp=[];who=[]
        for j,geo in enumerate(self.living):
            pose=(*b.p[j],b.rot[j],b.peeled[(j-36)//8] if j>=36 else 0.)
            if getattr(geo,'material_pose',None)!=pose:
                geo.material_pose=pose
                geo.current=b.mesh(j)[0]
                geo.update(geo.current)
            p=geo.current
            w=b.film[j]
            if w<.002:continue
            # Surface beads and flattened rivulets move with actual material samples.
            pick,shape=self.wet_sites[j];n=len(pick)
            r=min(.00149,(w*1e-6/(4.19*n))**(1/3))
            centers.extend(p[pick]);sizes.extend(r*shape)
            temp.extend([b.wetT[j]]*n);who.extend([j]*n)
        self.beads('Film',centers,sizes,temp,who)
        centers=[];sizes=[];temp=[];who=[]
        for i,k in zip(*np.where(b.grit>.00015)):
            j=i if i<8 else (38+8*(i-8))
            h=(k+.45)/12
            if i<8:pt=self.grit_local[i,k]+b.p[j]
            else:pt=self.living[j].current[10*int(h*66)+5]
            r=.00093*(b.grit[i,k]/.004)**.333
            centers.append(pt);sizes.append([r*.85,r,r*.55]);temp.append(b.T[j,k]);who.append(j)
        self.beads('Grit',centers,sizes,temp,who)
        for name,source in [('Jets',b.air),('Runoff',b.runoff)]:
            d=source[source[:,:,6]>1.e-7]
            rad=(d[:,6]*1.e-6/9.6)**(1/3)
            self.beads(name,d[:,:3],rad[:,None]*[.74,.78,3.52],np.full(len(d),14.7 if name=='Jets' else b.wetT.mean()),[-1]*len(d))
        pool=np.where(b.pool>.001)[0]
        self.beads('Pool',[[X[k],YB,.934] for k in pool],[[.022*np.sqrt(b.pool[k]),.022*np.sqrt(b.pool[k]),.00051] for k in pool],[b.wetT.mean()]*len(pool),[-1]*len(pool))

# Optical frame is right, down and forward. Widths at the plane of interest are in metres.
VIEWS={
 'overview':((.776,-.004,.963),(-.22,-1.19,1.64),2.17),
 'raw':((.717,.400,.978),(-.21,-.31,.632),.644),
 'wash':((.642,.406,1.04),(-.246,-.54,.291),.52),
 'board':((.695,-.078,.965),(-.064,-.233,.78),.83),
 'trim':((.412,-.164,.968),(-.14,-.21,.229),.237),
 'carrot':((.565,-.085,.97),(.202,-.229,.427),.41),
 'peel':((.558,-.058,1.06),(.233,.187,.206),.312),
 'slicer':((.562,-.035,1.042),(-.309,.181,.144),.346),
 'section':((.558,.009,1.093),(.056,.253,.138),.265),
 'scrap':((1.179,-.29,.961),(.254,-.104,.543),.583),
 'guideA':((.508,-.078,.961),(-.012,-.035,.469),.436),
 'guideB':((.886,-.078,.961),(.015,-.035,.469),.436),
 'drop':((.874,-.386,.984),(.086,-.32,.459),.546),
 'paired':((.696,-.438,.964),(.028,-.12,.779),.802),
 'service':((.81,-.36,.963),(.143,-.38,1.048),1.155),
 'detail':((.861,-.469,.963),(-.046,-.247,.222),.386)
}
class Lens:
    def __init__(self,s):
        self.cam=UsdGeom.Camera.Define(s,'/World/KitLens')
        self.cam.CreateHorizontalApertureAttr(36.0)
        self.cam.CreateVerticalApertureAttr(20.25)
        self.cam.CreateClippingRangeAttr(Gf.Vec2f(.008,25.))
        self.op=self.cam.AddTransformOp()
        self.set('overview')
    def set(self,key):
        aim,rel,width=VIEWS[key];aim=np.array(aim);eye=aim+rel
        distance=np.linalg.norm(rel)
        self.cam.CreateFocalLengthAttr(float(36*distance/width))
        self.op.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*aim),Gf.Vec3d(0,0,1)).GetInverse())
        m=np.array(self.cam.ComputeLocalToWorldTransform(0))
        self.pose=m[:3,:3].T*[1,-1,-1]
        self.eye=m[3,:3]
        self.fx=W*self.cam.GetFocalLengthAttr().Get()/self.cam.GetHorizontalApertureAttr().Get()
        self.key=key
