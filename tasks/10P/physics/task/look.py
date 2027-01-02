"""Session-only USD geometry for kitchen_10. SI dimensions, oriented cross-section grids."""
from .model import *
from .jet import N as N_RAYS, profile
from .produce import grid,add,xyz,ell,R,rgb,grain,pi,sin,cos
from pxr import Gf,UsdGeom,UsdShade,Vt,Sdf,UsdLux
import cv2
from pathlib import Path
cv2.setNumThreads(1)
STEEL=[.52,.545,.58]
BLACK=[.026,.035,.04]
TEAL=[.016,.23,.224]
BRICK=[.66,.205,.071]
SHELL=[.695,.775,.741]
LIGHT=[.357,.86,.712]
WHITE=[.89,.91,.905]
def v3(p):return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(p,dtype=np.float32))
def slab(P,key,center,size,c,r=.36,m=0,bevel=.001,rad=None,B=np.eye(3),wood=False):
    w,h,z=A(size)*.5
    b=min(bevel,w*.45,h*.45,z*.49)
    rad=min(rad or 2*b,w*.94,h*.94)
    u=np.linspace(0,pi/2,9)[None,:]
    seq=[(rad*.99,-z),(b,-z),(.25*b,-z+.29*b),(0,-z+b),(0,z-b),(.25*b,z-.29*b),(b,z),(rad*.99,z)]
    strips=[]
    for inset,height in seq:
        arc=[]
        for i in range(4):
            a=u+i*pi/2
            x=(w-rad)*(1 if i in (0,3) else -1)
            y=(h-rad)*(1 if i in (0,1) else -1)
            arc.append(xyz(x+(rad-inset)*cos(a),y+(rad-inset)*sin(a),height)[0])
        row=np.vstack(arc)
        strips.append(np.vstack([row,row[0]]))
    pat=A(strips)
    add(P,key,pat@B.T+center,c,r,m)
    for sign in [-1,1]:
        u,v=grid(240,241) if wood and sign==1 else grid(2,2)
        pat=xyz((u*2-1)*(w-rad*.988),(v*2-1)*(h-rad*.988),sign*z)
        color=c
        if wood:
            u=pat[:,:,0]
            v=pat[:,:,1]
            a=v*186+.5*sin(27*u+v*8.5)
            color=rgb(c,.86+.068*sin(a)+.071*sin(3*a+sin(sin(32*u)))+.068*grain(u*100,v*100,a)+.088*sin(np.floor((v+.29)*28)*6.95))
        add(P,key,pat@B.T+center,color,r,m)
def loop(P,key,w,h,z,c,thick=.002,depth=.002,rad=.012,offset=(0,0)):
    seq=[]
    for d,zz in [(0,-depth),(thick,-depth),(thick,0),(0,0),(0,-depth)]:
        row=[]
        for i in range(4):
            a=np.linspace(0,pi/2,10)+i*pi/2
            x=(w/2-rad)*(1 if i in (0,3) else -1)
            y=(h/2-rad)*(1 if i in (0,1) else -1)
            row.extend(xyz(x+(rad-d)*cos(a)+offset[0],y+(rad-d)*sin(a)+offset[1],z+zz))
        seq.append(row+[row[0]])
    add(P,key,A(seq),c,.27)
def rod(P,key,pos,r,h,c,B=np.eye(3),m=.65):
    u,v=grid(8,49)
    t=2*pi*u
    s=A([.001,.91,.997,1,1,.997,.91,.001])[:,None]
    z=(A([0,0,.022,.042,.958,.978,1,1])[:,None]-.5)*h
    add(P,key,xyz(r*s*cos(t),r*s*sin(t),z)@B.T+pos,c,.24,m)
def static(P):
    slab(P,'beech',[.62,-2.95,.925],[.49,.58,.020],[.647,.398,.186],.45,0,.003,.017,wood=True)
    loop(P,'juiceGroove',.469,.559,.9351,[.301,.151,.051],.002,.00022,.018,(.62,-2.95))
    for j,mark in enumerate(MARK):
        color=(TEAL,BRICK)[j]
        slab(P,'crisper',mark+[.031,0,-.002],[.39,.281,.004],[.377,.425,.436],rad=.01)
        loop(P,'shelfMark',.278,.229,mark[2]+.00016,color,.006,.00036,.014,mark[:2])
        for n in range(j+1):slab(P,'shelfMark',mark+[-.149,n*.047,.00025],[.01,.038,.0006],color)
        s=PAD[j]
        slab(P,'balance',s+[0,-.025,-.022],[.286,.279,.024],BLACK,.32,.16,.005,.017)
        slab(P,'readout',s+[0,-.138,-.009],[.142,.043,.003],[.039,.083,.078],.24,.03,.001,.006)
        rod(P,'zero',s+[.097,-.137,-.008],.013,.003,color,m=.17)
        for x in [-.103,.103]:
            for y in [-.067,.067]:rod(P,'foot',s+[x,y,-.013],.014,.009,STEEL)
def instruments(t):
    parts={}
    P=parts['fixed']=[]
    static(P)
    for j,color in enumerate((TEAL,BRICK)):
        P=parts['pan'+str(j)]=[]
        slab(P,'steel',[0,0,-.004],[.272,.216,.008],STEEL,.28,.69,.002,.012)
        P=parts['box'+str(j)]=[]
        slab(P,'floor',[0,0,.002],[.25,.202,.004],SHELL,rad=.012)
        loop(P,'walls',.250,.202,TRAY,SHELL,.004,.052,.012)
        loop(P,'rim',.253,.205,TRAY,color,.005,.004,.014)
        slab(P,'divider',[-.031,0,.028],[.004,.194,.048],SHELL)
        for d in [-1,1]:
            slab(P,'index',[d*.125,0,.036],[.003,.04,.019],color)
        P=parts['lid'+str(j)]=[]
        slab(P,'lid',[0,0,.005],[.256,.208,.006],WHITE,.27,.0,.002,.014)
        loop(P,'lip',.257,.209,.008,color,.007,.006,.014)
        loop(P,'ridge',.226,.179,.0095,SHELL,.002,.0015,.012)
        for k in range(j+1):slab(P,'mark',[-.081+k*.014,0,.0084],[.007,.043,.001],color)
        P=parts['seal'+str(j)]=[]
        loop(P,'gasket',.251,.203,.002,color,.004,.0035,.013)
    for i,n in enumerate(TOOL):
        P=parts[n]=[]
        z=[.052,.102][i]
        w=[.162,.102][i]
        if i==0:
            for a in t.groups[0][:-1]:
                x=a['cuts'][1]
                slab(P,'blade',[x,0,z*.508],[.00081,.05,z*.984],STEEL,.24,.91)
                add(P,'edge',A([[[x-.000405,y,.001] for y in (-.025,.025)],[[x,y,0] for y in (-.025,.025)],[[x+.000405,y,.001] for y in (-.025,.025)]]),WHITE,.17,.83)
        else:
            u,v=grid(3,81)
            for r in [.00975,.01025]:
                add(P,'tube',xyz(r*cos(2*pi*u),r*sin(2*pi*u),z*v),STEEL,.22,.82)
            for k in range(6):
                B=R('z',k*pi/3)
                slab(P,'radial',B@[.024,0,z/2],[.028,.00053,z],STEEL,.17,.86,B=B)
        for d in (-1,1):
            slab(P,'guide',[d*(w*.5-.005),0,z*.5],[.004,.022,z],STEEL,.29,.68)
        slab(P,'bridge',[0,0,z+.004],[w,.042,.008],BLACK,.29,.13,.002,.009)
        for d in [-1,1]:rod(P,'pin',[d*.039,0,z+.019],.004,.029,STEEL)
        rod(P,'handle',[0,0,z+.035],.012,.113,[.16,.057,.019],R('y',pi/2),.08)
        for d in [-1,1]:rod(P,'ferrule',[d*.051,0,z+.035],.0123,.006,STEEL,R('y',pi/2))
    return parts


class Geometry(list):
    pose=None
    matrix=None

class Finish:
 def __init__(self,stage,out):
    self.s=stage
    self.file=(out/'albedo.png').resolve()
    self.canvas=np.zeros((4096,4096,3),np.uint8)
    self.xy=[0,0,0]
    self.mats={}
 def uv(self,patch):
    h,w=patch.p.shape[:2]
    x,y,bottom=self.xy
    if x+w+4>4096:x=0;y=bottom
    assert y+h+4<=4096
    self.canvas[y:y+h+4,x:x+w+4]=np.pad(np.rint(patch.color**(1/2.2)*255).astype(np.uint8),((2,2),(2,2),(0,0)),mode='edge')
    self.xy=[x+w+4,y,max(bottom,y+h+4)]
    v,u=np.indices((h,w))
    return np.stack([(u+x+2.5)/4096,1-(v+y+2.5)/4096],-1).reshape(-1,2)
 def material(self,q,m,a,color=None):
    key=(q,m,a,str(color))
    if key in self.mats:return self.mats[key]
    path='/Prep/Mat/m'+str(len(self.mats))
    mat=UsdShade.Material.Define(self.s,path)
    self.mats[key]=mat
    types=Sdf.ValueTypeNames
    sh=UsdShade.Shader.Define(self.s,path+'/shader')
    sh.CreateIdAttr('UsdPreviewSurface')
    if color is None:
        uv=UsdShade.Shader.Define(self.s,path+'/uv')
        uv.CreateIdAttr('UsdPrimvarReader_float2')
        uv.CreateInput('varname',types.Token).Set('st')
        tex=UsdShade.Shader.Define(self.s,path+'/map')
        tex.CreateIdAttr('UsdUVTexture')
        tex.CreateInput('file',types.Asset).Set(Sdf.AssetPath(str(self.file)))
        tex.CreateInput('sourceColorSpace',types.Token).Set('sRGB')
        tex.CreateInput('st',types.Float2).ConnectToSource(uv.CreateOutput('result',types.Float2))
        sh.CreateInput('diffuseColor',types.Color3f).ConnectToSource(tex.CreateOutput('rgb',types.Float3))
    else:sh.CreateInput('diffuseColor',types.Color3f).Set(Gf.Vec3f(*color))
    sh.CreateInput('roughness',types.Float).Set(q)
    sh.CreateInput('metallic',types.Float).Set(m)
    if a<1:sh.CreateInput('opacity',types.Float).Set(a)
    mat.CreateSurfaceOutput().ConnectToSource(sh.CreateOutput('surface',types.Token))
    return mat
 def build(self,key,patches,color=None):
    soup={}
    for p in patches:soup.setdefault((p.name,p.rough,p.metal,p.alpha),[]).append(p)
    ret=Geometry()
    root=UsdGeom.Xform.Define(self.s,'/Prep/'+key)
    ret.op=root.AddTransformOp()
    ret.visibility=root.GetVisibilityAttr()
    ret.hidden=False
    for (part,q,m,a),group in soup.items():
        path='/Prep/'+key+'/'+part
        mesh=UsdGeom.Mesh.Define(self.s,path)
        points=[];uv=[];ind=[];idx=0
        for p in group:
            h,w=p.p.shape[:2]
            ii=np.arange(w*h).reshape(h,w)[:-1,:-1].ravel()+idx
            ind.append(np.stack([ii,ii+1,ii+w+1,ii+w],-1))
            points.append(p.p.reshape(-1,3))
            if color is None:uv.append(self.uv(p))
            idx+=w*h
        geom=np.vstack(points)
        faces=np.vstack(ind)
        mesh.CreatePointsAttr(v3(geom))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces),4,np.int32)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel().astype(np.int32)))
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateSubdivisionSchemeAttr('none')
        if uv:
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'vertex').Set(Vt.Vec2fArray.FromNumpy(np.vstack(uv).astype('f')))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(self.material(q,m,a,color))
        ret.append((mesh,geom))
    return ret
 def save(self):
    assert cv2.imwrite(str(self.file),self.canvas[:,:,::-1])
    self.canvas=None

def position(geo,p,mat=np.eye(3),attached=None):
    # Compare against the last *published* values. Never use a tolerance or
    # a solver array view that will mutate in place on the next substep.
    pose=(p.tobytes(),mat.tobytes())
    if pose!=geo.pose:
        geo.matrix=Gf.Matrix4d(Gf.Matrix3d(*map(float,mat.T.ravel())),Gf.Vec3d(*map(float,p)))
        geo.op.Set(geo.matrix)
        geo.pose=pose
    if attached is not None and attached.pose!=pose:
        attached.op.Set(geo.matrix)
        attached.pose=pose
def visible(geo,flag):
    if geo.hidden==bool(flag):
        geo.visibility.Set('inherited' if flag else 'invisible')
        geo.hidden=not bool(flag)
def screen(f,j):
    # local seven-segment LCD readout. Decimal is fixed before the last column.
    digits=[]
    for i in range(4):
        x=PAD[j]+[(i-1.5)*.023,-.137,-.007]
        for k,(u,v) in enumerate([(0,1),(1,.5),(1,-.5),(0,-1),(-1,-.5),(-1,.5),(0,0)]):
            a=[]; size=[.011,.0025,.00065] if not u else [.0025,.011,.00065]
            slab(a,'segment',x+[.006*u,.012*v,0],size,LIGHT)
            digits.append(f.build(f'display{j}_s{i}_{k}',a,LIGHT))
    a=[]
    rod(a,'decimal',x+[-.012,-.012,0],.0014,.0007,LIGHT,m=0.)
    f.build('dot'+str(j),a,LIGHT)
    return digits

class Scene:
 def __init__(self,s,t,folder):
    self.s=s
    for name in ['ColdStock0','FillStream']:
        p=s.GetPrimAtPath('/World/'+name)
        if p:p.SetActive(False)
    f=Finish(s,folder)
    parts=instruments(t)
    self.skin={}
    self.film={}
    for i,a in enumerate(t.food):
        parts[a['name']]=a['parts']
        # attached droplets follow peaks of the skin's material surface
        surface=a['parts'][0].p
        gen=np.random.default_rng(409+i)
        anchors=surface[gen.integers(2,len(surface)-2,12),gen.integers(0,surface.shape[1],12)]
        pa=[]
        for row in anchors:add(pa,'dew',ell(row,gen.uniform(.00037,.00083),n=8),[.65,.86,.88],.09,0,.36)
        self.film[i]=f.build('film_'+a['name'],pa)
    for name,P in parts.items():self.skin[name]=f.build(name,P)
    self.display=[screen(f,j) for j in range(2)]
    self.digits=[None,None]
    P=[]
    u,v=grid(47,24)
    add(P,'water',xyz(.004*cos(2*pi*u),.004*sin(2*pi*u),v),[.48,.73,.77],.09,0,.51)
    self.stream=f.build('jet',P)
    P=[]
    for i in range(48):add(P,'splash',ell([0,0,0],.0016,n=8),[.67,.84,.89],.08,0,.51)
    self.drops=f.build('drops',P)
    self.jet_points=self.stream[0][0].GetPointsAttr()
    self.drop_points=self.drops[0][0].GetPointsAttr()
    self.jet_base=self.stream[0][1].reshape(47,24,3)
    self.jet_u=self.jet_base[:,:,2]
    self.drop_index=np.arange(48)
    phase=self.drop_index*2.4
    self.drop_dir=cos(phase),sin(phase)
    self.drop_scale=.045*(.98+.27*sin(3.2*self.drop_index))
    f.save()
    for i,z in enumerate([1.036,.772]):
        lt=UsdLux.RectLight.Define(s,'/Prep/ColdLight'+str(i))
        lt.CreateWidthAttr(.213);lt.CreateHeightAttr(.075)
        lt.CreateIntensityAttr(1100.)
        lt.CreateColorAttr((.84,.94,1))
        lt.AddTranslateOp().Set((3.039,-3.042,z))
    self.publish(t)
 def publish(self,t,camera=None):
    p=t.pos()
    water=self.liquid(t,p) if t.flow>0. else None
    # One notification, including camera, droplets and the deforming jet.
    # Never query composed USD until the entire change block has closed.
    with Sdf.ChangeBlock():
        if camera is not None:camera()
        self.rigid(t,p)
        visible(self.drops,water is not None)
        visible(self.stream,water is not None)
        if water is not None:
            self.jet_points.Set(water[0])
            self.drop_points.Set(water[1])
    self.jet_contact=None
    if water is not None:
        self.jet_contact=water[2]
        self.jet_contact['usd_edge_m']=np.asarray(self.jet_points.Get())[-24:-1].tolist()
 def rigid(self,t,p):
    for i,n in enumerate(t.order):
        film=None
        if i<30:
            wet=t.wet[i]>.001
            visible(self.film[i],wet)
            if wet:film=self.film[i]
        position(self.skin[n],p[i],t.matrix(n),film)
    reading=t.reading()
    for j in range(2):
        position(self.skin['pan'+str(j)],PAD[j]+[0,0,t.d.qpos[t.panQ[j]]])
        squash=max(.18,1.-t.compression[j]/.0035)
        position(self.skin['seal'+str(j)],p[32+j]+[0,0,.002*(1-squash)],np.diag([1,1,squash]))
        grams=t.net[j] if t.net[j] else reading[j]
        chars=f'{min(9999,max(0,int(round(grams*10)))):04d}'
        if self.digits[j]==chars:continue
        self.digits[j]=chars
        for k,geo in enumerate(self.display[j]):
            on=['abcdef','bc','abdeg','abcdg','bcfg','acdfg','acdefg','abc','abcdefg','abcdfg'][int(chars[k//7])]
            visible(geo,'abcdefg'[k%7] in on)
 def liquid(self,t,p):
    # Recast at this exposure. Only the undeformed mesh and angular basis
    # are invariant, never the traced contact, wetness or splash position.
    points,owner=t.jet.trace(t,p,rim=True)
    rim=points[N_RAYS:]
    edge=np.vstack((rim,rim[0]))
    pt=self.jet_base.copy()
    u=self.jet_u
    pt[:,:,:2]*=profile(t.flow,t.d.time,u)[:,:,None]/.004
    pt[:,:,2]=u*(edge[:,2]-HOTIP[2])
    pt+=HOTIP
    pt[-1]=edge
    contact=dict(axis_and_disk_m=points[:N_RAYS].tolist(),actor=owner[:N_RAYS].tolist(),
                 rim_actor=owner[N_RAYS:].tolist(),rim_m=rim.tolist())
    pts=self.drops[0][1].copy().reshape(48,-1,3)
    i=self.drop_index
    s=(i*.037+t.d.time*3.15)%1
    r=s*self.drop_scale
    dx,dy=self.drop_dir
    src=points[i%N_RAYS]
    pts+=(src+xyz(dx*r,dy*r,.017*s*(1-s)*4-.138*s**2))[:,None,:]
    return v3(pt.reshape(-1,3)),v3(pts.reshape(-1,3)),contact
