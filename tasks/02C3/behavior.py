"""Contact-only robot bridge for 02C3 cakes105. No Guide, recipe, actions or playback."""
from __future__ import annotations

import ast
from collections import defaultdict
from functools import lru_cache
import ctypes
import importlib
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom as G, UsdLux, UsdPhysics as P, UsdShade as S
from scipy.spatial.transform import Rotation

STATION=([0.,-1.22,0.],math.pi/2)
FREE={'valve0','valve1'}
DELTA=np.array([1.30,-.25,0.])
BASE='/World/Batch/'
CUTS=tuple('cod'+str(i) for i in range(3))
ROOTS=tuple('piece'+str(i) for i in range(4))
TOOL=('fork','blade','press','turner')
X=np.array([1.,0.,0.])
Z=np.array([0.,0.,1.])
DARK=(.028,.047,.045)
STEEL=(.43,.47,.49)
WARM=(.90,.82,.65)

@lru_cache(maxsize=4096)
def _roles(u,v):
    # Only path-dependent facts. No contact, pressure, history or poses cached.
    ru,rv=u.startswith('robot_'),v.startswith('robot_')
    tu,tv=u in TOOL,v in TOOL
    return ('|'.join(sorted((u,v))),tu or tv,ru or tu,rv or tv,ru,rv)


def _selected(payload,root):
    folder=Path(payload).resolve()/'task'
    lib=ModuleType('_fishcake_'+str(id(folder)))
    lib.__path__=[str(folder)]
    lib.__package__=lib.__name__
    sys.modules[lib.__name__]=lib
    def module(name):
        return importlib.import_module('.'+name,lib.__name__)
    m=module('model')
    # All named preparations on the wheelless trolley move together at reset.
    for key in ('SAUCE','COLD','DRAIN','BOARD','EGG','CRUMB','LID'):
        setattr(m,key,getattr(m,key)+DELTA)
    for name in ('geometry','surface','contact','seasoning','fold','vessel','water'):
        module(name)
    lathe=lib.surface.lathe
    @lru_cache(maxsize=32)
    def profile_vertices(n,shape,dtype,encoded):
        return lathe(np.frombuffer(encoded,dtype=dtype).reshape(shape),n)
    def cached_lathe(rz,n=96):
        # water.well scales its vertices in place. Never return the cache's
        # vertex buffer to a caller. The original grid is already shared.
        profile=np.asarray(rz)
        if profile.dtype.hasobject:return lathe(rz,n)
        vertices,faces=profile_vertices(n,profile.shape,profile.dtype,profile.tobytes())
        return vertices.copy(),faces
    lib.surface.lathe=cached_lathe
    dest=Path(tempfile.mkdtemp(prefix='cakes_mesh_',dir=root))
    if sys.platform=='darwin':
        binary=dest/'mesh.dylib'
        subprocess.run(['clang++','-std=c++17','-dynamiclib','-O3','-ffp-contract=off',
                        '-fmodules-cache-path='+str(dest),str(folder/'mesh.cpp'),'-o',str(binary)],
                        check=True,cwd=dest,env=dict(os.environ,TMPDIR=str(dest)))
        # Load the identical ctypes signatures without calling the Linux compiler.
        g=lib.geometry
        node=next(a for a in ast.parse((folder/'geometry.py').read_text()).body
                  if isinstance(a,ast.FunctionDef) and a.name=='init_library')
        node.body=node.body[:1]+node.body[next(j for j,n in enumerate(node.body)
                 if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Tuple)):]
        g.lib=ctypes.CDLL(str(binary))
        exec(compile(ast.Module([node],[]),str(folder/'geometry.py'),'exec'),vars(g))
        g.init_library(dest)
    else:
        lib.geometry.init_library(dest)
    # Retain the selected material equations. Use real supports instead of
    # predefined quadrant centres, and require cod for both covered clocks.
    file=folder/'model.py'
    tree=ast.parse(file.read_bytes(),str(file))
    batch=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Batch')
    functions=[n for n in batch.body if isinstance(n,ast.FunctionDef) and n.name in ('heat','fry')]
    edits={
        "on":"self.contact_face[i] and abs(co)>.95",
        "on_plate":"self.chilled[i]",
        "contact":"self.wet_pan and self.poaching[i] and self.fluid>100",
        "here":"self.in_pot[p.i]",
        "lid":"self.covered"
    }
    count=0
    for fn in functions:
        for node in ast.walk(fn):
            if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
                key=node.targets[0].id
                if key in edits:
                    node.value=ast.parse(edits[key],mode='eval').body
                    count+=1
    if count!=len(edits):raise ValueError('unexpected heat equations')
    env=dict(vars(m))
    exec(compile(ast.fix_missing_locations(ast.Module(functions,[])),str(file),'exec'),env)
    # These are the passive calibration methods, without inheriting any guide.
    lib.Reactor=type('Material',(m.Batch,),dict(
        heat=env['heat'],fry=env['fry'],init_season=lib.seasoning.Season.init_season,
        season_at=lib.seasoning.Season.season_at,separation=lib.contact.Contacts.separation,
        deposit=lib.contact.Contacts.deposit))
    # With free hand motion a flake can leave the central bed. Keep it
    # in the original settling and heat solve at the pot bottom and block
    # cutting it into a serving while any centre has lost starch support.
    source=folder/'fold.py'
    old=next(z for z in ast.parse(source.read_bytes()).body if isinstance(z,ast.ClassDef) and z.name=='Muscle')
    settle=next(n for n in old.body if isinstance(n,ast.FunctionDef) and n.name=='settle')
    guard=next(n for n in settle.body if isinstance(n,ast.If) and isinstance(n.body[0],ast.Raise))
    guard.body=ast.parse('self.unseated=np.flatnonzero(self.top<.010)').body
    scope=dict(vars(lib.fold))
    exec(compile(ast.fix_missing_locations(ast.Module([settle],[])),str(source),'exec'),scope)
    lib.Flakes=type('SupportedFlakes',(lib.fold.Muscle,),{'settle':scope['settle']})
    path=folder/'evidence.py'
    sound=next(n for n in ast.parse(path.read_bytes()).body if isinstance(n,ast.ClassDef) and n.name=='Sound')
    # The trolley now extends beyond x=1. The original decay branch
    # needs the same bounded stereo pan already used by Sound.tick.
    advance=next(n for n in sound.body if getattr(n,'name','')=='advance')
    for n in ast.walk(advance):
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='sqrt':
            n.args[0]=ast.parse('A(1-np.clip(c.d.p[0]/.84,-.94,.94),1+np.clip(c.d.p[0]/.84,-.94,.94))',mode='eval').body
    exec(compile(ast.fix_missing_locations(ast.Module([sound],[])),str(path),'exec'),env)
    lib.Sound=env['Sound']
    return lib


def _mat(s,name,rgb,metal=0.,rough=.43):
    path='/World/BatchLooks/'+name
    mat=S.Material.Define(s,path)
    sh=S.Shader.Define(s,path+'/pbr')
    sh.CreateIdAttr('UsdPreviewSurface')
    from pxr import Sdf
    sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(metal)
    sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(rough)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
    return mat


# Each of these vessels has a plain opaque wall and the stock is depicted
# as a filled cylinder. Identical ingredients carry identical artwork.
_PRINT={
    "mayonnaise":"MAYO","shallot":"SHALLOT","bay_leaf":"BAY LEAF","milk":"MILK",
    "mash_parsley":"PARSLEY","chives":"CHIVES","egg":"EGG","flour":"FLOUR",
    "breadcrumbs":"BREADCRUMBS","poach_water":"WATER","potato_water":"WATER",
    "capers":"CAPERS","horseradish":"HORSERADISH","dijon_mustard":"DIJON",
    "sauce_parsley":"PARSLEY","lemon_zest":"LEMON ZEST","sunflower_oil":"OIL",
    "salt":"SALT","black_pepper":"PEPPER"}
_CELLS=tuple(sorted(set(_PRINT.values())))

def _paper(s):
    atlas=Path(__file__).resolve().with_name("ingredients.png")
    if not atlas.is_file():raise FileNotFoundError(atlas)
    mat=_mat(s,'StockPaper',(.91,.85,.73),rough=.69)
    base=str(mat.GetPath())
    uv=S.Shader.Define(s,base+'/Coordinates')
    uv.CreateIdAttr('UsdPrimvarReader_float2')
    uv.CreateInput('varname',Sdf.ValueTypeNames.String).Set('st')
    uv.CreateOutput('result',Sdf.ValueTypeNames.Float2)
    ink=S.Shader.Define(s,base+'/Print')
    ink.CreateIdAttr('UsdUVTexture')
    ink.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(atlas)))
    ink.CreateInput('wrapS',Sdf.ValueTypeNames.Token).Set('clamp')
    ink.CreateInput('wrapT',Sdf.ValueTypeNames.Token).Set('clamp')
    ink.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB')
    ink.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(),'result')
    ink.CreateOutput('rgb',Sdf.ValueTypeNames.Float3)
    S.Shader.Get(s,base+'/pbr').GetInput('diffuseColor').ConnectToSource(ink.ConnectableAPI(),'rgb')
    return mat

def _wrap(s,key,k,r,h,mat):
    # The station has 18 flat side panels per vessel. The matte sleeve spans
    # eight adjacent panels with the name printed on both approach faces.
    # All coordinates are fixed to the body, independent of the camera.
    from pxr import Vt
    cell=_CELLS.index(_PRINT[k])
    col,row=cell%4,cell//4
    interval=math.tau/18
    high=h-.0018
    low=max(.004,high-1.22*r)
    wall=r+.0018
    slope=math.tan(interval/2)
    pts=[];uv=[]
    def edge(j,sign,z,outer):
        a=j*interval
        x=wall+.00014 if outer else wall
        y=sign*(x*slope if outer else r*.18-.00001)
        return (x*math.cos(a)-y*math.sin(a),x*math.sin(a)+y*math.cos(a),z)
    def quad(points,st=None):
        pts.extend(points)
        if st is None:st=[(.015,.015)]*4
        uv.extend([((col+u)/4.,(7-row+v)/8.)for u,v in st])
    widths=.5+.5*np.sin(interval*np.arange(-2,3))/math.sin(2*interval)
    for j in range(8,16):
        k0=(j-8)%4
        a,b=widths[k0:k0+2]
        face=[(d,z)for d,z in ((-1,low),(1,low),(1,high),(-1,high))]
        p=[edge(j,d,z,True)for d,z in face]
        q=[edge(j,d,z,False)for d,z in face]
        quad(p,[(a,0.),(b,0.),(b,1.),(a,1.)])
        quad([q[0],q[1],p[1],p[0]])
        quad([p[3],p[2],q[2],q[3]])
        if j==8:quad([p[0],p[3],q[3],q[0]])
        if j==15:quad([q[1],q[2],p[2],p[1]])
    label=G.Mesh.Define(s,BASE+key+'/Paper')
    label.CreateSubdivisionSchemeAttr('none')
    label.CreateDoubleSidedAttr(True)
    label.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(pts,'f')))
    label.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(len(pts),dtype='i')))
    label.CreateFaceVertexCountsAttr([4]*(len(pts)//4))
    label.CreateExtentAttr(G.PointBased.ComputeExtent(label.GetPointsAttr().Get()))
    st=G.PrimvarsAPI(label).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,G.Tokens.vertex)
    st.Set(Vt.Vec2fArray.FromNumpy(np.asarray(uv,'f')))
    S.MaterialBindingAPI.Apply(label.GetPrim()).Bind(mat)


def _plain(obj):
    t=type(obj)
    if t is float or t is int or t is str or t is bool or obj is None:return obj
    if isinstance(obj,np.ndarray):return obj.tolist()
    if isinstance(obj,np.generic):return obj.item()
    if isinstance(obj,dict):return {key:_plain(v) for key,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [_plain(v) for v in obj]
    return obj


def world(R,p):
    M=np.eye(4)
    M[:3,:3]=R.T
    M[3,:3]=p
    return Gf.Matrix4d(*M.ravel().tolist())


def _bunches(lib):
    """Batch the same four live sprigs with the selected seeded leaf grids.

    Folded cress and lemon are separate surfaces. A single cress calculation
    depends on the current side position and the integrated flex vector.
    It is repeated whenever either input changes. The selected tubes routine
    keeps all tangent, normal, radius and cross-section operations.
    """
    grid=lib.surface.grid
    data=[lib.cress.plant(i,grid) for i in range(4)]
    spans,factors,leaves,offset,t2=[np.stack(field) for field in list(zip(*data))[:5]]
    fingers=np.array([9,14,19,22])
    previous=None
    result=None
    def update(c):
        origin=c.side.p-.014*Z
        flex=factors[:,:,None]*c.sprig
        def bound(v):
            v[...,1]=np.maximum(-.011,v[...,1])
            v[...,2]=np.maximum(.00022,v[...,2])
            return v
        spine=bound(spans+t2[:,None,:,:]*flex[:,:,None,:])
        starts=spine[:,:,fingers,None,None,:]
        pts=starts+leaves+flex[:,:,None,None,None,:]*offset[:,None,None,:,:,:]
        for ax,mid,span in [(0,0.,.041),(1,.006,.0195)]:
            d=pts[...,ax]-starts[...,ax]
            room=np.maximum(.002,span+np.sign(d)*(mid-starts[...,ax]))
            pts[...,ax]=starts[...,ax]+room*np.tanh(d/room)
        pts=bound(pts)+origin
        tubes=lib.cress.tubes
        stems=np.concatenate((tubes(spine+origin,.00056).reshape(4,4,-1,3),
                              tubes(pts[:,:,:,:14,7],.000166).reshape(4,4,-1,3)),axis=2)
        return [((pts[i].reshape(-1,3),data[i][5]),
                 (stems[i].reshape(-1,3),data[i][6])) for i in range(4)]
    def prepare(snapshot):
        def smooth(pair):
            pts,faces=pair
            pts=np.ascontiguousarray(pts,dtype=np.float32)
            return (pts,faces,*lib.geometry.stats(pts,faces,True))
        return [(smooth(x),smooth(y)) for x,y in update(snapshot)]
    def launch(c,pool):
        if group.pending is not None:raise RuntimeError("unfinished cress")
        key=(c.side.p.tobytes(),c.sprig.tobytes())
        if previous==key:return
        from types import SimpleNamespace as S
        snapshot=S(side=S(p=c.side.p.copy()),sprig=c.sprig.copy())
        snapshot.side.p.flags.writeable=snapshot.sprig.flags.writeable=False
        group.pending=(key,pool.submit(prepare,snapshot))
    def drain():
        nonlocal previous,result
        if group.pending is None:return
        key,work=group.pending
        group.pending=None
        result=work.result()
        previous=key
    def group(c,i,grid,combine):
        nonlocal previous,result
        key=(c.side.p.tobytes(),c.sprig.tobytes())
        if key!=previous:
            result=update(c)
            previous=key
        return result[i]
    group.pending=None
    group.launch=launch
    group.drain=drain
    return group


class Scene:
    def __init__(self,adapter,native):
        self.a=adapter
        self.stage=s=adapter.host.stage
        self.native=native
        self.materials={}
        self.bodies={}
        self.rigid={}
        self.colliders={}
        self.mass={}
        self.fills={}
        self.radius={}
        self.visual_ops={}
        if G.GetStageUpAxis(s)!='Z' or G.GetStageMetersPerUnit(s)!=1.:
            raise ValueError('expected metres and Z-up')
        if s.GetPrimAtPath('/World/Guide') or s.GetPrimAtPath('/World/Cook'):
            raise ValueError('start from bare kitchen_02')
        if len([p for p in s.Traverse() if p.IsA(P.Scene)])!=1:
            raise ValueError('expected one physics scene')
        for stem in ('Steamer','Lid','Oil','Trivet'):
            for j in range(2):
                p=s.GetPrimAtPath('/World/'+stem+str(j))
                if p:p.SetActive(False)
        for key in sorted(FREE):
            path='/World/'+key
            p=s.GetPrimAtPath(path)
            j=P.RevoluteJoint.Get(s,path+'/pivot')
            if not j or j.GetAxisAttr().Get()!='Z' or P.DriveAPI.Get(j.GetPrim(),'angular'):
                raise ValueError('unexpected hob control '+key)
            P.RigidBodyAPI(p).CreateKinematicEnabledAttr(False)
            j.CreateJointEnabledAttr(True)
            self.report(p)
            self.bodies[key]=path
        fill=UsdLux.RectLight.Define(s,'/World/FoldWorkLight')
        fill.CreateWidthAttr(.37)
        fill.CreateHeightAttr(.25)
        fill.CreateIntensityAttr(1170.)
        fill.CreateColorAttr(Gf.Vec3f(1.,.961,.91))
        fill.AddTranslateOp().Set(Gf.Vec3d(.13,-.4,1.47))
        G.Xform.Define(s,'/World/Cook')
        G.Xform.Define(s,BASE[:-1])
        self.grip=S.Material.Define(s,'/World/BatchLooks/Rubber')
        ph=P.MaterialAPI.Apply(self.grip.GetPrim())
        ph.CreateStaticFrictionAttr(1.22)
        ph.CreateDynamicFrictionAttr(.92)
        ph.CreateRestitutionAttr(.015)
        class Passive(adapter.lib.surface.Kitchen):
            def actuator(self,c):
                # No appearance-only carriage, lift jaws, or ideal feeds.
                if adapter.drops:
                    self.recording=None
                    for lot in sorted({q[0] for q in adapter.drops}):
                        xyz=np.stack([q[2] for q in adapter.drops if q[0]==lot])
                        self.put('drops_'+lot,adapter.lib.surface.scatter(xyz,(.003,.003,.004),17),
                                 (.748,.661,.39),adapter._source_C(lot),.24)
        # The selected package is private to this instance. Its mesh cache
        # and all persistent tags/visibility rules remain unchanged.
        self.cress_source=adapter.lib.cress.group
        adapter.lib.cress.group=_bunches(adapter.lib)
        self.view=Passive(s)
        self.fill_depth={}
        self.op_values={}
        for n in ('trolley','leg0','leg1','leg2','leg3'):
            self.view.mesh[n][0].AddTranslateOp().Set(Gf.Vec3d(*DELTA))
        self.stations()
        self.loose()
        if s.GetCompositionErrors():raise ValueError(str(s.GetCompositionErrors())[:512])

    def report(self,p):
        if self.native:
            from pxr import PhysxSchema as F
            F.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.)
            r=F.PhysxRigidBodyAPI.Apply(p)
            r.CreateSleepThresholdAttr(0.)
            r.CreateSolverPositionIterationCountAttr(12)
            r.CreateSolverVelocityIterationCountAttr(3)

    def base(self,key,p,g=None):
        path=BASE+key
        b=G.Xform.Define(self.stage,path)
        b.AddTranslateOp().Set(Gf.Vec3d(*map(float,p)))
        if g is not None:
            self.bodies[key]=path
            self.rigid[key]=P.RigidBodyAPI.Apply(b.GetPrim())
            self.rigid[key].CreateRigidBodyEnabledAttr(True)
            self.mass[key]=P.MassAPI.Apply(b.GetPrim()).CreateMassAttr(float(g*.001))
            self.report(b.GetPrim())

    def primitive(self,key,label,p,half,color=None,yaw=0.,collision=True):
        path=BASE+key+'/'+label
        if len(half)==2:
            g=G.Cylinder.Define(self.stage,path)
            g.CreateRadiusAttr(float(half[0]))
            g.CreateHeightAttr(float(2*half[1]))
            g.CreateAxisAttr('Z')
        else:
            g=G.Cube.Define(self.stage,path)
            g.CreateSizeAttr(2.)
        g.AddTranslateOp().Set(Gf.Vec3d(*map(float,p)))
        if yaw:g.AddRotateZOp().Set(float(math.degrees(yaw)))
        if len(half)==3:g.AddScaleOp().Set(Gf.Vec3f(*map(float,half)))
        if color is None:g.MakeInvisible()
        else:
            if color not in self.materials:
                metal=.85 if color==STEEL else .0
                self.materials[color]=_mat(self.stage,'dish'+str(len(self.materials)),color,metal)
            S.MaterialBindingAPI.Apply(g.GetPrim()).Bind(self.materials[color])
        if collision:
            p=g.GetPrim()
            self.colliders[key,label]=P.CollisionAPI.Apply(p).CreateCollisionEnabledAttr(True)
            S.MaterialBindingAPI.Apply(p).Bind(self.grip,materialPurpose='physics')
            if self.native:
                from pxr import PhysxSchema as F
                F.PhysxCollisionAPI.Apply(p).CreateContactOffsetAttr(.00085)
        return g

    def vessel(self,key,p,r,h,base=.006):
        self.base(key,p)
        self.primitive(key,'bottom',[0,0,-base/2],[r*.96,base/2])
        for j,t in enumerate(np.arange(24)*math.tau/24):
            xy=(r-.0022)*np.array([math.cos(t),math.sin(t)])
            self.primitive(key,f'lip{j}',[*xy,h/2],[.0024,r*.134,h/2],yaw=t)

    def stations(self):
        m=self.a.m
        self.base('cart',DELTA+[0.,-.94,.865])
        self.primitive('cart','top',[0,0,0],[.646,.305,.025])
        for i in range(4):
            self.primitive('cart','leg'+str(i),[.52*(2*(i%2)-1),.05+.26*(2*(i//2)-1),-.445],[.022,.022,.42])
        for key,p,h in [('raw',m.RAW,[.138,.102,.0085]),('root',m.ROOT,[.134,.109,.0085]),
                        ('board',m.BOARD,[.125,.125,.0095])]:
            self.base(key,p)
            self.primitive(key,'plane',[0,0,-h[2]],h)
        for i in range(4):
            for j,y in enumerate((-.011,.011)):
                self.primitive('root',f'saddle{i}_{j}',m.offset(i,.042)+[0,y,.00325],[.023,.004,.00325])
        for k,p,r,h in [('pan',m.PAN,.158,.048),('pot',m.POT,.118,.086),
                ('egg',m.EGG,.072,.018),('sheet',m.CRUMB,.079,.018),('cool',m.COLD,.112,.011),
                ('plate',m.PLATE,.166,.012),('loose',m.GREEN,.108,.009),('colander',m.DRAIN,.109,.064)]:
            self.vessel(k,p,r,h,.008 if k in ('pan','pot') else p[2]-.890)
        for k,p,r,ang in [('pan',m.PAN,.158,.86),('pot',m.POT,.118,-.83)]:
            for label,dist,h in [('sleeve',.041,[.012,.065,.007]),('handle',.125,[.017,.083,.014])]:
                self.primitive(k,label,[0,-r-dist,.033]@self.a.lib.surface.yaw(ang),h,yaw=-ang)
            # Fixed sink outlet with a spring-loaded service pad. Fluid moves
            # only during a physical press, even with the gas valve on.
            self.base('drain_'+k,p+[-.022,-r-.032,.002])
            self.primitive('drain_'+k,'button',[0,0,.006],[.012,.006],DARK)
            self.primitive('drain_'+k,'housing',[0.,0.,-.006],[.017,.006],STEEL)
            self.primitive('drain_'+k,'outlet',[0.,.020,-.004],[.009,.021,.004],STEEL)

    def loose(self):
        c,m=self.a.c,self.a.m
        for key,b in zip(CUTS,c.fish):
            self.base(key,b.p+Z*.0006,b.g)
            self.primitive(key,'tissue',[0.,0.,0.],[.0258,.075,.0115])
        self.roots=[]
        for name,p in zip(ROOTS,c.parts):
            self.base(name,p.b.p+Z*.0006,p.b.g)
            self.roots.append(self.primitive(name,'starch',[0,0,0],[.0268,p.b.h]))
        self.base('lid',c.lid.p,535)
        self.primitive('lid','glass',[0,0,-.0028],[.157,.0032])
        self.primitive('lid','knob',[0,0,.023],[.023,.023])
        self.base('reserve',m.SAUCE+Z*.0005,184)
        self.primitive('reserve','base',[0,0,-.005],[.051,.005])
        for j,t in enumerate(np.arange(20)*math.tau/20):
            self.primitive('reserve','wall'+str(j),[.050*math.cos(t),.050*math.sin(t),.016],[.002,.0081,.016],yaw=t)
        self.base('side',c.side.p+Z*.0005,c.side.g)
        self.primitive('side','bunch',[0,0,0],[.089,.021,.015])
        self.tools()
        self.cups()

    def tools(self):
        # Handles on weighted freestanding heads, including a separate blade.
        for key,x in zip(TOOL[:3],[-.607,-.557,-.502]):
            self.base(key,DELTA+[x,-1.079,.891],{'press':145,'fork':88,'blade':126}[key])
            if key=='press':
                self.primitive(key,'face',[0,0,.005],[.032,.005],DARK)
            elif key=='fork':
                for i in range(-2,3):
                    self.primitive(key,f'tine{i+2}',[.006*i,0,.015],[.0013,.004,.015],STEEL)
                self.primitive(key,'bridge',[0.,0.,.031],[.016,.005,.003],STEEL)
            else:
                self.primitive(key,'edge',[0,0,.022],[.001,.051,.022],STEEL)
            self.primitive(key,'shank',[0,0,.052],[.004,.042 if key=='press' else .022],STEEL)
            self.primitive(key,'grip',[0,0,.102],[.009,.038],DARK)

        self.base('turner',DELTA+[-.558,-1.184,.891],135.)
        for i in range(-3,4):
            self.primitive('turner','slot'+str(i+3),[i*.007,0,.0011],[.002,.048,.001],STEEL)
        self.primitive('turner','bridge',[0,-.046,.002],[.024,.004,.002],STEEL)
        self.primitive('turner','upright',[0,-.046,.032],[.004,.004,.030],STEEL)
        self.primitive('turner','grip',[0,-.046,.101],[.008,.039],DARK)

    def cups(self):
        m,c=self.a.m,self.a.c
        self.lots=[k for k in c.lots if k not in ('cod','potato','lemon_wedge','watercress')]
        if set(self.lots)!=set(_PRINT):raise RuntimeError('Unexpected stock vessels')
        paper=_paper(self.stage)
        colors=dict(mayonnaise=WARM,shallot=(.643,.285,.304),capers=(.121,.163,.048),
                    horseradish=(.751,.632,.404),dijon_mustard=(.563,.324,.069),
                    bay_leaf=(.093,.113,.033),sunflower_oil=(.876,.619,.146),
                    milk=(.973,.947,.861),egg=(.893,.454,.045),breadcrumbs=(.749,.461,.193),
                    lemon_zest=(.946,.716,.027),black_pepper=DARK,salt=(.86,.89,.94))
        for key in m.HERBS[1:]+['sauce_parsley']:colors[key]=(.046,.188,.036)
        for i,k in enumerate(sorted(self.lots,key=c.total,reverse=True)):
            big=i<6
            r=.052 if i==0 else .034 if big else .023
            rho=.42 if k=='breadcrumbs' else .75 if k=='flour' else 1.
            h=max(.034,c.total(k)/rho*1e-6/(math.pi*r*r)*1.18)
            p=DELTA+np.array([-.070+i*.115,-1.152,.891]) if big else DELTA+np.array([-.089+((i-6)%7)*.101,-.987-.067*((i-6)//7),.891])
            # The back row clears the board and colander.
            key='cup_'+k
            self.base(key,p,49+c.total(k))
            self.radius[k]=(r,h,rho)
            shell=(.162+.014*(i%5),.307,.324)
            self.primitive(key,'cup',[0,0,h/2],[r+.002,h/2])
            self.primitive(key,'foot',[0,0,.0015],[r+.002,.0015],shell,collision=False)
            for j,t in enumerate(np.arange(18)*math.tau/18):
                q=[r*math.cos(t),r*math.sin(t),h/2]
                self.primitive(key,f'side{j}',q,[.0018,r*.18,h/2],shell,yaw=t,collision=False)
            _wrap(self.stage,key,k,r,h,paper)
            self.fills[k]=self.primitive(key,'source',[0,0,h/2],[r-.001,h/2],colors.get(k,(.64,.756,.824)),collision=False)

    def display(self):
        a,c=self.a,self.a.c
        self.view.update(c)
        groups={}
        for tag,(_,_,keys) in self.view.groups.items():
            if not isinstance(tag,tuple):continue
            name,i=tag[:2]
            if name in ('mash','shell'):who=ROOTS[i]
            elif name in ('leaf','lemon'):who='side'
            elif name=='fish':
                if c.muscle is None:who=CUTS[i]
                elif c.muscle.owner is None:continue
                else:who=ROOTS[c.muscle.owner[12*i+tag[2]]]
            else:continue
            groups.update(dict.fromkeys(keys,who))
        for n in ['lip','glass','dew','knob']:groups[n]='lid'
        for n in ['glaze','mayo','tartare_bowl','relish0','relish1','relish2']:groups[n]='reserve'
        # The original mesh cache emits world vertices and an X roll.
        # Compose only the residual 3-D rigid motion, about the measured COM.
        transforms={}
        edits=[]
        identity=Gf.Matrix4d(1.)
        for k in (self.visual_ops.keys()-groups.keys()) & self.view.vis:
            if self.op_values.get(k)!=identity:
                edits.append((self.visual_ops[k],identity))
                self.op_values[k]=identity
        for k in groups.keys() & self.view.vis:
            who=groups[k]
            if who not in transforms:
                b=a.handles[who]
                R=a.rot[who]@a.lib.surface.rot(getattr(b,'angle',0.))
                transforms[who]=world(R,b.p-R@b.p)
            if k not in self.visual_ops:
                g=self.view.mesh[k][0]
                old=g.GetOrderedXformOps()
                op=g.AddTransformOp(opSuffix='rigid')
                g.SetXformOpOrder([op,*old])
                self.visual_ops[k]=op
            op=self.visual_ops[k]
            if self.op_values.get(k)!=transforms[who]:
                edits.append((op,transforms[who]))
                self.op_values[k]=transforms[who]
        for key,src in self.fills.items():
            r,h,rho=self.radius[key]
            amount=c.qty(key)
            if amount<1.e-9:
                if self.fill_depth.get(key)!=0.:src.MakeInvisible()
                self.fill_depth[key]=0.
                continue
            depth=min(h-.003,amount*1.e-6/(math.pi*(r-.001)**2*rho))
            if self.fill_depth.get(key)==depth:continue
            self.fill_depth[key]=depth
            edits.append((src.GetHeightAttr(),float(depth)))
            edits.append((src.GetPrim().GetAttribute('xformOp:translate'),Gf.Vec3d(0.,0.,.003+depth/2)))
        # All attributes and transform ops already exist. Never query the
        # composed tree or change a collision actor inside this block.
        with Sdf.ChangeBlock():
            for attr,value in edits:
                if not attr.Set(value):raise RuntimeError('visual attribute write failed')

    def transfer(self):
        # The rigid carrier changes shape/mass with the solved material. The
        # three empty loin proxies end when their 36 daughters enter the bed.
        for k,p in zip(ROOTS,self.a.c.parts):
            old=self.roots[p.i]
            r=.0268+.0062*p.mash+.002*p.fold+.014*p.press
            for attr,new in ((old.GetHeightAttr(),2*p.b.h),(old.GetRadiusAttr(),r)):
                if abs(attr.Get()-new)>1.e-6:attr.Set(float(new))
        if self.a.c.muscle is not None:
            for k in CUTS:
                if k in self.bodies:
                    self.colliders[k,'tissue'].Set(False)
                    self.rigid[k].GetRigidBodyEnabledAttr().Set(False)
                    del self.bodies[k]
        for key,attr in self.mass.items():
            if key not in self.bodies:continue
            if key.startswith('cup_'):kg=(49+self.a.c.qty(key[4:]))*.001
            elif key=='reserve':kg=(184+self.a.c.cream.g)*.001
            elif key in self.a.handles:kg=self.a.handles[key].g*.001
            else:continue
            if abs(attr.Get()-kg)>1.e-6:attr.Set(float(kg))


class Adapter:
    substeps=2

    def __init__(self,host):
        self.host=host
        self.lib=_selected(host.payload,host.root)
        self.m=m=self.lib.model
        self.drops=[]
        self.c=c=self.lib.Reactor(SimpleNamespace(p=np.zeros(3),v=np.zeros(3)))
        c.init_season()
        c.poaching=[False]*3
        c.chilled=[False]*3
        c.in_pot=[False]*4
        c.contact_face=[False]*4
        c.covered=False
        self.handles=dict(zip((*CUTS,*ROOTS,'side','lid','reserve'),
                              [*c.fish,*c.food,c.side,c.lid,c.bowl]))
        self.sound=self.lib.Sound()
        self.mash_J=0.
        self.retained=0.
        self.drained=set()
        self.simmer=self.stand=0.
        self.fork_crumb=0.
        self.modes=[0.,0.]
        self.misses=defaultdict(float)
        self.transfers=[]
        self.scene=None
        self.batch=self.view=None
        self.combined=False
        self.collider_info={}
        self.previous_names=None
        self.pair_cache={}
        self.previous_pairs=None
        self.n=0
        self.active=False
        self.subscription=None
        self.last_visual=-1
        self.last_pcm=None
        self.pos={}
        self.rot={}
        self.omega={}
        self.v={}
        self.frame=None
        self.cache={}
        self.history={}
        self.steps=0
        self.in_pot_once=set()

    def _install(self,native):
        if self.scene:raise RuntimeError('duplicate 02C3 setup')
        s=self.host.stage
        with Usd.EditContext(s,s.GetSessionLayer()):
            self.scene=Scene(self,native)

    def install(self):
        spec=importlib.util.spec_from_file_location('_cakes646',Path(__file__).with_name('points.py'))
        points=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(points)
        points.bind(self)
        self._install(True)

    def _connect_view(self):
        # Observe only the existing attached CPU scene. Never drive this view.
        try:
            import omni.physics.tensors as api
            paths=list(self.scene.bodies.values())
            view=api.create_simulation_view("numpy",stage_id=self.host.sid)
            batch=view.create_rigid_body_view(paths)
            found=batch.prim_paths
            lookup={key:i for i,key in enumerate(found)}
            if len(found)!=len(lookup):raise ValueError('duplicate rigid body')
            self.order=np.array([lookup[path] for path in paths],np.intp)
            self.batch,self.view=batch,view
            self.batch_paths=paths
            self.remaining_crosschecks=7
        except Exception as exc:
            print('02C3 direct pose API',str(exc),flush=True)

    def _read_one(self,names):
        raw=[]
        for k in names:
            response=self.host.eng.get_rigidbody_transformation(self.scene.bodies[k])
            if not response.get('ret_val'):raise RuntimeError('missing rigid '+k)
            p,q=response['position'],response['rotation']
            raw.append((p[0],p[1],p[2],q[0],q[1],q[2],q[3]))
        return np.asarray(raw,float)

    def _poses(self,names):
        if self.batch is not None:
            try:
                if list(self.scene.bodies.values())!=self.batch_paths or not self.view.is_valid:
                    raise RuntimeError('rigid membership changed')
                data=np.asarray(self.batch.get_transforms()[self.order],float)
                if self.remaining_crosschecks:
                    check=self._read_one(names)
                    if not np.array_equal(data,check):raise RuntimeError('pose crosscheck failed')
                    self.remaining_crosschecks-=1
                    if not self.remaining_crosschecks:print('02C3 validated rigid view',len(names),flush=True)
                return data
            except Exception as exc:
                print('02C3 direct pose fallback',str(exc),flush=True)
                self.batch=self.view=None
        return self._read_one(names)

    def _read(self,dt):
        names=tuple(self.scene.bodies)
        data=self._poses(names)
        if not np.isfinite(data).all():raise ValueError('invalid rigid readback')
        R=Rotation.from_quat(data[:,3:]).as_matrix()
        if dt:
            if names==self.previous_names:
                velocity=(data[:,:3]-self.previous_p)/dt
                relative=R@self.previous_R.transpose(0,2,1)
            else:
                velocity=(data[:,:3]-np.stack([self.pos[k] for k in names]))/dt
                relative=R@np.stack([self.rot[k].T for k in names])
            # Each factor came from Rotation.from_quat for finite physical
            # poses. A product of orthogonal proper rotations is a rotation.
            try:w=Rotation.from_matrix(relative,assume_valid=True).as_rotvec()/dt
            except TypeError:w=Rotation.from_matrix(relative).as_rotvec()/dt
        else:
            velocity=w=np.zeros_like(data[:,:3])
        self.previous_names=names;self.previous_p=data[:,:3];self.previous_R=R
        for i,k in enumerate(names):
            self.pos[k],self.rot[k],self.v[k],self.omega[k]=data[i,:3],R[i],velocity[i],w[i]
            if k in self.handles:
                b=self.handles[k]
                b.p[:]=self.pos[k]
                b.v[:]=self.v[k]
                if k!='reserve':
                    b.angle=math.atan2(R[i,2,1],R[i,2,2]) if k in ROOTS else 0.
                    b.w=w[i,0]
        for j,k in enumerate(('valve0','valve1')):
            Q=self.rot[k]
            self.modes[j]=math.degrees(math.atan2(Q[1,0],Q[0,0]))

    def _connect(self):
        self._read(None)
        self._clear()
        self.frame=self._measurement()
        self.sync_display()

    def start(self):
        if self.host.tick or self.host.t or self.frame:raise RuntimeError('expect reset')
        from pxr import PhysicsSchemaTools as T
        self.path_for=T.intToSdfPath
        self._connect_view()
        self._connect()
        h=self.host
        owner=next((base for base in type(h).__mro__ if '_contacts' in base.__dict__),None)
        self.combined=bool(owner and owner.__name__=='ArmKitchen' and getattr(h,'independent',False)
            and getattr(h,'microphone',None) is None and getattr(h,'food',None) is None
            and getattr(h,'subscription',None) is not None and all(hasattr(h,k) for k in ('hits','touch','actor_paths')))
        self.subscription=self.host.sim.subscribe_contact_report_events(self._callback)
        if self.subscription is None:raise RuntimeError('missing contact reports')
        # Only this ArmKitchen instance. Process the same zero-force points
        # as its original callback, then the food subset on the same fetch.
        if self.combined:h.subscription=None

    def _name(self,n):
        if n not in self.cache:
            s=str(self.path_for(n))
            if s.startswith(BASE):s=s[len(BASE):].partition('/')[0]
            elif s.startswith('/World/'):s=s[7:].partition('/')[0]
            self.cache[n]=s
        return self.cache[n]

    def _clear(self):
        self.up=defaultdict(float)
        self.lab=defaultdict(float)
        self.control_J=defaultdict(float)
        self.work=defaultdict(float)
        self.peak=0.
        self.impact=0.
        self.pressure={}
        self.flow=0.
        self.best=0.
        self.callback_error=None
        self.num_contacts=0
        self.transfers=[]
        self.c.d.p=np.zeros(3)
        self.c.d.v=np.zeros(3)
        self.c.tool='park'

    def before(self,dt):
        if (self.active or self.n>=3*self.substeps or self.host.tick!=self.c.tick or
                not math.isclose(dt,1./(60*self.substeps),rel_tol=1.e-6)):
            raise RuntimeError('bad substep')
        if not self.n:self._clear()
        self.active=True
        self.dt=dt
        self.contacts=[]
        self.contact_load=defaultdict(float)
        if self.previous_pairs!=tuple(self.scene.bodies):
            self.previous_pairs=tuple(self.scene.bodies)
            self.pair_cache.clear()
            if getattr(self,'reports',None) is not None:
                self.names646.clear();self.routes646.clear()
        self.net=defaultdict(lambda:np.zeros(3))
        self.moment=defaultdict(lambda:np.zeros(3))
        self.support=defaultdict(float)
        self.active_pairs=set()

    def _actor_pair(self,id0,id1):
        # h.hits uses the leaf of each actor. Food support needs the
        # collider leaf too, including the lip of a merged static actor.
        u,v=self._name(id0),self._name(id1)
        real=u in self.scene.bodies or v in self.scene.bodies
        pair=touch=None
        if self.combined:
            paths=self.host.actor_paths
            for ident in (id0,id1):
                if ident not in paths:paths[ident]=str(self.path_for(ident))
            pa,pb=paths[id0],paths[id1]
            la,lb=pa.rsplit('/',1)[-1],pb.rsplit('/',1)[-1]
            if pa!=pb:pair=tuple(sorted((la,lb)))
            if pa=='/World/fridge' and pb.startswith('/World/robot_'):touch=lb
            if pb=='/World/fridge' and pa.startswith('/World/robot_'):touch=la
        item=u,v,real,pair,touch
        self.pair_cache[id0,id1]=item
        return item

    def _collider(self,n):
        path=str(self.path_for(n))
        item=(self._name(n) if path.startswith(BASE) else None,path.rsplit('/',1)[-1])
        self.collider_info[n]=item
        return item

    def capture646(self,headers,data):
        if not self.active and not self.combined:return
        h=self.host
        def supports(top,base,surface):
            return (base not in ('pan','pot','plate','egg','sheet','cool','colander') or
                    surface=='bottom' or (top=='lid' and surface.startswith('lip')))
        def resolve(i,j,ii,jj):
            u,v,enabled,pair,touch=self.pair_cache.get((i,j)) or self._actor_pair(i,j)
            if enabled:
                aa,a=self.collider_info.get(ii) or self._collider(ii)
                bb,b=self.collider_info.get(jj) or self._collider(jj)
                if aa is not None:u=aa
                if bb is not None:v=bb
                self.routes646.append((u,v,a,b,_roles(u,v),(u,v),(v,u),
                                       supports(u,v,b),supports(v,u,a)))
            self.names646[i,j,ii,jj]=pair,touch,None,None,1.,enabled,len(self.routes646)-1,-1,-1
        try:
            block=self.reports.collect(headers,data,self.names646,resolve,
                  h.hits if self.combined else None,h.touch if self.combined else None,
                  self.fast_vector,self.active,True)
            if not block:return
            rows=np.frombuffer(block,dtype=float).reshape(-1,12).copy()
            impulse=rows[:,3:6];normal=rows[:,9:12]
            rows[:,1]=np.abs((impulse[:,None,:]@normal[:,:,None])[:,0,0])
            extra=[]
            self.num_contacts+=self.reports.cake(rows,self.routes646,self.support,self.up,
                self.lab,self.active_pairs,self.history,extra,self.dt)
            for idx in extra:
                u,v,a,b,roles=self.routes646[int(rows[idx,0])][:5]
                J=float(rows[idx,1]);imp=impulse[idx];pt=rows[idx,6:9];n=normal[idx]
                _,_,act_u,act_v,robot_u,robot_v=roles
                if act_v:self.contact_load[u]+=J/self.dt
                if act_u:self.contact_load[v]+=J/self.dt
                if robot_u or robot_v:
                    who,k=(u,v) if robot_u else (v,u)
                    self.control_J[who+'|'+k]+=float(np.linalg.norm(imp))
                if act_v and u in ROOTS:
                    self.net[u]+=imp/self.dt
                    self.moment[u]+=np.cross(pt-self.pos[u],imp)/self.dt
                if act_u and v in ROOTS:
                    self.net[v]+=-imp/self.dt
                    self.moment[v]+=np.cross(pt-self.pos[v],-imp)/self.dt
                self.contacts.append((u,v,a,b,pt,J,n))
        except BaseException as exc:self.callback_error=exc

    def _callback(self,headers,data):
        if getattr(self,"reports",None) is not None:return self.capture646(headers,data)
        if not self.active and not self.combined:return
        try:
            points=[]
            metadata=[]
            native=self.scene.native
            actors=self.pair_cache
            colliders=self.collider_info
            if self.combined:hits=self.host.hits
            for hd in headers:
                n=hd.num_contact_data
                if not n:continue
                i,j=hd.actor0,hd.actor1
                info=actors.get((i,j))
                if info is None:info=self._actor_pair(i,j)
                u,v,enabled,pair,touch=info
                enabled=enabled and self.active
                if touch:self.host.touch.add(touch)
                if pair:total,position=hits.get(pair,(0.,None))
                elif not enabled:continue
                if enabled:
                    ii,jj=hd.collider0,hd.collider1
                    aa,a=colliders.get(ii) or self._collider(ii)
                    bb,b=colliders.get(jj) or self._collider(jj)
                    if aa is not None:u=aa
                    if bb is not None:v=bb
                    meta=(u,v,a,b,_roles(u,v))
                offset=hd.contact_data_offset
                for q in range(offset,offset+n):
                    cp=data[q]
                    imp=cp.impulse
                    ix,iy,iz=(imp.x,imp.y,imp.z) if native else imp
                    if pair:
                        magnitude=math.sqrt(ix*ix+iy*iy+iz*iz)
                        replace=magnitude>total or position is None
                        total+=magnitude
                    if enabled and (ix or iy or iz):
                        pos=cp.position
                        px,py,pz=(pos.x,pos.y,pos.z) if native else pos
                        if pair and replace:position=(px,py,pz)
                        normal=cp.normal
                        nx,ny,nz=(normal.x,normal.y,normal.z) if native else normal
                        points.append((ix,iy,iz,nx,ny,nz,px,py,pz))
                        metadata.append(meta)
                    elif pair and replace:
                        pos=cp.position
                        position=pos[0],pos[1],pos[2]
                if pair:hits[pair]=total,position
            if not points:return
            buf=np.asarray(points,float)
            impulse,normal,xyz=buf[:,:3],buf[:,3:6],buf[:,6:9]
            projected=np.abs((impulse[:,None,:]@normal[:,:,None])[:,0,0])
            # Header order, positivity threshold, support surfaces, preload
            # tests and signed robot moments all use original measurements.
            for idx,(u,v,a,b,roles) in enumerate(metadata):
                J=float(projected[idx])
                if J<=1.e-10:continue
                imp=impulse[idx];n=normal[idx];pt=xyz[idx]
                self.num_contacts+=1
                if abs(n[2])>.5 and imp[2]*n[2]>0:
                    key=(u,v) if n[2]>0 else (v,u)
                    top,base=key
                    surface=b if base==v else a
                    if (base not in ('pan','pot','plate','egg','sheet','cool','colander') or
                            surface=='bottom' or (top=='lid' and surface.startswith('lip'))):
                        self.support[key]+=abs(imp[2])/self.dt
                        self.up[key]+=abs(imp[2])
                self.active_pairs.add((u,v))
                _,_,act_u,act_v,robot_u,robot_v=roles
                if act_v:self.contact_load[u]+=J/self.dt
                if act_u:self.contact_load[v]+=J/self.dt
                if robot_u or robot_v:
                    who,k=(u,v) if robot_u else (v,u)
                    self.control_J[who+'|'+k]+=float(np.linalg.norm(imp))
                if act_v and u in ROOTS:
                    self.net[u]+=imp/self.dt
                    self.moment[u]+=np.cross(pt-self.pos[u],imp)/self.dt
                if act_u and v in ROOTS:
                    self.net[v]+=-imp/self.dt
                    self.moment[v]+=np.cross(pt-self.pos[v],-imp)/self.dt
                self.contacts.append((u,v,a,b,pt,J,n))
        except BaseException as exc:
            self.callback_error=exc

    def _sink(self,k,pt):
        m=self.m
        # First encountered collector on a downward trajectory wins. Wrong
        # ingredients remain off-recipe residue, never redirected by identity.
        targets=[('reserve',self.pos['reserve'],.047,.021),('pot',m.POT,.102,.071),
                 ('pan',m.PAN,.146,.033),('egg',m.EGG,.063,.005),
                 ('sheet',m.CRUMB,.070,.013),('board',m.BOARD,.117,.001)]
        for name,center,r,h in targets:
            if np.sum((pt[:2]-center[:2])**2)>r*r:continue
            if center[2]-.045<=pt[2]<=center[2]+h:
                if name=='pan' and self.c.covered:return 'waste'
                if name=='reserve' and self.rot[name][2,2]<.8:return 'waste'
                return name
        if pt[2]<.89 and (-.635<pt[1]<0 and abs(pt[0])<.80 or
                abs(pt[0]-DELTA[0])<.646 and abs(pt[1]-DELTA[1]+.94)<.305):return 'waste'
        return 'waste' if pt[2]<0 else None

    def _receive(self,k,n,where,x,src):
        c,m=self.c,self.m
        dest='waste'
        if where=='reserve' and k in m.SALS:
            dest='sauce'
            c.mix*=c.cream.g/max(1.e-9,c.cream.g+n)
        elif where=='pan':
            if k in ('poach_water','milk','bay_leaf') and not c.oil:dest='pan'
            if k=='sunflower_oil' and c.fluid<.01:
                if not c.frying:c.temp['oil']=(c.temp['pan']*460+21*95)/555
                c.wet_pan=False
                c.frying=True
                dest='pan'
            if k=='breadcrumbs' and c.oil>0:dest='test'
        elif where=='pot':
            if k=='potato_water' or (k=='salt' and c.potwater>.001):dest='pot'
            elif k in m.HERBS+['salt','black_pepper']+m.SALS and not c.in_binder and any(c.in_pot):
                dest='food'
        elif k in m.BREAD and where==('board','egg','sheet')[m.BREAD.index(k)]:dest='dish'
        g=c.move(k,dest,n,src)
        self.transfers.append([k,src,dest,float(g)])
        if dest=='food':c.season_at(k,g,x[:2]-m.POT[:2])
        if dest=='waste':self.misses[k]+=g
        if k=='potato_water' and dest=='pot':
            c.temp['pot']+=(100-c.temp['pot'])*4.18*g/(390+4.18*c.qty(k,'pot'))
        self._levels()

    def _levels(self):
        c=self.c
        c.potwater=c.qty('potato_water','pot')
        c.oil=c.qty('sunflower_oil','pan')
        c.fluid=c.qty('milk','pan')+c.qty('poach_water','pan')
        c.probe=c.qty('breadcrumbs','test')
        c.cream.g=sum(c.qty(k,'sauce') for k in self.m.SALS)
        c.cream.normal=c.cream.g*.00981*max(0.,self.rot['reserve'][2,2])

    def _pour(self,dt):
        c=self.c
        pending=[]
        for k,g,x,v in self.drops:
            x+=v*dt-.5*9.81*dt**2*Z
            v-=9.81*dt*Z
            landed=self._sink(k,x)
            if landed is None:pending.append((k,g,x,v))
            else:
                self._receive(k,g,landed,x,'flight')
                self.impact+=g*.001*abs(v[2])
        self.drops=pending
        for key in (*self.scene.lots,'reserve'):
            bowl=key=='reserve'
            name=key if bowl else 'cup_'+key
            R=self.rot[name]
            if R[2,2]>.999:continue
            r,h,rho=(.048,.033,.965) if bowl else self.scene.radius[key]
            available=c.cream.g if bowl else c.qty(key)
            if not available:continue
            theta=math.acos(np.clip(R[2,2],-1.,1.))
            # The selected tilted cylinder integration, scaled to each cup.
            w=self.lib.water
            angle=math.atan(math.tan(min(theta,math.pi/2))*r/w.R*w.H/h)
            keep=w.retained(angle)*(r/w.R)**2*(h/w.H)*rho
            flow=min(max(0.,available-keep),dt*min(245.,c.total(key)*.95 if not bowl else 92.))
            if flow<=1.e-9:continue
            down=-R[2,:2]
            lip=R@np.r_[r*down/max(1.e-8,np.linalg.norm(down)),h]
            x=self.pos[name]+lip
            v=self.v[name]+np.cross(self.omega[name],lip)-Z*.03
            for k in (self.m.SALS if bowl else [key]):
                source='sauce' if bowl else 'stock'
                n=c.move(k,'flight',flow*c.qty(k,source)/available,source)
                if n>0:self.drops.append([k,n,x.copy(),v.copy()])
            self.flow+=flow
            self._acoustic('pour',x,v,flow,0.,0.)
            if bowl:self._levels()

    def _acoustic(self,name,x,v,scale,work,load):
        c=self.c
        if scale>self.best:
            c.tool=name
            c.d.p=x.copy()
            c.d.v=v.copy()
            self.best=scale
        self.peak=max(self.peak,load)
        self.work[name]+=float(work)

    def _motion(self,key,pt):
        if key not in self.scene.bodies:return np.zeros(3)
        if (pt.dtype==self.pos[key].dtype==self.omega[key].dtype==self.v[key].dtype==float):
            # Same double expressions as below, without per-element NumPy objects.
            a,b,c=self.omega[key].tolist()
            x,y,z=pt.tolist()
            i,j,k=self.pos[key].tolist()
            x-=i;y-=j;z-=k
            u,v,w=self.v[key].tolist()
        else:
            a,b,c=self.omega[key]
            x,y,z=pt-self.pos[key]
            u,v,w=self.v[key]
        return np.array((u+(b*z-c*y),v+(c*x-a*z),w+(a*y-b*x)))

    def _drain(self,name,N,dt):
        c=self.c
        for k in (('milk','poach_water','bay_leaf') if name=='pan' else ('potato_water','salt')):
            source=name
            dm=c.move(k,'drain',N*dt*c.total(k)*.25,source)
            if dm:self.flow+=dm
        if name=='pan' and c.fluid<=.01:c.move('cod','discard',source='liquor')
        self._levels()

    def _pose_load(self):
        c,m=self.c,self.m
        # Preserve support insertion order and the native sum operation.
        bearing=defaultdict(list)
        for (top,bot),q in self.support.items():
            if top in self.handles and bot not in TOOL and not bot.startswith('robot_'):
                bearing[top].append(q)
        for k,b in self.handles.items():
            if k not in self.scene.bodies:continue
            up=sum(bearing.get(k,()))
            if k=='reserve':
                b.landed=up>0.
                b.floor_force=up
                c.cream.velocity[:]=b.v
                continue
            b.normal=up
            b.landed=up>0.
            b.attached=self.contact_load[k]>0.
            b.torque=float(np.linalg.norm(self.moment[k]))
        c.covered=(self.support['lid','pan']>0 and
                   np.linalg.norm(c.lid.p-m.PAN-Z*.054)<.018 and self.rot['lid'][2,2]>.97)
        for i,name in enumerate(CUTS):
            c.poaching[i]=self.support[name,'pan']>0.
            c.chilled[i]=self.support[name,'cool']>0.
            b=c.fish[i]
            if c.muscle is None and b.g>0:
                pos='pan' if c.poaching[i] else ('plate' if c.chilled[i] else None)
                if pos and pos!=c.fish_source[i]:
                    c.move('cod',pos,b.g,c.fish_source[i])
                    c.fish_source[i]=pos
        for i,name in enumerate(ROOTS):
            p=c.parts[i]
            c.in_pot[i]=self.support[name,'pot']>0.
            if c.in_pot[i] and i not in self.in_pot_once:
                self.in_pot_once.add(i)
                c.move('potato','root',p.b.g)
            if self.support[name,'colander']>0 and i in self.in_pot_once:
                self.drained.add(i)
            # A face lies in oil only on an actual skillet reaction. Use
            # its normal rather than x-roll to resolve arbitrary 3-D flips.
            contact=self.support[name,'pan']>0 and abs(self.rot[name][2,2])>.95
            c.contact_face[i]=bool(contact and c.oil>0 and p.press>.97 and
                            np.linalg.norm(p.b.p[:2]-m.PAN[:2])<.112)
            if c.muscle is not None and c.muscle.owner is not None:
                stress=p.b.torque/.038+float(np.linalg.norm(self.net[name]))
                if not p.b.landed:p.b.damage+=max(0.,stress-p.strength())*self.dt*.8
                c.retention(p,self.dt)
        if len(self.drained)==4 and c.potwater<.01:
            self.retained=max(self.retained,float(c.qty('potato','root')))
        if all(self.support[n,'colander']>0 for n in ROOTS):c.air+=self.dt

    def _heat(self,dt):
        c=self.c
        a,b=self.modes
        c.mode='boil' if a>=61 else 'simmer' if a>5 else 'off'
        c.rootmode='boil' if b>=68 else 'low' if b>26 else 'dry' if b>5 else 'off'
        c.frymode='heat' if a>5 else 'off'
        # The original heat solver updates its own recipe counters. Read
        # only increments from actually covered, immersed, supported cod.
        original=c.simmer
        c.heat(dt)
        valid=all(c.poaching) and c.fluid>100 and c.covered
        if valid and c.simmer>original:self.simmer+=dt
        if valid and c.mode=='off' and self.simmer+1.e-6>=240:self.stand+=dt
        c.simmer,c.stand=self.simmer,self.stand

    def _dressing(self,N,W,x,dt):
        c,m=self.c,self.m
        tip=x-m.POT
        weight=np.maximum(0.,1-((self.lib.seasoning.CENTRES-tip[:2])**2).sum(1)/.059**2)**2
        work=dt*W*weight/max(1.e-12,weight.sum())
        c.beat_J+=work
        c.bed.load(tip,W*dt,True)
        local=1.-np.exp(-work/.052)
        for k in c.free:
            take=c.free[k]*local
            c.free[k]-=take
            c.bound[k]+=take
            # Preserve positivity of the four-zone exchange at high slip.
            exchange=np.minimum(work[:,None],work[None,:])/.045
            exchange/=max(1.,exchange.sum(1).max())
            mix=c.bound[k]
            mix+=(exchange*(mix[None,:]-mix[:,None])).sum(1)

    def _fork(self,key,pt,v,N,dt):
        c,m=self.c,self.m
        speed=np.linalg.norm(v[:2])
        W=.36*N*speed
        if key=='egg' and c.qty('egg','dish')>0:
            c.egg=m.clip(c.egg+W*dt/.68)
        if key=='reserve' and c.cream.g>0 and (np.linalg.norm(pt[:2]-c.bowl.p[:2])<.049
                 and pt[2]-c.bowl.p[2]<self.lib.vessel.height(c.cream.g)+.004):
            c.mix=m.clip(c.mix+W*dt/1.2)
        if key in CUTS and c.muscle is None:
            i=CUTS.index(key)
            local=self.rot[key].T@(pt-self.pos[key])
            slip=abs(float(self.rot[key][:,1]@v))
            sites=m.seams(i)
            w=np.maximum(0.,1-np.abs(local[1]-sites)/.010)
            energy=.38*min(5.,N)*slip*dt
            c.joints[i]+=energy*w/max(1.,w.sum())
            c.flaked=float(c.separation().min())
        if key in ROOTS:
            i=ROOTS.index(key)
            p=c.parts[i]
            if c.in_pot[i] and c.potwater<.01 and i in self.drained:
                if N>1.6 and not c.in_binder:
                    self.mash_J+=W*dt
                    p.mash=m.clip(p.mash+max(0.,N-1.6)*dt*p.gel/65.)
                    p.b.h=.027-.011*p.mash
                if p.mash>.5 and not c.in_binder:self._dressing(N,W,pt,dt)

    def _divide(self,x,N,work):
        c,m=self.c,self.m
        if not work or c.muscle is None or c.muscle.owner is not None or min(p.fold for p in c.parts)<.99:return
        d=self.rot['blade'][:,1]
        axis=0 if abs(d[1])>abs(d[0]) else 1
        tangent=1-axis
        edge=x-m.POT
        if abs(edge[axis])>.009 or abs(d[tangent])<.88:return
        sites=np.linspace(-.0698,.0698,32).reshape(2,16)
        w=(abs(sites-edge[tangent])<.05*abs(d[tangent]))
        cost=c.cut_J[axis]
        cost+=min(.02,work)*w/max(1,w.sum())
        depth=c.kerf[axis]
        depth[:]=np.minimum(c.seam_height[axis],cost/(29*.070/16))
        c.muscle.blade[axis]=edge[axis]
        c.split=float(np.min(c.kerf/c.seam_height))
        for p in c.parts:
            j=(p.i>>tangent)&1
            p.opening[axis]=2*m.HALF*np.min(depth[j]/c.seam_height[axis,j])
        if c.split>.999 and np.min(c.muscle.top)>=.010:
            # Map the four cut quadrants to measured supporting bodies.
            xy=np.stack([p.b.p[:2]-m.POT[:2] for p in c.parts])
            zones=(xy[:,0]>=c.muscle.blade[0]).astype(int)+2*(xy[:,1]>=c.muscle.blade[1])
            if sorted(zones)!=[0,1,2,3] or not all(c.in_pot):return
            order=np.argsort(zones)
            previous=c.muscle.zones()
            c.muscle.zones=lambda:order[previous]
            c.muscle.divide(c)
            del c.muscle.zones
            # Bind positions to the actual supporting starch, not the ideal
            # nominal quadrants used by the standalone transfer operator.
            for p,k in zip(c.parts,ROOTS):
                ids=np.flatnonzero(c.muscle.owner==p.i)
                p.fish_local=(c.muscle.x[ids]+m.POT-p.b.p)@self.rot[k]

    def _blade(self,key,pt,v,N,dt):
        c,m=self.c,self.m
        if key not in ROOTS:return
        p=c.parts[ROOTS.index(key)]
        local=self.rot[key].T@(pt-p.b.p)
        velocity=self.rot[key].T@v
        if c.in_binder:
            self._divide(pt,N,float(np.linalg.norm(v))*N*dt)
            return
        if not self.support[key,'root']:return
        lane=int(m.root_lane(np.asarray(local[0])))
        angle=math.atan2(local[1],local[2])
        sector=int(m.root_sector(np.asarray(angle)))
        r=max(.010,float(m.root_radius(p.i,local[0],angle)))
        speed=abs(velocity[1]*math.cos(angle)-velocity[2]*math.sin(angle))
        before=p.rind[lane,sector]
        p.rind[lane,sector]=m.clip(before+.47*min(3.6,N)*speed*dt/(48*.009*math.tau/24*r))
        removed=c.lots['potato']['body_masses_g'][p.i]*.083*(p.rind[lane,sector]-before)/p.rind.size
        src='root' if p.i in self.in_pot_once else 'stock'
        p.b.g-=c.move('potato','peels',removed,src)
        p.peel=float(p.rind.mean())
        axis=int(np.argmax(abs(self.rot[key].T@self.rot['blade'][:,0])))
        if abs(local[axis])<.008:
            energy=N*np.linalg.norm(velocity)*dt
            p.fracture[axis]+=energy
            p.planes[axis]=m.clip(p.fracture[axis]/(105*.064*.054))
            p.cut=float(p.planes.mean())

    def _merge(self):
        c,m=self.c,self.m
        if c.in_binder or c.flaked<.99 or min(p.mash for p in c.parts)<1.:return
        if not all(c.in_pot) or any(s[2]<.94 for s in c.cod):return
        # A measured flake must bear on a mashed piece in the pot and
        # reach the selected starch model's bearing domain before transfer.
        centres=[]
        for i,key in enumerate(CUTS):
            if not any(self.support[key,k]>0 for k in ROOTS):return
            xyz=c.fish[i].p+m.seams(i,True)[:,None]*self.rot[key][:,1]-m.POT
            if min(c.bed.patch(*xyz[:,:2].T))<.010:return
            centres.append(xyz)
        for i,b in enumerate(c.fish):
            c.move('cod','food',b.g,c.fish_source[i])
            c.drops[i]=np.zeros(12)
        c.move('potato','food',source='root')
        c.in_binder=True
        muscle=c.muscle=self.lib.Flakes(c)
        muscle.x=np.concatenate(centres)
        muscle.start=muscle.x.copy()
        muscle.top=c.bed.patch(*muscle.x[:,:2].T)
        muscle.weights=muscle.thermal_weights()
        delivery=sum(c.free.values())+sum(c.bound.values())
        for p in c.parts:
            p.flake=c.flaked
            p.T=[p.skin,p.skin]
            p.b.g+=delivery[p.i]
        for b in c.fish:b.g=b.normal=0.;b.landed=False

    def _tools(self,dt):
        c,m=self.c,self.m
        fold=[]
        for u,v,a,b,x,J,n in self.contacts:
            label_pair,has_tool,act_u,act_v,_,_=_roles(u,v)
            if getattr(self,"reports",None) is None:self.lab[label_pair]+=J
            if has_tool:
                self.pressure.setdefault(label_pair,[]).append([self.n,float(J/self.dt),x.tolist()])
            if (u,v) not in self.history and (v,u) not in self.history:
                speed=abs(float(n@(self._motion(u,x)-self._motion(v,x))))
                if speed>.009:self.impact+=min(.05,J)
            if not (act_u or act_v):continue
            for tool,key,label,normal in ((u,v,a,n),(v,u,b,-n)):
                if (tool.startswith('robot_') or tool in TOOL) and key.startswith('drain_') and (b if tool==u else a)=='button':
                    self._drain(key[6:],min(8.,max(0.,normal[2]*J/dt)),dt)
                if tool not in TOOL:continue
                N=min(10.,J/dt)
                rel=self._motion(tool,x)-self._motion(key,x)
                if label.startswith('tine'):
                    self._fork(key,x,rel,N,dt)
                    if key in ROOTS and c.in_binder and self.support[key,'pot']>0:fold.append((x,rel,N))
                    if key=='sheet' and c.qty('breadcrumbs','dish')>0:
                        self.fork_crumb+=c.move('breadcrumbs','fork',min(.18-self.fork_crumb,N*dt),'dish')
                    if key=='pan' and self.fork_crumb>0 and c.oil>0:
                        self._receive('breadcrumbs',self.fork_crumb,'pan',x,'fork')
                        self.fork_crumb=0.
                elif label=='edge':self._blade(key,x,rel,N,dt)
                elif label=='face' and key in ROOTS and self.support[key,'board']>0 and c.qty('flour','dish')>0:
                    p=c.parts[ROOTS.index(key)]
                    if c.split>.999 and p.flakes:
                        p.press=m.clip(p.press+dt*max(0,min(8.,N)-1)*p.gel*.24)
                        p.b.h=m.HALF-(m.HALF-.0125)*p.press
                speed=np.linalg.norm(rel)
                if speed>.001:
                    self._acoustic(tool,x,rel,N*speed,.36*N*speed*dt,N)
        self.history=self.active_pairs
        if c.muscle is not None and c.muscle.owner is None:
            if fold:
                pts,vs,N=map(np.asarray,zip(*fold))
                x,v=[np.average(q,axis=0,weights=N) for q in (pts,vs)]
                load=min(4.6,float(N.sum()))
                W=.36*load*np.linalg.norm(v[:2])
                d=c.d
                c.d=SimpleNamespace(p=x,v=v)
                # Work changes the starch, never the PhysX poses.
                original=[p.b.p.copy() for p in c.parts]
                c.muscle.move(c,dt,load,W)
                for p,xyz in zip(c.parts,original):p.b.p[:]=xyz
                c.d=d
                c.flake_damage+=dt*max(0.,float(N.sum())-5.2)*.14
            else:c.muscle.arrest(c,dt)
        else:self._merge()

    def _bread(self,dt):
        c,m=self.c,self.m
        for i,name in enumerate(ROOTS):
            p=c.parts[i]
            if p.press<=.97 or not p.flakes:continue
            for k,support in enumerate(('board','egg','sheet')):
                normal=self.support[name,support]
                if not normal or not c.qty(m.BREAD[k],'dish'):continue
                # Both real faces can receive a film. A rolling edge wets
                # only the material sectors at the measured contact azimuth.
                axis=self.rot[name][2]
                wet=c.egg if k==1 else 1.
                request=wet*min(8.,normal)*dt*[1.7,5.2,8.][k]
                if abs(axis[2])>.8:
                    c.deposit(p,k,int(axis[2]<0),request/m.NS,'dish')
                else:
                    weight=np.maximum(0,-m.NORMALS@axis[:2]-.87)
                    c.deposit(p,k,2,request*weight/max(1.,weight.sum()),'dish')

    def after(self,dt):
        if not self.active or dt!=self.dt:raise RuntimeError('unpaired 02C3 fetch')
        self.active=False
        if self.callback_error:raise self.callback_error
        sprig_v=self.c.side.v.copy()
        self._read(dt)
        self.lib.cress.advance(self.c,dt,sprig_v)
        self.n+=1
        self.steps+=1
        if abs(self.steps*dt-self.host.t)>1.e-6:raise RuntimeError('material clock mismatch')
        if (self.n==3*self.substeps and self.host.sensor is not None
            and self.host.tick+1-self.host.sensor.last>=2):
            # The live positions at the final fetch completely specify the
            # garnish geometry. Only plain copies enter the existing pool.
            self.lib.cress.group.launch(self.c,self.scene.view.pool)
        self._pose_load()
        self._pour(dt)
        self._tools(dt)
        self._bread(dt)
        self._heat(dt)

    def _measurement(self):
        c,m=self.c,self.m
        error={k:float(c.total(k)-sum(b.values())) for k,b in c.stock.items()}
        if max(map(abs,error.values()))>1.e-6 or min(min(b.values()) for b in c.stock.values())<-1.e-7:
            raise ValueError('ingredient conservation '+str(error))
        lots={}
        for k,spec in c.lots.items():
            n=float(spec['issued'])
            left=n*(c.qty(k)/spec['total_g'])
            lots[k.replace('_',' ')]=dict(issued=n,used=n-left,remaining=left,unit=spec['unit'])
        on_plate={k:float(self.up[k,'plate']*20) for k in (*ROOTS,'side')}
        counter=sum(force*20 for (q,s),force in self.up.items() if q=='reserve' and s=='Suite')
        reserve_seated=counter>0 and np.linalg.norm(c.bowl.p-m.CUP)<.055 and self.rot['reserve'][2,2]>.95
        on_plate['reserve']=counter if reserve_seated else 0.
        formed=[p.press>.97 and bool(p.flakes) for p in c.parts]
        broken=[p.b.damage>=.5 for p in c.parts]
        served=[p.i for k,p in zip(ROOTS,c.parts) if formed[p.i] and on_plate[k]>0]
        garnish=on_plate['side']>0
        face_s=[t for p in c.parts for t in p.contact]
        cooked=sum(b.g*z[2] for b,z in zip(c.fish,c.cod))
        if c.muscle is not None:
            cooked=sum(g*c.cod[i][2] for g,(i,j) in zip(c.muscle.g,c.muscle.ids))
        cod=[float(np.sum(p.fish_g)) for p in c.parts]
        v=dict(formed_cakes=sum(formed),cooked_cod_g=cooked,
               cooked_potato_g=sum(p.gel*c.lots['potato']['body_masses_g'][p.i] for p in c.parts),
               fish_simmer_s=c.simmer,covered_stand_s=c.stand,drained_potato_g=self.retained,
               fork_mash_J=self.mash_J,flake_g=sum(cod),
               sauce_mixed_g=c.mix*c.cream.g,
               min_egg_film_g=min(p.coat[1] for p in c.parts),
               min_crumb_g=min(p.coat[2] for p in c.parts),
               test_crumb_brown_g=c.probe*c.testbrown,
               min_fry_face_s=min(face_s),max_fry_face_s=max(face_s),
               min_crust_g=min(max(0.,p.coat[2]-p.steam_g[1])*min(p.brown) for p in c.parts),
               intact_cakes=sum(not broken[i] for i in served),broken_cakes=sum(broken),
               sauce_on_plate_g=c.cream.g if reserve_seated else 0.,
               watercress_on_plate_g=c.qty('watercress','served') if garnish else 0.,
               lemon_on_plate_g=c.qty('lemon_wedge','served') if garnish else 0.,
               cakes_with_cod=sum(cod[i]>0. for i in served))
        pieces=[dict(id=p.i,source_ids=p.flakes,cod_g=cod[p.i],total_g=p.b.g,
                     peel=p.peel,cut=p.cut,gel=p.gel,mash=p.mash,fold=p.fold,press=p.press,
                     core_C=p.core,face_C=p.T,flake_C=p.fish_C,wet_g=p.water,contact_s=p.contact,
                     brown=p.brown,coating_g=p.coat,shed_g=p.shed,damage=p.b.damage,
                     plate_N=on_plate[k],pan_N=self.up[k,'pan']*20,pot_N=self.up[k,'pot']*20,
                     xyz_m=p.b.p,face_normal=self.rot[k][:,2]) for p,k in zip(c.parts,ROOTS)]
        speeds={k:float(np.linalg.norm(self.v[k])) for k in on_plate}
        return _plain(dict(tick=c.tick,values=v,lots=lots,served_ids=['cake-'+str(i) for i in served],
            min_support_N=min(on_plate.values()),max_speed_m_s=max(speeds.values()),
            assist_N=20*sum(self.control_J.values()),serving_N=on_plate,velocity_m_s=speeds,
            robot_contact_N={k:20*q for k,q in self.control_J.items()},
            contact_N={k:20*q for k,q in self.lab.items()},
            pieces=pieces,cod_skin_core_set_drip=c.cod,physical_substeps=self.steps,
            cod_support_N=[20*self.up[k,'pan'] for k in CUTS],lid_support_N=20*self.up['lid','pan'],
            valve_degrees=self.modes,gas_W=c.watts,heat_J=c.energy,temperatures_C=c.temp,
            peel_waste_g=c.qty('potato','peels'),potato_drain_s=c.air,dry_s=c.dry,tender_s=c.tender,
            membrane_work_J=c.joints,cut_J=float(c.cut_J.sum()),split=c.split,spice_work_J=c.beat_J,
            stock_g=c.stock,transfers_g=self.transfers,unrecovered_g=self.misses,
            residual_g=error,egg_beaten=c.egg,sauce_mix=c.mix,material_s=self.steps/(60*self.substeps),
            tool_J=self.work,loaded_points=self.pressure,flow_g_s=20*self.flow,impact_Ns=self.impact,
            in_flight_g=sum(x[1] for x in self.drops),fish_separation=c.separation(),
            lifted_crumb_g=self.fork_crumb,opened_blade_m=c.kerf,
            support_deficit_ids=([] if c.muscle is None or c.muscle.owner is not None else
                                  np.flatnonzero(c.muscle.top<.010)),
            gas_active=[v>5 for v in self.modes],bowl_m=c.bowl.p))

    def finish_tick(self):
        c=self.c
        if self.active or self.n!=3*self.substeps or self.host.tick!=c.tick+1:
            raise RuntimeError('incomplete 02C3 control')
        if not self.num_contacts:raise RuntimeError('missing 02C3 contact stream')
        if abs(self.host.t-.05*self.host.tick)>1.e-6:raise RuntimeError('clock mismatch')
        if self.up['side','plate']>0:
            for tag in ('watercress','lemon_wedge'):c.move(tag,'served')
        c.tick+=1
        c.scrape=20*sum(self.work.values())
        c.drive_N=self.peak
        c.impact=self.impact
        c.flow=self.flow*20
        self._source650(c)
        with Usd.EditContext(self.host.stage,self.host.stage.GetSessionLayer()):self.scene.transfer()
        self.frame=self._measurement()
        self.n=0

    def _ready(self):
        if self.active or self.n or self.host.tick!=self.c.tick or self.frame is None:
            raise RuntimeError('observation during substep')

    def _source650(self,c):
        if getattr(self,'_pending650',None) is not None:raise RuntimeError('unfinished source')
        if not getattr(self.host,'_queue650',False):
            self.last_pcm=self.sound.tick(c)
            return
        from types import SimpleNamespace as S
        def frozen(x):
            y=x.copy()
            y.flags.writeable=False
            return y
        b=c.bowl
        bowl=S(active=b.active)
        if b.active:
            bowl.loss=b.loss
            bowl.p=frozen(b.p)
        snap=S(bubble=c.bubble,flow=c.flow,scrape=c.scrape,impact=c.impact,drive_N=c.drive_N,
               d=S(p=frozen(c.d.p),v=frozen(c.d.v)),tool=c.tool,frying=c.frying,potwater=c.potwater,
               bowl=bowl,bowl_hits=tuple(map(tuple,c.bowl_hits)) if b.active else ())
        # The source has its own generator. The main thread waits for this
        # precise block in audio(), before the next 20 Hz control interval.
        self._pending650=self.host._audio_pool.submit(self.sound.tick,snap)

    def sync_display(self):
        self.lib.cress.group.drain()
        self._ready()
        if self.c.tick==self.last_visual:return
        with Usd.EditContext(self.host.stage,self.host.stage.GetSessionLayer()):
            self.scene.display()
            for i in range(2):
                flame=self.host.stage.GetPrimAtPath('/World/flame'+str(i))
                if flame:
                    op=G.Imageable(flame).GetVisibilityAttr()
                    value='inherited' if self.c.watts[i]>0 else 'invisible'
                    if op.Get()!=value:op.Set(value)
        self.last_visual=self.c.tick

    def measure(self):
        self._ready()
        return {'physical':self.frame}

    def audio(self):
        self._ready()
        if getattr(self,'_pending650',None) is not None:
            try:self.last_pcm=self._pending650.result()
            finally:self._pending650=None
        self.lib.cress.group.drain()
        if self.last_pcm is None:raise RuntimeError('no reset PCM')
        if self.last_pcm.shape!=(2400,2) or self.last_pcm.dtype!=np.int16:
            raise RuntimeError('audio mismatch')
        return self.last_pcm

    def _source_C(self,k):
        return 100. if k=='potato_water' else 9. if k in self.m.SALS else 19. if k=='egg' else 21.

    def surface(self):
        self.sync_display()
        view=self.scene.view
        out={'/World/Cook/'+key:float(view.temp['/World/Cook/'+key]+273.15) for key in view.vis}
        for k in self.scene.lots:
            path=BASE+'cup_'+k
            out[path]=294.15
            out[path+'/source']=273.15+self._source_C(k)
        for k in TOOL:out[BASE+k]=294.15
        for k in ('pan','pot'):out[BASE+'drain_'+k]=273.15+self.c.temp[k]
        return out

    def close(self):
        self.subscription=None
        self.batch=self.view=None
        if self.scene:self.scene.view.pool.shutdown(wait=True)
        for name in list(sys.modules):
            if name==self.lib.__name__ or name.startswith(self.lib.__name__+'.'):
                sys.modules.pop(name,None)
