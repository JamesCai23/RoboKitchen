"""Original selected nonlinear food/material fields in the measured material frames."""
import re,copy
import numpy as np
from pxr import UsdGeom as G,UsdShade as Sh,Gf,Sdf,Vt
from _rk04selected import surfaces as sf
from _rk04selected import model as m
from .variant import Pieces
from .project import owner
ROOT='/World/Pockets/'
def data(k,p,c,r,T,metal=0,opacity=1):
    shp=p.shape
    x=np.ascontiguousarray(p.reshape(-1,3),dtype='f')
    col=np.ascontiguousarray(np.broadcast_to(c,shp).reshape(-1,3),dtype='f')
    return x,sf.quads(shp[:-1]),col,float(r),float(T),float(metal),float(opacity)

def assemble(b,static=False):
    forms={}
    def add(k,*args):forms[k]=data(k,*args)
    if static:sf.table(add)
    sf.kitchen(add,b);sf.greens(add,b);sf.tools(add,b)
    for i in range(6):
        sf.fruit(add,b,i);sf.pork(add,b,i)
    return forms

def as_v(x):
    return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(x,dtype=np.float32))
def rigid(x,p,r):
    return (x-p)@r.T+p

class View:
    def __init__(self,e):
        self.e=e
        self.meshes={};self.kelvin={}
        self.stage=e.stage
        self.cache={}
        self.fields=Pieces(e.host)
        self.attrs={}
        self.hidden=set()
        self.last_flame=None
        self.data={}
        G.Xform.Define(e.stage,ROOT[:-1])
        G.Xform.Define(e.stage,'/World/PocketLooks')
    def create(self,k):
        g=G.Mesh.Define(self.stage,ROOT+k)
        g.CreateSubdivisionSchemeAttr('none')
        g.CreateDoubleSidedAttr(True)
        g.CreateDisplayColorPrimvar('vertex')
        mat=Sh.Material.Define(self.stage,'/World/PocketLooks/m_'+k)
        surface=Sh.Shader.Define(self.stage,str(mat.GetPath())+'/Surface')
        surface.CreateIdAttr('UsdPreviewSurface')
        read=Sh.Shader.Define(self.stage,str(mat.GetPath())+'/Read')
        read.CreateIdAttr('UsdPrimvarReader_float3')
        read.CreateInput('varname',Sdf.ValueTypeNames.String).Set('displayColor')
        surface.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(
          read.CreateOutput('result',Sdf.ValueTypeNames.Float3))
        mat.CreateSurfaceOutput().ConnectToSource(surface.CreateOutput('surface',Sdf.ValueTypeNames.Token))
        Sh.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat)
        params=[surface.CreateInput(n,Sdf.ValueTypeNames.Float) for n in ('roughness','metallic','opacity')]
        self.meshes[k]=(g,params)
        self.attrs[k]=(g.CreateVisibilityAttr(),g.CreateFaceVertexCountsAttr(),g.CreateFaceVertexIndicesAttr(),
                       g.CreatePointsAttr(),g.CreateExtentAttr(),g.GetDisplayColorPrimvar())
    def orient(self,k,x):
        e=self.e;b=e.b
        rigid=self.fields.project.world
        if k=='bindBowl':return x+e.mix-m.M
        if k.startswith('dock'):return x+e.dock-m.DOCK
        if k.startswith(('stem','calyx')):
            i=int(k[-1])
            center=m.RAW[2*i]+[-m.D[2*i]/2-.041*b.trim[i],0,-.006*b.trim[i]]
            j=e.caps[i]
            return (x-center)@e.rot[j].T+e.pos[j]
        if k in ('enamel','glass','pull','condensate'):j=m.LID
        elif k in ('knife','edge','tang','knifeGrip'):j=m.KN
        elif k.startswith('spoon'):j=m.SP
        elif k in ('sieveRim','sieveHandle','mesh','sift_charge'):j=m.SIEVE
        elif k.startswith('perilla'):j=m.SH
        elif k.startswith('petiole'):
            return (x-m.HERB-[.045,0.,0.])@e.rot[e.petiole].T+e.pos[e.petiole]
        elif k=='white':
            return (x-m.LEEK)@e.rot[m.ON].T+b.p[m.ON]
        elif k in ('sauceBowl','lot_sauce') or k.startswith(('ramekin_','lot_')):
            j=m.SB if k in ('sauceBowl','lot_sauce') else m.CUP[k.split('_',1)[1]]
            return rigid(x,b.p[j],e.rot[j]@sf.ry(-b.charge[j]))
        else:
            a=re.match(r'(skin|face|seeds|collar|pocket|dew|flour|pork|matrix|pepper|leek_bits)([0-5])',k)
            if not a:return x
            i=int(a[2])
            if a[1] in ('pork','matrix','pepper','leek_bits'):
                if a[1]=='leek_bits' and b.leek_g<1e-5:return rigid(x,b.p[m.ON],e.rot[m.ON])
                if not b.bond[i]:return rigid(x,b.p[6+i],e.rot[e.pork[i]])
            return rigid(x,b.p[i],e.rot[i]@sf.rx(b.angle[i]))
        return rigid(x,b.p[j],e.rot[j])
    def update(self):
        e=self.e;b=e.b
        new=not bool(self.meshes)
        # Project a measured bonded pork centre into the renderer's axial
        # coordinates. The unmodified world-space state remains in the solver.
        render=copy.copy(b);render.p=b.p.copy()
        for i in np.flatnonzero(b.bond):
            render.p[i+6]=b.p[i]+(b.p[6+i]-b.p[i])@e.rot[i]@sf.rx(b.angle[i])
        data0=self.fields.solve(render,new,data)
        self.data=data0
        for j in e.sticks:
            a=e.pos[j]
            # Material follows the measured free rigid body's orientation.
            x=sf.tube(a+e.rot[j][:,0]*-.102,a+e.rot[j][:,0]*.102,.00195,.004,n=20)
            data0['stick_'+str(j)]=data('',x,[.51,.194,.056],.35,21)
        if b.packets:
            sift=[(mw,x) for lot,mw,x,*_ in b.packets if lot=='sift']
            if sift:
                amount,points=map(np.asarray,zip(*sift))
                r=(amount*1e-6*.75/(np.pi*.68))**(1/3)
                data0['dusting']=data('',sf.beads(points,r[:,None],7),[.88,.82,.65],.38,21.)
        # Exclude the decorative second spoon. All visible movable tools have physical bodies.
        for key in ['secondSpoon','secondCup']:
            data0.pop(key,None)
        static={'board','dish','bindBowl','handle','grip','sideA0','sideA1','sideB0','sideB1','dock0','dock1','dock2'}
        edits=[]
        for k in set(self.meshes)-data0.keys()-static-self.hidden:
            edits.append((self.attrs[k][0],'invisible'))
            self.hidden.add(k)
            self.kelvin.pop(ROOT+k,None)
        for k,(x,faces,rgb,rough,temp,metal,opac) in data0.items():
            if not len(x):continue
            world=self.orient(k,x)
            if isinstance(world,tuple):pts,bounds=world
            else:pts,bounds=np.ascontiguousarray(world,dtype=np.float32),None
            if k not in self.meshes:self.create(k)
            old=self.cache.get(k)
            visibility,counts,indices,positions,extent,colors=self.attrs[k]
            if old is None or k in self.hidden:
                edits.append((visibility,'inherited'))
                self.hidden.discard(k)
            if old is None or faces.shape!=old[0] or len(pts)!=len(old[1]):
                edits.append((counts,Vt.IntArray.FromNumpy(np.full(len(faces),4,dtype='i'))))
                edits.append((indices,Vt.IntArray.FromNumpy(np.ascontiguousarray(faces.ravel(),dtype='i'))))
            if old is None or pts[0,0]!=old[1][0,0] or not np.array_equal(pts,old[1]):
                edits.append((positions,owner(pts)))
                # float32 min and max commute with casting finite doubles.
                if bounds is None:bounds=np.array([[pts[:,j].min() for j in range(3)],[pts[:,j].max() for j in range(3)]],dtype='f')
                edits.append((extent,as_v(bounds)))
            if old is None or (rgb is not old[2] and not np.array_equal(rgb,old[2])):
                edits.append((colors,as_v(np.maximum(0,rgb))))
            params=(rough,metal,opac)
            if old is None or old[3]!=params:
                for j,(inp,v) in enumerate(zip(self.meshes[k][1],params)):
                    if old is None or v!=old[3][j]:edits.append((inp,v))
            self.kelvin[ROOT+k]=273.15+(b.plate if k=='dish' else temp)
            self.cache[k]=(faces.shape,pts,rgb,params)
        self.kelvin[ROOT+'dish']=b.plate+273.15
        flame='inherited' if b.power>0 else 'invisible'
        if flame!=self.last_flame:
            edits.append((e.flame.CreateVisibilityAttr(),flame))
            self.last_flame=flame
        # Group changes only after computing the entire same-tick publication.
        # No scene queries or simulation steps while the block is open.
        with Sdf.ChangeBlock():
            for attr,value in edits:
                if not attr.Set(value):raise RuntimeError('incomplete pocket publication')
    def close(self):
        self.cache.clear()
        self.data.clear()
