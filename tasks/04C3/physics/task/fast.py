"""Vector field evaluation, without any temporal interpolation or geometry LOD."""
from .bake import basis
from .surfaces import *
import ctypes as ct
import os
from functools import cache
from concurrent.futures import ThreadPoolExecutor
from pxr import Vt

lib=ct.CDLL(os.getenv('POCKET_LIBRARY',str(Path(__file__).resolve().parents[1]/'mesh.so')))
lib.geometry.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p]
lib.geometry.restype=None
smooth_names=('pork','matrix','skin','face','spoon','perilla','reduction','pocket')

def output_vectors(n):
    # Allocate a new, private array for one complete native write. Never borrow
    # a stage attribute or recycle a Vt array (its storage is copy-on-write).
    # NumPy is the read-only consumer. Its memoryview retains the Vt owner.
    if n>=2048:
        owner=Vt.Vec3fArray(n)
        a=np.asarray(owner)
        if (isinstance(a.base,memoryview) and a.base.obj is owner and a.dtype==np.float32
                and a.shape==(n,3) and a.strides==(12,4) and a.flags.aligned):
            return a
    return np.empty((n,3),np.float32)

def usd_vectors(a,color=False):
    # Geometry has joined. Publish the owner exactly once and keep it immutable
    # through all previous-state comparisons and parallel audits.
    if color and a.min()<0:
        return Vt.Vec3fArray.FromNumpy(np.maximum(a,0.))
    if isinstance(a.base,memoryview) and isinstance(a.base.obj,Vt.Vec3fArray):
        return a.base.obj
    return Vt.Vec3fArray.FromNumpy(a)

@cache
def templates():
    # Work solely with rest UVs to establish the field dimensions.
    shapes={}
    grain={}
    for i in range(6):
        f=basis(i)
        assert len(f)==15
        dims=[(119,25),(119,25),(119,89),None,(103,6,10),(161,83),None,(57,6,9),
              (44,21),(43,32),(43,32),None,(129,5,7),(145,22,10),(95,136)]
        assert [a.shape[1] for a in f.values()]==[12]*4+[3,15,3,3,4,4,4,3,3,18,18]
        for (k,a),shape in zip(f.items(),dims):
            if shape:
                assert len(a)==math.prod(shape) and a.flags.c_contiguous
                shapes[k]=quads(shape)
        # Independent random fields for stem/calyx and excess starch.
        rng=np.random.default_rng(473+i)
        rng.random((44,21));rng.random((2,43,32))
        x=rng.uniform(.539,.922,129);rng.uniform(-.87,.87,129)
        dust=PREP[i]+xyz(x*.054-.013,rng.normal(0,.018,len(x)),.00012)
        grain[i]=beads(dust,[.00046,.00041,.00015],5)
    return shapes,grain

@lru_cache(48)
def inclusions(i,leekcut):
    # Offsets only. The onion source moves with its node, and the inclusions
    # use the same per-substep spoon and gap deformation as the pork.
    rng=np.random.default_rng(332+i)
    centers=rng.random((round(52*min(1.,leekcut/37)),3))-.5
    leek=beads(centers*[.039,.031,.013],[.0018,.0013,.0014],6)
    pepper=beads(rng.uniform([-.014,-.013,.006],[.013,.013,.009],(21,3)),.00038,5)
    return centers*[.061,.043,.014],leek,pepper

@lru_cache(24)
def offcut(i,trim,dusted):
    parts=[]
    def add(*args):parts.append(args)
    rng=np.random.default_rng(473+i)
    rng.random((44,21));rng.random((2,43,32))
    rng.random((2,129))
    if dusted:rng.normal(0,.018,129)
    j=i//2;D0=D[i]
    if i%2==0:
        x,v=grid(22,64);th=v*2*pi
        # Offcut rests on the far side of its own trim station.
        off=RAW[i]+[-D0/2-.041*trim,0,-.006*trim]
        rr=profile(j,0)*(.99-.54*x**2)*(1+.083*np.cos(6*th+j))
        a=xyz(-.019*x+.007*np.cos(th*6+j)*np.exp(-x*7),rr*np.cos(th),rr*np.sin(th))
        add('calyx%d'%j,a+off,col([.026,.016,.029],1+.28*np.cos(th*6+j)+.14*rng.random(x.shape)),.55,21)
        add('stem%d'%j,tube(off+[-.016,0,0],off+[-.033,.003,.003],.006,.004),[.046,.044,.029],.55,21)

    return parts

def pieces(b,previous):
    shapes,grain=templates()
    controls=np.empty((6,33),float)
    fields=np.zeros((6,17,4),np.uintp)
    owners=[]
    data={}
    for i in range(6):
        q=b.soft[i];g=min(1,b.coat[i]*.32)
        wet=1-exp(-b.oil[i]*.36-b.film[i,1]*1.75)
        intensity=b.film_solids[i,1]/max(.01,b.film[i,1])
        facewet=1-exp(-1.03*b.film[i,0]-.39*b.oil[i])
        sauce=clip(1-np.exp(-1.45*b.film[i,0]))
        T=b.T[i,3];coag=1-exp(-max(0,T-48)*.08)
        coat=1-exp(-.75*b.coat[i]-.25*b.oil[i])
        dry=min(1.,b.evap[i,1]/1.2)
        crust=coag*(.62*b.brown[i,0]+.38*dry)
        angle=(1-b.pack[i])*b.tack*(.22*sin(i+b.mix_angle*4)+.06)
        grab=b.tag=='pack' and b.i==i and b.lift_tool
        plane=0.
        if b.soft[i]>.01 and b.support[i]>0:
            loc=b.p[i,:2]
            plane=PAN[2] if norm(loc-PAN[:2])<.137 else PL[2] if norm(loc-PL[:2])<.142 else B[2]
        controls[i]=[*b.p[i],*b.p[i+6],*b.p[SP],R[i],D[i],b.angle[i],q,b.gap[i],plane,wet,g,intensity,b.brown[i,1],
            facewet,sauce,b.brown[i,0],b.tack,b.pack[i],b.set[i],coag,crust,coat,angle,b.bond[i],
            grab and b.gap[i]>.012,spoon_support(b,i),-pi/2*smooth((b.u-.23)/.21)]
        skin=(.232-.083*wet,b.T[i,2],0.,1.,None)
        slot=(.32,b.T[i,1],0.,1.,None)
        props=[skin,skin,skin,None,(.051,b.T[i,2],.012,.72,[.218,.058,.009]) if b.film[i,1]>.04 else None,
            (.36-.251*facewet-.046*sauce,b.T[i,0],.08*sauce,1.,None),None,
            (.36-.19*g,b.T[i,0],0.,1.,lerp([.595,.453,.21],[.24,.068,.009],q)),
            (.38,b.T[i,1],0.,1.,None),slot,slot,None,
            (.49,b.T[i,1],0.,1.,lerp([.94,.91,.85],[.51,.28,.095],q)) if b.dust[i]>0 else None,
            (.207+.043*dry-.117*coat,T,0.,1.,None),(.231+.041*dry-.171*coat,T,0.,1.,None) if b.tack>.001 else None]
        for j,((k,d),prop) in enumerate(zip(basis(i).items(),props)):
            fields[i,j,0]=d.ctypes.data
            if prop is None:continue
            rough,temp,metal,opac,color=prop
            pts=output_vectors(len(d))
            rgb=output_vectors(len(d)) if color is None else np.empty_like(pts)
            if color is not None:rgb[:]=color
            fields[i,j,1:]=pts.ctypes.data,rgb.ctypes.data,len(pts)
            data[k]=(pts,shapes[k],rgb,float(rough),float(temp),float(metal),float(opac))
        if b.leekcut or b.dispensed['black_pepper']:
            centers,leek,pepper=inclusions(i,b.leekcut)
            owners.extend((leek,pepper))
            v=b.leek_g/G['long_onion']
            # Transform the small solids in the same native pass as the mince.
            for j,key,local,enabled,c,temp,rough in [
                (15,'leek_bits',leek,b.leekcut,lerp([.76,.836,.489],[.418,.262,.114],b.set[i]),T if v>.5 else 21.,.43),
                (16,'pepper',pepper,b.dispensed['black_pepper'],[.036,.015,.008],T,.58)]:
                if not enabled:continue
                pos=np.empty((local.size//3,3),'f')
                color=np.empty_like(pos);color[:]=c
                if j==15 and v<1:
                    src=beads(b.p[ON]+[0,0,.002]+centers,[.0018,.0013,.0014],6)
                    pos[:]=lerp(src,pocket(b,i,local),v).reshape(-1,3)
                else:
                    assert local.dtype==np.float64 and local.flags.c_contiguous
                    fields[i,j]=local.ctypes.data,pos.ctypes.data,0,len(pos)
                data[key+str(i)]=(pos,quads(local.shape[:-1]),color,rough,float(temp),0.,1.)
    return data,geometry(data,previous,controls.ctypes.data,fields.ctypes.data)

@lru_cache(96)
def solid_color(n,rgb):
    colors=np.empty((n,3),np.float32)
    colors[:]=rgb
    colors.setflags(write=False)
    return colors

def aux(b,static=False):
    data={}
    def add(k,p,c,r,T,metal=0,opacity=1):
        shape=p.shape
        if isinstance(c,list) and len(c)==3:
            colors=solid_color(p.size//3,tuple(c))
        else:
            colors=np.ascontiguousarray(np.broadcast_to(c,shape).reshape(-1,3),dtype=np.float32)
        data[k]=(np.ascontiguousarray(p.reshape(-1,3),dtype=np.float32),quads(shape[:-1]),colors,float(r),float(T),float(metal),float(opacity))
    if static:table(add)
    kitchen(add,b);tools(add,b);greens(add,b)
    for i in range(6):
        if b.dust[i]>0:add('residue%d'%i,templates()[1][i],[.77,.749,.66],.75,21)
        if not i%2:
            for args in offcut(i,b.trim[i//2],b.dust[i]>0):add(*args)
    return data

def geometry(data,previous,controls=None,parts=None):
    blocks=np.zeros((len(data),11),np.uintp)
    attrs={}
    for j,(k,(p,f,c,*_)) in enumerate(data.items()):
        a=output_vectors(len(p)) if k.startswith(smooth_names) else None
        e=np.empty((2,3),np.float32)
        old=previous.get(k)
        # Keep old and current owners alive through the synchronous native call.
        # A topology change also needs fresh normals, even at equal vertex count.
        assert p.shape==c.shape and p.dtype==c.dtype==np.float32
        assert p.flags.c_contiguous and c.flags.c_contiguous
        blocks[j,:7]=p.ctypes.data,f.ctypes.data,a.ctypes.data if a is not None else 0,e.ctypes.data,len(p),len(f),c.ctypes.data
        if old is not None and old[0].shape==p.shape:
            if old[1] is f:blocks[j,7]=old[0].ctypes.data
            blocks[j,8]=old[2].ctypes.data
        attrs[k]=a,e,blocks[j,9:]
    lib.geometry(len(data),blocks.ctypes.data,controls,parts)
    return attrs

class Build:
    def __init__(self):
        templates()
        self.worker=ThreadPoolExecutor(1)
    def prepare(self,b,previous,static=False):
        future=self.worker.submit(pieces,b,previous)
        d=aux(b,static)
        attrs=geometry(d,previous)
        tissue,fields=future.result()
        d.update(tissue)
        attrs.update(fields)
        return d,attrs
    def close(self):
        self.worker.shutdown()

lib.clearance.argtypes=[ct.c_void_p]*3
lib.clearance.restype=None

def gap_test(b,data):
    controls=np.zeros((6,33),float)
    fields=np.zeros((6,4,4),np.uintp)
    result=np.zeros((6,4),float)
    for i in np.flatnonzero(b.bond):
        controls[i,:3]=b.p[i]
        controls[i,9:14]=R[i],D[i],b.angle[i],b.soft[i],b.gap[i]
        for n,stem in enumerate(('pork','matrix','leek_bits','pepper')):
            if (k:=stem+str(i)) in data:
                p=data[k][0]
                fields[i,n,1]=p.ctypes.data
                fields[i,n,3]=len(p)
    lib.clearance(controls.ctypes.data,fields.ctypes.data,result.ctypes.data)
    return [dict(id=i,points=int(num),outside=int(bad),min_clearance_m=low,open_end_m=end) if num else None
            for i,(num,bad,low,end) in enumerate(result)]
