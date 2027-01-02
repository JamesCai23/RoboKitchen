"""Rendered material boundaries for the live scene. Geometry in metres."""
from .recipe import *
from . import winding,wet,batches
from pxr import UsdGeom as G,UsdShade as Sh,Sdf,Gf,Vt,Usd
from functools import lru_cache
from ctypes import memmove, CDLL, c_void_p, c_size_t, c_int
_memcmp=CDLL(None).memcmp
_memcmp.argtypes=(c_void_p,c_void_p,c_size_t)
_memcmp.restype=c_int

def packed_array(values,cls=Vt.Vec3fArray):
    # Allocate a new, uniquely owned POD array for every changed field.
    # This is the only write, before the value can be borrowed by USD.
    # Never reuse storage returned by Get(), a prim or a previous exposure.
    if values.nbytes<12288 or not values.flags.c_contiguous:
        return cls.FromNumpy(values)
    value=cls(len(values))
    storage=np.asarray(value)
    if (storage.dtype!=values.dtype or storage.shape!=values.shape or
            not storage.flags.c_contiguous or storage.flags.owndata or
            storage.base is None):
        return cls.FromNumpy(values)
    memmove(storage.ctypes.data,values.ctypes.data,values.nbytes)
    return value

def different(a,b):
    # Packed float32 buffers on both sides. A mismatch on signed zero is
    # harmless, and there is no full-size temporary equality mask.
    return b is None or a.shape!=b.shape or _memcmp(a.ctypes.data,b.ctypes.data,a.nbytes)!=0

@lru_cache(None)
def quad_counts(count):
    return Vt.IntArray.FromNumpy(np.full(count,4,'i'))

@lru_cache(64)
def fixed_indices(n,h,w):
    return Vt.IntArray.FromNumpy(grid(n,h,w).ravel())

CREAM=(.81,.76,.645)
STEEL=(.39,.42,.44)
IRON=(.025,.028,.035)
OAK=(.30,.13,.049)
CER=(.84,.824,.77)
WHITE=(.92,.86,.69)
Z=A([0.,0.,1.])
@lru_cache(None)
def grid(n,w,m,loop=False):
    q=np.arange(w*m).reshape(w,m)
    b=np.stack([q,np.roll(q,-1,1),np.roll(np.roll(q,-1,1),-1,0),np.roll(q,-1,0)],-1)
    if not loop:b=b[:-1]
    return (b.reshape(1,-1,4)+(w*m*np.arange(n)[:,None,None])).reshape(-1,4).astype('i')
def normalize(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)
def rot(q):
    return A([[cos(q),sin(q),0],[-sin(q),cos(q),0],[0,0,1]])
def lathe(p,profile,m=96):
    r,h=A(profile).T
    t=np.arange(m)*2*pi/m
    return A(p)+np.stack([r[:,None]*np.cos(t),r[:,None]*np.sin(t),h[:,None]+0*t],-1)
def tube(lines,r,m=12):
    x=np.asarray(lines,float).reshape(-1,len(np.asarray(lines)[-1]) if np.ndim(lines)==3 else len(lines),3)
    delta=normalize(np.diff(x,axis=1))
    tan=normalize(np.concatenate([delta[:,:1],delta[:,1:]+delta[:,:-1],delta[:,-1:]],1))
    # transport using a stable local basis
    up=np.broadcast_to([0.,0.,1.],tan.shape).copy()
    up[abs(tan[:,:,2])>.92]=[0,1,0]
    a=normalize(np.cross(tan,up))
    b=np.cross(tan,a)
    t=np.arange(m)[None,None,:,None]*2*pi/m
    return x[:,:,None,:]+(a[:,:,None,:]*np.cos(t)+b[:,:,None,:]*np.sin(t))*r
@lru_cache(64)
def ell_basis(m,n):
    t=np.linspace(-pi/2+.001,pi/2-.001,n)[:,None]
    return lathe([0,0,0],np.column_stack([np.cos(t),np.sin(t)]),m)
def ell(points,size,m=28,n=18,pear=0,seed=0):
    p=np.asarray(points).reshape(-1,1,1,3)
    v=ell_basis(m,n)
    if not pear:return p+v*np.asarray(size).reshape(-1,1,1,3)
    w=np.arange(len(p))[:,None,None]+seed
    f=(1-pear*v[:,:,2])*(1+pear*.135*np.sin(w*4+v[:,:,0]*8+v[:,:,1]*5))
    return p+v*np.asarray(size).reshape(-1,1,1,3)*np.stack([f,f,1+f*0],-1)
def cutbox(pos,size,exponent=.14,steps=12):
    # A single sampled superellipsoid with bevelled cut edges
    v=ell([[0,0,0]],[1,1,1],4*steps,steps+1)[0]
    return np.asarray(pos)+(np.sign(v)*abs(v)**exponent)*np.asarray(size)*.5
def rounded(c,size,bevel=.002):
    x,y,z=np.asarray(size)*.5
    e=min(x*.85,y*.85,z*.85,bevel)
    rings=[]
    for dz,b in [(-z,.0005),(-z,e),(-z+.36*e,.84*e),(-z+e,0),(z-e,0),(z-.36*e,.84*e),(z,e),(z,.0005)]:
        ang=np.arange(4)[:,None]*pi/2+np.linspace(.001,pi/2-.001,7)
        a=np.cos(ang).ravel()
        v=np.sin(ang).ravel()
        q=np.column_stack([(x-2*e)*np.sign(a)+(2*e-b)*a,(y-2*e)*np.sign(v)+(2*e-b)*v,0*a+dz])
        if b==.0005 and abs(dz)==z:q[:,:2]*=.0001
        rings.append(q)
    return np.asarray(c)+np.stack(rings)
class Surface:
    def __init__(self,stage):
        self.stage=stage
        self.mesh={}
        self.shader_params={}
        self.material={}
        self.fields={}
        self.rendered=set()
        self.topology={}
        self.previous_points={}
        self.previous_colors={}
        self.previous_extents={}
        self.color_attr={}
        self.rod_order=None
        self.rod_input=None
        self.mesh_buffers=[tuple(np.empty((M,49,16,3),np.float32) for _ in range(3)) for i in range(2)]
        self.buffer_index=0
        self.meat_input=None
        self.draw_cache={}
        self.edits=[]
        self.pork_tissue=None
        self.prior_visibility=set()
        self.prior_flame=None
        self.fixed=set()
        self.rng=np.random.default_rng(10004)
        self.shredvec=self.rng.uniform(-1,1,(2,800,1,3))*[.005,.006,.0013]
        self.jitter=self.rng.uniform(.86,1.07,(M,1,1,1))
        self.pepv=self.rng.normal(0,[.025,.024,.001],(5,114,3))
        self.pores=self.rng.normal(0,.054,(80,15,56))
        self.pepv[:,:,:2]*=np.minimum(1.,.051/(np.linalg.norm(self.pepv[:,:,:2],axis=2,keepdims=True)+1.e-12))
        from .strands import solver
        self.extrema=solver()[0].extrema
        self.station()
        self.flush()
        self.fixed=self.rendered.copy()
    def mat(self,col,rough,metal,opacity):
        key=(tuple(col),rough,metal,opacity)
        if key not in self.material:
            path='/World/CarbonaraLooks/L'+str(len(self.material))
            mat=Sh.Material.Define(self.stage,path)
            sh=Sh.Shader.Define(self.stage,path+'/Surface')
            sh.CreateIdAttr('UsdPreviewSurface')
            color=sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f)
            color.Set(Gf.Vec3f(*map(float,col)))
            sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(float(rough))
            sh.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(float(metal))
            if opacity<1:sh.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(float(opacity))
            mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
            self.material[key]=(mat,color)
        return self.material[key]
    def unchanged(self,name,*args):
        # Small, exact input keys. Keep no references to mutable solver arrays.
        key=tuple(v.tobytes() if isinstance(v,np.ndarray) else v for v in args)
        if key==self.draw_cache.get(name):return True
        self.draw_cache[name]=key
        return False
    def retain(self,name,T=20.):
        self.fields['/World/Food/'+name]=float(T)
        self.rendered.add(name)
        if name not in self.prior_visibility:
            self.edits.append((self.mesh[name].GetVisibilityAttr(),'inherited'))
    def put(self,name,q,col,T=20.,rough=.34,metal=0.,op=1.,vary=False):
        v=np.asarray(q,dtype=np.float32)
        if not v.size:return
        if v.ndim==3:v=v[None]
        n,h,w,_=v.shape
        pts=np.ascontiguousarray(v.reshape(-1,3))
        path='/World/Food/'+name
        if name not in self.mesh:
            m=G.Mesh.Define(self.stage,path)
            m.CreateDoubleSidedAttr(True)
            m.CreateSubdivisionSchemeAttr('none')
            self.mesh[name]=m
            if vary:
                # Independent shader per variable field. Also supply primvar
                # colors for viewers that display the unbound USD surface.
                shader=Sh.Material.Define(self.stage,'/World/CarbonaraLooks/V_'+name)
                sh=Sh.Shader.Define(self.stage,str(shader.GetPath())+'/Surface')
                sh.CreateIdAttr('UsdPreviewSurface')
                clr=sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f)
                sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(float(rough))
                reader=Sh.Shader.Define(self.stage,str(shader.GetPath())+'/Read')
                reader.CreateIdAttr('UsdPrimvarReader_float3')
                reader.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('displayColor')
                clr.ConnectToSource(reader.CreateOutput('result',Sdf.ValueTypeNames.Float3))
                shader.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
                self.color_attr[name]=m.CreateDisplayColorPrimvar('vertex').GetAttr()
            else:shader=self.mat(col,rough,metal,op)[0]
            Sh.MaterialBindingAPI.Apply(m.GetPrim()).Bind(shader)
        m=self.mesh[name]
        if self.topology.get(name)!=v.shape:
            f=grid(n,h,w)
            self.edits.append((m.GetFaceVertexCountsAttr(),quad_counts(len(f))))
            if name!='spaghetti':
                self.edits.append((m.GetFaceVertexIndicesAttr(),fixed_indices(n,h,w)))
            self.topology[name]=v.shape
        if name=='spaghetti' and self.rod_order is not getattr(self,'published_order',None):
            ordered=batches.faces(grid(n,h,w),self.rod_order)
            self.edits.append((m.GetFaceVertexIndicesAttr(),packed_array(ordered.ravel(),Vt.IntArray)))
            self.published_order=self.rod_order
        # Keep read-only views of the exact Vt buffers already given to USD.
        # No solver allocation is borrowed across draws.
        if different(pts,self.previous_points.get(name)):
            value=packed_array(pts)
            self.edits.append((m.GetPointsAttr(),value))
            self.previous_points[name]=np.asarray(value)
            bounds=np.empty((2,3),np.float32)
            self.extrema(len(pts),pts,bounds)
            if not np.array_equal(bounds,self.previous_extents.get(name)):
                self.edits.append((m.GetExtentAttr(),Vt.Vec3fArray.FromNumpy(bounds)))
                self.previous_extents[name]=bounds
        if vary:
            colors=np.ascontiguousarray(np.broadcast_to(np.asarray(col,'f'),v.shape).reshape(-1,3))
            if different(colors,self.previous_colors.get(name)):
                value=packed_array(colors)
                self.edits.append((self.color_attr[name],value))
                self.previous_colors[name]=np.asarray(value)
        self.retain(name,T)
    def flush(self):
        # Prim creation, binding, attribute lookup and stage reads are outside
        # the block. Commit the resolved attribute values before Kit can render.
        with Sdf.ChangeBlock():
            for attr,value in self.edits:
                if not attr.Set(value):raise RuntimeError('USD publication failed')
        self.edits.clear()
    def station(self):
        put=self.put
        # The chopping insert is seated flush in this recess at reset.
        put('board',rounded(TRAY-[0,0,.014],[.404,.230,.012],.004),(.748,.717,.612))
        x,y=MEAT[:2]
        gap=.0006
        dx=board.HALF+gap
        dy=board.WIDTH*.5+gap
        for i,(x0,x1,y0,y1) in enumerate([
                (.608,x-dx,.009,.239),(x+dx,1.012,.009,.239),
                (x-dx,x+dx,.009,y-dy),(x-dx,x+dx,y+dy,.239)]):
            put('boardTop'+str(i),rounded([.5*(x0+x1),.5*(y0+y1),.931],
                [x1-x0,y1-y0,.008],.0006),(.748,.717,.612))
        put('edge',rounded(TRAY+[0,.111,.0003],[.18,.012,.001]),(.038,.35,.35))
        put('tray',rounded(DRY-[0,0,.0025],[.281,.101,.005],.002),CER)
        # A hanging scrap bowl with a rolled lip resting in a counter-edge ring.
        for t in [-1,1]:
            put('scrapBracket'+str(t+1),tube(WASTE+A([[t*.075,.153,-.012],[t*.075,.132,-.012],[t*.075,.118,.014],[t*.075,.078,.028]]),.003),STEEL,metal=.9)
        put('scrapRing',lathe(WASTE,[(.109,.025),(.115,.025),(.115,.029),(.109,.029)]),STEEL,metal=.88)
        put('waste',lathe(WASTE,[(0,-.015),(.094,-.015),(.113,.037),(.108,.038),(.088,0),(0,0)]),(.132,.23,.267))
        put('potshell',lathe(POT,[(0,-.008),(.132,-.008),(.144,-.001),(.146,.11),(.145,.117),(.142,.118),(.14,.114),(.14,.009),(.136,.002),(.129,0),(0,0)]),IRON,rough=.33,metal=.38)
        for i in [-1,1]:
            put('potEar'+str(i+1),tube(POT+A([[.14*i,-.041,.085],[.173*i,-.037,.09],[.188*i,-.022,.09],[.188*i,.022,.09],[.173*i,.037,.09],[.14*i,.041,.085]]),.006),STEEL,metal=.92)
        for i,p in enumerate(PLATES):
            put('plate'+str(i),lathe(p,[(0,-.006),(.05,-.006),(.05,-.011),(.055,-.011),(.056,-.006),(.082,.003),(.096,.016),(.126,.023),(.13,.025),(.13,.027),(.128,.028),(.112,.027),(.093,.023),(.079,.013),(.070,.006),(.057,.001),(.048,0),(0,0)],128),CER,rough=.18)
        put('rasp_bin',lathe(GRATE-[0,0,.053],[(0,-.007),(.067,-.007),(.077,.042),(.075,.043),(.065,0),(0,0)]),STEEL,metal=.88)
        for i in range(2):
            put('graterRail'+str(i),rounded(GRATE+[0,(-1+2*i)*.034,-.005],[.164,.004,.012]),STEEL,metal=.86)
        put('measure',lathe(CUP,[(0,-.009),(.037,-.009),(.043,.067),(.04,.069),(.035,0),(0,0)]),(.58,.707,.76),op=.38)
    def pork(self,s):
        # Same 3-D tissue coordinates on both sides of every cutting plane.
        # The unfractured portion is continuous across future knife planes.
        # Draw only exterior and broken interfaces. Keep the 3-D tissue field
        # in the original slab coordinates when pieces move or turn.
        xs=np.r_[0,np.flatnonzero(s.cuts[:9]>.083)+1,10]
        ys=np.r_[0,np.flatnonzero(s.cuts[9:]>.083)+1,8]
        # Material coordinates depend on fracture planes, not the live pose.
        key=tuple(xs),tuple(ys)
        if self.pork_tissue is None or key!=self.pork_tissue[0]:
            groups=[np.arange(80).reshape(10,8)[x:X,y:Y].ravel()
                    for x,X in zip(xs,xs[1:]) for y,Y in zip(ys,ys[1:])]
            n=len(groups)
            ids=np.array([g[0] for g in groups])
            dims=np.array([np.ptp(s.org[g],axis=0)+.011 for g in groups])
            offsets=np.array([s.org[g].mean(0) for g in groups])
            # Dense tapered rings across the broad top and bottom for fat seams.
            h=16 if n==80 else 40
            m=56 if n==80 else 156
            a=np.linspace(-1,1,h)
            zeta=np.sign(a)*np.sin(np.pi*.5*np.abs(a))**.52
            t=np.arange(m)*2*pi/m
            profile=np.stack([np.cos(t),np.sin(t)],-1)
            profile=np.sign(profile)*np.abs(profile)**.28
            rs=np.maximum(1.e-21,1-abs(zeta)**10)**.1
            v=np.empty((n,h,m,3))
            v[...,:2]=.5*dims[:,None,None,:]*profile[None,None]*rs[None,:,None,None]
            v[...,2]=.00535*zeta[None,:,None]
            x,y,z=(v+np.column_stack([offsets,np.zeros(n)])[:,None,None]).transpose(3,0,1,2)*1000
            layer=z+.16*y+1.18*np.sin(.16*x+.31*y)+.46*np.sin(.93*y+.33*x)
            lean=np.clip(.5+(.63*np.sin(layer*1.16)+.31*np.sin(.34*x+.28*y)+.15*np.cos(.76*y)+.17)*3,0,1)
            crust_gain=1+.19*np.sin(1.2*x+1.6*z)
            raw=lean[...,None]*[.43,.074,.061]+(1-lean[...,None])*[.855,.651,.49]
            gold=lean[...,None]*[.133,.022,.007]+(1-lean[...,None])*[.433,.168,.039]
            ridges=np.sin(.32*x+.13*y+1.34*z)*np.cos(y*.84+x*.77)
            pores=.077*np.sin(x*3.8+y*1.11)*np.cos(3.77*z+.37*y)
            tone=1+pores[...,None]+.06*ridges[...,None]
            gloss=np.clip(.32-.23*ridges+.07*np.sin(y+z),0,.62)[...,None]
            profile=np.concatenate((v,ridges[...,None],lean[...,None],raw,gold-raw,crust_gain[...,None],tone,gloss),axis=-1)
            self.pork_tissue=key,groups,ids,np.ascontiguousarray(profile,dtype=float)
        _,groups,ids,profile=self.pork_tissue
        ctr=s.pork if len(ids)==80 else np.array([s.pork[g].mean(0) for g in groups])
        states=np.ascontiguousarray(np.column_stack([ctr,s.angle[ids],s.insert.roll[ids],s.loss[ids],s.render[ids],
             s.cooked[ids],np.full(len(ids),s.coat)]),dtype=float)
        n,h,m,stride=profile.shape
        assert stride==14 and states.shape==(n,9)
        if self.meat_input is not None and key==self.meat_input[0] and np.array_equal(states,self.meat_input[1]) and s.action!='tip':
            self.retain('pancetta',s.skin.mean())
            return
        self.meat_input=(key,states)
        shape=(2,n,h,m,3)
        if getattr(self,'meat_shape',None)!=shape:
            self.meat_shape=shape
            self.meat_work=np.empty(shape)
        q,color=self.meat_work
        self.pork_bottom=np.empty(n)
        s.p.f.protein(n,h*m,profile,states,q,color,self.pork_bottom)
        if s.action=='tip' and len(q)==80 and s.insert.bearing.any():
            up=decant.rotation(s.insert.pitch)[2]
            face=((q-s.insert.lip)@up).min(axis=(1,2))
            self.mesh_checks['board_minmax_signed_m']=[face[s.insert.bearing].min(),face[s.insert.bearing].max()]
        self.put('pancetta',q,color,s.skin.mean(),.29,vary=True)
        rough=np.float32(.29-.1*float(s.coat))
        if rough!=self.shader_params.get('pancetta'):
            shader=Sh.Shader.Get(self.stage,'/World/CarbonaraLooks/V_pancetta/Surface')
            self.edits.append((shader.GetInput('roughness').GetAttr(),float(rough)))
            self.shader_params['pancetta']=rough
    def prepare_pasta(self,s):
        # Only data used by wet.native_mesh can invalidate a section.
        # Clip/tip witnesses, temperature and free water are always current.
        p=s.p
        mode=2 if s.action=='twist' else int(s.effector=='tongs')
        key=(p.h,mode,p.fork.pose[4] if mode==2 else s.opening if mode else None)
        arrays=(p.x,p.radius,s.coating)
        if mode:arrays+= (s.tool,)
        if mode==2:arrays+= (p.fork.tines(),)
        old=self.rod_input
        if old is not None and key==old[0] and all(np.array_equal(a,b) for a,b in zip(arrays,old[1])):
            return None
        order=self.rod_order
        if old is None or not np.array_equal(p.x,old[1][0]):
            area=batches.locality(p.x,order) if order is not None else None
            if order is None or area>1.80*self.order_area:
                proposed=batches.section_order(p.x)
                new_area=batches.locality(p.x,proposed)
                if order is None or area>1.8*new_area:
                    order=proposed
                self.order_area=min(area,new_area) if area is not None else new_area
        # Only one geometry job is in flight. The previous frame keeps
        # its own rings until all contact evidence has been written.
        self.buffer_index=1-self.buffer_index
        return (key,tuple(a.copy() for a in arrays)),order,wet.native_mesh(s,self.jitter,self.mesh_buffers[self.buffer_index])
    def pasta(self,s,pending=None):
        result=self.prepare_pasta(s) if pending is None else pending.result()
        temp=s.sT+min(1.,s.coat)*.64*(s.eggT-s.sT)
        if result is not None:
            self.rod_input,self.rod_order,mesh_data=result
            q,surf_normal,color,film,checks=mesh_data
            self.cached_rings=q,checks
        else:
            q,checks=self.cached_rings
            self.retain('spaghetti',temp)
        self.mesh_checks.update(checks)
        self.near_rod_ids=np.flatnonzero((np.linalg.norm(s.p.x-s.tool,axis=2)<.155).any(1))
        self.near_rings=q[self.near_rod_ids]
        m=q.shape[2]
        hit=np.flatnonzero(s.p.fork.contacts[:,0])
        if len(hit):j=s.p.fork.contacts[hit,1].astype(int)
        self.fork_segments=np.empty((0,3,m,3),dtype='f')
        if len(hit):
            idx=(2*j[:,None]+[-1,0,1]).clip(0,q.shape[1]-1)
            segment=q[hit[:,None],idx]
            tine=s.p.fork.tines()[s.p.fork.contacts[hit,0].astype(int)-1]
            d=segment-tine[:,None,None,:]
            d[...,2]-=np.clip(d[...,2],0,winding.LENGTH)
            gaps=np.linalg.norm(d,axis=3)-winding.TIP
            self.fork_segments=segment
            self.mesh_checks.update(fork_ring_gap_m=np.percentile(gaps.min(axis=(1,2)),[0,50,100]),
                                    fork_low_m=float(tine[:,2].min()-winding.TIP),
                                    fork_pasta_top_m=float(q[hit,...,2].max()))
        if result is not None:
            self.put('spaghetti',q,color,temp,.265,vary=True)
            mesh=self.mesh['spaghetti']
            if 'wet' not in self.shader_params:
                mesh.SetNormalsInterpolation('vertex')
                shader=Sh.Shader.Get(self.stage,'/World/CarbonaraLooks/V_spaghetti/Surface')
                self.wet_inputs=[shader.CreateInput(k,Sdf.ValueTypeNames.Float).GetAttr()
                                 for k in ('roughness','clearcoat','clearcoatRoughness','ior')]
            if different(surf_normal,getattr(self,'last_normals',None)):
                value=packed_array(surf_normal.reshape(-1,3))
                self.edits.append((mesh.GetNormalsAttr(),value))
                self.last_normals=np.asarray(value).reshape(surf_normal.shape)
            param=np.float32([max(.145,.46-.16*float(s.p.h)-.18*film),.98*film,.123+.07*(1.-film),1.47])
            old=self.shader_params.get('wet')
            for j,attr in enumerate(self.wet_inputs):
                if old is None or old[j]!=param[j]:self.edits.append((attr,float(param[j])))
            self.shader_params['wet']=param
        if s.film.beads:
            pts=np.array([a[0] for a in s.film.beads])
            r=(np.array([a[2] for a in s.film.beads])*1e-6*3/(4*pi))**(1/3)
            self.put('hot_drips',ell(pts,r[:,None]*[.91,.91,1.2],10,7),(.66,.54,.34),s.film.liquid_T,.106,op=.74)
        i,j=np.where(s.film.grams>.002)
        if len(i):
            r=(s.film.grams[i,j]*1e-6*3/(4*pi))**(1/3)
            self.put('wet_tips',ell(s.p.x[i,j]-[0,0,.0011],r[:,None]*[.93,.93,1.15],8,6),(.76,.63,.38),s.film.liquid_T,.08,op=.67)
    def details(self,s):
        put=self.put
        p=s.pan
        insert=s.insert
        if self.unchanged('deck',insert.lip,insert.pitch):
            self.retain('chopInsert')
            self.retain('inlay')
        else:
            R=decant.rotation(insert.pitch)
            deck=rounded([-board.HALF,0,-board.DEPTH/2],[board.HALF*2,board.WIDTH,board.DEPTH],.0012)
            grain=.025*np.sin(deck[...,1]*4356+.41*np.sin(deck[...,0]*146))+.047*np.sin(deck[...,1]*596+.37*np.cos(deck[...,0]*53))
            self.board_face=insert.lip+deck[-2]@R
            put('chopInsert',insert.lip+deck@R,(1+grain[...,None])*A([.538,.288,.111]),rough=.38,vary=True)
            put('inlay',insert.lip+rounded([-.129,0,.00003],[.002,.102,.00006],.00002)@R,(.159,.069,.031))
        if self.unchanged('skillet',p):
            for name in ('skillet','grip','helper'):self.retain(name,s.panT)
        else:
            put('skillet',lathe(p,[(0,-.008),(.109,-.008),(.122,-.005),(.13,.002),(.137,.013),(.139,.060),(.14,.065),(.138,.067),(.135,.067),(.134,.064),(.132,.019),(.129,.01),(.121,.002),(.112,0),(0,0)],128),(.023,.026,.031),s.panT,.29,.34)
            put('grip',tube(p+A([[0,-.134,.047],[0,-.158,.055],[0,-.174,.063],[0,-.301,.076],[0,-.324,.076]]),np.array([.012,.009,.011,.014,.01])[None,:,None,None],24),STEEL,s.panT,.23,.87)
            put('helper',tube(p+A([[-.044,.13,.054],[-.04,.158,.059],[-.032,.165,.059],[.032,.165,.059],[.04,.158,.059],[.044,.13,.054]]),.0045),STEEL,s.panT,.2,.91)
        if self.unchanged('lid',s.lid):
            self.retain('lid',s.wT if s.cover>.8 else 20)
            self.retain('lidPull')
        else:
            put('lid',lathe(s.lid,[(0,0),(.144,0),(.145,.003),(.141,.006),(.045,.015),(0,.016)]),STEEL,s.wT if s.cover>.8 else 20,.35,.63)
            put('lidPull',lathe(s.lid,[(.012,.016),(.012,.023),(.023,.029),(.022,.039),(.014,.042),(0,.042)]),IRON)
        if self.unchanged('bowl',s.pose,s.spout.angle):
            self.retain('egg_bowl')
        else:
            put('egg_bowl',s.pose+lathe([0.,0.,0.],[(0,-.007),(.039,-.007),(.05,-.001),(.062,.022),(.071,.046),(.073,.082),(.069,.083),(.066,.047),(.058,.025),(.045,.006),(.03,0),(0,0)])@decant.rotation(s.spout.angle),CER,rough=.17)
        angle=s.pitch if s.action=='salt' else 0.
        if self.unchanged('salt_cup',s.saltpos,angle,s.salt):
            self.retain('salt_cup')
            if s.salt<5.5:self.retain('sea_salt')
        else:
            put('salt_cup',s.saltpos+lathe([0,0,0],[(0,-.018),(.022,-.018),(.026,.011),(.023,.012),(.018,-.01),(0,-.01)])@decant.rotation(angle),CER)
            if s.salt<5.5:put('sea_salt',ell(s.saltpos,[.019,.019,.008*(1-s.salt/5.5)]),WHITE)
        if self.unchanged('mill',s.mill,s.millTurn):
            for name in ('pepper_mill','millBand','millBurr','millKey','millNut'):self.retain(name)
        else:
            put('pepper_mill',lathe(s.mill,[(0,0),(.029,0),(.03,.007),(.027,.018),(.022,.023),(.021,.029),(.015,.046),(.019,.059),(.027,.065),(.028,.072),(.024,.079),(.019,.082),(.03,.089),(.033,.099),(.029,.112),(.02,.12),(.008,.124),(0,.124)]),(.324,.452,.013),rough=.19)
            put('millBand',lathe(s.mill,[(.023,.080),(.024,.081),(.024,.084),(.023,.085)]),STEEL,metal=.9)
            put('millBurr',lathe(s.mill,[(.019,0),(.018,.003),(.010,.003),(.008,0)]),STEEL,metal=.82)
            put('millKey',s.mill+rounded([0,0,.130],[.015,.005,.003],.001)@rot(s.millTurn),STEEL,metal=.9)
            put('millNut',lathe(s.mill,[(.005,.124),(.006,.129),(.005,.132),(0,.132)]),STEEL,metal=.9)
        if s.action in ['grate','chop','reset'] or s.solid.sum()>.001:
            if self.unchanged('teeth'):
                for name in ('grater','teeth','teethOpen'):self.retain(name)
            else:
                put('grater',rounded(GRATE-[0,0,.0018],[.16,.069,.0025],.0007),STEEL,metal=.87)
                a=np.indices((20,8)).reshape(2,-1).T
                pos=GRATE+np.column_stack([(a[:,0]-9.5)*.0075+(a[:,1]%2)*.002,(a[:,1]-3.5)*.0075,np.zeros(len(a))])
                put('teeth',tube(pos[:,None,:]+A([[-.002,0,0],[-.001,.001,.0017],[.001,.001,.0017],[.002,0,0]]),.00043,6),STEEL,metal=.95)
                put('teethOpen',ell(pos,[.0018,.0024,.00019],8,4),IRON)
        for j,k in enumerate(['pecorino','parmesan']):
            if s.solid[j]>.025 and self.unchanged(k,s.solid[j],s.cheese[j]):
                self.retain(k)
            elif s.solid[j]>.025:
                q=rounded([0,0,0],[.062,.052,.028*s.solid[j]/50],.001)
                q[...,0]*=1+.24*q[...,1]/.026
                grain=np.sin(q[...,1]*1207+q[...,0]*908)*np.cos(q[...,2]*1583)
                q[...,2]+=.00032*grain
                put(k,q+s.cheese[j],(1+.106*grain[...,None])*A([.921,.789-.098*j,.475-.109*j]),vary=True)
            b=s.shborn[j].copy()
            if s.mixed>0:b[:672]=False
            if b.any() and self.unchanged(k+'Grated',b,s.shreds[j]):
                self.retain(k+'Grated')
            elif b.any():
                q=s.shreds[j,b,None,:]+self.shredvec[j,b]*A([-.78,0.,.76])[None,:,None]+A([[0,0,0],[0,0,.00067],[0,0,0]])
                put(k+'Grated',tube(q,.00065,5),(.932,.855-.045*j,.647-.134*j),rough=.48)
        if s.melt<.999:
            if self.unchanged('butter',s.melt,s.butter):
                self.retain('unsalted_butter',s.bT)
            else:
                b=(1-s.melt)**(1/3)
                put('unsalted_butter',np.stack([rounded(x-[0,0,.011*(1-b)],[.023*b,.022*b,.022*b],.002) for x in s.butter]),(.917,.733,.279),s.bT,.28)
        amounts=emulsion.budget(s)
        # Only free liquid wets the pan floor. Reduce footprint as well
        # as thickness, stopping below a microlitre of remaining liquid.
        z=0.
        for name,ml,col,T in [('fat',amounts['free_oil_ml'],(.47,.243,.041),s.bT),
                              ('sauce_pool',amounts['free_aqueous_ml'],(.831,.518,.143),s.eggT)]:
            self.mesh_checks[name+'_free_ml']=float(ml)
            if ml<.001:continue
            radius=min(.111,(ml*1.e-6/(pi*.016))**(1./3.))
            h=ml*1.e-6/(pi*radius**2)
            layer=lathe(p+Z*z,[(0,0),(radius,0),(radius,h*.82),(.97*radius,h*1.10),(.89*radius,h),(0,h)])
            put(name,layer,col,T,.12,0.,.74 if name=='fat' else 1.)
            z+=h
        if self.unchanged('garlic',s.gar,s.damage,s.elastic,s.extract) and s.effector!='flat':
            self.retain('garlic_clove',s.garT)
            return
        h=server.garlic_h(s)
        spread=np.sqrt(server.HEIGHT/(2*h))
        shape=np.column_stack(([.015,.014]*spread,.009*spread,h))
        gar=ell(s.gar,shape,32,25,pear=.24)
        dz=(gar[...,2]-s.gar[:,None,None,2])/h[:,None,None]
        crush=s.damage[:,None,None]+s.elastic[:,None,None]*115
        gar[...,0]+=.0042*np.sin(1.48*dz)
        # Flatten the loaded face without breaching the blade or board.
        gar[...,2]+=h[:,None,None]*.45*np.minimum(1.,crush)*dz*(1.-dz**2)
        streak=np.sin(1640*gar[...,1]+3.1*dz+.8*np.sin(777*gar[...,0]))
        stain=np.clip(crush*(dz+.4),0.,1.)[...,None]
        col=A(CREAM)-s.extract*A([.07,.23,.40])+stain*A([.026,-.012,-.067])
        put('garlic_clove',gar,col+.014*streak[...,None],s.garT,.28,vary=True)
        if s.effector=='flat':
            self.mesh_checks['blade_to_cloves_m']=s.tool[2]-gar[...,2].max((1,2))
            self.mesh_checks['cloves_to_board_m']=gar[...,2].min((1,2))-GAR[2]
    def fluids(self,s):
        put=self.put
        for i,pos in enumerate(s.egg):
            if self.unchanged(('egg',i),pos,s.opened[i]):
                for k in range(2):self.retain('egg%dhalf%d'%(i,k))
                continue
            q=ell([pos],[.022,.021,.029],36,27,pear=.13)[0]
            q=(q-pos)[:, :, [0,2,1]]+[0,0,0]
            # Two halves of the same shell, opened by rim contact
            q[...,2]*=-1
            split=s.opened[i]
            col=[(.625,.357,.191),(.51,.243,.121),(.721,.449,.229)][i]
            for k in range(2):
                put('egg%dhalf%d'%(i,k),q[13*k:14+13*k]+pos+[0,(2*k-1)*.011*split,0],col,rough=.48)
        volume=.000161*s.broken.mean()+.000078*s.mixed
        volume-=decant.MIX_M3*(s.poured+s.spout.lost+sum(q[2] for q in s.spout.parcels))
        if volume>1.e-8:
            xy=s.pose+[0,0,decant.level(0.,volume)]
            if not self.unchanged('bowl_plane',s.spout.angle,volume):
                self.bowl_plane=decant.plane(s.spout.angle,volume)
            if self.bowl_plane is not None and self.unchanged('egg_surface',volume,s.pose,s.spout.angle,s.beat,s.mixed,s.tick if s.action in ('beat','fold') else None):
                self.retain('whole_egg')
                p=None
            else:
                p=None if self.bowl_plane is None else self.bowl_plane.copy()
            if p is not None:
                p+=s.pose
                p[...,2]+=.0016*np.sin(125*p[...,0]+s.tick*.7)*np.cos(131*p[...,1])*(s.action in ['beat','fold'])
                c=A([.684,.60,.301])+s.beat*A([.152,-.138,-.278])+s.mixed*A([.04,.097,.138])
                put('whole_egg',p,c,20,.13,vary=True)
            for k,frac in enumerate(s.broken):
                if frac and s.beat<.98:
                    pos=xy+A([.024*cos(2*pi*k/3),.024*sin(2*pi*k/3),0])
                    put('yolk%d'%k,ell([pos],A([.019,.019,.013])*(frac*(1-s.beat))**.33,pear=.09),(.84,.225,.004),rough=.12)
        z=POT+[0,0,s.level()]
        q=lathe(z,[(r,.002*(r/.14)**40) for r in np.linspace(.139,0,31)],112)
        agitation=unit((s.wT-89)/11)
        q[...,2]+=(np.sin(q[...,0]*210+1.74*s.tick)*np.sin(q[...,1]*178-.7*s.tick)+np.cos(307*q[...,1]+.91*s.tick))*.00089*agitation
        put('pasta_water',q,(.323,.29,.156),s.wT,.095,op=.41)
        for side in [0,1]:
            amount=agitation*(1-s.cover) if side==0 else min(1,s.sizzle*20)
            if amount<.01:continue
            t=np.arange(193)
            rad=np.sqrt((t*.61803)%1)*(.136 if not side else .117)
            c=(z if side==0 else s.pan+[0,0,.002])+np.column_stack([rad*np.cos(17*t),rad*np.sin(17*t),.0007*np.sin(t+s.tick*1.34)])
            w=.00045+(.0026 if not side else .0016)*np.mod(t*.718+s.tick*.179,1)*amount
            put('froth%d'%side,ell(c,w[:,None]*[1,1,.72],8,6),(.75,.654,.4),s.wT if side==0 else s.bT,.114,op=.62)
        if s.reserve>0 and self.unchanged('reserved',s.reserve):self.retain('reserved',s.cupT)
        elif s.reserve>0:put('reserved',lathe(CUP,[(0,0),(.035,0),(.036,.00026*s.reserve),(0,.00026*s.reserve)]),(.631,.497,.293),s.cupT,.107,op=.82)
        if s.ladle>0:
            zz=.010+.00039*s.ladle
            put('scoop',s.tool+lathe([0,0,0],[(0,.003),(.017,.007),(.024,.014),(.028,zz),(0,zz)])@decant.rotation(s.pitch),(.631,.497,.293),s.cupT,.17)
        strip=s.spout.ribbon()
        if strip is not None:
            path,radius=strip
            ribbon=tube(path,radius[None,:,None,None],20)
            # A broad tongue at the lip contracts to a nearly round falling strand.
            width=1.+.63*np.exp(-np.arange(len(path))*.14)
            ribbon[...,1]=path[None,:,None,1]+(ribbon[...,1]-path[None,:,None,1])*width[None,:,None]
            ribbon[...,0]=path[None,:,None,0]+(ribbon[...,0]-path[None,:,None,0])/width[None,:,None]
            put('egg_ribbon',ribbon,(.874,.499,.077),s.eggT,.118)
        if s.water_flight:
            path=np.array([b[0] for b in s.water_flight[::-1]])
            sizes=np.array([np.sqrt(1e-6*b[2]/(.005*pi*max(.10,np.linalg.norm(b[1])))) for b in s.water_flight[::-1]])
            if s.flow>0:
                path=np.vstack([s.pourEdge,path])
                sizes=np.r_[sizes[0],sizes]
            if len(path)>1:put('ladle_stream',tube(path,sizes[None,:,None,None],12),(.675,.565,.401),s.cupT,.091,op=.79)
            else:put('ladle_bead',ell(path,[sizes[0]]*3),(.675,.565,.401),s.cupT,.091,op=.79)
        if s.flow>.001 and s.action not in ('pour','adjust'):
            p=s.pourEdge.copy() if s.action in ('salt','adjust','save') else s.tool.copy()
            dst=s.pan+[0,0,.034]
            if s.action=='crack':dst=BOWL+[0,0,.017]
            if s.action=='save':dst=CUP+[0,0,.012]
            if s.action=='salt':dst=z
            t=np.linspace(0,1,17)[:,None]
            drop=max(.001,p[2]-dst[2])
            flight=math.sqrt(2*drop/9.81)
            v0=A([.093 if s.action!='salt' else -.081,0.,0.])
            if s.action=='crack':v0[:2]=(dst-p)[:2]/flight
            path=p+v0*flight*t+decant.G*.5*(flight*t)**2
            w=np.sqrt(s.flow)*.014*(1-.39*t[:,0]+.09*np.sin(42*t[:,0]+s.tick))
            egg=s.action in ('crack','pour')
            put('stream',tube(path,w[None,:,None,None]),(.872,.529,.093) if egg else CREAM,20 if egg else s.cupT,.11)
        for j,m in enumerate(s.pep):
            if not m:continue
            if j==0 and (s.poured>.01 or s.spout.angle>.001):continue
            pt=(s.pose+[0,0,decant.level(0.,volume)+.00035] if j==0 else PLATES[j-1])
            n=int(540*m)
            q=pt+self.pepv[j,:n]
            if j:
                x=contact.sample_rods(s.p.x[s.p.loc==j])
                z=contact.porcelain(pt,q[:,:2])
                s.p.f.pepper(len(x),x,len(q),q,z)
                q[:,2]=z
                dm=np.linalg.norm(q[:,None,:2]-s.pork[None,:,:2],axis=2)
                q[:,2]=np.maximum(q[:,2],np.where(dm<.005,s.pork[:,2]+contact.height(s)+.0003,0.).max(1))
            if n:put('black_pepper%d'%j,ell(q,[.00072,.00053,.00055],6,4,.3),(.042,.021,.009))
    @staticmethod
    def slots():
        rails=[]
        for y in np.linspace(-.042,.042,17):
            u=math.sqrt(server.R**2-y*y)
            rails.append(rounded([0,y,-.00056],[2*u,.0033,.00112],.0004))
        return np.array(rails)
    def tool(self,s):
        put=self.put
        d=s.tool
        e=s.effector
        if s.server.active and self.unchanged('skimmer',s.server.xyz,s.server.angle):
            for name in ('slotted','spoonEdge','stemslotted'):self.retain(name)
        elif s.server.active:
            # Same plane, pitch and footprint as the unilateral contacts.
            x=s.server.xyz
            a=s.server.angle
            R=A([[1,0,0],[0,cos(a),sin(a)],[0,-sin(a),cos(a)]])
            if not hasattr(self,'rails'):
                self.rails=self.slots()
            put('slotted',x+self.rails@R,STEEL,metal=.88)
            put('spoonEdge',x+lathe([0,0,0],[(.044,-.0013),(.046,-.0013),(.046,0),(.044,0)])@R,STEEL,metal=.91)
            put('stemslotted',x+tube(A([[0,.045,0],[0,.064,.007],[0,.082,.028],[0,.223,.106]]),.005)@R,STEEL,metal=.91)
        if e=='slotted':return
        if e in ('knife','flat'):
            q=rounded([0,0,.021],[.002,.153,.042],.0008)
            if e=='flat':q=rounded([0,0,.001],[.042,.153,.002],.00065)
            put('blade',d+q@rot(s.theta),STEEL,metal=.94)
            put('knifeEdge',d+rounded([-.021,0,.00055] if e=='flat' else [0,0,0],[.00045,.152,.0009],.0001)@rot(s.theta),(.82,.83,.84),metal=.8)
            put('knife',d+rounded([0,.131,.041 if e=='knife' else .005],[.021,.119,.019],.007)@rot(s.theta),OAK)
        if e in ['fork','tongs','spoon','slotted','ladle']:
            if e=='fork' and s.action=='twist':
                # Use the solved axes and rounded tips directly. The collar
                # and spring branches are above the long straight contacts.
                tool=s.p.fork
                tips=tool.tines()
                axis=tool.pose[:3]
                tip=winding.TIP
                neck=winding.LENGTH
                put('fork',tube(tips[:,None,:]+A([[0,0,0],[0,0,neck]]),tip,20),STEEL,rough=.21,metal=.925)
                put('forkPoints',ell(tips,[tip,tip,tip],20,14),STEEL,rough=.21,metal=.925)
                f=np.linspace(0.,1.,15)[None,:,None]
                start=(tips-axis)[:,None,:]
                r=1-(1-.007/tool.span)*f*f*(3-2*f)
                branches=axis+start*r+Z*(neck+(.143-.52*tool.span)*f)
                put('forkSprings',tube(branches,.00175,12),STEEL,rough=.21,metal=.9)
                heel=axis+Z*(neck+.143-.52*tool.span)
                put('forkCollar',lathe(heel,[(0,-.006),(.009,-.006),(.010,-.004),(.010,.009),(.007,.017),(0,.018)]),STEEL,rough=.21,metal=.86)
                put('stemfork',lathe(heel,[(.006,.01),(.005,.051),(.006,.087),(.011,.091),(.011,.19),(0,.193)]),STEEL,rough=.24,metal=.9)
                return
            if e=='fork':
                q=[]
                for i in range(4):
                    k=(i-1.5)*.005
                    q.append(A([[k,0,0],[k,.002,.041],[k,.009,.065],[k/2,.015,.071]])@rot(s.theta)+d)
                put('fork',tube(q,.00166,9),STEEL,metal=.965)
            elif e=='tongs':
                # Side paddles share the collision frame and pad opening.
                a=s.opening
                for k in [-1,1]:
                    q=A([[0,k*(a+.002),.017],[0,k*(a+.004),.025],
                         [0,k*(a+.008),.064],[0,k*(.017+.29*a),.158],
                         [0,k*.011,.231],[0,k*.006,.254]])
                    put('tongs'+str(k+1),tube(d+q@rot(s.theta),.004),STEEL,metal=.88)
                    if not hasattr(self,'pad'):
                        self.pad=rounded([0,0,0],[.055,.0066,.035],.0023)
                        self.pad[...,2]+=.007-.00052*np.cos(476*self.pad[...,0])*np.sin(90*(self.pad[...,2]+.0175))
                    pad=self.pad.copy()
                    pad[...,1]+=k*a
                    put('jaws'+str(k+1),d+pad@rot(s.theta),STEEL,metal=.89)
                    for edge in [-1,1]:
                        v=np.linspace(0,1,10)
                        rib=np.column_stack([edge*.022*(1-v),k*(a+.002+v*.00025),.002+.021*v])
                        put('flute%d%d'%(k+1,edge+1),tube(d+rib@rot(s.theta),.00125),STEEL,metal=.86)
                put('tongPin',tube(d+A([[0,-.010,.253],[0,.010,.253]])@rot(s.theta),.0055),STEEL,metal=.88)
                return
            elif e=='spoon':put('spoon',ell([d+[0,0,.006]],[.024,.036,.006],pear=.07),OAK)
            else:
                curve=lathe([0,0,0],[(0,0),(.020,.004),(.028,.012),(.032,.027),(.032,.037),(.030,.037),(.030,.027),(.026,.014),(.017,.006),(0,.002)])
                put('ladle',d+curve@decant.rotation(s.pitch),STEEL,metal=.86)
                handle=A([[0,.030,.032],[0,.041,.056],[0,.092,.180],[0,.108,.215]])
                put('stemladle',tube(d+handle@decant.rotation(s.pitch),.004),STEEL,metal=.9)
                return
            col=OAK if e=='spoon' else STEEL
            put('stem'+e,tube(d+A([[0,.014,.066] if e=='fork' else [0,.034,.006],[0,.022,.079],[0,.038,.215]])@rot(s.theta),.0065),col,metal=.0 if e=='spoon' else .87)
    def draw(self,s,executor=None,pending=None):
        self.mesh_checks={}
        self.rendered=self.fixed.copy()
        clock=time.monotonic_ns
        t0=clock()
        if pending is None and executor is not None:pending=executor.submit(self.prepare_pasta,s)
        if pending is None:self.pasta(s)
        t1=clock();self.pork(s)
        t2=clock();self.details(s)
        t3=clock();self.fluids(s)
        t4=clock();self.tool(s)
        t5=clock()
        if pending is not None:self.pasta(s,pending)
        t6=clock()
        for k in self.prior_visibility-self.rendered:
            self.edits.append((self.mesh[k].GetVisibilityAttr(),'invisible'))
        self.flush()
        self.prior_visibility=self.rendered.copy()
        self.geometry_ns=dict(pasta=t1-t0+t6-t5,meat=t2-t1,utensils=t3-t2,fluids=t4-t3,tool=t5-t4,publish=clock()-t6)
        self.fields['/World/Food/potshell']=s.wT
        flame=tuple(s.knob>.025)
        if flame==self.prior_flame:return
        self.prior_flame=flame
        for i in (0,1):
            v=self.stage.GetPrimAtPath('/World/CrownFlame'+str(i))
            if v:v.GetAttribute('visibility').Set('inherited' if s.knob[i]>.025 else 'invisible')
