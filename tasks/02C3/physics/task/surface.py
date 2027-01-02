"""Tissue meshes and vessels in metres. Material coordinates persist through the cook."""
from .model import *
from . import geometry
from .meshcache import GeometryCache
from concurrent.futures import ThreadPoolExecutor
from . import breading,cress,seasoning_mesh
from .muscle_surface import frame,flex,fibres
from .support import lift_tab
from .sauce_surface import profile, emulsion
from functools import lru_cache
PI=m.pi
sin,cos=np.sin,np.cos
def rng(i):return np.random.default_rng(i+20303)
def rot(x):return np.array([[1,0,0],[0,m.cos(x),m.sin(x)],[0,-m.sin(x),m.cos(x)]])
def yaw(x):return np.array([[m.cos(x),m.sin(x),0],[-m.sin(x),m.cos(x),0],[0,0,1]])
def blend(a,b,t):return np.asarray(a)*(1-t)+np.asarray(b)*t
def sp(x,n):return np.sign(x)*np.abs(x)**n
def combine(*shapes):
    points,faces=[],[]
    n=0
    for p,f in shapes:
        points.append(p)
        faces.append(f+n)
        n+=len(p)
    return np.concatenate(points),np.concatenate(faces)
def move(mesh,p,R=None):
    v,f=mesh
    return (v if R is None else v@R)+p,f
@lru_cache(None)
def grid(n,h,wrap=True):
    i=np.arange(n*(h-1)).reshape(h-1,n)
    j=np.roll(i,-1,axis=1)
    if not wrap:i,j=i[:,:-1],j[:,:-1]
    return np.stack([i,j,j+n,i+n],axis=-1).reshape(-1,4).astype('i')
def lathe(rz,n=96):
    a=np.linspace(0,PI*2,n,endpoint=False)[None,:]
    r,z=np.asarray(rz).T[:,:,None]
    return np.stack((r*cos(a),r*sin(a),z+0*a),axis=-1).reshape(-1,3),grid(n,len(rz))
@lru_cache(None)
def unit(n,h,q):
    a,b=np.meshgrid(np.linspace(0,PI*2,n,endpoint=False),np.linspace(-PI*.5,PI*.5,h))
    v=np.stack((sp(cos(a)*cos(b),q),sp(sin(a)*cos(b),q),sp(sin(b),q)),axis=-1)
    return v.reshape(-1,3),grid(n,h)
def blob(p,r,q=.64,n=32,h=17,noise=0.,seed=1):
    v,f=unit(n,h,q)
    r=np.asarray(r)
    v=v*r
    if noise:
        x,y,z=v.T
        v=v*(1+noise*(.48*sin(176*x+seed)*cos(137*y+seed)+.35*sin(410*y+z*198)+.22*rng(seed).normal(size=len(v))))[:,None]
    return v+p,f
def scatter(c,r,seed=0,q=.75,n=7,h=5):
    if len(c)<=400 or (len(c)==1570 and seed==24):
        w,f=scatter_pattern(len(c),tuple(r),seed,q,n,h)
    else:
        w,f=scatter_pattern.__wrapped__(len(c),tuple(r),seed,q,n,h)
    return (w+c[:,None,:]).reshape(-1,3),f

@lru_cache(384)
def scatter_pattern(N,r,seed,q,n,h):
    v,f=unit(n,h,q)
    random=rng(seed)
    ang=random.uniform(0,PI*2,N)[:,None]
    w=v[None,:,:]*np.asarray(r)*random.uniform(.6,1.35,(N,1,3))*random.uniform(.84,1.16,(N,len(v),1))
    x,y=w[:,:,0].copy(),w[:,:,1].copy()
    w[:,:,0]=x*cos(ang)-y*sin(ang)
    w[:,:,1]=x*sin(ang)+y*cos(ang)
    return w,(f[None,:,:]+np.arange(N)[:,None,None]*len(v)).reshape(-1,4)
def disc(n,r,z,seed):
    g=rng(seed)
    a=g.uniform(0,2*PI,n)
    d=r*np.sqrt(g.random(n))
    return np.column_stack((d*cos(a),d*sin(a),np.broadcast_to(z,(n,))))
def inox(p,r):return blob(p,r,.23,16,10)
def boxmesh(n):
    a,b=np.meshgrid(np.linspace(-1,1,n),np.linspace(-1,1,n))
    sides=[]
    for i in range(3):
        for d in (-1,1):
            v=np.stack((a*d,b,d+0*a),axis=-1).reshape(-1,3)
            sides.append((np.roll(v,i,axis=1),grid(n,n,False)))
    return combine(*sides)
@lru_cache(None)
def root_mesh(i):
    # Eight sectors share exactly the same cut coordinates on adjacent faces.
    v,f=boxmesh(13)
    cells=[]
    for k in range(8):
        sign=A(2*(k%2)-1,2*((k//2)%2)-1,2*(k//4)-1)
        a=.5*(v+sign)
        x,y,z=a.T
        sphere=a*np.sqrt(1-(np.roll(a,1,axis=1)**2+np.roll(a,2,axis=1)**2)*.5+
                  (np.roll(a,1,axis=1)*np.roll(a,2,axis=1))**2/3)
        X=.027*sphere[:,0]
        t=np.arctan2(sphere[:,1],sphere[:,2])
        d=np.sqrt(np.sum(sphere[:,1:]**2,axis=1))/np.sqrt(np.maximum(1.e-9,1-sphere[:,0]**2))
        radius=d*root_radius(i,X,t)
        raw=np.column_stack((X,radius*sin(t),radius*cos(t)))
        q=np.column_stack((x*np.sqrt(1-y*y*.5),y*np.sqrt(1-x*x*.5),z))
        cells.append((raw,sign,q))
    return cells,np.concatenate([f+len(v)*j for j in range(8)])
def boundary(x,y,i):
    return 1+.026*sin(64*x+2*i)*cos(87*y)+.017*cos(182*x+245*y+i)+.009*sin(440*x-233*y)
@lru_cache(128)
def heap_sites(i,raw):
    coords=np.frombuffer(raw,dtype='d').reshape(-1,3)
    # Round the outside of the common mound while preserving the two internal
    # cut surfaces. The free surface is shared by knife, flake and starch.
    q=coords/np.array([.035,.035,HALF])
    sign=offset(i,1)
    a,b,z=q.T
    X,Y=.035*(a+sign[0]),.035*(b+sign[1])
    t=np.clip((1+z)/2,0,1)
    # Use the same deformed top in the mesh, fork and slide equations.
    # Only the outermost skirt rounds under the mash, away from the cuts.
    xx=X*(1-.145*(Y/.070)**6*(X/.070)**2-.035*(1-t)**8*(X/.070)**6)
    yy=Y*(1-.072*(X/.070)**6*(Y/.070)**2-.035*(1-t)**8*(Y/.070)**6)
    pre=np.column_stack((xx-sign[0]*.035,yy-sign[1]*.035,0*t))
    cut=[]
    for axis,v in enumerate((Y,X)):
        inner=np.maximum(0,-sign[axis]*q[:,axis])**5
        pre[:,axis]+=inner*(.00049*sin(433*v+4*z)+.00041*cos(740*v-7*z))
        cut.append(inner*sign[axis]*.0008)
    return pre,xx,yy,t,(1-z)*HALF,cut

def heap(p,coords):
    base,xx,yy,t,depth,cut=heap_sites(p.i,coords.tobytes())
    pre=base.copy()
    pre[:,2]=geometry.curds(p,xx,yy)*t-p.b.h
    for axis,opening in enumerate(p.opening):
        pre[:,axis]+=cut[axis]*np.clip((opening-depth)/.002,0,1)
    return pre

MESH_N=65
PATCH=(MESH_N-1)**2
def fluff(v):
    # Masher ridges and smaller, torn starch edges sculpt the continuous
    # matrix. Use shared coordinates at the joining planes of each quarter.
    x,y,z=v.T
    a=328*x-177*y+263*z+.68*sin(614*y+78*z)
    b=150*x+395*y-139*z+.42*sin(618*x-539*z)
    c=814*x+1174*y+331*z+.75*sin(589*y+745*z)
    d=1052*x-876*y-835*z+.61*cos(932*x+83*y)
    return (.00145*sp(sin(a)*cos(b),.63)+.00086*sin(1.85*b+.32*cos(c))*cos(1.8*a)
            +.00065*sp(sin(c+.26*d)*cos(d),.58)+.00047*sin(1.71*c-1.23*d)*sin(.58*c+d)
            +.00032*cos(2.17*c-.71*b)*cos(2.07*d-.55*a))

def potato(p):
    i=p.i
    if p.mash>=1.:
        return move(geometry.matrix(p),p.b.p,rot(p.b.angle))
    cells,f=root_mesh(i)
    v=[]
    for j,(raw,sign,q) in enumerate(cells):
        x,y,z=raw.T
        t=np.arctan2(y,z)
        removal=p.rind[root_lane(x),root_sector(t)]
        cut=raw*(1-.0285*removal[:,None])
        for ax in range(3):
            span=.032 if ax==2 else .0268
            u=(y*(2*(i//2)-1) if ax==2 else z)
            open_at=np.clip((p.planes[ax]*2*span+u-span)/.0035,0,1)
            cut[:,ax]+=sign[ax]*open_at*(.00085+.001*p.planes[ax]**4)
        cut=cut@rot(p.pin_rad)
        if p.cut>.99 and p.b.landed:cut[:,2]=np.maximum(cut[:,2],-.027)
        if p.mash==0.:
            v.append(cut)
            continue
        d=.033+.002*p.fold
        mash=q*A(d,d,p.b.h)
        x,y,z=mash.T
        mash=mash*boundary(x,y,i)[:,None]
        top=q[:,2]>0.
        mash[top,2]+=geometry.relief(mash[top])*q[top,2]**2
        v.append(blend(cut,mash,p.mash))
    return np.concatenate(v)@rot(p.b.angle)+p.b.p,f

@lru_cache(None)
def filet(i):
    # Matched internal fracture surfaces. Oblique seams curl differently at
    # the thick end and the thin tail. Neighbouring tissues share coordinates.
    v,f=boxmesh(23)
    pieces=[]
    edge=np.r_[-.077,seams(i),.077]
    g=rng(531+i)
    bow,slant,skew=g.uniform(-1,1,(3,13))
    x,y,z=v.T
    u=x*np.sqrt(1-.46*z*z)
    w=z*np.sqrt(1-.44*x*x)
    def sept(j):
        return (edge[j]+.0024*bow[j]*(x*x-.37)+.0026*slant[j]*x+.0012*skew[j]*z+
                .0012*sin(4*x+z+1.7*i+j*.59)+.00048*sin(13*x+j+.7*z)+.00028*sin(41*x+5*z+2*j))
    for k in range(12):
        Y=blend(sept(k),sept(k+1),.5+.5*y)
        t=Y/.077
        full=.98-.085*t-.10*t*t+.041*sin(7*t+i*3)+.027*cos(13*t+i)
        X=.026*u*full+.002*sin(3*t+i)+.00049*cos(t*25+6*u+i)
        fine=.00024*cos(38*x+5*t+2*i)+.00013*sin(71*x+8*t-2*z)
        H=.0115*w*(1-.11*t+.065*cos(4*x+5*t+i)+.039*sin(17*t+8*x))
        H+=.00068*sin(6*t+i+3*x)+fine+.00025*cos(t*44+8*u)
        H=np.maximum(H,-.01145)
        pieces.append((np.column_stack((X,Y,H)),y>.99,f))
    return pieces

@lru_cache(None)
def membrane(i,k):
    # The septum uses only one panel of the six-sided material grid.
    v,mem,f=filet(i)[k]
    return breading.compact(f[mem[f].all(axis=1)],len(v))

@lru_cache(150)
def tear(i,k,broken):
        v,mem,f=filet(i)[k]
        q=v.mean(axis=0)
        g=rng(i*40+k+1234)
        x,y,z=(v-q).T
        # Rounded muscle fibres curl with the neighbouring septum.
        # Taper the fractured lips, leaving their matched seam intact
        # while unloaded. Fine bundles grow from this same face below.
        end=np.minimum(1.,abs(x)/.024)**2
        grain=y+.0021*sin(118*x+1.33*k)+.0008*cos(134*z+i)
        groove=(.5+.5*cos(grain*1640+.53*sin(166*x+i)))**3
        ripped=(v-q)*A(1-.064*broken,1-.08*broken,1-.024*broken)
        ripped[:,1]+=broken*(.0014*sin(162*x+91*z+k)+.00036*sin(522*x+246*z+i)-end*.16*y)
        ripped[:,2]+=broken*(.0016*sin(106*x+.9*k)+.00067*cos(184*x+78*y+i)
                             -.00036*groove-.13*z*((y/.011)**2+end))
        ripped[:,0]+=broken*(.0014*sin(322*y+86*z+i)+.00044*cos(496*y+194*z))
        turned=ripped@rot(broken*g.uniform(-.22,.22))@yaw(broken*g.uniform(-.155,.155))
        return ripped,turned+q,broken*A(g.uniform(-.002,.002),g.uniform(-.0005,.0005),.0004),membrane(i,k)

def muscle_shape(c,i,k,broken):
        b=c.fish[i]
        ripped,rest,shift,skin=tear(i,k,broken)
        raw=rest*(1-.036*c.cod[i][2])+b.p
        raw+=shift
        if c.drops[i] is not None:raw[:,2]+=c.drops[i][k]
        raw[:,2]=np.maximum(raw[:,2],b.p[2]-b.h+(c.drops[i][k] if c.drops[i] is not None else 0))
        dst,temp,spin=flex(c,i,k,ripped,raw,rot,yaw)
        return dst,skin,filet(i)[k][2],temp,spin

@lru_cache(None)
def crust(i,j):
    # Nonperiodic islands resolved by both contact topography and the regional toast dose.
    g=rng(708+i*2+j)
    n=2080
    p=disc(n,.049,0,i*10+j+53)
    x,y,_=p.T
    p[:,:2]*=boundary(x,y,i)[:,None]
    p[:,2]=(.01278+g.normal(0,.00031,n)+.00023*sin(x*428+3*j)*cos(y*337+i))*(2*j-1)
    a=g.uniform(0,PI*2,820)
    d=.049*boundary(.049*cos(a),.049*sin(a),i)
    rim=np.column_stack((d*cos(a),d*sin(a),g.uniform(0,.0127,len(a))*(2*j-1)))
    pts=np.vstack([p,rim])
    t=breading.field(*pts.T,i,j)+g.normal(0.,.085,len(pts))
    t+=np.where(g.random(len(pts))<.046,g.uniform(.33,.84,len(pts)),0.)
    return pts,np.clip(np.round(t*7),0,12).astype('i')

@lru_cache(None)
def shreds(i,j):
    v,_=crust(i,j)
    seed=rng(94+i*100+j)
    seed.random(len(v))
    grains=scatter(v,(.00122,.00071,.00069),i*40+j*9,.73,6,4)
    pieces=grains[0].reshape(-1,24,3)
    local=pieces-v[:,None,:]
    aspect=seed.uniform(.53,1.33,(len(v),1))
    local[:,:,0]*=aspect
    local[:,:,1]*=1.14-.29*aspect
    slope=-.19*local[:,:,2]
    local[:,:,2]+=.00016*sin(1651*local[:,:,0]+seed.uniform(0,2*PI,(len(v),1)))
    pieces[:]=local+v[:,None,:]
    pieces[:2080,:,2]+=(2*j-1)*.00028
    pieces[2080:,:,:2]*=1.008
    return pieces,slope

@lru_cache(None)
def shreds_plan(i,j):
    v,groups=crust(i,j)
    sectors=(np.mod(np.arctan2(v[:,1],v[:,0]),2*PI)/ARC).astype(int)%NS
    region=np.where(np.arange(len(v))<2080,j,2)
    return sectors,region,rng(94+i*100+j).random(len(v))

@lru_cache(None)
def shreds_faces():
    return (grid(6,4)[None]+np.arange(2900,dtype='i')[:,None,None]*24).reshape(-1,4)

def grain_shape(i,j,dry):
    v,slope=shreds(i,j)
    if dry==0:return v
    w=v.copy()
    w[:,:,2]+=dry*slope
    return w

def leaf(p,l,w,a,h,seed):
    x,y=np.meshgrid(np.linspace(-1,1,10),np.linspace(0,1,23))
    pts=np.stack([x*w*sp(sin(PI*y),.59)*(.81+.39*y)*(1+.07*sin(y*33+seed)),y*l,
                  h*y+.0035*sin(PI*y)-.002*abs(x)+.0007*sin(31*y+8*abs(x))],axis=-1)
    return pts.reshape(-1,3)@yaw(a)+p,grid(10,23,False)

STEEL=(.49,.51,.54)
TEAL=(.048,.31,.43)
DARK=(.023,.019,.018)
WARM=(.79,.75,.664)
HERB=(.045,.209,.021)
@lru_cache(1)
def starch_indices():
    # All portions have the same panel layout. Rebase the wall indices once.
    f=geometry.lattice(0)[2]
    return f[:PATCH],f[2*PATCH:]-2*MESH_N*MESH_N

def starch_mesh(p):
    v,f=potato(p)
    if not (p.flake and p.mash>=1.):return v,f
    # Finish panel normals and bounds alongside the loin jobs. Nothing
    # here touches USD or uses a different tessellation.
    v=np.ascontiguousarray(v,dtype='f')
    face,wall=starch_indices()
    def panel(points,indices):
        return points,indices,*geometry.stats(points,indices,True)
    n=MESH_N*MESH_N
    return panel(v[:n],face),panel(v[n:2*n],face),panel(v[2*n:],wall)

@lru_cache(32)
def garnish_sites(i,j,opened):
    # Reproduce the draw order for each topology, including cut shoulders.
    seed=rng(300+i*25+j)
    raw=seed.uniform(-.0349,.0349,(552 if j else 259,3))
    raw[:,2]=(2*j-1)*(HALF-.00055)
    sites=[]
    if j:
        for axis in (0,1):
            for direction in (-1,1):
                if direction==-1 and not opened[axis]:continue
                walls=seed.uniform(-1,1,(310,3))*A(.0347,.0347,.018)
                walls[:,axis]=direction*offset(i,.03475)[axis]
                sites.append((axis,direction,walls if direction==-1 else walls[::17]))
    return raw,sites

class FoldPanels:
    """CPU geometry only, isolated from both the stage and its current ID table."""
    def __init__(self,c,pool):
        assert c.step=='two_gentle_folds' and c.muscle.owner is None
        assert all(b.g==0 for b in c.fish)
        assert all(p.flake and p.mash>=1 and not p.press for p in c.parts)
        self.begin=time.monotonic()
        self.tick=c.tick+1
        self.pool=pool
        self.groups={}
        self.batches=[]
        # Use the original mesh generators, including the herb anchors,
        # fibres and pepper. No warm-up or past frame supplies coordinates.
        Kitchen.tissue(self,c)
        self.done=time.monotonic()

    def coating(self,p,R):
        assert not np.any(p.patch)

    def use(self,tag,state,body=None,temperature=None):
        self.panels=[]
        self.batches.append((tag,state,body,self.panels))
        return False

    def put(self,key,geo,color,temp=21.,rough=.46,metal=0.,alpha=1.):
        # Do not retain the pre-exchange temperature. All surface probes
        # are evaluated at publication after the final ten ms of heating.
        pts=np.ascontiguousarray(geo[0],dtype='f')
        faces=geo[1]
        stats=geo[2:] if len(geo)==4 else geometry.stats(pts,faces,False)
        self.panels.append((key,(pts,faces,*stats),color,rough,metal,alpha))

    def apply(self,view,c):
        assert c.tick==self.tick
        for tag,state,body,panels in self.batches:
            i=tag[1]
            if tag[0]=='fish':
                T=c.muscle.C[12*i+tag[2]]
                if view.use(tag,state,temperature=T):continue
                for key,geo,color,*finish in panels:
                    view.put(key,geo,color,T,*finish)
            else:
                assert tag[0]=='mash'
                p=c.parts[i]
                def probe(key):
                    if key.startswith(('cut_herb','potato')):return p.core
                    if key.startswith(('loose_','dollop')):return c.spice_C[i]
                    return p.T[int(key[-1])]
                if view.use(tag,state,body,probe):continue
                for key,geo,color,*finish in panels:
                    view.put(key,geo,color,probe(key),*finish)
        view.recording=None

class Kitchen(GeometryCache):
    def __init__(self,stage):
        self.init_cache()
        self.pool=ThreadPoolExecutor(4,thread_name_prefix='starch')
        self.stage=stage
        self.mesh={}
        self.smooth=set()
        self.static=set()
        self.temp={}
        self.vis=set()
        self.fixed()
        self.publish()
        self.static=set(self.vis)
    def put(self,key,geo,color,temp=21.,rough=.46,metal=0.,alpha=1.):
        from pxr import UsdGeom as G,UsdShade as S,Gf,Vt,Sdf
        path='/World/Cook/'+key
        points,faces=geo[:2]
        self.register(key)
        self.vis.add(key)
        self.temp[path]=float(temp)
        if key not in self.mesh:
            mesh=G.Mesh.Define(self.stage,path)
            mesh.CreateSubdivisionSchemeAttr('none')
            mesh.CreateDoubleSidedAttr(True)
            mat=S.Material.Define(self.stage,'/World/CookLooks/'+key)
            sh=S.Shader.Define(self.stage,'/World/CookLooks/'+key+'/pbr')
            sh.CreateIdAttr('UsdPreviewSurface')
            mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
            S.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
            inputs=[sh.CreateInput(k,Sdf.ValueTypeNames.Color3f if k=='diffuseColor' else Sdf.ValueTypeNames.Float)
                    for k in ('diffuseColor','roughness','metallic','opacity')]
            self.mesh[key]=[mesh,inputs,None,None]
        mesh,inputs,old,top=self.mesh[key][:4]
        if old is False:self.writes.append((mesh.GetVisibilityAttr(),'inherited'))
        state=(tuple(map(float,color)),float(rough),float(metal),float(alpha))
        self.shade(key,state)
        topology=top is not faces and (top is None or top.shape!=faces.shape or not np.array_equal(top,faces))
        if topology:
            self.writes.append((mesh.GetFaceVertexCountsAttr(),Vt.IntArray.FromNumpy(np.full(len(faces),4,'i'))))
            self.writes.append((mesh.GetFaceVertexIndicesAttr(),Vt.IntArray.FromNumpy(np.ascontiguousarray(faces.ravel(),dtype='i'))))
            self.mesh[key][3]=faces
        pts=np.ascontiguousarray(points,dtype=np.float32)
        if len(self.mesh[key])==5:
            if not topology and np.array_equal(pts,self.mesh[key][4]):return
            self.mesh[key][4]=pts
        else:self.mesh[key].append(pts)
        self.writes.append((mesh.GetPointsAttr(),Vt.Vec3fArray.FromNumpy(pts)))
        shaded=key.startswith(('loin','fibres','septum','mash_face','potato','cress','shoots','toast'))
        normals,bounds=geo[2:] if len(geo)==4 else geometry.stats(pts,faces,shaded)
        if normals is not None:
            if not key in self.smooth:
                mesh.SetNormalsInterpolation('vertex')
                self.smooth.add(key)
            self.writes.append((mesh.GetNormalsAttr(),Vt.Vec3fArray.FromNumpy(normals)))
        self.writes.append((mesh.GetExtentAttr(),Vt.Vec3fArray.FromNumpy(bounds)))
    def bowl(self,key,p,r,h,color,metal=0,temp=21,base=.007):
        profile=[(0,-base),(.77*r,-base),(.84*r,-base*.7),(.93*r,h*.15),
                 (.988*r,h*.79),(r,h),(.997*r,h+.001),(r-.003,h+.0015),
                 (r-.004,h),(.91*r,h*.22),(.86*r,.003),(.78*r,0),(0,0)]
        if key in ('pot','cool'):
            profile[-2:]=[(.86*r,-.001),(0,-.001)]
        self.put(key,move(lathe(profile),p),color,temp,.29,metal)
    def fixed(self):
        self.put('trolley',inox(A(0,-.94,.865),(.646,.305,.025)),(.237,.118,.048))
        for i in range(4):
            self.put('leg%d'%i,inox(A(0,-.89,.42)+offset(i,.26)*A(2,1,0),(.022,.022,.42)),STEEL,21,.29,.9)
        for key,p,d in [('raw',RAW,(.138,.102,.0085)),('root',ROOT,(.134,.109,.0085)),('board',BOARD,(.125,.125,.0095))]:
            self.put(key,inox(p-Z*d[2],d),(.46,.244,.116),21,.55)
        for k,p,r,h,col in [('egg',EGG,.072,.018,WARM),('sheet',CRUMB,.079,.018,STEEL),
                          ('cool',COLD,.112,.011,DARK),('plate',PLATE,.166,.012,(.81,.813,.79)),
                          ('loose',GREEN,.108,.009,TEAL),('colander',DRAIN,.109,.064,STEEL)]:
            self.bowl(k,p,r,h,col,.82 if col==STEEL else 0,base=p[2]-.89)
        for i in range(4):
            center=ROOT+offset(i,.042)
            # Low saddles leave the underside accessible to the peel pin.
            self.put('saddle%d'%i,combine(*[inox(center+A(0,y,.00325),(.023,.004,.00325)) for y in (-.011,.011)]),DARK)
        self.put('colanderHoles',scatter(disc(170,.083,.0001,34)+DRAIN,(.002,.002,.0003)),DARK)
        for n,p,r in [('skillet',PAN,.158),('saucepan',POT,.118)]:
            angle=.86 if n=='skillet' else -.83
            pivot=p+A(0,0,.033)
            self.put(n+'Sleeve',move(inox(A(0,-r-.041,0),(.012,.065,.007)),pivot,yaw(angle)),STEEL,21,.24,.94)
            self.put(n+'Handle',move(blob(A(0,-r-.125,.001),(.017,.083,.014),.38),pivot,yaw(angle)),DARK)
            for j in [-1,1]:
                self.put(n+('A' if j<0 else 'B'),move(blob(A(.006*j,-r-.044,.007),(.002,.002,.001)),pivot,yaw(angle)),STEEL,21,.25,.8)
    def tissue(self,c):
        # Read-only mesh workers overlap the dense starch lattice with
        # muscle deformation. No solver step runs until these have joined.
        bed=b''.join(a.tobytes() for a in (c.bed.J,c.bed.beat,c.bed.dent))
        jobs={}
        for p in c.parts:
            stamp=(p.b.h,p.b.landed,p.mash,p.peel,p.cut,p.pin_rad,p.rind.tobytes(),
                   p.planes.tobytes(),p.opening.tobytes(),p.fold,p.flake,p.press,bed,
                   *[v[p.i] for group in (c.free,c.bound) for v in group.values()],*p.flakes)
            old=self.groups.get(('mash',p.i))
            if not old or stamp!=old[0]:
                jobs[p.i]=stamp,p
        sep=c.separation()
        muscle_state=c.muscle
        loins={}
        # Full seams or completely separated lobes before the cut have
        # identical indexing. Keep the original individual path for partial
        # tears, the blade, pressing and attached cakes.
        if muscle_state is None or (muscle_state.owner is None and c.parts[0].opening[0]<=0):
            for i in range(3):
                value=sep[i,0]
                if value not in (0.,1.) or not (sep[i]==value).all():continue
                old=self.groups.get(('fish',i,0))
                if muscle_state is not None or not old or old[0][0:3]!=(value,*c.cod[i][2:]):
                    loins[i]=self.pool.submit(geometry.loin,c,i,value)
        jobs={i:(stamp,self.pool.submit(starch_mesh,p)) for i,(stamp,p) in jobs.items()}
        for i,b in enumerate(c.fish):
            s,_,done,loss=c.cod[i]
            for k in range(12):
                n=12*i+k
                broken=min(sep[i,k-1] if k else 1.,sep[i,k] if k<11 else 1.)
                tag=('fish',i,k)
                stamp=(broken,done,loss,len(c.specks))
                if muscle_state is None:
                    dz=c.drops[i][k] if c.drops[i] is not None else 0.
                    hit=self.use(tag,stamp+('loin',dz,b.h),b,s)
                elif muscle_state.owner is None:
                    # Independent rolling, shearing and settling before division.
                    stamp+=('fold',*muscle_state.x[n],muscle_state.strain[n],muscle_state.spin[n],
                            c.split<.999,*muscle_state.blade,c.parts[0].opening[0],
                            c.parts[0].b.p[0],c.parts[1].b.p[0])
                    hit=self.use(tag,stamp,temperature=muscle_state.C[n])
                else:
                    owner=c.parts[muscle_state.owner[n]]
                    T=owner.fish_C[muscle_state.slot[n]]
                    # All attached grains rotate about the same material
                    # origin as their parent flake, including during a flip.
                    hit=self.use(tag,stamp+('bound',owner.i,owner.press,owner.b.h),owner.b,T)
                if hit:continue
                if i in loins:
                    v,body,septum,bundle=loins[i].result()[k]
                    temp=s if muscle_state is None else muscle_state.C[n]
                else:
                    v,skin,f,temp,spin=muscle_shape(c,i,k,broken)
                    normal=A(0,.000071,0)@rot(spin)
                    ids,polys=skin
                    body=(v,f)
                    septum=(v[ids]+normal,polys)
                    if broken>.01:bundle=fibres(v,12*i+k,grid)
                muscle=blend((.811,.604,.529),(.902,.804,.691),done)*(.947+.049*m.sin(3.1*i+5*k))
                # Expressed liquor and exposed membrane retain a glossy film.
                wet=clip((c.cod[i][3]/12)*.58+broken*.4)
                self.put('loin%d_flake%02d'%(i,k),body,muscle,temp,.25-.112*wet)
                seasoning_mesh.fish(self,c,i,k,v,temp)
                self.put('septum%d_%02d'%(i,k),septum,
                         blend((.465,.207,.146),(.723,.592,.481),done),temp,.126)
                if broken>.01:
                    self.put('fibres%d_%02d'%(i,k),bundle,
                             blend(muscle,(1.,.94,.864),.55*broken),temp,.183)
        for job in loins.values():job.result()
        for i,p in enumerate(c.parts):
            b=p.b
            R=rot(b.angle)
            temp=p.skin if not p.flake else sum(p.T)*.5
            key='potato%d'%i
            def probe(key):
                if key.startswith('cut_herb'):return p.core
                if key.startswith(('loose_','dollop')):return c.spice_C[i]
                if not p.flake:return temp
                if key.startswith('potato'):return p.core if p.press<.99 else temp
                return p.T[int(key[-1])]
            stamp=jobs[i][0] if i in jobs else self.groups[('mash',i)][0]
            tone=blend((.357,.162,.059),(.762,.592,.322),p.peel)+p.gel*A(.123,.156,.187)
            if self.use(('mash',i),stamp,b,probe):
                if p.peel>=1:
                    self.shade(key,(tuple(tone),.375 if p.flake else .47,0.,1.))
                    if p.flake:
                        for j in range(2):self.shade('mash_face%d_%d'%(i,j),(tuple(tone),.365,0.,1.))
                self.coating(p,R)
                continue
            pat=jobs[i][1].result()
            if p.flake and p.mash>=1.:
                for side in (0,1):
                    self.put('mash_face%d_%d'%(i,side),pat[side],tone,p.T[side],.365)
                self.put(key,pat[2],tone,p.core if p.press<.99 else temp,.375)
            elif p.flake:
                v,f=pat
                for side in (0,1):
                    self.put('mash_face%d_%d'%(i,side),(v,f[side*PATCH:(side+1)*PATCH]),tone,p.T[side],.365)
                self.put(key,(v,f[2*PATCH:]),tone,p.core if p.press<.99 else temp,.375)
            elif p.peel<1.:
                v,f=pat
                raw=np.concatenate([raw for raw,_,_ in root_mesh(i)[0]])
                x,y,z=raw.T
                t=np.arctan2(y,z)
                skinned=p.rind[root_lane(x),root_sector(t)]>.6
                opened=np.sum(skinned[f],axis=1)>=2
                if opened.any():self.put(key,(v,f[opened]),(.774,.62,.337),temp,.37)
                if (~opened).any():self.put('russet%d'%i,(v,f[~opened]),(.395,.188,.072),temp,.63)
                outer=(np.hypot(y,z)>.96*root_radius(i,x,t))&~skinned
                if outer.any():
                    eyes=v[outer][rng(i).integers(0,outer.sum(),max(1,int(40*(1-p.peel))))]
                    self.put('eyes%d'%i,scatter(eyes,(.0014,.00087,.00048),i),(.172,.066,.024),temp)
            else:self.put(key,pat,tone,temp,.47)
            if p.mash>.15:
                for j in (0,1):
                    sign=2*j-1
                    n=552 if j else 259
                    if p.mash<1. or p.press:
                        pts=disc(n,.032+.015*p.press,sign*(b.h-.0012-p.press*.001),i*25+j)
                    if p.mash>=1.:
                        raw,sites=garnish_sites(i,j,tuple(p.opening>0))
                        unpressed=heap(p,raw)
                        pts=blend(unpressed,pts,p.press) if p.press else unpressed
                        keep=np.ones(len(pts),bool)
                        for slot in range(len(p.flakes)):
                            center,ang,side=frame(p,slot)
                            if side!=sign:continue
                            x,y,z=((pts-center)@yaw(-ang)).T
                            keep&=((x/.012)**2+(y/.006)**2+(z/.009)**2>.81)
                        pts=pts[keep]
                        if j and p.press<.995 and p.fold>.99:
                            for axis,direction,raw_wall in sites:
                                walls=heap(p,raw_wall)
                                if direction==-1:
                                    walls=walls[(walls[:,2]+HALF)>2*HALF-p.opening[axis]][::17]
                                if not len(walls):continue
                                label='%d_%d_%d'%(i,axis,direction+1)
                                self.put('cut_herb'+label,move(scatter(walls,(.0016,.0015,.00082),i+axis),b.p,R),HERB,p.core,.32)
                    localtemp=p.T[j] if p.flake else temp
                    seasoning_mesh.dressing(self,c,p,pts,R,localtemp,sign)
            self.coating(p,R)
        self.recording=None
    def coating(self,p,R):
            self.recording=None
            if not np.any(p.patch):return
            i,b=p.i,p.b
            for j in range(2):
                stamp=(p.patch[:,(j,2),:].tobytes(),clip(1-p.water[j]/4.5))
                if self.use(('shell',i,j),stamp,b,p.T[j]):
                    self.update_coat(p,j)
                    continue
                self.finish_state[('shell',i,j)]=(p.brown[j],clip(p.oil/4))
                breading.coat(self,p,j,R)
                v,groups=crust(i,j)
                sectors,region,threshold=shreds_plan(i,j)
                cover=(p.patch/CAP[:,:,None])[:,region,sectors]
                for layer in (0,1):
                    take=(threshold<cover[layer])&(threshold>=cover[2])
                    if layer==0:take&=threshold>=cover[1]
                    if not take.any():continue
                    col=(.91,.835,.686) if layer==0 else (.844,.566,.214)
                    self.put('wash%d_%d_%d'%(i,j,layer),move(scatter(v[take]*(.99+.007*layer),
                            (.00152,.00121,.00042) if layer else (.00057,.00048,.00019),i*3+j,n=5,h=4),b.p,R),col,p.T[j],.78 if not layer else .18)
                if not np.any(cover[2]):continue
                # Split, flattened bread shreds shrink as water leaves the wet
                # binder. Each flake keeps the same shape seed on both turns.
                grains=geometry.grains(*shreds(i,j),groups,threshold<cover[2],stamp[1],R,b.p)
                for group,xyz in grains:
                    col=breading.tint(p.brown[j]*group/7)
                    faces=shreds_faces()[:len(xyz)//24*18]
                    self.put('crumb%d_%d_%d'%(i,j,group),(xyz,faces),
                             col*(.94+.004*group),p.T[j],.55-.19*clip(p.oil/4))

    def dishes(self,c):
        self.recording=None
        t=c.temp
        self.temp['/World/Cook/cool']=t['plate']
        if c.qty('cod','drips')>.005:
            self.put('drip',blob(COLD+A(0,-.087,.00035),(.017,.006,.0004),noise=.14),(.57,.488,.347),t['plate'],.13)
        self.bowl('pan',PAN,.158,.048,(.022,.021,.019),.39,t['pan'],.008)
        self.bowl('pot',POT,.118,.086,STEEL,.85,t['pot'],.008)
        p=c.lid.p-Z*.006
        self.put('glass',move(lathe([(0,.024),(.078,.021),(.143,.009),(.154,.004)]),p),(.68,.81,.82),t['lid'],.13,0,.16)
        self.put('lip',move(lathe([(.151,.006),(.15,0),(.157,0),(.157,.005),(.151,.006)]),p),STEEL,t['lid'],.22,.9)
        self.put('knob',move(lathe([(0,.023),(.014,.023),(.016,.03),(.025,.039),(.024,.05),(.018,.052),(0,.053)]),p),DARK,t['lid'])
        if t['lid']>44:
            q=disc(int((t['lid']-44)*9),.138,0,83)
            q[:,2]=.024-.72*np.sum(q[:,:2]**2,axis=1)
            self.put('dew',scatter(q+p,(.0018,.0013,.00065),89),(.77,.76,.7),t['lid'],.1,0,.52)
        if c.fluid>1:
            self.put('milk',move(lathe([(0,.001),(.129,.001),(.13,.003+.014*c.fluid/304),(.124,.014*c.fluid/304),(0,.014*c.fluid/304)]),PAN),(.801,.746,.647),t['pan'],.175)
        if c.qty('bay_leaf','pan')>.1:
            for i in range(2):
                self.put('bay%d'%i,leaf(PAN+A(.011,-.032,.025+i*.002),.067,.016,(-1)**i*.69,.002,42+i),(.064,.136,.024),t['pan'])
        from .water import well,BOTTOM
        self.put('boiling_insert',move(well(lathe),c.liner.p-Z*c.liner.h),STEEL,t['pot'],.27,.88)
        if c.potwater>0:
            self.put('boiling',move(well(lathe,c.water_depth()),POT),(.62,.69,.65),t['pot'],.12,0,.34)
        if c.oil>.02:
            self.put('oil',move(lathe([(0,.0001),(.133,.0001),(.138,.0019),(.134,.0008),(0,.00073)]),PAN),(.155,.093,.017),t['oil'],.105,.13,.59)
        if c.probe:
            self.put('test',blob(PAN+A(.002,0,.0027),(.004,.003,.0028),noise=.19),blend(WARM,(.505,.165,.012),c.testbrown),t['test'])
        if c.bubble>.002:
            n=int(min(850,20+330*c.bubble))
            if c.frying:
                ctr=PAN
                active=[p.b.p for p in c.parts if p.b.landed and m.dist(p.b.p[:2],PAN[:2])<.10]
                g=rng(c.tick)
                if active:
                    a=g.uniform(0,PI*2,n)
                    r=g.uniform(.046,.056,n)
                    v=np.column_stack((r*cos(a),r*sin(a),a*0+.001))
                    v[:,:2]+=np.asarray(active)[g.integers(0,len(active),n),:2]-PAN[:2]
                else:v=disc(n,.009,.002,c.tick)
            else:
                ctr=POT if c.potwater else PAN
                v=disc(n,.059 if c.potwater else .126,BOTTOM+c.water_depth() if c.potwater else .016,c.tick)
            self.put('froth',scatter(ctr+v,(.0011,.0012,.0013),c.tick),(.751,.616,.386),t['oil'] if c.frying else min(t['pan'] if not c.potwater else t['pot'],100.),.16,0,.68)
        # The same hollow bowl exists before dosing, during the spoon
        # withdrawal, on the lifter and finally on the counter.
        center=c.bowl.p
        tb=t['bowl']
        self.put('tartare_bowl',move(lathe(profile(),144),center),(.476,.253,.140),tb,.275)
        self.put('glaze',move(lathe([(.05201,.0217),(.0521,.022),(.05208,.0231),(.052,.02335)],144),center),
                 (.798,.616,.401),tb,.20)
        def dressing_T(key):
            return t['tartare']
        sauce_stamp=(c.cream.g,c.mix,*c.cream.offset,*c.bowl.p,*(c.qty(k,'sauce')+c.qty(k,'served')>0 for k in SALS))
        if c.cream.g>.001 and not self.use('sauce',sauce_stamp,temperature=dressing_T):
            surface,top=emulsion(c,lathe)
            self.put('mayo',move(surface,center),(.942,.872,.712),t['tartare'],.139)
            for j,(name,col,size,n) in enumerate([
                    ('capers',(.239,.182,.073),(.00252,.00146,.00126),49),
                    ('sauce_parsley',(.068,.233,.019),(.00218,.00097,.00052),77),
                    ('shallot',(.87,.692,.581),(.00152,.00118,.00104),89)]):
                if c.qty(name,'sauce')+c.qty(name,'served')<=0:continue
                v=disc(n,.041,0,64+j)
                v[:,:2]=blend(v[:,:2]*.28+np.array([-.021+j*.021,.011]),v[:,:2],c.mix)
                v[:,:2]+=1.9*c.cream.offset*(1-(v[:,:2]**2).sum(axis=1)[:,None]/.048**2)
                g=rng(371+j)
                v[:,2]=top(*v[:,:2].T)-size[2]*g.uniform(.06,1.16,n)
                flecks=scatter(v+center,size,51+j,.57,8,5)
                self.put('relish%d'%j,flecks,col,t['tartare'],.205)
        self.recording=None
        if c.qty('egg','dish')>0:
            h=.5*bed_height(1,c.qty('egg','dish'))
            self.put('yolk',blob(EGG+Z*h,(.065,.065,h),.25,64,15,.05),blend((.88,.341,.013),(.885,.557,.074),c.egg),19,.167)
        if c.qty('breadcrumbs','dish')>0 and not self.use('bed',c.qty('breadcrumbs','dish')):
            h=.5*bed_height(2,c.qty('breadcrumbs','dish'))
            self.put('bed',blob(CRUMB+Z*h,(.069,.069,h),.28,64,19,.047),WARM)
            self.put('flakes',scatter(CRUMB+disc(1570,.066,2*h,809),(.0021,.0015,.0014),24),(.83,.741,.527))
        self.recording=None
        if c.qty('flour','dish')>0 and not self.use('flour',c.qty('flour','dish')):
            breading.flour(self,c.qty('flour','dish'),scatter)
    def garnish(self,c):
        x=c.side.p-.014*Z
        g=rng(718)
        for i in range(4):
            # At this scale even a double-precision 0.2 mm stem offset
            # cannot resolve the residual vibration. Physics keeps damping.
            bend=tuple(c.sprig) if np.max(abs(c.sprig))>1.e-23 else (0.,0.,0.)
            if not self.use(('leaf',i),bend,c.side):
                bunch,stems=cress.group(c,i,grid,combine)
                self.put('cress%d'%i,bunch,[(.077,.267,.022),(.113,.336,.031),(.024,.158,.018),(.048,.214,.024)][i],18,.31)
                self.put('shoots%d'%i,stems,(.192,.392,.063),18,.40)
            # Long cut faces share an arcing rind and converge on the core.
            p=x+A((-.078,-.049,.049,.078)[i],(.000,.008,.008,0)[i],.0033)
            R=yaw([-.27,-.145,.13,.255][i])
            length=.025*(c.lots['lemon_wedge']['body_masses_g'][i]/17)**(1/3)
            width=.0125+g.uniform(-.0006,.00065)
            radius=.027+g.uniform(-.0015,.0013)
            if self.use(('lemon',i),(),c.side):
                for _ in (-1,1):g.choice(21*74,175,replace=False)
                continue
            def face(t,f,side,inset):
                # Radius fraction runs from the cut axis to the peel.
                arc=np.sqrt(np.maximum(.00001,1-t*t))
                d=f*arc
                return np.stack([side*(width-inset*.46)*d+.0007*sin(3*t+i)*f,
                                 length*t,.026-(radius-inset)*d+.001*t],axis=-1)
            def skin(inset):
                a,t=np.meshgrid(np.linspace(-1,1,23),np.linspace(-1,1,47))
                pts=face(t,np.ones_like(t),a,inset)
                pts[:,:,2]-=(1-a*a)*(.0026-.001*t*t)*np.sqrt(1-t*t)
                pts[:,:,2]+=.00017*sin(92*a+17*t)*cos(89*t)
                pts[:,:,2]-=(.026-radius-.0026)
                return pts.reshape(-1,3),grid(23,47,False)
            shell=skin(0.)
            shift=Z*(radius+.0026-.026)
            self.put('peel%d'%i,move(shell,p,R),(.992,.61,.006),19,.39)
            t,f=np.meshgrid(np.linspace(-1,1,57),np.linspace(0,1,20))
            pith=[]
            pulp=[]
            juice=[]
            for side in [-1,1]:
                v=face(t,f,side,0)+shift
                pith.append((v.reshape(-1,3),grid(57,20,False)))
                # Each juice sac radiates from the pith along a tilted fan.
                a,r=np.meshgrid(np.linspace(-1.42,1.42,74),np.linspace(.075,.994,25))
                u=sin(a)*r
                d=cos(a)*r/np.sqrt(1-u*u)
                v=face(u,d,side,.00245)+shift
                v[:,:,0]+=side*(.00055+.00027*sin(53*a+21*r)*cos(76*r+8*a))
                pulp.append((v.reshape(-1,3),grid(74,25,False)))
                sites=g.choice(v[2:-2].reshape(-1,3),175,replace=False)
                juice.append(scatter(sites,(.00043,.00076,.00134),i+side+7,.88,5,4))
            self.put('pith%d'%i,move(combine(*pith),p,R),(.93,.824,.48),19,.46)
            self.put('lemon%d'%i,move(combine(*pulp),p,R),(.94,.638,.07),19,.21)
            self.put('vesicles%d'%i,move(combine(*juice),p,R),(.966,.741,.184),19,.174)

    def actuator(self,c):
        p=c.d.p
        tool=c.tool
        # Slotted cooling slides and flush lift-out base leaves are there
        # before loading. Guide attaches at a raised tab clear of the food.
        for fish,decks in [(False,c.leaves),(True,c.tongues)]:
            for i,xyz in enumerate(decks):
                if xyz is None:continue
                label=('slide' if fish else 'leaf')+str(i)
                docked=(fish,i)==c.lifter and tool=='insert'
                tab=lift_tab(i,fish)
                temp=c.temp['plate' if fish else 'pot']
                if fish:
                    plates=[inox(A(k*.0063,0,-.00047),(.00255,.084,.00046)) for k in range(-4,5)]
                    plates+=[inox(A(0,sign*.082,-.00047),(.0285,.002,.00046)) for sign in (-1,1)]
                    plates.append(inox(A(0,-.085,.008),(.008,.003,.009)))
                else:
                    side=np.sign(tab[0])
                    slab,f=inox(A(0,0,-.00049),(.0385,.0385,.00048))
                    # Round off the one corner at the inner pan wall.
                    xy=slab[:,:2]+offset(i,.041)[:2]
                    slab[:,:2]+=xy*(np.minimum(1,.100/np.maximum(1e-7,np.linalg.norm(xy,axis=1)))-1)[:,None]
                    plates=[(slab,f),inox(A(side*.0405,0,-.00045),(.004,.010,.00045)),
                            inox(A(side*.044,0,.009),(.00165,.009,.010))]
                self.put(label,move(combine(*plates),xyz),(.36,.396,.409),temp,.31,.88)
                if docked and m.dist(p,xyz+tab)<.009:
                    self.put('lift_post',inox(p+Z*.064,(.004,.007,.067)),STEEL,25,.26,.89)
                    self.put('lift_grip',inox(p+Z*.131,(.009,.012,.023)),TEAL,23)
                    if 'wiper_m' in c.tool_contact:
                        w=c.tool_contact['wiper_m']
                        self.put('wiper',inox(w+Z*.017,(.0013,.032,.0155)),TEAL,23)
                    if 'comb_N' in c.tool_contact:
                        w=POT+A(.052*(i-1),-.079,.116)
                        self.put('comb',inox(w,(.027,.001,.014)),TEAL,23)
        if tool=='insert':return
        if tool=='bowl_lifter':
            # Contact z=0 in the guide frame. The rails clear the flange
            # even fully closed. The return bridge passes behind the bowl.
            rails=[]
            soles=[]
            for sign in (-1,1):
                toe=sign*(c.bowl.gap+.004)
                rail=sign*(c.bowl.gap+.010)
                soles.append(inox(A(toe,0,-.00065),(.004,.008,.00065)))
                rails.extend([inox(A(sign*(c.bowl.gap+.0065),0,-.0025),(.0055,.008,.00125)),
                              inox(A(rail,0,.029),(.0024,.008,.032)),
                              inox(A(rail,.033,.060),(.0024,.037,.0029))])
            rails.append(inox(A(0,.068,.060),(.077,.004,.003)))
            self.put('lift_rails',move(combine(*rails),p),STEEL,21,.27,.84)
            self.put('lift_shoes',move(combine(*soles),p),(.127,.206,.184),21,.57)
            self.put('lift_socket',move(lathe([(0,0),(.011,0),(.011,.009),(.007,.014),(.007,.082),(0,.082)],36),
                                           p+A(0,.068,.061)),DARK,21,.35)
            return
        if seasoning_mesh.tool(self,c):return
        if tool=='jug':
            from . import water
            origin=p+A(0,water.R,0)@rot(c.pour_angle)
            R=rot(c.pour_angle)
            self.put('hot_measure',move(lathe(water.profile(),128),origin,R),(.45,.65,.62),94,.18,.05,.31)
            if c.cup_g>.001:
                self.put('hot_charge',move(water.fluid(lathe,c.pour_angle,c.cup_g),origin,R),(.63,.78,.79),100,.11,0,.56)
            if getattr(c,'jets',None):
                segments=[]
                for g,x,v in c.jets:
                    r=np.sqrt(g*1.e-6/(.01*PI*max(.12,np.linalg.norm(v))))
                    segments.append(blob(x,(r,r,.006*abs(v[2])+.0006),.78,12,8))
                self.put('hot_stream',combine(*segments),(.64,.79,.78),100,.14,0,.68)
            return
        if tool=='tablespoon':
            self.put('spoon_bowl',move(lathe([(0,0),(.012,.001),(.018,.006),(.020,.015),(.019,.015),(.017,.006),(.012,.002),(0,.001)]),p),STEEL,19,.215,.89)
            self.put('spoon_handle',move(combine(inox(A(0,-.019,.025),(.003,.0016,.012)),
                        move(inox(A(0,0,0),(.004,.068,.0017)),A(0,-.074,.074),rot(-.61))),p),STEEL,19,.22,.94)
            if c.spoonful and c.spoonful['g']>.01:
                h=.009*(c.spoonful['g']/18.)**.4
                self.put('spoon_tartare',blob(p+Z*(.001+h),(.017,.017,h),.85,noise=.03),(.872,.793,.611),c.spoonful['C'],.26)
            return
        if tool=='peeler':
            i=c.tool_contact.get('root')
            tip=p.copy()
            if i is not None and 'radius_m' in c.tool_contact:
                tip[2]=max(tip[2],c.parts[i].b.p[2]+c.tool_contact['radius_m']-.0013)
                center=c.parts[i].b.p
                self.put('pin',combine(*[inox(center+A(sign*.030,0,0),(.005,.002,.002)) for sign in (-1,1)]),STEEL,20,.24,.85)
                self.put('pin_cradle',combine(*[inox(center+A(sign*.035,0,-.015),(.002,.005,.018)) for sign in (-1,1)]),TEAL)
            ang=c.peeler_tilt
            R=np.array([[cos(ang),0,-sin(ang)],[0,1,0],[sin(ang),0,cos(ang)]])
            self.put('peel_edge',move(combine(inox(A(0,0,.0006),(.0068,.001,.00065)),inox(A(0,-.0035,.002),(.0068,.001,.001))),tip,R),STEEL,20,.19,.94)
            self.put('peel_arms',move(combine(*[inox(A(k*.007,0,.010),(.001,.002,.010)) for k in [-1,1]],inox(Z*.020,(.008,.003,.002))),tip,R),TEAL)
            self.put('peeler_handle',move(inox(Z*.049,(.005,.006,.030)),tip,R),DARK)
            return
        if tool=='paring' and c.root_axis is not None:
            ax=c.root_axis
            R=yaw(.5*PI*ax)
            if ax==2:
                side=1 if p[1]>ROOT[1] else -1
                R=np.array([[0,0,side],[1,0,0],[0,side,0]])
            self.put('paring_steel',move(inox(Z*.020,(.00072,.035,.020)),p,R),STEEL,20,.21,.90)
            self.put('paring_bevel',move(inox(Z*.0017,(.00042,.035,.0017)),p,R),(.704,.711,.748),20,.19,.96)
            self.put('paring_handle',move(inox(A(0,.037,.038),(.0045,.024,.005)),p,R),DARK)
            return
        if c.pad is not None:
            k,dock=c.pad
            contact=p if tool=='face_pad' else dock
            self.put('pastry_pad',move(lathe([(0,0),(.046,0),(.049,.004),(.049,.012),(.045,.015),(0,.015)]),contact),TEAL)
            self.put('pad_post',inox(contact+Z*.055,(.006,.006,.043)),STEEL,22,.23,.87)
            if c.qty(BREAD[k],'pad')>.01:
                self.put('pad_mass',move(lathe([(0,-.0015),(.046,-.001),(.046,0),(0,0)]),contact),
                         (WARM,(.844,.566,.214),(.93,.84,.665))[k],19 if k==1 else 21,.22 if k==1 else .62)
        if tool in ('park','face_pad'):return
        if tool=='cutter' and c.knife_axis is not None:
            axis=c.knife_axis
            R=yaw(.5*PI*axis)
            edge=p.copy()
            edge[2]=max(POT[2],edge[2])
            self.put('divider',move(inox(Z*.026,(.00078,.078,.026)),edge,R),STEEL,24,.26,.96)
            self.put('divider_bevel',move(inox(Z*.002,(.00049,.078,.002)),edge,R),(.741,.732,.717),24,.18,.98)
            self.put('divider_grip',move(blob(Z*.058,(.008,.069,.009),.44),edge,R),DARK)
            for j in (-1,1):
                dist=.001 if 'cheek_N' not in c.tool_contact else max(.001,abs(c.parts[0].b.p[axis]-POT[axis])-.036)
                self.put('cheek%d'%(j+1),move(inox(A(j*dist,0,.021),(.0007,.067,.013)),edge,R),TEAL)
            return
        if tool=='roller' and c.roller:
            k,i,pos=c.roller
            R=yaw(c.roller_a)
            n=c.qty(BREAD[k],'roller')
            base=(WARM,(.844,.566,.214),(.886,.74,.486))[k]
            self.put('nap',move(lathe([(0,0),(.008,0),(ROLL,.001),(ROLL,.042),(.0085,.044),(0,.044)],48),p),
                     blend(TEAL,base,clip(n/.36)),19 if k==1 else 21,.25 if k==1 else .63)
            self.put('axle',move(lathe([(0,.044),(.003,.044),(.003,.115),(.007,.12),(.007,.16),(0,.16)],28),p),STEEL,21,.27,.88)
            self.put('roller_stripe',move(inox(A(.0057,0,.0442),(.0024,.0007,.0004)),p,R),TEAL)
            if n>.001:
                a=np.linspace(0,PI*2,220)
                pts=np.column_stack((ROLL*cos(a),ROLL*sin(a),rng(26).uniform(.001,.043,len(a))))
                self.put('nap_pickup',move(scatter(pts[:max(1,int(220*n/.36))],(.0008,.00072,.0012),36),p,R),
                         base,19 if k==1 else 21,.23 if k==1 else .71)
            return
        b=c.active
        if c.feed:
            k,start=c.feed
            if c.flow>0:
                h=p[2]-start[2]
                g=rng(c.tick)
                a=np.linspace(0,1,85)
                q=np.column_stack([.006*sin(a*5+c.tick*.3),.003*a,-h*a**1.32])
                rad=.0055*clip(c.flow/75)+.001
                liquid=k in ('milk','poach_water','potato_water','sunflower_oil','egg')
                if not liquid:q+=g.normal(0,.005,q.shape)
                if k in HERBS:q[:,2]+=.032*a**1.32
                self.put('pour',scatter(p+q,(rad,rad,rad*1.41),c.tick),{'chives':HERB,'mash_parsley':HERB,'lemon_zest':(.94,.63,.051),'sunflower_oil':(.493,.291,.03)}.get(k,WARM),20,.19 if liquid else .59,0,.53 if 'water' in k else 1.)
            vessel=lathe([(0,0),(.044,0),(.047,.002),(.047,.066),(.044,.066),(.044,.004),(0,.004)])
            self.put('measure',move((vessel[0]-A(0,-.047,.066),vessel[1]),p,rot(c.pour_angle)),TEAL)
            return
        if tool=='turner' or (tool=='spoon' and b):
            angle=b.angle-c.pick_angle if b else 0
            R=rot(angle)
            base=p-A(0,0,b.h+.001 if b else .014)@R
            width=min(.044,b.halfwidth) if b else .044
            reach=.078 if b in c.fish else (.031 if b in c.food else .044)
            fingers=[inox(A(k*width*.29,0,0),(width*.105,reach,.00082)) for k in range(-3,4)]
            fingers+=[inox(A(0,y,0),(width,.004,.0009)) for y in (-reach+.003,reach-.003)]
            if b:
                brackets=[inox(A(sign*(b.gap+.002),0,b.h*.9),(.002,.016,b.h*.9+.001)) for sign in (-1,1)]
                self.put('retainers',move(combine(*brackets),base,R),TEAL,25,.36)
            self.put('slots',move(combine(*fingers),base,R),STEEL,30,.26,.97)
            self.put('shank',move(inox(A(.093,0,.019),(.058,.008,.002)),base,rot(0)@np.array([[.94,0,.34],[0,1,0],[-.34,0,.94]])),STEEL,25,.25,.94)
            self.put('turn_handle',inox(base+A(.197,0,.04),(.065,.015,.012)),DARK)
        elif tool=='grip':
            d=b.gap+.002 if b else .028
            self.put('pads',combine(*[inox(p+A(sign*d,0,.016),(.002,.016,.024)) for sign in (-1,1)]),TEAL)
            self.put('yoke',inox(p+Z*.041,(d+.002,.01,.003)),STEEL,23,.24,.9)
        else:
            r=.034 if tool=='masher' else .014
            width=.0011 if tool=='knife' else .003
            self.put('tines',combine(*[inox(p+A(k*r/3,0,.016),(width,.004,.017)) for k in range(-3,4)]),STEEL,28,.21,.89)
            self.put('join',inox(p+Z*.032,(r+.003,.004,.005)),STEEL,25,.27,.91)
            self.put('grip',move(blob(A(0,0,.089),(.008,.006,.062),.39),p,rot(.29)),STEEL,24,.27,.86)
    def update(self,c,fold=None):
        self.vis=set(self.static)
        if fold is None:self.tissue(c)
        else:fold.apply(self,c)
        self.dishes(c)
        self.garnish(c)
        self.recording=None
        self.actuator(c)
        for key,obj in self.mesh.items():
            if key not in self.vis and obj[2] is not False:
                self.writes.append((obj[0].GetVisibilityAttr(),'invisible'))
                obj[2]=False
        self.publish()
