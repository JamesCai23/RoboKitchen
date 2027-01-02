"""Oriented banana sections bearing on glass, pulp and neighbouring pieces."""
from functools import lru_cache
from math import atan2,cos,pi,sin
import numpy as np
from .model import BOWL,BOWL_WALL,G,N,rot,seat
from .surfaces import flesh

DELTA=.00125
AXIS=np.arange(-72,73)*DELTA
GRID_X,GRID_Y=AXIS+BOWL[0],AXIS+BOWL[1]
X,Y=np.meshgrid(GRID_X,GRID_Y)
GLASS=np.interp(np.hypot(X-BOWL[0],Y-BOWL[1]),*zip(*BOWL_WALL))
AZIMUTH=np.arange(20)*2*pi/20
NORMALS=np.array([(x,r*cos(a),r*sin(a)) for x,r in
                  [(-1,0),(-.88,.475),(-.48,.877),(0,1),(.48,.877),(.88,.475),(1,0)]
                  for a in (AZIMUTH if r else [0.])])

@lru_cache(2*N)
def hull(i,j):
    vertices=flesh(i,j).a[:,:3].astype('f8')-[0.,0.,seat(i)]
    # Each plane is an outer support plane touching the actual uncut anatomy.
    # The convex proxy stays fixed in the material frame during transport.
    return vertices,(vertices@NORMALS.T).max(axis=0)

@lru_cache(2*N)
def boundary_vertices(i,j):
    from scipy.spatial import ConvexHull
    vertices,_=hull(i,j)
    # Linear projections reach their extrema at convex-hull vertices.
    return np.ascontiguousarray(vertices[ConvexHull(vertices).vertices])

def matrix(pitch,yaw):
    c,s=cos(yaw),sin(yaw)
    return np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])@rot(pitch)

def pose(b,i,damage):
    diagonal=np.array([1.,1.,1.-damage])
    m=diagonal[:,None]*matrix(b.angle,b.yaw)
    centre=np.array([0.,0.,seat(i)])
    return b.p+diagonal*centre-m@centre,m

class StackPatch:
    def __init__(self,contact,number):
        self.contact=contact
        self.number=number
    @property
    def rect(self):
        x,y,nx,ny,_=self.contact.box[self.number]
        return slice(y,y+ny),slice(x,x+nx)
    @property
    def minimum(self):return self.contact.range[self.number,0]
    @property
    def maximum(self):return self.contact.range[self.number,1]
    @property
    def valid(self):return self.contact.box[self.number,4]>=0
    def grid(self,bank):
        _,_,nx,ny,_=self.contact.box[self.number]
        field=bank[self.number,:nx*ny].reshape(ny,nx).view()
        field.flags.writeable=False
        return field
    @property
    def top(self):return self.grid(self.contact.upper)
    @property
    def bottom(self):return self.grid(self.contact.lower)
    @property
    def inside(self):return self.grid(self.contact.inside)
    @property
    def aim(self):
        x,y,nx,_,best=self.contact.box[self.number]
        if best<0:raise ValueError('no accessible bearing on slice')
        row,col=divmod(best,nx)
        return float(GRID_X[x+col]-.003),float(GRID_Y[y+row]-.003)
    def under_tines(self,point):
        x,y,nx,ny,_=self.contact.box[self.number]
        top=self.contact.upper[self.number]
        inside=self.contact.inside[self.number]
        row=round((point[1]+.003-BOWL[1]-AXIS[0])/DELTA)-y
        if not 0<=row<ny:return -np.inf
        high=-np.inf
        for dx in (-.009,-.003,.003,.009):
            col=round((point[0]+dx-BOWL[0]-AXIS[0])/DELTA)-x
            if 0<=col<nx and inside[row*nx+col]:high=max(high,top[row*nx+col])
        return high

class ChipContact:
    def __init__(self,library):
        import ctypes as ct
        self.lib=ct.CDLL(str(library))
        self.bounds=self.lib.chip_bounds
        self.bounds.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_double,ct.c_void_p]
        self.bounds.restype=None
        self.limits=np.empty((2,3))
        self.best=np.empty(1,'i4')
        self.height=GLASS.copy()
        self.owner=np.empty(GLASS.shape,'i1')
        for i in range(2):
            for j in range(N):boundary_vertices(i,j)
        self.rays=self.lib.chip_patch
        self.rays.argtypes=[ct.c_int]*3+[ct.c_void_p]*4+[ct.c_double]*2+[ct.c_void_p]*4
        self.rays.restype=None
        self.stack=self.lib.chip_stack
        self.stack.argtypes=[ct.c_int]*4+[ct.c_double]*3+[ct.c_void_p]*18
        self.stack.restype=None
        vertices=[boundary_vertices(i,j) for i in range(2) for j in range(N)]
        self.vertices=np.ascontiguousarray(np.concatenate(vertices))
        self.starts=np.cumsum([0]+[len(v) for v in vertices],dtype='i4')
        self.planes=np.ascontiguousarray([hull(i,j)[1] for i in range(2) for j in range(N)])
        self.signatures=np.full((2*N,5),np.nan)
        self.box=np.zeros((2*N,5),'i4')
        self.range=np.empty((2*N,2))
        self.upper=np.empty((2*N,GLASS.size))
        self.lower=np.empty_like(self.upper)
        self.inside=np.empty(self.upper.shape,bool)
        self.out=np.empty((2*N,3))
        self.ids=np.empty(2*N,'i4')
        self.bodies=np.empty((2*N,10))
        self.patches=[StackPatch(self,k) for k in range(2*N)]
        self.pointers=tuple(a.ctypes.data for a in (self.ids,self.bodies,GRID_X,GRID_Y,GLASS,
            self.vertices,self.starts,NORMALS,self.planes,self.signatures,self.box,self.range,
            self.upper,self.lower,self.inside,self.height,self.owner,self.out))
    def apply(self,k,pieces):
        ordered=sorted(pieces,key=lambda v:v[0].p[2]+seat(v[1])*(1.-k.damage[v[1],v[2]]))
        n=len(ordered)
        for j,(b,i,section) in enumerate(ordered):
            self.ids[j]=i*N+section
            self.bodies[j,:9]=(*b.p,b.angle,b.yaw,k.damage[i,section],b.rate,b.mass,seat(i))
        self.bodies[:n,9]=k.pulp_height(self.bodies[:n,0],self.bodies[:n,1])
        self.stack(n,GLASS.shape[1],GLASS.shape[0],len(NORMALS),DELTA,G,k.pulp_profile()[0],*self.pointers)
        for j,(b,i,section) in enumerate(ordered):
            number=i*N+section
            height,owner,torque=self.out[number]
            if not np.isfinite(height):continue
            member=int(owner)
            k.chunk_support[b.name]=(float(height),'Bowl' if member<0 else f'B{member//N}c{member%N}')
            k.chip_shapes[b.name]=self.patches[number]
            b.roll_load=float(torque)
    def extents(self,i,j,turn,centre,squash):
        v=boundary_vertices(i,j)
        self.bounds(v.ctypes.data,len(v),turn.ctypes.data,centre.ctypes.data,squash,self.limits.ctypes.data)
        return self.limits
    def patch(self,rect,centre,normals,planes,reach):
        sy,sx=rect
        gx=GRID_X[sx]-centre[0]
        gy=GRID_Y[sy]-centre[1]
        shape=(len(gy),len(gx))
        upper=np.empty(shape)
        lower=np.empty(shape)
        inside=np.empty(shape,bool)
        self.rays(len(gx),len(gy),len(planes),gx.ctypes.data,gy.ctypes.data,
                  normals.ctypes.data,planes.ctypes.data,centre[2],reach,
                  upper.ctypes.data,lower.ctypes.data,inside.ctypes.data,self.best.ctypes.data)
        return upper,lower,inside,int(self.best[0])
class Footprint:
    def __init__(self,b,i,j,damage,solver=None):
        self.signature=tuple(b.p[:2]),b.angle,b.yaw,damage
        vert,planes=hull(i,j)
        squash=max(1.e-8,1.-damage)
        turn=matrix(b.angle,b.yaw)
        centre=np.array([b.p[0],b.p[1],seat(i)*squash])
        if solver is None:
            extreme=(vert@turn.T)*np.array([1.,1.,squash])+centre
            lo,hi=zip(*((axis.min(),axis.max()) for axis in extreme.T))
        else:
            lo,hi=solver.extents(i,j,turn,centre,squash)
        self.minimum,self.maximum=lo[2],hi[2]
        ix=np.searchsorted(GRID_X,[lo[0]-DELTA,hi[0]+DELTA])
        iy=np.searchsorted(GRID_Y,[lo[1]-DELTA,hi[1]+DELTA])
        self.rect=(slice(*iy),slice(*ix))
        normals=(NORMALS@turn.T)/np.array([1.,1.,squash])
        if solver is not None:
            reach=.22*(self.maximum-self.minimum)
            self.top,self.bottom,self.inside,best=solver.patch(self.rect,centre,normals,planes,reach)
            self.buffers=self.inside.ctypes.data,self.top.ctypes.data,self.bottom.ctypes.data
            self.valid=best>=0
            if self.valid:
                row,col=divmod(best,self.inside.shape[1])
                self.aim=(float(GRID_X[ix[0]+col]-.003),float(GRID_Y[iy[0]+row]-.003))
            return
        else:
            x=X[self.rect]-centre[0];y=Y[self.rect]-centre[1]
            rhs=planes[:,None,None]-normals[:,0,None,None]*x-normals[:,1,None,None]*y
            nz=normals[:,2]
            pos=nz>1.e-9
            neg=nz< -1.e-9
            self.top=np.min(rhs[pos]/nz[pos,None,None],axis=0)+centre[2]
            self.bottom=np.max(rhs[neg]/nz[neg,None,None],axis=0)+centre[2]
            self.inside=self.top>self.bottom
            if np.any(~(pos|neg)):self.inside&=np.all(rhs[~(pos|neg)]>=0,axis=0)
        self.valid=self.inside.any()
        if self.valid:
            high=self.top[self.inside].max()
            reachable=self.inside & (self.top>=high-.22*(self.maximum-self.minimum))
            centreline=np.where(reachable,x*x+y*y,np.inf)
            best=np.unravel_index(np.argmin(centreline),x.shape)
            self.aim=(float(X[self.rect][best]-.003),float(Y[self.rect][best]-.003))
    def under_tines(self,point):
        z=-np.inf
        sy,sx=self.rect
        for dx in (-.009,-.003,.003,.009):
            y=round((point[1]+.003-BOWL[1]-AXIS[0])/DELTA)-sy.start
            x=round((point[0]+dx-BOWL[0]-AXIS[0])/DELTA)-sx.start
            if 0<=y<self.top.shape[0] and 0<=x<self.top.shape[1] and self.inside[y,x]:
                z=max(z,self.top[y,x])
        return z

def supports(kitchen,pieces):
    if kitchen.chip_contact is not None:
        kitchen.chip_contact.apply(kitchen,pieces)
        return
    height=GLASS.copy()
    owner=np.full(GLASS.shape,-1,'i1')
    liquid=kitchen.pulp_profile()[0]
    for b,i,j in sorted(pieces,key=lambda item:item[0].p[2]+seat(item[1])*(1.-kitchen.damage[item[1],item[2]])):
        damage=kitchen.damage[i,j]
        patch=kitchen.chip_shapes.get(b.name)
        signature=tuple(b.p[:2]),b.angle,b.yaw,damage
        if patch is None or patch.signature!=signature:
            patch=Footprint(b,i,j,damage)
            kitchen.chip_shapes[b.name]=patch
        rect=patch.rect
        top,who=height[rect],owner[rect]
        if not patch.inside.any():continue
        lift=np.where(patch.inside,top-patch.bottom,-np.inf)
        contact=np.unravel_index(np.argmax(lift),lift.shape)
        surface=lift[contact]
        parent=int(who[contact])
        buoyant=liquid-.95*(patch.maximum-patch.minimum)-patch.minimum
        paste=kitchen.pulp_height(b.p[0],b.p[1])
        if paste>0:
            buoyant=max(buoyant,liquid+paste-min(paste,b.mass*G/35.)-patch.minimum)
        if buoyant>surface:surface,parent=buoyant,-1
        name='Bowl' if parent<0 else f'B{parent//N}c{parent%N}'
        kitchen.chunk_support[b.name]=(float(surface),name)
        b.roll_load=0.
        if b.p[2]<=surface+.00015 and buoyant<=lift[contact] and (abs(b.angle)>.001 or abs(b.rate)>.001):
            patch_contact=lift>=lift[contact]-.00013
            arms=(X[rect][patch_contact]-b.p[0])*cos(b.yaw)+(Y[rect][patch_contact]-b.p[1])*sin(b.yaw)
            b.roll_load=-b.mass*G*float(np.clip(0.,arms.min(),arms.max()))
        bearing=b.p[2]+patch.top
        higher=patch.inside & (bearing>top)
        top[higher]=bearing[higher]
        who[higher]=i*N+j

def turn(kitchen,b,goal):
    if goal is None and b.yaw_rate==0.:return
    h=kitchen.h
    inertia=max(b.mass,1.e-7)*.010**2
    delta=0. if goal is None else atan2(sin(goal-b.yaw),cos(goal-b.yaw))
    drive=0. if goal is None else float(np.clip(inertia*44.*(np.clip(delta*18.,-6.,6.)-b.yaw_rate),
                                                     -.029*b.mass*G,.029*b.mass*G))
    speed=b.yaw_rate
    b.yaw_rate=(speed+h*drive/inertia)/(1.+h*(50. if b.support!='free' else 1.2))
    if goal is None and abs(b.yaw_rate)<1.e-6:b.yaw_rate=0.
    b.yaw+=h*b.yaw_rate
    if goal is not None:kitchen.force(b.name,b.p,(0.,0.,0.),(0.,0.,drive),drive*h*b.yaw_rate)
