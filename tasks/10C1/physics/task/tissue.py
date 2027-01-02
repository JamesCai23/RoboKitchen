"""Tissue in material coordinates (metres). A cell is bonded to its neighbours
until the cutting edges traverse their common face. All hulls exist at reset."""
from process import *
from scipy.spatial import ConvexHull
from functools import lru_cache
import ctypes as ct

def roll(a):
    return np.array([[1.,0,0],[0,cos(a),-sin(a)],[0,sin(a),cos(a)]])
def turn(a):
    return np.array([[cos(a),-sin(a),0],[sin(a),cos(a),0],[0,0,1.]])
def stack(*v):return np.stack(np.broadcast_arrays(*v),-1)

# x, y, z extents of the flesh. All three lie on the cutting tile.
dims=np.array([[.070,.068,.061],[.172,.032,.032],[.182,.030,.016]])
cuts=[(7,7,6),(19,4,4),(21,3,2)]
@lru_cache(None)
def seams(j):
    rng=np.random.default_rng(1060+j)
    out=[]
    for ax,(length,n) in enumerate(zip(dims[j],cuts[j])):
        a=np.linspace(0,length,n+1)-(length/2 if ax!=2 else 0.)
        a[1:-1]+=rng.uniform(-.205,.205,n-1)*length/n
        out.append(a)
    return out

def field(j,p):
    x,y,z=np.moveaxis(p,-1,0)
    if j==0:
        t=z/.0305-1
        return (x/.035)**2+(y/.034)**2+t*t-1+.016*np.cos(172*x+48*y)*np.sin(164*y)*(1-t*t)
    u=x/dims[j,0]+.5
    if j==1:
        r=(.01562-.00755*u+.00023*np.cos(121*x))
        return ((y-.00043*np.sin(48*x))**2+(z-r)**2)/r**2-1
    # Concave celery channel with longitudinal fibres and flared butt
    a=y/(.0147-.003*u)
    lo=.0057*a*a+.00028*(1-np.cos(1630*y+10*x))
    hi=.0106-.0024*u+.0049*a*a+.00045*np.sin(1140*y+12*x)
    return np.maximum(abs(a)**5+((z-(lo+hi)/2)/((hi-lo)/2))**4-1,abs(a)-1.)

def albedo(j,p):
    x,y,z=p.T
    noise=np.sin(1325*y+82*x)*np.cos(2100*z+39*x)
    if j==0:
        layer=np.sqrt((x/.035)**2+(y/.034)**2+((z-.0305)/.0305)**2)
        value=.96+.036*noise-.22*np.maximum(0,np.cos(66*layer+.19*np.sin(x*121)))**6
        return value[:,None]*[.87,.81,.564]+np.maximum(0,1-layer[:,None])*.08
    if j==1:
        r=.0156-.00755*(x/.172+.5)
        heart=np.clip(4*(.68-np.hypot(y,z-r)/r),0,1)
        return (1+.047*noise+.052*np.sin(762*x))[:,None]*[.87,.151,.009]+heart[:,None]*[-.113,.098,.018]
    v=.96+.126*np.cos(1630*y+10*x)+.043*noise
    return v[:,None]*[.369,.611,.131]+np.clip(.5-5*x,0,1)[:,None]*[.24,.12,.16]

@lru_cache(None)
def dice(j):
    lines=seams(j); pieces=[]
    for ix in np.ndindex(cuts[j]):
        lo,hi=np.array([a[k:k+2] for a,k in zip(lines,ix)]).T
        v=np.stack(np.meshgrid(*[np.linspace(a,b,5) for a,b in zip(lo,hi)],indexing='ij'),-1)
        f=field(j,v)
        if f.min()>=0:continue
        edge=[v[::4,::4,::4][f[::4,::4,::4]<=0]]
        for ax in range(3):
            q,g=v.swapaxes(0,ax),f.swapaxes(0,ax)
            hit=(g[:-1]<0)!=(g[1:]<0)
            if hit.any():
                a=q[:-1][hit];b=q[1:][hit]
                for _ in range(9):
                    mid=(a+b)*.5
                    take=(field(j,mid)<0)==(g[:-1][hit]<0)
                    a[take]=mid[take];b[~take]=mid[~take]
                edge.append((a+b)*.5)
        pts=np.unique(np.vstack(edge),axis=0)
        if len(pts)<4:continue
        hull=ConvexHull(pts)
        if hull.volume<3.e-10:continue
        tri=pts[hull.simplices].copy()
        cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        reverse=(cross*hull.equations[:,:3]).sum(1)<0
        tri[reverse]=tri[reverse,::-1]
        axis=np.full(len(tri),-1)
        for ax in range(3):
            if ix[ax]>0:axis[np.max(abs(tri[:,:,ax]-lo[ax]),1)<1.e-8]=ax
            if ix[ax]+1<cuts[j][ax]:axis[np.max(abs(tri[:,:,ax]-hi[ax]),1)<1.e-8]=ax
        center=pts[hull.vertices].mean(0)
        # Split broad cut faces to sample fibre colour within, not just on their edges.
        cut=axis>=0
        if cut.any():
            t=tri[cut];m=t.mean(1)
            tri=np.concatenate([tri[~cut]]+[np.stack((t[:,k],t[:,(k+1)%3],m),axis=1) for k in range(3)])
            axis=np.r_[axis[~cut],np.tile(axis[cut],3)]
        pieces.append((center,hull.volume,tri,axis,ix))
    center,vol,tris,ax,ix=zip(*pieces)
    x=np.concatenate(tris);idx=np.repeat(np.arange(len(tris)),[len(t) for t in tris])
    mesh=x.reshape(-1,3);colors=albedo(j,mesh)
    colors*=np.random.default_rng(100+j).uniform(.91,1.055,(len(tris),1))[idx.repeat(3)]
    return np.array(center),np.array(vol),mesh,colors,np.concatenate(ax),idx,np.array(ix)

def freed(s,i):
    # Blade order z (side feed), y and x (downstrokes). No free piece until all cuts complete.
    d=s.front[i-9]
    return np.array([d[2],d[1],d[0]])
def offsets(s,i):
    centers,_,_,_,_,_,ix=dice(i-9)
    # compliant feeder opens saw kerfs on each cut plane
    v=freed(s,i)
    a=(ix-(np.array(cuts[i-9])-1)*.5)*[.00037,.00047,.00015]
    a[:,2]=0
    return a*v
@lru_cache(None)
def cell_geometry(j):
    centers,_,points,colors,axis,idt,ix=dice(j)
    which=idt.repeat(3).astype('i')
    return which,np.ascontiguousarray(points-centers[which]),points.reshape(-1,3,3).mean(1)

@lru_cache(maxsize=96)
def exposed_faces(j,v):
    _,_,points,_,axis,idt,_=dice(j)
    q=cell_geometry(j)[2]
    mask=axis<0
    for ax,u in enumerate(v):
        if u>0:
            hit=(q[:,0]/dims[j,0]+.5 if ax==2 else 1-q[:,2]/dims[j,2])
            mask|=(axis==ax)&(hit<=u)
    tr=np.arange(len(points),dtype='i').reshape(-1,3)[mask]
    return tr,1000+500*j+idt[mask]

@lru_cache(None)
def mover():
    fn=ct.CDLL(str(here/'librays.so')).carry
    fn.restype=None
    fn.argtypes=[ct.c_int]+[ct.c_void_p]*6
    return fn

@lru_cache(None)
def packed_cells():
    fn=ct.CDLL(str(here/'librays.so')).landed_cells
    fn.restype=None
    fn.argtypes=[ct.c_int]+[ct.c_void_p]*6+[ct.c_double]*2+[ct.c_void_p]*2
    return fn

def veggie_mesh(scene,s,i,p,M,inside):
    j=i-9
    centers,_,points,colors,axis,idt,ix=dice(j)
    which,local,q=cell_geometry(j);T=s.core[i]
    colour=colors
    if inside:
        if s.chunk[i]<.12:return
        body=s.bed.lots[i]
        mid=s.bed.pos[body]+s.pot
        L=s.bed.rotation[body]
        if s.bed.landed[body].all():
            x=np.empty(local.shape,'f')
            colour=np.empty_like(x)
            packed_cells()(len(x),*(a.ctypes.data for a in (which,local,L,s.bed.scale[body],mid,colors)),
                           1-.19*s.brown[i]-.54*s.coat,s.coat,x.ctypes.data,colour.ctypes.data)
            tr,face=exposed_faces(j,tuple(freed(s,i)))
            # landed_cells already clamps its outputs and packs float32.
            scene.bins['wet']=[(x,tr,colour,np.full(len(x),T+(s.surface-T)*.53,'f'),face)]
            return
        x=np.empty_like(local)
        mover()(len(x),*(a.ctypes.data for a in (which,local,L,s.bed.scale[body],mid,x)))
        colour=colors*(1-.19*s.brown[i]-.54*s.coat)+np.array([.248,.016,.001])*s.coat
        T=np.where(s.bed.landed[body][which],T+(s.surface-T)*.53,21.)
        waiting=~s.bed.released[body][which]
        if waiting.any():
            x[waiting]=(points[waiting]+offsets(s,i)[which[waiting]])@M.T+p
    else:
        x=(points+offsets(s,i)[which])@M.T+p
    # Expose only the swept portion of a bonded interface.
    tr,face=exposed_faces(j,tuple(freed(s,i)))
    # Each thermal face keeps a unique child ID in the original parent's range.
    scene.bins.setdefault('wet' if inside or np.any(s.front[j]) else 'skin',[]).append(
        (x,tr,colour,np.full(len(x),T),face))
    if j==2 or inside:return
    if s.peeled[j]<1:
        # Thin external tunic, lifted in the +X direction by the contour head.
        sel=(axis<0)&(points.reshape(-1,3,3).mean(1)[:,0]>=dims[j,0]*(s.peeled[j]-.5))
        tri=points.reshape(-1,3,3)[sel].reshape(-1,3)
        if len(tri):
            q=tri.copy()
            if j==0:q=(q-[0,0,.0305])*[1.028,1.029,1.032]+[0,0,.0305]
            else:q[:,1:]=(q[:,1:]-[0,.014])*1.029+[0,.014]
            q[:,2]=np.maximum(0.,q[:,2])
            dye=[.491,.177,.032] if j==0 else [.584,.108,.008]
            skin=(.95+.136*np.sin(q[:,1]*1337+58*q[:,2])+.064*np.cos(541*q[:,0]))[:,None]*dye
            scene.bins.setdefault('grain',[]).append((q@M.T+p,np.arange(len(q),dtype='i').reshape(-1,3),skin,np.full(len(q),21.),130+j))

def shell(i,z,w,ang):
    lob=1+.042*np.cos(5*ang+i)*(.68+.32*z)+.021*np.sin(3*ang-i*z)
    u=w*lob*(1+.066*z)
    return R[i]*stack(u*np.cos(ang),u*np.sin(ang)*(.97+.025*sin(i)),.899*(1+z)-.155*np.exp(-w*w*16)*(z>0))
def wedge(i,j):
    a,b=np.meshgrid(np.linspace(0,1,24),np.linspace(0,1,21),indexing='ij')
    return shell(i,-np.cos(pi*a),np.sin(pi*a),(j+b)*pi/2)
def spread(s,i,j):
    # Spring-back after severing. Keep the quarters captive for the core cutter.
    ang=(j+.5)*pi/2
    return np.array([cos(ang)*s.cuts[i,1],sin(ang)*s.cuts[i,0],0])*(.0018+.007*s.cuts[i,2])
class Bed:
    def __init__(self):
        lib=ct.CDLL(str(here/'librays.so'))
        self.advect=lib.advect
        self.advect.argtypes=[ct.c_int,ct.c_void_p]+[ct.c_double]*4
        self.advect.restype=ct.c_double
        self.physics=lib.settle
        self.physics.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*6+[ct.c_double]*3+[ct.c_void_p,ct.c_double,ct.c_void_p,ct.c_void_p]
        self.physics.restype=None
        axis=np.array([[1.,0,0],[0,1,0],[0,0,1],[1,1,0],[1,-1,0],[0,1,1],[0,1,-1],[1,0,1],[1,0,-1],[1,1,1],[1,-1,1],[-1,1,1],[-1,-1,1]])
        axis/=np.linalg.norm(axis,axis=1)[:,None]
        a=np.arange(32)*2*pi/32
        self.axes=np.vstack((axis,-axis,stack(np.cos(a),np.sin(a),0)))
        self.lots=[];self.hull=[];m=[];centers=[];parents=[]
        for i in range(12):
            first=len(m)
            if i<9:
                for j in range(4):
                    pts=wedge(i,j).reshape(-1,3)
                    ang=(j+.5)*pi/2
                    c=R[i]*np.array([.529*cos(ang),.529*sin(ang),.86])
                    centers.append(c);self.hull.append(pts-c);m.append(tom[i]*.974/4)
            else:
                cen,vol,mesh,_,_,ids,_=dice(i-9)
                total=mass[i-8]-[12,5,0][i-9]
                centers.extend(cen);m.extend(vol*(total/vol.sum()))
                for n,x in enumerate(cen):self.hull.append(mesh.reshape(-1,3,3)[ids==n].reshape(-1,3)-x)
            self.lots.append(slice(first,len(m)))
            parents.extend([i]*(len(m)-first))
        self.parent=np.array(parents);self.mass=np.array(m);self.center=np.array(centers)
        self.pos=np.zeros_like(self.center);self.vel=self.pos.copy()
        self.scale=np.zeros(len(m));self.rotation=np.zeros((len(m),3,3))
        self.support=np.zeros((len(m),58));self.reaction=np.zeros(4)
        self.present=np.zeros(12,bool);self.pv=0.;self.settling=0
        self.released=np.zeros(len(m),bool);self.landed=self.released.copy()
        self.up=np.zeros(len(m));self.airborne=np.zeros_like(mass);self.delivered=np.zeros_like(mass)
    def aim(self,i):
        # Choose the lowest accessible landing patch. Gravity carries the
        # sliding pieces forward from the lip during their fall.
        if i>=9:return np.array([0.,-.054,.207])
        a=np.arange(16)*pi/8
        trials=np.vstack(([0.,0.],*[stack(r*np.cos(a),r*np.sin(a)) for r in (.025,.047)]))
        idx=self.landed
        xy=self.pos[idx,:2];h=self.pos[idx,2]+self.scale[idx]*self.support[idx,2]
        r=np.max(self.support[idx,:2],axis=1)*self.scale[idx]
        d2=((trials[:,None]-xy)**2).sum(2)
        height=h*np.exp(-d2/(2*(.019+r)**2))
        score=height.max(1)+.21*height.sum(1)
        return np.r_[trials[np.argmin(score)]-[0,.068],.207]
    def unload(self,s,i,d,delta,speed):
        sl=self.lots[i];M=roll(-d.tilt)
        offset=np.array([spread(s,i,j) for j in range(4)]) if i<9 else offsets(s,i)
        xyz=self.center[sl]+offset+[0,delta,0]
        lip=.046 if i<9 else .037
        local=np.flatnonzero((~self.released[sl])&(xyz[:,1]>=lip))
        if not len(local):return
        ids=sl.start+local
        origin=xyz[local]@M.T
        self.pos[ids]=origin+d.p-s.pot
        self.vel[ids]=d.v+M@[0,speed,0]+np.cross([-d.omega,0,0],origin)
        for k in ids:
            # High rotational drag following a small roll off the lip.
            self.rotation[k]=turn(speed*.08*sin(3*k))@roll(-d.tilt-speed*(.93 if i<9 else .33)*(1+.15*sin(7*k)))
            self.support[k]=((self.hull[k]@self.rotation[k].T)@self.axes.T).max(0)
            if i<9:self.support[k,:]+=.00009
        self.released[ids]=True;self.present[i]=True
        s.on[i]=not self.released[sl].all()
        j=max(0,i-8);g=self.mass[ids].sum()
        s.reserve[j]-=g;self.airborne[j]+=g;d.m-=g*.001
        self.settling=25
        s.audio[1]+=speed*g*.00981
        s.event('edge release',parent=i,ids=ids,net_g=g,angle=d.tilt,lip_m=lip,travel_m=delta,
                xyz=self.pos[ids]+s.pot,v_mps=self.vel[ids],tile_kg=d.m)
    def top(self):
        return self.pos[:,2]+self.support[:,2]*self.scale
    def check_delivery(self,s,i):
        sl=self.lots[i]
        ok=self.landed[sl]
        s.event('empty tile',parent=i,received=int(ok.sum()),expected=len(ok),
                free_g=self.mass[sl][~ok].sum(),top_m=self.top()[sl].max(),
                highest_m=self.top().max(),max_v_mps=np.linalg.norm(self.vel[sl],axis=1).max())
        s.check(not s.on[i] and ok.all() and self.top()[sl].max()<rim,'incomplete tip '+str(i))
    def advance(self,s):
        self.reaction[:]=0
        self.up.fill(0.)
        if not self.present.any():return
        scale=np.r_[np.cbrt(np.maximum(0,1-s.juice)*np.minimum(1,s.chunk[:9]/30)),
                    np.minimum(1,s.chunk[9:]/8)**.45*(1-.113*s.soft[9:])]
        vals=scale*self.present
        self.scale[:]=vals[self.parent]*self.released
        if vals.max()<.05:return
        tool=np.zeros(3);radius=0.
        for key,r in (('spoon',.015),('blade',.028)):
            if key in s.active and lens(s.d[key].p[:2]-s.pot[:2])<.091:
                tool=s.d[key].p-s.pot;radius=r
        flying=self.released&~self.landed
        if flying.any() or radius or s.shakeF or abs(s.spin)>.09:self.settling=12
        # Quiescent food stays under static friction between thermal increments.
        steps=5 if self.settling else 1
        self.settling=max(0,self.settling-1)
        self.physics(len(self.mass),steps,*[x.ctypes.data for x in (self.pos,self.vel,self.mass,self.scale,self.support,self.axes)],
                     s.liquid(),s.pv-self.pv,s.spin,tool.ctypes.data,radius,self.reaction.ctypes.data,self.up.ctypes.data)
        self.pv=s.pv
        s.audio[1]+=self.reaction[2]*s.speed
        if not flying.any():return
        # Require both a real support impulse and whole-mesh containment.
        # Book each child only once, even when its siblings are still aloft.
        hit=np.flatnonzero(flying & (self.up>0.) & (self.top()<rim))
        if not len(hit):return
        outer=(self.pos[hit]@self.axes[26:].T+self.support[hit,26:]*self.scale[hit,None]).max(1)
        hit=hit[outer<.108*cos(pi/32)]
        for i in np.unique(self.parent[hit]):
            ids=hit[self.parent[hit]==i];sl=self.lots[i]
            self.landed[ids]=True
            g=mass*0;j=max(0,i-8);g[j]=self.mass[ids].sum()
            self.airborne-=g;self.delivered+=g;s.add(g,21.)
            s.gpresent[i]=self.mass[sl][self.landed[sl]].sum()/self.mass[sl].sum()
            s.event('pan entry',parent=i,ids=ids,received_g=g.sum(),xyz=self.pos[ids]+s.pot,
                    top_m=self.top()[ids],up_Ns=self.up[ids],airborne_g=self.airborne[j])
