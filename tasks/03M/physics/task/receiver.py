"""Rinse boundary of the 03M hydraulic circuit. SI except volumes in ml."""
from math import pi, sin
import numpy as np
from pxr import UsdGeom
from .aperture import surface
from .spec import PATH, SCRAPS

def dot(a,b):
    return np.einsum('...i,...i->...',a,b)

def approach(x,v,r):
    """First time in [0,1] at which |x+t*v| reaches r, or infinity."""
    a=dot(v,v)
    b=dot(x,v)
    c=dot(x,x)-r*r
    disc=b*b-a*c
    with np.errstate(invalid='ignore', divide='ignore'):
        t=c/(-b+np.sqrt(disc))
    return np.where(c<=0,0.,np.where((b<0)&(t>=0)&(t<=1),t,np.inf))

def sweep(start,delta,radius,tri):
    """Sphere against a finite triangle, including all three edges and vertices."""
    edge=np.roll(tri,-1,axis=1)-tri
    n=np.cross(edge[:,0],edge[:,1])
    n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-25)
    s=dot(start-tri[:,0],n)
    speed=dot(delta,n)
    t=np.maximum(abs(s)-radius,0.)/np.maximum(abs(speed),1e-25)
    on_plane=start+np.minimum(t,1.)[:,None]*delta
    inside=np.all(dot(np.cross(edge,on_plane[:,None]-tri),n[:,None])>=-1e-16,axis=1)
    face=np.where(inside & ((s*speed<0)|(t==0)) & (t<=1),t,np.inf)
    # Clamp the closest point to a segment by also testing its endpoint spheres.
    x=start[:,None]-tri
    v=delta[:,None]
    along=dot(x,edge)/np.maximum(dot(edge,edge),1e-25)
    rate=dot(v,edge)/np.maximum(dot(edge,edge),1e-25)
    side=approach(x-along[:,:,None]*edge,v-rate[:,:,None]*edge,radius[:,None])
    u=along+np.minimum(side,1.)*rate
    side=np.where((u>=0)&(u<=1),side,np.inf)
    vertex=approach(x,v,radius[:,None])
    time=np.column_stack((face,side,vertex))
    k=time.argmin(axis=1)
    row=np.arange(len(k))
    points=np.concatenate(((on_plane-n*dot(on_plane-tri[:,0],n)[:,None])[:,None],
                           tri+u[:,:,None]*edge,tri),axis=1)
    return time[row,k],points[row,k]

class Skin:
    def __init__(self,tri):
        from .film_ops import load
        self.kernel=load()
        self.tri=tri=np.ascontiguousarray(tri,dtype=np.float64)
        self.lower=tri.min(1)
        self.upper=tri.max(1)

    def description(self):
        if not hasattr(self,'table'):
            arrays=self.tri,self.lower,self.upper
            assert all(a.flags.c_contiguous and a.dtype==np.float64 for a in arrays)
            self.table=(len(self.tri),*(a.ctypes.data for a in arrays))
        return self.table

    @classmethod
    def posed(cls,vertices,faces,floor):
        from .film_ops import load
        kernel=load()
        if kernel is None:
            tri=vertices[faces]
            area=.5*np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])[:,2]
            z=np.maximum(0.,tri[:,:,2].mean(1)-floor)
            return cls(tri),z,area*1e6
        patch=cls.__new__(cls)
        patch.kernel=kernel
        n=len(faces)
        patch.tri=np.empty((n,3,3))
        patch.lower=np.empty((n,3));patch.upper=np.empty((n,3))
        z=np.empty(n);area=np.empty(n)
        kernel.make_patch(np.ascontiguousarray(vertices),faces,n,floor,patch.tri,patch.lower,patch.upper,z,area)
        return patch,z,area

    def hits(self,start,end,radius):
        if self.kernel is not None:
            t=np.empty(len(start));face=np.empty(len(start),'i');x=np.empty_like(start,dtype=float,order='C')
            self.kernel.contact_sphere(len(start),np.ascontiguousarray(start,float),np.ascontiguousarray(end,float),
                np.ascontiguousarray(radius,float),len(self.tri),self.tri,self.lower,self.upper,t,face,x)
            for i in np.flatnonzero(np.isfinite(t)):
                yield i,t[i],face[i],x[i]
            return
        lo=np.minimum(start,end)-radius[:,None]
        hi=np.maximum(start,end)+radius[:,None]
        possible=(hi[:,2]>=self.lower[:,2].min()) & (lo[:,2]<=self.upper[:,2].max())
        for axis in (0,1):
            possible &= (hi[:,axis]>=self.lower[:,axis].min()) & (lo[:,axis]<=self.upper[:,axis].max())
        ix=np.flatnonzero(possible)
        if not len(ix):return
        candidates=True
        for axis in (2,0,1):
            candidates=candidates & (lo[ix,axis,None]<=self.upper[:,axis]) & (hi[ix,axis,None]>=self.lower[:,axis])
        rows,faces=np.nonzero(candidates)
        if not len(rows):return
        i=ix[rows]
        t,point=sweep(start[i],end[i]-start[i],radius[i],self.tri[faces])
        ok=np.isfinite(t)
        yield from zip(i[ok],t[ok],faces[ok],point[ok])

class Receiver:
    """Fixed solid catch. Only the outside of its rolled lip feeds the well."""
    def __init__(self,stage):
        xf=UsdGeom.XformCache()
        def geometry(path):
            prim=stage.GetPrimAtPath(path)
            v,f,_=surface(prim)
            m=np.asarray(xf.GetLocalToWorldTransform(prim))
            return v@m[:3,:3]+m[3,:3],f
        base=UsdGeom.Cylinder(stage.GetPrimAtPath('/World/Catch/Base'))
        xyz=np.asarray(xf.GetLocalToWorldTransform(base.GetPrim()))[3,:3]
        self.xy=xyz[:2]
        self.floor=float(xyz[2]+base.GetHeightAttr().Get()/2)
        self.base_r=base.GetRadiusAttr().Get()
        lip,faces=geometry('/World/Catch/Lip')
        self.lip=Skin(lip[faces])
        # Mesh bands follow the turned outside up to the crest, then the inside.
        rings=lip.reshape(6,-1,3)
        self.n=rings.shape[1]
        self.crest=rings[3,0,2]
        self.r0,self.r1=np.linalg.norm(rings[[5,4],0,:2]-self.xy,axis=1)
        self.z0,self.z1=rings[[5,4],0,2]-self.floor
        self.slope=(self.r1-self.r0)/(self.z1-self.z0)
        self.factor=.5*self.n*sin(2*pi/self.n)
        self.unit=(rings[-1,:,:2]-self.xy)/self.r0
        well,faces=geometry('/World/Well1_1/well')
        self.well=Skin(well[faces])
        self.well_z=well[:,2].min()
        self.faces=np.stack([surface(stage.GetPrimAtPath(PATH[name]+'/Tissue'))[1] for name in SCRAPS])
        self.faces=np.ascontiguousarray(self.faces,dtype=np.int32)
        self.depth=self.ml=self.outer=self.inner=self.received=0.
        self.air=self.film_in=self.film_out=self.balance=0.
        self.temp=15.
        self.film=[]  # (end of surface travel in simulation seconds, ml, retained)
        self.totals={}
        self.wetted=np.zeros(len(SCRAPS))
        from .film import Film
        self.optics=Film(stage)
        # Only the unchanging metal perimeter and sample lattice exist
        # at reset. Water geometry and optical fields remain live.
        self.optics.grid(self)
        self.patches={}
        self.level_fixed=None
        self.begin()

    def begin(self):
        self.events=[]
        self.impulse=np.zeros(3)
        self.energy=0.
        self.added=0.
        self.release=0.

    def gross(self,h):
        # Volume of the regular polygon basin including its tapered inner wall.
        d=max(0.,h-self.z0)
        return self.factor*(h*self.r0**2+self.r0*self.slope*d*d+self.slope**2*d**3/3)*1e6

    def solids(self,L):
        # Cache only a stationary set of actual supported tissue meshes.
        if hasattr(self,'anchors') and np.array_equal(L.pose[10:],self.anchors):return
        changed=np.arange(len(SCRAPS)) if not hasattr(self,'anchors') else np.flatnonzero(
                    np.any(L.pose[10:]!=self.anchors,axis=1))
        self.level_fixed=None
        self.anchors=L.pose[10:].copy()
        world=L.tissue[changed]@L.M[10:][changed].transpose(0,2,1)+self.anchors[changed,None,:3]
        for i,vertices in zip(changed,world):
            if np.max(np.linalg.norm(vertices[:,:2]-self.xy,axis=1))>self.r0 or vertices[:,2].min()>self.crest:
                self.patches.pop(i,None)
                self.wetted[i]=0.
                continue
            self.patches[i]=Skin.posed(vertices,self.faces[i],self.floor)
        # Exact pose equality only. Sort by the original body order, so
        # ties in the earliest hit test still use the anatomical labels.
        self.skins=[(int(i),self.patches[i][0])for i in sorted(self.patches)]
        self.profiles=[(int(i),*self.patches[i][1:])for i in sorted(self.patches)]

    def level(self):
        # A true fixed point for the same mass and the same complete set
        # of oriented triangles has the same wetted volume. Poses changing
        # by even one bit invalidate this certificate in solids().
        if self.level_fixed==(self.ml,self.depth):return
        h=self.depth
        for _ in range(5):
            for i,z,a in self.profiles:
                self.wetted[i]=max(0.,a@np.minimum(z,h))
            old=h
            h+=(self.ml+self.wetted.sum()-self.gross(h))/(1e6*self.factor*self.r0**2)
            if h==old:
                self.level_fixed=(self.ml,h)
                break
        if not 0<=h<self.z1:
            raise RuntimeError('outside solid receiver capacity')
        self.depth=h

    def resolve(self,L,p,old,flight,reactions):
        """Earliest contact only. No endpoint-height deletion or outlet under the base."""
        use=np.flatnonzero(((p[:,7]==0)|(p[:,7]==3)) & (p[:,2]<self.crest+.01))
        if not len(use):return use
        self.solids(L)
        start=old[use]
        end=p[use,:3]
        radius=np.cbrt(p[use,6]*.75e-6/pi)
        level=self.floor+self.depth
        if self.lip.kernel is None:
            first={}
            def claim(i,t,key,tri,x,retained):
                if i not in first or t<first[i][0]:
                    first[i]=(t,key,tri,x,retained)
            for i,t,f,x in self.lip.hits(start,end,radius):
                inside=f>=3*2*self.n
                claim(i,t,'inner_lip' if inside else 'outer_lip',f,x,inside)
            for i,t,f,x in self.well.hits(start,end,radius):
                claim(i,t,'well',f,x,False)
            for j,skin in self.skins:
                for i,t,f,x in skin.hits(start,end,radius):
                    claim(i,t,SCRAPS[j],f,x,True)
            ix=np.flatnonzero((end[:,2]-radius<=level)&(end[:,2]<start[:,2]))
            t=np.maximum(0.,(start[ix,2]-radius[ix]-level)/(start[ix,2]-end[ix,2]))
            pos=start[ix]+t[:,None]*(end[ix]-start[ix])
            pos[:,2]=level
            inside=np.linalg.norm(pos[:,:2]-self.xy,axis=1)<=self.base_r
            for i,f,x in zip(ix[inside],t[inside],pos[inside]):
                claim(i,f,'surface' if self.ml else 'base',-1,x,True)
            indices=list(first)
        else:
            bodies=[self.lip,self.well]+[skin for _,skin in self.skins]
            descriptions=np.asarray([body.description() for body in bodies],dtype=np.uintp)
            order,component,face=np.empty((3,len(start)),dtype=np.int32)
            when=np.empty(len(start));position=np.empty((len(start),3))
            count=self.lip.kernel.first_witness(len(start),np.ascontiguousarray(start),
                np.ascontiguousarray(end),radius,len(bodies),descriptions,level,
                np.ascontiguousarray(self.xy),self.base_r,order,component,face,when,position)
            indices=order[:count]
        for i in indices:
            if self.lip.kernel is None:
                t,key,f,x,inside=first[i]
            else:
                t,f,x=when[i],face[i],position[i]
                body=component[i]
                if body<0:key='surface' if self.ml else 'base';inside=True
                elif body==0:
                    inside=f>=6*self.n
                    key='inner_lip' if inside else 'outer_lip'
                elif body==1:key='well';inside=False
                else:key=SCRAPS[self.skins[body-2][0]];inside=True
            j=use[i]
            ml=p[j,6]
            impulse=.001*ml*p[j,3:6]
            self.impulse+=impulse
            self.energy+=.5*impulse@p[j,3:6]
            if key in SCRAPS:reactions.append((10+SCRAPS.index(key),x,impulse))
            self.totals[key]=self.totals.get(key,0.)+ml
            if inside:self.inner+=ml
            else:self.outer+=ml
            hit_s=L.seconds-(1.-t)*flight[j]
            # Inelastic wet contact. Surface runoff is a separate inventory
            # until gravity carries it to the basin or the exterior well.
            fall=max(0.,x[2]-(level if inside else self.well_z))
            delay=0. if key=='well' else (2*fall/9.81)**.5
            self.film.append((hit_s+delay,ml,inside))
            self.events.append(dict(parcel=int(j),tag=p[j,7],part=key,triangle=int(f),retained=bool(inside),
                                    ml=ml,radius_m=radius[i],start=start[i],trial_end=end[i],fraction=t,
                                    hit_m=x,hit_s=hit_s,impulse_Ns=impulse,film_s=delay))
        return use[indices] if len(indices) else use[:0]

    def advance(self,L,inlet,air):
        if self.film:
            pending=[]
            for due,ml,inside in self.film:
                if due>L.seconds:pending.append((due,ml,inside))
                elif inside:self.added+=ml
                else:self.release+=ml
            self.film=pending
        self.received+=self.release
        if self.ml or self.added:
            self.solids(L)
            self.temp=(self.ml*self.temp+self.added*15.)/(self.ml+self.added)
            self.ml+=self.added
            self.level()
            # Bounded lumped thermal exchange with the supported wet scraps
            # and the massive steel fixture, modelled at ambient temperature.
            from .water import CAPACITY
            c=self.ml*4.18
            g=.02*np.clip(self.wetted/.32,0.,1.)
            next_T=(c*self.temp+L.h*(.65*22.+g@L.T[10:]))/(c+L.h*(.65+g.sum()))
            L.T[10:]+=L.h*g*(next_T-L.T[10:])/CAPACITY[10:]
            self.temp=next_T
        self.air=air
        self.film_in=sum(v for _,v,inside in self.film if inside)
        self.film_out=sum(v for _,v,inside in self.film if not inside)
        self.balance=inlet-air-self.ml-self.received-self.film_in-self.film_out
        if max(abs(self.balance),abs(self.inner-self.ml-self.film_in),
               abs(self.outer-self.received-self.film_out))>1e-7:
            raise RuntimeError('unaccounted rinse transfer')

        self.optics.observe(L.seconds,self.events)

    def log(self):
        return dict(catch_ml=self.ml,catch_depth_mm=self.depth*1000,catch_C=self.temp,
                    catch_freeboard_mm=(self.crest-self.floor-self.depth)*1000,
                    displacement_ml=self.wetted.sum(),catch_film_ml=self.film_in,
                    well_film_ml=self.film_out,well_ml=self.received,tap_air_ml=self.air,
                    to_catch_ml=self.added,to_well_ml=self.release,impact_J=self.energy,
                    impact_Ns=self.impulse,contacts_ml=self.totals.copy(),balance_ml=self.balance)

    def publish(self,stage,edits):
        if self.depth>0:
            self.optics.publish(self,stage,edits)
