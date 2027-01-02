"""Render the physical food, fracture surfaces and measured fluid state in Isaac."""
from .scene import *
from .contact import level
from . import surface
from concurrent.futures import ThreadPoolExecutor
import os
def pin(index):
    if 'CARROT_CPUS' in os.environ:
        cpus=list(map(int,os.environ['CARROT_CPUS'].split(',')))
        os.sched_setaffinity(0,cpus[2:] if index==2 else [cpus[index]])

def packet(m,geometry_only=False):
    p,f,c,r=m
    p=np.ascontiguousarray(p,'d')
    box=np.empty((2,3),'f')
    surface.kernel.bounds(len(p),p,box)
    def vectors(x):
        # One contiguous float buffer per property, including varying colors.
        return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(x,'f4').ravel())
    geometry=vectors(p),vectors(surface.normals(p,f)),vectors(box)
    if geometry_only:return geometry
    return (*geometry,vectors(np.broadcast_to(c,p.shape)),
            Vt.FloatArray.FromNumpy(np.ascontiguousarray(np.broadcast_to(r,len(p)),'f4')))

class Geometry:
    def __init__(self,s):
        self.s=s;self.last={};self.cache={};self.falling={};self.activated=set();self.wet={};self.hidelist=set();self.uploaded={};self.print_depth={}
        self.pool=ThreadPoolExecutor(3,initializer=pin,initargs=(2,))
        self.attrs={}
        self.staged=None
        self.raw={}
        t=np.linspace(0,2*pi,91)
        r=np.linspace(.0001,.106,35)[:,None]
        self.water_grid=(r*np.cos(t),r*np.sin(t))
        self.water_faces=tri(len(r),len(t))
        self.reflection=.036*np.cos(t[None,:,None]*7+281*r[:,:,None])
        bins=np.linspace(0,16,len(T))
        self.q=bins.astype(int)%16
        self.weight=bins-np.floor(bins)
        rng=np.random.default_rng(49)
        self.centres=np.stack((rng.uniform(-.093,.093,102),rng.uniform(-.093,.093,102)),1)
        self.centres=self.centres[np.linalg.norm(self.centres,axis=1)<.099]
        self.seeds=rng.random(len(self.centres))
        self.dew_count=0
        # Reserve the index buffer and constant primvars before heating.
        # Every triangle is collapsed and the mesh is hidden until boiling.
        path='/Glaze/pan/vapor'
        self.upload(path,self.bubbles(np.zeros((1,12,29,3))),'Vapour')
        self.upload(path,None)
        # The lid can start collecting condensate on consecutive controls.
        # Keep its reversed winding separate from the boiling surface.
        self.dew_points=np.zeros_like(self.cap_points)
        self.dew_indices=self.cap_indices[:,::-1].copy()
        path='/Glaze/lid/dew'
        self.upload(path,(self.dew_points,self.dew_indices,[.55,.598,.57],.052),'Water')
        self.upload(path,None)
        # Before the first contact only empty, invisible topology exists.
        # New contact locations come exclusively from Film.step on the plate.
        self.print_xy={}
        self.radial=np.linspace(.0001,1.,14)[:,None]
        self.profile=1.-self.radial*self.radial
        flat=patch(np.zeros((14,len(T),3)),[.86,.557,.263],.064)
        self.print_faces=flat[1]
        for i in range(N):
            path='/Glaze/plate/print%02d'%i
            self.upload(path,flat,'Broth')
            self.upload(path,None)

    def print_packets(self,changes):
        results=[]
        for i,rad,deep,pos in changes:
            if i not in self.print_xy:
                t=T[None,:]
                rr=self.radial*rad*(1+.045*np.sin(3*t+i)+.032*np.cos(8*t-i))
                self.print_xy[i]=(rr*np.cos(t)+pos[0],rr*np.sin(t)+pos[1])
            # Only depth evolves once the first footprint is pinned.
            p=np.empty((14,len(T),3))
            p[:,:,0],p[:,:,1]=self.print_xy[i]
            p[:,:,2]=.006012+deep*self.profile
            m=p.reshape(-1,3),self.print_faces,None,None
            results.append(('/Glaze/plate/print%02d'%i,m,packet(m,geometry_only=True)))
        return results

    def upload(self,path,m,style='Root',renew=False,values=None):
        s=self.s
        if m is None:
            if path in self.hidelist:return
            self.hidelist.add(path)
            if path in self.cache:self.cache[path][0].MakeInvisible()
            elif s.GetPrimAtPath(path):UsdGeom.Imageable(s.GetPrimAtPath(path)).MakeInvisible()
            return
        self.hidelist.discard(path)
        if path not in self.cache:
            if not s.GetPrimAtPath(path):
                g=shape(s,path,m,style)
                self.cache[path]=(g,len(m[1]))
                return
            g=UsdGeom.Mesh.Get(s,path)
            self.cache[path]=(g,len(g.GetFaceVertexCountsAttr().Get()))
        g,n=self.cache[path]
        p,f,c,r=m
        if g.GetVisibilityAttr().Get()=='invisible':g.MakeVisible()
        with Sdf.ChangeBlock():
            if n!=len(f)or renew:
                g.GetFaceVertexCountsAttr().Set(ints(np.full(len(f),3)))
                g.GetFaceVertexIndicesAttr().Set(ints(f));self.cache[path]=(g,len(f))
            if path not in self.attrs:
                self.attrs[path]=(g.GetPointsAttr(),g.GetNormalsAttr(),g.GetExtentAttr(),
                                  g.GetPrim().GetAttribute('primvars:displayColor'),
                                  g.GetPrim().GetAttribute('primvars:roughness'))
            for attr,value in zip(self.attrs[path],values if values is not None else packet(m)):
                attr.Set(value)
    def ribbon(self,h,i):
        a=h.h;u=min(a.peel[i],1.)
        L=rm(i)*u*2*pi
        n=max(3,int(920*L))
        t=np.linspace(0,L,n)
        y=np.linspace(-.0049,.0049,6)
        current=h.x['peeler']
        if i not in self.falling:
            if u>=.999:self.falling[i]=(h.time,current.copy(),h.v[FOODS[i]].copy())
            start=current.copy();age=0.
        else:
            when,start,vc=self.falling[i];age=h.time-when
        # Curl radius from the peeled skin curvature. A detached strip falls
        # with the scraper launch point as its origin. Its first end hits
        # the board before the tail. A shallow nest limits further travel.
        radius0=.0105+.003*np.sin(3*i)
        freeFall=.5*9.81*(age+t/.56)**2
        height=np.maximum(B+.005+.0008*(i%5)+.0013*np.sin(87*t+i),start[2]-freeFall)
        phase=t/radius0+2.31*i
        XX=start[0]+radius0*(np.cos(phase)-np.cos(phase[0]))+.29*t*np.sin(i*2.84)
        YY=start[1]+radius0*(np.sin(phase)-np.sin(phase[0]))+.35*t*np.cos(i*2.84)
        normal=np.stack((.28*np.sin(phase),.28*np.cos(phase),np.ones(n)),1)
        v=np.c_[XX,YY,height][:,None]+normal[:,None]*y[None,:,None]
        return patch(v+O,[.72,.129,.018],.423)
    def water(self,h):
        a=h.h
        if a.bath.sum()<1.e-6:return None
        x,y=self.water_grid
        z=level(a,x,y,h.time)
        rgb=np.array([.232,.176,.089])*(1.-a.sugar*.45)+self.reflection
        return np.stack((x,y,z),2).reshape(-1,3),self.water_faces,rgb.reshape(-1,3),.080
    def drops(self,h,lid=False):
        a=h.h
        amount=min(1.,a.drops/.000135)if lid else min(1.,a.vaporRate*3000)
        if amount<.022 or (not lid and not a.bath.sum()):return None
        centres=self.centres[self.seeds<amount]
        q=self.seeds[self.seeds<amount]
        if not len(q):return None
        # Condensate hangs under the glass. Boiling bubbles grow as caps
        # on the moving solution, with a pinched foot at the meniscus.
        age=(h.time*(1.49+q*1.26)+q*5.45)%1.
        r=(.00038+.00104*(.5+.5*np.cos(87*q))) if lid else (
            (.00026+.00308*age**.69)*(.34+.66*np.sin(q*145.)**2))
        if not lid:
            centres=centres+.00056*np.stack((np.cos(6*h.time+q*87),np.sin(8*h.time+q*61)),1)
            pieces=np.array([h.x[k]-P for k in FOODS])
            dist=np.linalg.norm(centres[:,None]-pieces[None,:,:2],axis=2)
            ok=((dist>(a.film.r[None,:]+r[:,None]*.64))|(~a.active[None,:])).all(1)
            centres,q,age,r=centres[ok],q[ok],age[ok],r[ok]
            if not len(r):return None
        x,y=centres.T
        z=(np.interp(np.hypot(x,y),[0,.055,.095,.116],[.023,.021,.014,.002])
           if lid else level(a,x,y,h.time))
        t=np.linspace(0,2*pi,29)[None,None,:]
        phi=np.linspace(.001,1.78,12)[None,:,None]
        seeds=q[:,None,None];rr=r[:,None,None]
        radial=rr*np.sin(phi)*(1+.046*np.cos(2*t+96*seeds)+.022*np.sin(3*t+49*seeds))
        hgt=rr*(.56+.29*seeds)*(np.cos(phi)-.028)
        px=radial*np.cos(t)+x[:,None,None]
        py=radial*np.sin(t)+y[:,None,None]
        pz=z[:,None,None]+(-1 if lid else 1)*hgt+0.*t
        pts=np.stack((px,py,pz),3)
        if not lid:return self.bubbles(pts)
        p=pts.reshape(-1,3)
        self.dew_points[:len(p)]=p
        self.dew_points[len(p):]=p[0]
        return self.dew_points,self.dew_indices,[.55,.598,.57],.052
    def fluid_packet(self,h,kind):
        if kind=='solution':
            m=self.water(h)
        else:
            m=self.drops(h,kind=='dew')
        return m,packet(m,geometry_only=kind in ('vapor','dew')) if m is not None else None

    def prepare(self,h):
        # This is called after the current heat solve. No USD access in
        # these jobs. The controller waits for publish before the next
        # substep, so cut tracks and the blade pose remain immutable.
        if self.staged is not None:raise RuntimeError('unpublished geometry')
        a=h.h
        thickness=a.film.depth()
        jobs=[];cuts={};liquids=[]
        if a.bath.sum()>=1.e-6:
            liquids.append(('/Glaze/pan/solution','Broth',self.pool.submit(self.fluid_packet,h,'solution')))
        if a.vaporRate*3000>=.022 and a.bath.sum():
            liquids.append(('/Glaze/pan/vapor','Vapour',self.pool.submit(self.fluid_packet,h,'vapor')))
        # Lid drop radius and position depend only on the selected seeds.
        # Their threshold sets are nested. Equal counts imply identical
        # vertices, topology and material, even as the rigid lid moves.
        amount=min(1.,a.drops/.000135)
        count=int(np.count_nonzero(self.seeds<amount)) if amount>=.022 else 0
        if count!=self.dew_count:
            self.dew_count=count
            liquids.append(('/Glaze/lid/dew','Water',self.pool.submit(self.fluid_packet,h,'dew')))
        if a.coat.any():
            # Same 16 angular film bins as Film.interface. One interpolation
            # per set of faces, with one closing bin for periodicity.
            left=thickness[:,:,self.q]
            layers=np.ascontiguousarray(left+(thickness[:,:,(self.q+1)%16]-left)*self.weight)
        for i,k in enumerate(FOODS):
            # A newly exposed ring belongs to its parent piece. The full
            # raw stock carries no fictitious face between uncut neighbours.
            v0=i==0 or a.cut[i-1]>0.
            v1=i==N-1 or a.cut[i]>0.
            u=a.peel[i]
            values=(v0,v1,float(u),float(a.soft[i].mean()),float(a.coat[i].sum()),float(a.tracks[i].strain.max()))
            # The wedge elastically displaces the exposed sides of the slit.
            # Use the measured edge transform, not the stroke target.
            blade=(h.x['knife']-h.x[k])@h.R[k]
            near=abs(blade[2])<.008 and abs(blade[1])<.045 and abs(blade[0])<.025
            signature=values+(near,h.tick if values[4] else 0,)
            dirty=near or signature!=self.last.get(k)
            # Compare to the last mesh sent, so cumulative movement is never
            # lost. Ignore only sub-0.05 micron film and sub-0.0001 softness
            # changes. Thermal mapping and rigid motion use every exposure.
            if values[4] and not near and not a.tracks[i].work.any():
                old=self.uploaded.get(i)
                if old and old[0]==values[:3] and abs(old[1]-values[3])<1.e-4 and np.max(abs(old[2]-thickness[i]))<5.e-8:
                    dirty=False
                elif dirty:self.uploaded[i]=(values[:3],values[3],thickness[i].copy())
            if dirty:
                self.last[k]=signature
                if values[4] and v0 and v1 and not near and not a.tracks[i].work.any():
                    if i not in self.wet or self.wet[i].peel!=u:
                        self.wet[i]=surface.Wet(a.s[i],u)
                    w=self.wet[i]
                    jobs.append(('/Glaze/'+k+'/tissue',w,self.pool.submit(w.packet,values[3],layers[i])))
                else:
                    cuts[i]=self.pool.submit(self.cut_surface,h,i,k,values,blade,near,v0,v1)
        changes=[]
        for i,kg in enumerate(a.film.dish.sum(1)):
            if kg<=1.e-10:continue
            rad=a.film.r[i]*1.075
            deep=2.*kg/(a.film.rho[i]*pi*rad**2)
            if abs(self.print_depth.get(i,-1.)-deep)<5.e-8:continue
            self.print_depth[i]=deep
            changes.append((i,rad,deep,a.film.foot[i].copy()))
        prints=self.pool.submit(self.print_packets,changes) if changes else None
        self.staged=(h.tick,jobs,cuts,liquids,prints)

    def publish(self,h):
        if self.staged is None:self.prepare(h)
        tick,jobs,cuts,liquids,prints=self.staged
        if tick!=h.tick:raise RuntimeError(('wrong surface tick',tick,h.tick))
        self.staged=None
        a=h.h
        for i,k in enumerate(FOODS):
            if i in cuts:
                mesh,values=cuts[i].result()
                self.upload('/Glaze/'+k+'/tissue',mesh,values=values)
            u=a.peel[i]
            if u>0 and (i not in self.falling or h.time-self.falling[i][0]<.35 or '/Glaze/peeling_'+str(i) not in self.cache):
                self.upload('/Glaze/peeling_'+str(i),self.ribbon(h,i))
        for i,k in enumerate(DOSES):
            if self.last.get(k)==a.loads[i]:continue
            self.last[k]=a.loads[i]
            self.upload('/Glaze/'+k+'/charge',charge(k,a.loads[i])if a.loads[i]>1.e-8 else None)
        # Charges which have emptied before their first update still need
        # the authored volume removed from the vessel.
        packets=[]
        for i,kg,p,v in a.flight:
            rho=DENSITY[list(DOSES)[i]]
            rad=(kg*.75/pi/rho)**(1./3)
            packets.append(loft([(.000001,-rad),(.82*rad,-.65*rad),(rad,0),(.82*rad,.65*rad),(.000001,rad)],COLS[list(DOSES)[i]],.159,12,move=p+O))
        self.upload('/Glaze/inFlight',join(packets)if packets else None,'Linen')
        if a.bath.sum()<1.e-6:self.upload('/Glaze/pan/solution',None)
        if a.vaporRate*3000<.022 or not a.bath.sum():self.upload('/Glaze/pan/vapor',None)
        # Batch writes to already-bound attributes. Do not query a composed
        # stage or wait for surface jobs inside the USD change block.
        ready=[]
        if prints is not None:
            for path,mesh,values in prints.result():
                if path in self.hidelist:
                    self.upload(path,mesh,'Broth',values=values)
                else:
                    ready.append((self.attrs[path],values))
        for path,style,job in liquids:
            mesh,values=job.result()
            if (mesh is None or path not in self.attrs or path in self.hidelist or
                    len(mesh[1])!=self.cache[path][1]):
                self.upload(path,mesh,style,values=values)
            else:ready.append((self.attrs[path],values))
        for path,w,job in jobs:
            values=job.result()
            if path not in self.attrs or len(w.f)!=self.cache[path][1]:
                self.upload(path,(w.p,w.f,w.c,w.r),values=values)
            else:ready.append((self.attrs[path],values))
        if ready:
            with Sdf.ChangeBlock():
                for attrs,values in ready:
                    for attr,value in zip(attrs,values):attr.Set(value)

    def bubbles(self,pts):
        # The evaporation rate can change the active cap count by an
        # order of magnitude in one step. Allocate the index buffer once
        # during initialization. Unused slots have exactly zero surface area.
        p=pts.reshape(-1,3)
        if not hasattr(self,'cap_indices'):
            vertices=pts.shape[1]*pts.shape[2]
            self.cap_points=np.empty((len(self.centres)*vertices,3))
            offsets=vertices*np.arange(len(self.centres),dtype='i4')[:,None,None]
            self.cap_indices=(tri(*pts.shape[1:3])[None]+offsets).reshape(-1,3)
        self.cap_points[:len(p)]=p
        self.cap_points[len(p):]=p[0]
        return self.cap_points,self.cap_indices,[.29,.202,.089],.052

    def cut_surface(self,h,i,k,values,blade,near,v0,v1):
        a=h.h
        raw=not any(values[2:5]) and not a.tracks[i].work.any()
        if raw:
            # Fixed reference coordinates, grain and roughness of this
            # particular unpeeled section. The wedge acts on a fresh copy.
            if i not in self.raw:self.raw[i]=a.s[i].pieces()
            p,f,c,r=self.raw[i]
            if near:p=p.copy()
        else:
            p,f,c,r=a.s[i].pieces(*values[2:5],tracks=a.tracks[i],layer=a.film.interface(i) if values[4] else None)
        if near:
            edge=(p-blade)@h.R[k].T@h.R['knife']
            side=1. if blade[2]>0 else -1.
            if (v1 if side>0 else v0):
                indentation=np.clip(.022*edge[:,2]+side*edge[:,0],0.,.00155)
                p[:,2]-=side*indentation*np.clip(edge[:,2]/.0003,0.,1.)
        n=len(a.s[i].rim[1]);l=len(a.s[i].ends[0][1])
        if not v0 or not v1:f=np.concatenate((f[:n],f[n:n+l]if v0 else f[:0],f[n+l:]if v1 else f[:0]))
        mesh=p,f,c,r
        # The root's authored vertex colors and roughness already cover
        # both internal faces. A dry knife stroke changes only geometry.
        return mesh,packet(mesh,geometry_only=raw)
