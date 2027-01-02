"""Optical boundary of the repair08 receiver. No forces or water transfers."""
import numpy as np
from . import film_ops
from scipy.spatial import Delaunay, cKDTree
from pxr import Gf, UsdGeom, Vt

# Same visible absorption coefficients (1/m) and index as RinseWater.mdl.
ABSORPTION=np.array([.35,.075,.03])
IOR=1.333
CAPILLARY=(.073/(999*9.81))**.5
F0=((IOR-1)/(IOR+1))**2

class Film:
    def __init__(self,stage):
        alloy=stage.GetPrimAtPath('/Finish/alloy/PBR')
        self.steel=np.array(alloy.GetAttribute('inputs:diffuseColor').Get(),dtype=np.float64)
        self.roughness=alloy.GetAttribute('inputs:roughness').Get()
        import os
        from concurrent.futures import ThreadPoolExecutor
        self.kernel=film_ops.load()
        self.workers=ThreadPoolExecutor(max_workers=4,initializer=os.sched_setaffinity,
                                        initargs=(0,os.sched_getaffinity(0)))
        self.history=[]
        self.now=0.
        self.stats={}
        self.topology={}
        self.last=None

    def close(self):
        self.workers.shutdown(wait=True)

    def observe(self,seconds,events):
        # A copy of the retained impacts, once per *physics* substep. Runoff
        # from a wall or scrap reaches the film only after its transit time.
        self.now=seconds
        if events or self.history:
            self.history=[a for a in self.history if seconds-a[0]<.18]
            for e in events:
                if e['retained']:
                    self.history.append((e['hit_s']+e['film_s'],*e['hit_m'][:2],
                                         e['radius_m'],abs(e['impulse_Ns'][2])))

    def grid(self,b):
        # Sample the actual polygon, retaining every bend and interpolating
        # along the straight wall segments. Grid spacing resolves the capillary
        # length, including at the rim. All surface coordinates are in metres.
        t=np.arange(9)/9
        edge=b.unit[:,None,:]*(1-t[None,:,None])+np.roll(b.unit,-1,0)[:,None,:]*t[None,:,None]
        x=np.arange(-b.r0,b.r0,.00118)
        xy=np.stack(np.meshgrid(x,x),axis=-1).reshape(-1,2)
        xy+=np.random.default_rng(303).uniform(-.00016,.00016,xy.shape)
        xy=xy[np.linalg.norm(xy,axis=1)<b.r0-.001]
        self.uv=np.vstack((xy/b.r0,edge.reshape(-1,2)))
        self.faces=Delaunay(self.uv).simplices
        a,c,d=self.uv[self.faces].transpose(1,0,2)
        left=c-a
        right=d-a
        areas=(left[:,0]*right[:,1]-left[:,1]*right[:,0])*.5
        # Drop roundoff triangles between collinear samples on a rim facet.
        valid=areas>1e-10
        self.faces=np.ascontiguousarray(self.faces[valid],dtype=np.int32)
        self.scan=np.argsort(self.uv[:,1]).astype(np.int32)
        areas=areas[valid]
        self.area=np.bincount(self.faces.ravel(),weights=np.repeat(areas/3,3))
        # Distance to supporting line of nearest facet, in units of radius.
        phase=(np.arctan2(self.uv[:,1],self.uv[:,0])%(2*np.pi/b.n))-np.pi/b.n
        self.edge=np.maximum(0.,np.cos(np.pi/b.n)-np.linalg.norm(self.uv,axis=1)*np.cos(phase))

    def impact_slopes(self,xy,h,parallel=False):
        # Damped capillary waves excited by measured vertical momentum. They
        # perturb the unresolved optical normal, never the collision plane.
        slope=np.zeros_like(xy)
        if not self.history:return slope
        items=np.asarray(self.history)
        items=items[items[:,0]<=self.now]
        if not len(items):return slope
        dt,x,y,r,J=items.T
        age=self.now-dt
        k=1/np.maximum(r,.00065)
        speed=np.sqrt((9.81/k+.073/999*k)*np.tanh(k*h))
        ring=r+age*speed
        width=.00085+.32*r+.005*age
        centers=np.column_stack([x,y])
        if self.kernel is not None:
            scale=J/(999*np.pi*r**3*np.sqrt(9.81*r+.073/(999*r)))
            amplitude=.24*np.tanh(.31*scale)*np.sqrt(r/ring)*np.exp(-age/.052)
            waves=np.column_stack([x,y,ring,width,amplitude])
            if parallel:
                # Each vertex belongs to one job. All jobs process the same
                # complete, ordered impact sequence at this physical instant.
                def sample(i):
                    coords=np.ascontiguousarray(xy[i::4])
                    out=np.empty_like(coords);out.fill(0.)
                    self.kernel.wave_slopes(coords,self.scan,len(coords),waves,len(waves),out)
                    slope[i::4]=.24*np.tanh(out/.24)
                jobs=[self.workers.submit(sample,i) for i in range(4)]
                def finish():
                    for job in jobs:job.result()
                    return slope
                return finish
            self.kernel.wave_slopes(xy,self.scan,len(xy),waves,len(waves),slope)
            return .24*np.tanh(slope/.24)
        nearby=cKDTree(xy).query_ball_point(centers,ring+3*width)
        if not any(nearby):return slope
        i=np.concatenate(nearby).astype(int)
        j=np.repeat(np.arange(len(items)),list(map(len,nearby)))
        delta=xy[i]-centers[j]
        dist=np.linalg.norm(delta,axis=1)
        # Small-slope response to impulse relative to the capillary momentum
        # scale, with radial spreading and viscous decay in the shallow film.
        scale=J/(999*np.pi*r**3*np.sqrt(9.81*r+.073/(999*r)))
        amplitude=.24*np.tanh(.31*scale)*np.sqrt(r/ring)*np.exp(-age/.052)
        u=(dist-ring[j])/width[j]
        ds=amplitude[j]*u*np.exp(-.5*u*u)/np.maximum(dist,.0005)
        for axis in range(2):
            slope[:,axis]=np.bincount(i,ds*delta[:,axis],minlength=len(xy))
        return .24*np.tanh(slope/.24)

    def nearest(self,xy,index,samples):
        if self.kernel is None:
            return cKDTree(samples).query(xy[index])[0]
        out=np.empty(len(index))
        self.kernel.patch_distance(xy,index,len(index),np.ascontiguousarray(samples),len(samples),out)
        return out

    def surface(self,b,xy,r):
        h=b.depth
        pending=self.impact_slopes(xy,h,parallel=True)
        distance=self.edge*r
        # Intersect the posed tissue facets with the computed free surface.
        # Preserve a transmissive path wherever a refracted ray could reach
        # the immersed part instead of the flat homogeneous metal.
        through=np.zeros(len(xy),bool)
        if self.kernel is not None:
            tables=np.asarray([skin.description() for _,skin in b.skins],dtype=np.uintp)
            self.kernel.submerged(len(xy),xy,self.scan,len(b.skins),tables,b.floor+h,
                                  .0011+h/np.sqrt(IOR**2-1),distance,through)
        else:
            sorted_y=xy[self.scan,1]
            for _,skin in b.skins:
                tri=skin.tri[skin.lower[:,2]<=b.floor+h]
                if not len(tri):continue
                lo,hi=tri[:,:,:2].min((0,1)),tri[:,:,:2].max((0,1))
                i0=np.searchsorted(sorted_y,lo[1]-.014,side='right')
                i1=np.searchsorted(sorted_y,hi[1]+.014,side='left')
                wide=self.scan[i0:i1]
                active=wide[(xy[wide,0]>lo[0]-.014)&(xy[wide,0]<hi[0]+.014)]
                submerged=tri[tri[:,:,2]<=b.floor+h,:2]
                d=self.nearest(xy,active,submerged)
                through[active]|=d<.0011+h/np.sqrt(IOR**2-1)
                edges=tri.reshape(-1,3)
                end=np.roll(tri,1,axis=1).reshape(-1,3)
                cross=(edges[:,2]<=b.floor+h) != (end[:,2]<=b.floor+h)
                if not cross.any():continue
                a=edges[cross]
                step=end[cross]-a
                line=a[:,:2]+step[:,:2]*((b.floor+h-a[:,2])/step[:,2])[:,None]
                distance[active]=np.minimum(distance[active],self.nearest(xy,active,line))

        # Short capillary rise, drawing from the adjacent film. The correction
        # integrates to zero over the triangulated footprint. Outside this
        # strip the actual front remains precisely at the hydrostatic height.
        u=distance/CAPILLARY
        peak=np.maximum(0.,np.exp(-u)-np.exp(-4.))
        shoulder=np.maximum(0.,u*(4.-u))**2
        coeff=np.sum(self.area*peak)/np.sum(self.area*shoulder)
        dz=min(.00068,.45*h)*(peak-coeff*shoulder)
        z=h+dz
        xyz=np.column_stack((xy,b.floor+z))
        if self.kernel is not None:
            normal=np.zeros_like(xyz)
            immersed=np.empty(len(self.faces),bool)
            self.kernel.accumulate_faces(xyz,self.faces,len(self.faces),normal,through,immersed)
        else:
            a,c,d=xyz[self.faces].transpose(1,0,2)
            n=np.cross(c-a,d-a)
            normal=np.column_stack([np.bincount(self.faces.ravel(),np.repeat(v,3)) for v in n.T])
            immersed=through[self.faces].any(axis=1)
        normal/=normal[:,2:3]
        waves=pending() if callable(pending) else pending
        normal[:,:2]+=waves
        normal/=np.linalg.norm(normal,axis=1)[:,None]
        return xyz,normal,immersed,waves

    def publish(self,b,stage,edits):
        eye=np.asarray(UsdGeom.Xformable(stage.GetPrimAtPath('/Meter')).ComputeLocalToWorldTransform(0))[3,:3]
        key=(b.depth,tuple(eye),b.anchors.tobytes())
        if not self.history and key==self.last:return
        # A change of eye alone affects refraction. Preserve the exact last
        # mesh only while level, supported scrap poses and wave state agree.
        settled=(not self.history and self.last is not None and
                 key[0]==self.last[0] and key[2]==self.last[2])
        self.last=None if self.history else key
        if not hasattr(self,'uv'):self.grid(b)
        r=b.r0+b.slope*max(0.,b.depth-b.z0)
        if not settled:
            xy=b.xy+r*self.uv
            self.mesh_state=self.surface(b,xy,r)
        xyz,n,through,waves=self.mesh_state

        # Snell into water, then Beer-Lambert on the round trip for the
        # specular substrate. No transport through a second coincident face.
        if self.kernel is not None:
            h=xyz[:,2]-b.floor
            path=np.empty_like(h)
            attenuation=np.empty_like(xyz)
            rough=np.empty_like(h)
            coat=np.empty_like(h)
            self.kernel.optical_fields(xyz,n,waves,np.ascontiguousarray(eye),len(h),ABSORPTION,
                IOR,b.floor,b.depth,self.roughness,F0,path,attenuation,rough,coat)
        else:
            view=eye-xyz
            cos_i=np.sum(view*n,axis=1)/np.linalg.norm(view,axis=1)
            cos_t=np.sqrt(1-(1-cos_i**2)/IOR**2)
            h=xyz[:,2]-b.floor
            path=h/cos_t
            attenuation=np.exp(-2*path[:,None]*ABSORPTION)
            # A thin film first fills the steel's microtexture. Impact zones and
            # the raised contact line have a smoother, more specular water lobe.
            wet=1-np.exp(-h/.00058)
            glint=np.clip(6*np.linalg.norm(waves,axis=1)+np.abs(h-b.depth)/.00042,0,1)
            rough=self.roughness*(1-.10*wet-.23*glint)
            coat=.06+(F0/.04-.06)*(1-(1-wet)*(1-glint))

        def vec(a):return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a,dtype='f'))
        def scalar(a):return Vt.FloatArray.FromNumpy(np.ascontiguousarray(a,dtype='f'))
        def ints(a):return Vt.IntArray.FromNumpy(np.ascontiguousarray(a,dtype='i'))
        if not settled:
            self.groups={}
            nwet=int(np.count_nonzero(through))
            for wet,group in enumerate(('Floor','Immersion')):
                mesh=UsdGeom.Mesh(stage.GetPrimAtPath('/World/CatchWater/'+group))
                count=nwet if wet else len(self.faces)-nwet
                if self.kernel is not None:
                    idx=np.empty((count,3),dtype='i')
                    used=np.empty(len(xyz),dtype='i')
                    size=self.kernel.split_mesh(self.faces,through,len(self.faces),len(xyz),wet,used,idx)
                    use=used[:size]
                    points=np.empty((size,3),'f')
                    normals=np.empty_like(points)
                    colours=np.empty_like(points)
                    roughness=np.empty(size,'f')
                    clearcoat=np.empty(size,'f')
                    bounds=np.empty((2,3),'f')
                    self.kernel.compact_fields(use,size,xyz,n,attenuation,rough,coat,self.steel,
                                               points,normals,colours,roughness,clearcoat,bounds)
                else:
                    use,idx=film_ops.ranks(self.faces[through if wet else ~through],len(xyz))
                    points=xyz[use];normals=n[use]
                    if len(use):bounds=np.array([points.min(0),points.max(0)])
                    colours=self.steel*attenuation[use]
                    roughness=rough[use];clearcoat=coat[use]
                self.groups[group]=(mesh,use)
                if not np.array_equal(self.topology.get(group),idx):
                    edits.append((mesh.GetFaceVertexCountsAttr(),ints(np.full(count,3,'i'))))
                    edits.append((mesh.GetFaceVertexIndicesAttr(),ints(idx.reshape(-1))))
                    self.topology[group]=idx
                edits.append((mesh.GetPointsAttr(),vec(points)))
                edits.append((mesh.GetNormalsAttr(),vec(normals)))
                if len(use):
                    edits.append((mesh.GetExtentAttr(),vec(bounds)))
                    if not wet:
                        p=mesh.GetPrim()
                        edits.append((p.GetAttribute('primvars:displayColor'),vec(colours)))
                        edits.append((p.GetAttribute('primvars:wetRoughness'),scalar(roughness)))
                        edits.append((p.GetAttribute('primvars:waterCoat'),scalar(clearcoat)))
        for group,(mesh,use) in self.groups.items():
            if not len(use):continue
            if group=='Floor':
                if settled:
                    p=mesh.GetPrim()
                    edits.append((p.GetAttribute('primvars:displayColor'),vec(self.steel*attenuation[use])))
            else:
                shade=stage.GetPrimAtPath('/Finish/film/Sheet')
                # A single transmission leg, using the mean optical length
                # of these small immersed patches as a conservative estimate.
                beer=np.exp(-path[use].mean()*ABSORPTION)
                edits.append((shade.GetAttribute('inputs:transmittance'),Gf.Vec3f(*beer.tolist())))
        self.stats=dict(path_mm=np.percentile(2000*path,[0,50,100]),
                        min_transmittance_rgb=attenuation.min(0),
                        floor_faces=int((~through).sum()),immersed_faces=int(through.sum()),
                        wave_slope_rms=float(np.sqrt(np.mean(waves**2))),
                        front_mm=np.percentile(1000*h,[0,50,100]),
                        meniscus_net_ml=float(np.sum(self.area*(h-b.depth))*r*r*1e6))
