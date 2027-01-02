"""Vary each anatomical mesh at its own material coordinates before attachment."""
from functools import lru_cache
import numpy as np
from pxr import UsdGeom as G, UsdShade, UsdPhysics as P, Sdf, Vt, Gf
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from spec import *
@lru_cache(maxsize=2)
def components(kind,indices,counts,n):
    ids=np.frombuffer(indices,np.int32);ct=np.frombuffer(counts,np.int32)
    ends=np.cumsum(ct)-1;start=ends-ct+1
    pairs=np.roll(ids,-1);pairs[ends]=ids[start]
    _,groups=connected_components(coo_matrix((np.ones(len(ids)),(ids,pairs)),shape=(n,n)),directed=False)
    return groups

def surface_normals(points,indices,counts):
    # Sum all polygon edges. Weld duplicated seam and pole positions before
    # averaging so no wet kernel is lit with an undefined normal.
    starts=np.cumsum(counts)-counts
    next_idx=np.roll(indices,-1);next_idx[starts+counts-1]=indices[starts]
    face=np.add.reduceat(np.cross(points[indices].astype('d'),points[next_idx].astype('d')),starts,axis=0)
    _,weld=np.unique(np.round(points,7),axis=0,return_inverse=True)
    summed=np.zeros((int(weld.max())+1,3))
    np.add.at(summed,weld[indices],np.repeat(face,counts,axis=0))
    normals=summed[weld];length=np.linalg.norm(normals,axis=1)
    weak=length<1e-14
    if np.any(weak):
        from scipy.spatial import cKDTree
        tree=cKDTree(points[~weak]);nearest=tree.query(points[weak],k=1)[1]
        normals[weak]=normals[~weak][nearest];length[weak]=length[~weak][nearest]
    return normals/length[:,None]

def weld_render_vertices(mesh):
    # Imported kernels and buds repeat their poles and seam vertices.
    # Share an index only when every rendered corner attribute is identical.
    pos=mesh.GetPointsAttr();norm=mesh.GetNormalsAttr();color=mesh.GetDisplayColorPrimvar()
    values=[np.asarray(attr.Get(),dtype=np.float32) for attr in (pos,norm,color)]
    rough=G.PrimvarsAPI(mesh).GetPrimvar('surfaceRoughness')
    roughness=np.asarray(rough.Get(),dtype=np.float32) if rough and rough.HasValue() else None
    attrs=values if roughness is None else [*values,roughness[:,None]]
    combined=np.concatenate(attrs,axis=1)
    _,first,inverse=np.unique(combined,axis=0,return_index=True,return_inverse=True)
    if len(first)==len(combined):return
    faces=mesh.GetFaceVertexIndicesAttr()
    old=np.asarray(faces.Get(),dtype=np.int32)
    indices=inverse[old].astype(np.int32)
    for attr,data in zip((pos,norm,color),values):
        attr.Set(Vt.Vec3fArray.FromNumpy(data[first]))
    if roughness is not None:rough.Set(Vt.FloatArray.FromNumpy(roughness[first]))
    faces.Set(Vt.IntArray.FromNumpy(indices))

def stem_cut(v):
    """Shape the last 6 mm of the supplied stem into a flat, trimmed end."""
    # The imported pole is rounded and eccentric. Retain the irregular
    # cross-section of its second ring and ease the stem into the branch.
    z=v[:,2]
    base=z.min()
    face=z<base+.00090
    axis=.5*(v[face,:2].min(0)+v[face,:2].max(0))
    blend=np.clip((base+.006-z)/.0051,0.,1.)
    v[:,:2]-=.76*axis*(blend**2*(3.-2.*blend))[:,None]
    z[face]=base
    return face

def dress(stage,k):
    rice=k in RICE;num=(RICE if rice else FLORETS).index(k)
    gen=np.random.default_rng(SEED+num+(0 if rice else 23))
    loc=path(k);mesh=G.Mesh.Get(stage,loc+('/SteamedRice' if rice else '/Sprig'))
    v=np.array(mesh.GetPointsAttr().Get(),dtype='f');ids=np.array(mesh.GetFaceVertexIndicesAttr().Get(),dtype='i')
    ct=np.array(mesh.GetFaceVertexCountsAttr().Get(),dtype='i')
    group=components(rice,ids.tobytes(),ct.tobytes(),len(v))
    centers=np.stack([np.bincount(group,weights=col)/np.bincount(group) for col in v.T],1)
    # Change individual grains, stem taper and bud sizes without detaching any head.
    size=gen.uniform(.87,1.14,(len(centers),3));size[np.argmax(np.bincount(group))]=1.
    if not rice:size[:,2]=1.
    v=centers[group]+(v-centers[group])*size[group]
    theta=gen.uniform(-np.pi,np.pi)
    v[:,:2]=v[:,:2]@np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    normz=(v[:,2]-v[:,2].min())/np.ptp(v[:,2])
    if rice:
        v[:,0]*=1.35+.05*np.sin(v[:,1]*103+theta)
        v[:,1]*=1.16+.07*np.cos(v[:,0]*114+theta)
    else:
        v[:,0]+=np.sin(normz*2.1)*.0025*np.sin(theta)
        v[:,1]*=1.+.18*(normz-.5)
    # Fit each nonuniform wet parcel to the recorded outer support dimensions.
    half=np.array([.0215,.0188,.016] if rice else [.0145,.014,.017])
    v=(v-(v.max(0)+v.min(0))*.5)*(2*half/np.ptp(v,axis=0))
    if not rice:cut=stem_cut(v)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(v.astype('f')))
    mesh.CreateExtentAttr([tuple(-half),tuple(half)])
    # Per-vertex normals of the varied exterior; USD sparse meshes share seams.
    normal=surface_normals(v,ids,ct)
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normal.astype('f')));mesh.SetNormalsInterpolation('vertex')
    colors=mesh.GetDisplayColorPrimvar();albedo=np.array(colors.Get())
    albedo*=gen.uniform(.88,1.08,(len(centers),1))[group]
    if not rice:
        # Lighter exposed pith inside the more fibrous green perimeter.
        xy=v[cut,:2];radius=np.linalg.norm((xy-xy.mean(0))/np.ptp(xy,axis=0),axis=1)
        albedo[cut]+=np.clip(1.-radius[:,None]*2.,0.,1.)*[.31,.24,.16]
    colors.Set(Vt.Vec3fArray.FromNumpy(np.clip(albedo,0,1).astype('f')))
    material=UsdShade.Material.Define(stage,loc+'/WetSurface')
    sh=UsdShade.Shader.Define(stage,loc+'/WetSurface/BRDF');sh.CreateIdAttr('UsdPreviewSurface')
    pc=UsdShade.Shader.Define(stage,loc+'/WetSurface/Albedo');pc.CreateIdAttr('UsdPrimvarReader_float3')
    pc.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('displayColor')
    pc.CreateOutput('result',Sdf.ValueTypeNames.Float3)
    sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(pc.ConnectableAPI(),'result')
    sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(float(gen.uniform(.18,.25) if rice else gen.uniform(.38,.55)))
    sh.CreateInput('clearcoat',Sdf.ValueTypeNames.Float).Set(.25 if rice else .08)
    sh.CreateInput('clearcoatRoughness',Sdf.ValueTypeNames.Float).Set(.13 if rice else .29)
    material.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    proxy=stage.GetPrimAtPath(loc+'/core')
    # World-aligned narrow-phase hull with the same varied support planes.
    proxy.SetActive(False)
    if rice:
        v=rice_surface(mesh,num)
        wet=float(RICE_WETNESS[k])
        sh.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(1.40)
        sh.GetInput('clearcoat').Set(.42+.45*wet)
        sh.GetInput('clearcoatRoughness').Set(.155-.081*wet)
        film=UsdShade.Shader.Define(stage,loc+'/WetSurface/GrainFilm')
        film.CreateIdAttr('UsdPrimvarReader_float')
        film.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('surfaceRoughness')
        film.CreateInput('fallback',Sdf.ValueTypeNames.Float).Set(.215-.082*wet)
        film.CreateOutput('result',Sdf.ValueTypeNames.Float)
        sh.GetInput('roughness').ConnectToSource(film.ConnectableAPI(),'result')
        collision_hull(stage,loc,v)
        weld_render_vertices(mesh)
    else:
        # Separate one distal pedicel with its own connected curds. It exists
        # from reset and can fall independently if the native neck joint breaks.
        centers=np.stack([np.bincount(group,weights=col)/np.bincount(group) for col in v.T],1)
        direction=np.array([np.cos(theta),np.sin(theta)])
        outer=np.where(centers[:,2]>.002,centers[:,:2]@direction,-1.)
        tip=centers[np.argmax(outer)]
        selected=(np.linalg.norm(centers[:,:2]-tip[:2],axis=1)<.0064)&(centers[:,2]>-.001)
        selected[np.argmax(np.bincount(group))]=False
        segments=selected[group[ids[np.cumsum(ct)-ct]]]
        if not segments.any() or segments.all():raise ValueError('head segmentation '+k)
        crown=CROWNS[num];actor=G.Xform.Define(stage,path(crown))
        origin=v[selected[group]].mean(0)
        actor.AddTranslateOp().Set(Gf.Vec3d(*(np.asarray(HOME[k])+origin)))
        P.RigidBodyAPI.Apply(actor.GetPrim())
        mass=P.MassAPI.Apply(actor.GetPrim());mass.CreateMassAttr(MASS[crown]);mass.CreateCenterOfMassAttr((0,0,0))
        head=G.Mesh.Define(stage,path(crown)+'/Buds');head.CreateSubdivisionSchemeAttr('none')
        UsdShade.MaterialBindingAPI.Apply(head.GetPrim()).Bind(material)
        for m,which,off,body in ((mesh,~segments,np.zeros(3),loc),(head,segments,origin,path(crown))):
            use,idx=np.unique(ids[np.repeat(which,ct)],return_inverse=True)
            points=(v[use]-off).astype('f')
            faces=ct[which];local_colors=albedo[use];local_normals=normal[use]
            collision_hull(stage,body,points)
            points,faces,idx,local_colors,local_normals=bud_surfaces(
                points,faces,idx,local_colors,local_normals,group[use],gen)
            m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype('f')))
            m.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack((points.min(0),points.max(0))).astype('f')))
            m.CreateFaceVertexCountsAttr(faces.tolist());m.CreateFaceVertexIndicesAttr(idx.tolist())
            m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(local_normals.astype('f')));m.SetNormalsInterpolation('vertex')
            m.CreateDisplayColorPrimvar('vertex').Set(Vt.Vec3fArray.FromNumpy(np.clip(local_colors,0,1).astype('f')))
            weld_render_vertices(m)
        joint=P.FixedJoint.Define(stage,loc+'/Pedicel')
        neck=origin.copy();neck[2]=float(v[selected[group],2].min())
        joint.CreateBody0Rel().SetTargets([loc]);joint.CreateBody1Rel().SetTargets([path(crown)])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*neck));joint.CreateLocalPos1Attr(Gf.Vec3f(*(neck-origin)))
        joint.CreateBreakForceAttr(1.35);joint.CreateBreakTorqueAttr(.0055)

def bud_surfaces(points,faces,indices,colors,normals,groups,gen):
    """Grow small terminal buds on the bare sides of the native branch heads."""
    from scipy.spatial import ConvexHull,cKDTree
    counts=np.bincount(groups)
    templates=np.flatnonzero(counts==35)
    heads=np.flatnonzero(counts==110)
    if not len(templates) or not len(heads):return points,faces,indices,colors,normals
    face_group=groups[indices[np.cumsum(faces)-faces]]
    patches=[]
    for tid in templates[:6]:
        keep=face_group==tid
        used,remap=np.unique(indices[np.repeat(keep,faces)],return_inverse=True)
        bud=points[used]-points[used].mean(0)
        patches.append((bud/np.ptp(bud,axis=0),faces[keep],remap,colors[used]))
    occupied=[points[groups==g].mean(0) for g in templates]
    density=cKDTree(occupied)
    outer=ConvexHull(points).equations
    vertices=[points];sizes=[faces];corners=[indices];tints=[colors]
    next_vertex=len(points)
    for head in heads:
        lobe=points[groups==head]
        center=lobe.mean(0);planes=ConvexHull(lobe).equations
        clearance=-(planes[:,:3]@center+planes[:,3])
        azimuth=gen.uniform(0.,2*np.pi)
        for j in range(92):
            z=-.63+1.63*(j+gen.uniform(.15,.85))/92
            a=azimuth+j*np.pi*(3.-np.sqrt(5.))+gen.uniform(-.08,.08)
            radius=np.sqrt(1.-z*z);direction=np.array([radius*np.cos(a),radius*np.sin(a),z])
            dot=planes[:,:3]@direction;out=dot>1e-7
            distance=(clearance[out]/dot[out]).min()
            base=center+distance*direction
            if density.query(base)[0]<.00142:continue
            # The lower half of each bud grows into the original curd body.
            # A bud outside this sprig's measured support envelope cannot be added.
            u=np.cross(direction,(0.,0.,1.));u/=np.linalg.norm(u)
            roll=gen.uniform(-np.pi,np.pi);u=u*np.cos(roll)+np.cross(direction,u)*np.sin(roll)
            basis=np.stack((u,np.cross(direction,u),direction))
            shape,c,f,color=patches[gen.integers(len(patches))]
            bud=(shape*gen.uniform([.0012,.0011,.0012],[.0021,.0018,.0020]))@basis+base
            excess=(bud@outer[:,:3].T+outer[:,3]).max()
            if excess>-.000005:continue
            vertices.append(bud);sizes.append(c);corners.append(f+next_vertex)
            pigment=gen.uniform(.83,1.20)
            tints.append(color*pigment*np.array([1.,1.,gen.uniform(.89,1.09)]))
            next_vertex+=len(shape)
    if len(vertices)==1:return points,faces,indices,colors,normals
    v=np.concatenate(vertices);c=np.concatenate(sizes);f=np.concatenate(corners)
    # Preserve all previously modelled surface normals exactly.
    n=surface_normals(v[len(points):],f[len(indices):]-len(points),c[len(faces):])
    return v,c,f,np.concatenate(tints),np.concatenate((normals,n))

def collision_hull(stage,body,v):
    from itertools import product
    from scipy.spatial import ConvexHull,HalfspaceIntersection
    hull=ConvexHull(v)
    original=v[hull.vertices];center=original.mean(axis=0)
    axes=np.vstack((np.eye(3),-np.eye(3)))
    contact=G.Xform.Define(stage,body+'/ClumpContact');contact.MakeInvisible()
    # Native cooking reduced the previous whole-food hull to 34 vertices.
    # Partition the same solid into small convex sectors. Internal cut faces
    # lie on the same rigid body and cannot collide with one another.
    dimensions=3 if 'Rice' in body else 2
    for index,signs in enumerate(product((-1.,1.),repeat=dimensions)):
        normals=np.eye(3)[:dimensions]*np.asarray(signs)[:,None]
        cuts=np.column_stack((normals,-normals@center))
        interior=center-normals.sum(axis=0)*.00001
        section=HalfspaceIntersection(np.vstack((hull.equations,cuts)),interior).intersections
        equations=ConvexHull(section).equations
        planes=list(np.column_stack((axes,-(section@axes.T).max(axis=0))))
        if '/Floret' in body:
            # Constrain the four contact sectors at the cut before spending
            # the remaining PhysX hull budget on the crown. A high shoulder
            # must not widen the actual support polygon at the bottom.
            for _ in range(5):
                q=HalfspaceIntersection(np.asarray(planes),section.mean(axis=0)).intersections
                q=q[q[:,2]<=section[:,2].min()+1e-7]
                violation=(q@equations[:,:3].T+equations[:,3]).max(0)
                if violation.max()<.000075:break
                planes.append(equations[violation.argmax()])
        while True:
            points=HalfspaceIntersection(np.asarray(planes),section.mean(axis=0)).intersections
            excess=points@equations[:,:3].T+equations[:,3]
            vertex,plane=np.unravel_index(np.argmax(excess),excess.shape)
            if excess[vertex,plane]<.00023 or len(planes)>=(18 if '/Floret' in body else 17):break
            planes.append(equations[plane])
        mesh=ConvexHull(points);faces=mesh.simplices.copy()
        triangle=points[faces]
        winding=np.cross(triangle[:,1]-triangle[:,0],triangle[:,2]-triangle[:,0])
        reverse=(winding*mesh.equations[:,:3]).sum(axis=1)<0
        faces[reverse]=faces[reverse][:,[0,2,1]]
        shell=G.Mesh.Define(stage,body+'/ClumpContact/Part'+str(index))
        shell.AddScaleOp().Set(Gf.Vec3f(.01))
        shell.CreatePointsAttr(Vt.Vec3fArray.FromNumpy((100*points).astype('f')))
        shell.CreateFaceVertexCountsAttr([3]*len(faces));shell.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
        shell.CreateSubdivisionSchemeAttr('none')
        P.CollisionAPI.Apply(shell.GetPrim());P.MeshCollisionAPI.Apply(shell.GetPrim()).CreateApproximationAttr('convexHull')

def cooked_surfaces(stage,stage_id):
    """Read the native food and parcel-wall shapes for contact calibration."""
    from omni.physx import get_physx_cooking_interface
    from pxr import PhysicsSchemaTools
    cooking=get_physx_cooking_interface()
    result={}
    for k in FOOD+BOXES:
        root=stage.GetPrimAtPath(path(k)+('/MouldContact' if k in BOXES else '/ClumpContact'))
        shapes=[];names=[]
        for part in root.GetChildren():
            matrix=np.array(G.Xformable(part).GetLocalTransformation())
            def receive(status,convexes):
                for mesh in convexes:
                    vertices=np.array([(v[0],v[1],v[2]) for v in mesh.vertices])
                    shapes.append((vertices@matrix[:3,:3]+matrix[3,:3]).tolist())
                    names.append(part.GetName())
            cooking.request_convex_collision_representation(stage_id=stage_id,
                collision_prim_id=PhysicsSchemaTools.sdfPathToInt(str(part.GetPath())),
                run_asynchronously=False,on_result=receive)
        if len(shapes)!=len(root.GetChildren()):raise RuntimeError('incomplete native convex geometry for '+k)
        result[k]={'shape_count':len(shapes),'shape_names':names,'vertices_m':shapes}
    return result

class Deformation:
    """Surface displacement from the same substep's native contact compression."""
    def __init__(self,stage):
        self.mesh={k:G.Mesh.Get(stage,path(k)+('/SteamedRice' if k in RICE else '/Buds' if k in CROWNS else '/Sprig')) for k in FOOD}
        self.rest={k:np.array(m.GetPointsAttr().Get()) for k,m in self.mesh.items()}
        self.normals={k:np.array(m.GetNormalsAttr().Get()) for k,m in self.mesh.items()}
        self.attributes={k:(m.GetPointsAttr(),m.GetNormalsAttr()) for k,m in self.mesh.items()}
        self.published=dict(self.rest)
        self.published_normals=dict(self.normals)
        self.last={}
    def publish(self,plant):
        for k in FOOD:
            rows=plant.contacts_local.get(k,{})
            before=self.last.get(k,{})
            radius=.0085 if k in RICE else .0055
            error=0.
            # Bound the change at every vertex of the actual Gaussian contact
            # field. Its largest spatial gradient is exp(-1/2) / radius.
            for contact in before.keys()|rows.keys():
                if contact not in before:error+=rows[contact][2]
                elif contact not in rows:error+=before[contact][2]
                else:
                    p0,n0,d0=before[contact];p1,n1,d1=rows[contact]
                    shift=.606531*np.linalg.norm(p1-p0)/radius
                    error+=np.linalg.norm(n1*d1-n0*d0)+min(d0,d1)*min(1.,shift)
            if error<=.000050:continue
            v=self.rest[k];new=v.copy();patches=[]
            for p,n,d in rows.values():
                if d<=0.:continue
                direction=np.asarray(n,dtype=np.float32)
                offset=v-np.asarray(p,dtype=np.float32)
                dist=np.einsum('ij,ij->i',offset,offset)
                bell=np.exp(-dist/(2*radius*radius))
                new+=bell[:,None]*(direction*np.float32(d))
                patches.append((bell,direction,d,offset))
            difference=new-self.published[k]
            small=np.einsum('ij,ij->i',difference,difference).max()<=.000050**2
            norm=self.normals[k].copy()
            for bell,direction,d,offset in patches:
                norm+=(bell*(norm@direction)*np.float32(d/radius**2))[:,None]*offset
            norm/=np.maximum(1e-10,np.linalg.norm(norm,axis=1))[:,None]
            if small:
                delta=norm-self.published_normals[k]
                if np.einsum('ij,ij->i',delta,delta).max()<=.010**2:continue
            self.last[k]=rows;self.published[k]=new;self.published_normals[k]=norm
            self.attributes[k][0].Set(Vt.Vec3fArray.FromNumpy(new))
            self.attributes[k][1].Set(Vt.Vec3fArray.FromNumpy(norm.astype('f')))

def rice_surface(mesh,seed):
    """Lay individual cooked kernels over a cohesive interior of irregular thickness."""
    gen=np.random.default_rng(SEED+901+seed)
    wet=RICE_WETNESS[RICE[seed]]
    grain_rng=np.random.default_rng(SEED+4111+seed)
    lean=grain_rng.uniform([-.003,-.0029],[.004,.0029])
    pts=np.array(mesh.GetPointsAttr().Get());counts=np.array(mesh.GetFaceVertexCountsAttr().Get())
    ids=np.array(mesh.GetFaceVertexIndicesAttr().Get(),dtype='i')
    colors=np.array(mesh.GetDisplayColorPrimvar().Get());groups=components(True,ids.tobytes(),counts.astype('i').tobytes(),len(pts))
    first=np.cumsum(counts)-counts;faceset=groups[ids[first]]
    major=int(np.argmax(np.bincount(groups)))
    def part(n):
        use,remap=np.unique(ids[np.repeat(faceset==n,counts)],return_inverse=True)
        return pts[use],counts[faceset==n],remap,colors[use]
    core,base_counts,base_ids,base_color=part(major)
    phase=gen.uniform(-np.pi,np.pi,3)
    radii=np.array([.0236,.0205,.0159])
    def surface(u):
        az=np.arctan2(u[:,1],u[:,0]);z=u[:,2]
        scale=1+.11*np.cos(3*az+phase[0])*(1-z*z)+.074*np.sin(5*az+phase[1])*(1-z*z)+.085*np.sin(2*az+phase[2])*z
        q=u*radii*scale[:,None]
        q[:,:2]+=z[:,None]*lean
        q[:,0]+=.0018*np.sin(az+phase[1])*(1-z*z)
        q[:,2]+=.0022*np.sin(2*az+phase[0])*(1-z*z)
        return q
    centered=core/core.std(0);unit=centered/np.maximum(.01,np.linalg.norm(centered,axis=1)[:,None])
    # Gelatinized starch fills the volume between the swollen kernels. Leave
    # roughly one millimetre for their exposed upper faces and shallow seams.
    starch_radius=.956+.009*np.sin(4*np.arctan2(unit[:,1],unit[:,0])+phase[1])*(1-unit[:,2]**2)
    verts=[surface(unit)*starch_radius[:,None]];ct=[base_counts];indices=[base_ids]
    grain_light=base_color.mean(axis=1)/base_color.mean()
    rgb=[np.array([.85,.786,.644])*(.94+.06*grain_light[:,None])];cursor=len(core)
    film=[np.full(len(core),.165-.066*wet)]
    def kernel(shape,size,col):
        # Swelling, taper, curvature and a longitudinal crease share the
        # template's own long axis. The moist film travels with the grain.
        hydration=np.clip(wet+grain_rng.normal(0,.19),.06,.99)
        x,y,z=shape.T
        end=np.clip(2*x,-1,1)
        belly=1.-end**2
        thickness=(.92+.16*hydration)*(1.+grain_rng.uniform(-.18,.18)*end)
        curve=grain_rng.uniform(-.14,.14)
        seam=np.exp(-65.*(y-.06)**2)*belly
        p=np.column_stack((x,y*thickness+curve*(belly-.5),
                           z*thickness*(1.-.18*seam)+grain_rng.uniform(-.09,.09)*end))
        cream=np.array([.96,.886,.731])+grain_rng.uniform(-.052,.057)*np.array([.15,.6,1.])
        tone=(.39*col+.61*cream)*grain_rng.uniform(.935,1.075)
        pearly=.91+.12*belly+.045*seam-.045*hydration
        rough=.267-.15*hydration+grain_rng.uniform(-.036,.032)
        film.append(np.clip(rough+.052*end**2-.041*seam,.085,.35))
        rgb.append(tone*pearly[:,None])
        return p*size
    templates=[]
    for g in range(len(np.bincount(groups))):
        if g==major:continue
        v,c,f,col=part(g);v=v-v.mean(0)
        _,_,axes=np.linalg.svd(v,full_matrices=False)
        shape=v@axes.T
        if np.linalg.det(axes)<0:shape[:,2]*=-1
        templates.append((shape/np.ptp(shape,axis=0),c,f,col))
    n=380;idx=np.arange(n);z=1-2*(idx+gen.uniform(.12,.88,n))/n
    az=idx*np.pi*(3-np.sqrt(5))+gen.normal(0,.078,n)
    r=np.sqrt(1-z*z);normal=np.stack((r*np.cos(az),r*np.sin(az),z),axis=1)
    # The inner grain layer fills the gaps between surface kernels. The moist
    # starch matrix lies below both layers, including the lower cut of the clump.
    inner=normal[::2].copy()
    inner[:,[0,1]]=inner[:,[1,0]]
    inner[:,2]*=-1.
    positions=np.vstack((surface(normal),surface(inner)*gen.uniform(.89,.96,(len(inner),1))))
    az=np.r_[az,np.arctan2(inner[:,1],inner[:,0])]
    normal=np.vstack((normal,inner))
    for i,(u,center) in enumerate(zip(normal,positions)):
        shape,c,f,col=templates[gen.integers(len(templates))]
        tangent=np.cross(u,(0,0,1));tangent/=np.linalg.norm(tangent)
        binormal=np.cross(u,tangent);ang=gen.normal(.45*np.sin(az[i]*2),.85)
        axis=np.cos(ang)*tangent+np.sin(ang)*binormal
        frame=np.stack((axis,np.cross(u,axis),u))
        dimensions=gen.uniform([.0046,.00215,.00175],[.0069,.00305,.00245])
        verts.append(kernel(shape,dimensions,col)@frame+center)
        ct.append(c);indices.append(f+cursor);cursor+=len(shape)
    # Nest shorter grains into the largest open spaces between the outer
    # kernels. Their surfaces stay inside the existing scoop envelope.
    from scipy.spatial import cKDTree,ConvexHull
    detail=np.random.default_rng(SEED+1701+seed)
    count=1900;ii=np.arange(count);z=1-2*(ii+.5)/count
    phi=ii*np.pi*(3-np.sqrt(5))+detail.uniform(0.,2*np.pi)
    side=np.sqrt(1-z*z);directions=np.stack((side*np.cos(phi),side*np.sin(phi),z),axis=1)
    candidates=surface(directions)
    gap=cKDTree(positions[:n]).query(candidates,k=1)[0]
    hull=ConvexHull(np.concatenate(verts));planes=hull.equations
    origin=np.concatenate(verts).mean(axis=0)
    radii_limit=-(planes[:,:3]@origin+planes[:,3])-.00006
    used=np.zeros(count,bool);tree=cKDTree(candidates);added=0
    for j in np.argsort(-gap):
        if used[j]:continue
        used[tree.query_ball_point(candidates[j],.0027)]=True
        u=directions[j];tangent=np.cross(u,(0.,0.,1.));tangent/=np.linalg.norm(tangent)
        angle=detail.uniform(-np.pi,np.pi)
        along=np.cos(angle)*tangent+np.sin(angle)*np.cross(u,tangent)
        frame=np.stack((along,np.cross(u,along),u))
        shape,c,f,col=templates[detail.integers(len(templates))]
        size=detail.uniform([.0035,.00185,.00145],[.0059,.00270,.00210])
        points=kernel(shape,size,col)@frame+candidates[j]*detail.uniform(.965,.986)
        relative=points-origin
        outer=(relative@planes[:,:3].T).max(axis=0);outward=outer>0.
        scale=min(1.,float((radii_limit[outward]/outer[outward]).min()))
        verts.append(origin+scale*relative);ct.append(c);indices.append(f+cursor);cursor+=len(shape)
        added+=1
        if added==240:break
    v=np.concatenate(verts);v-=(v.max(0)+v.min(0))*.5
    # Change the aspect ratio at constant nominal envelope volume.
    spread=gen.uniform(.93,1.09)
    v*=np.array([.046*spread,.040/spread,.032])/np.ptp(v,axis=0)
    f=np.concatenate(indices);c=np.concatenate(ct);start=np.cumsum(c)-c
    normals=surface_normals(v,f,c)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v.astype('f')))
    mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack((v.min(0),v.max(0))).astype('f')))
    mesh.CreateFaceVertexCountsAttr(c.tolist());mesh.CreateFaceVertexIndicesAttr(f.tolist())
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.astype('f')));mesh.SetNormalsInterpolation('vertex')
    mesh.GetDisplayColorPrimvar().Set(Vt.Vec3fArray.FromNumpy(np.clip(np.concatenate(rgb),0,1).astype('f')))
    # Exposed starchy faces and individual cooked kernels retain different
    # amounts of water. Keep the moisture field fixed in material coordinates.
    attr=G.PrimvarsAPI(mesh).CreatePrimvar('surfaceRoughness',Sdf.ValueTypeNames.FloatArray,'vertex')
    attr.Set(Vt.FloatArray.FromNumpy(np.concatenate(film).astype('f')))
    return v
