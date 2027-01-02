"""A sewn exterior skinned to the native mass-bearing hinge and strap chains."""
import math
import numpy as np
from pxr import UsdGeom,UsdShade,Vt
from spec import BASE,DX,DY,BAND,path,ROOT,TAB,INSET,SPINE

def floor_leaf(stage,name,sign,material):
    """Double canvas around a sewn-in floor insert, in the native leaf's frame."""
    from scene import mesh
    from appearance import uv
    nx,ny=33,13
    points=[];faces=[];coords=[]
    # Both leaves sample a continuous plain portion of the packet cotton atlas.
    for layer in (-1,1):
        for j in range(ny):
            v=j/(ny-1);y=(v if sign==1 else v-1)*DY
            for i in range(nx):
                u=i/(nx-1);x=(2*u-1)*DX
                edge=min(DX-abs(x),DY-abs(y),abs(y))
                piping=.0006*math.exp(-((edge-.006)/.003)**2)
                undulation=.00017*math.cos(47*x+28*y)*math.sin(63*y)**2
                points.append((x,y,layer*(.00230+piping+undulation)))
                coords.append((.756+.221*u,.286+.142*(y/DY+1)))
                idx=len(points)-1
                if i and j:
                    face=(idx-nx-1,idx-nx,idx,idx-1)
                    faces.append(face if layer==1 else face[::-1])
    ring=[*range(nx),*(r*nx+nx-1 for r in range(1,ny)),
          *range(nx*ny-2,nx*(ny-1)-1,-1),*(r*nx for r in range(ny-2,0,-1))]
    n=nx*ny
    faces.extend((a,b,n+b,n+a) for a,b in zip(ring,ring[1:]+ring[:1]))
    g=mesh(stage,path(name)+'/sole',points,faces,material);uv(g,coords)

def wall_coordinates():
    from gusset import ROWS,COLS
    # Four intervals per solver edge, including along the diagonal. Each
    # visible triangle lies entirely on a single simulated triangle.
    y,x=np.mgrid[:21,:41];x=x.ravel()*(COLS-1)/40;y=y.ravel()*(ROWS-1)/20
    ix=np.minimum(x.astype(int),COLS-2);iy=np.minimum(y.astype(int),ROWS-2)
    fx=x-ix;fy=y-iy;base=iy*COLS+ix;lower=fx>=fy
    indices=np.stack([base,np.where(lower,base+1,base+COLS+1),np.where(lower,base+COLS+1,base+COLS)],axis=1)
    weights=np.stack([1-np.maximum(fx,fy),np.where(lower,fx-fy,fx),np.where(lower,fy,fy-fx)],axis=1)
    return indices,weights

def surface(s):
    from scene import mesh
    from appearance import uv
    points=[];faces=[];coords=[];bones=[];weights=[]
    def vertex(rest,st,links):
        points.append(rest);coords.append(st)
        bones.append([k for k,w in links]);weights.append([w for k,w in links])
    from gusset import panel_data
    indices,weight=wall_coordinates()
    for side in ('front','back'):
        native=panel_data(side)[0]
        wall=np.einsum('ijk,ij->ik',native[indices],weight)-BASE
        for row in range(21):
            h=row/20
            for col in range(41):
                u=col/40
                vertex(wall[row*41+col],(.014+.55*u,.019+.535*h),())
                n=len(points)-1
                if row and col:faces.extend(((n-42,n-41,n),(n-42,n,n-1)))
    handle_start=len(faces);handle_vertex=len(points)
    curve=[(-.085,0),(-.079,.035),(-.059,.072),(-.028,.093),(.027,.096),(.055,.077),(.075,.045),(.084,0)]
    curve=np.asarray(curve)
    tangents=np.diff(curve,axis=0);tangents/=np.linalg.norm(tangents,axis=1)[:,None]
    directions=np.vstack((tangents[:1],tangents[:-1]+tangents[1:],tangents[-1:]))
    directions/=np.linalg.norm(directions,axis=1)[:,None]
    # A 12 mm woven tape with rolled selvedges, wrapped over the native chain.
    section=[(-.0050,-.0013),(.0050,-.0013),(.0058,-.00085),(.0060,0.),
             (.0058,.00085),(.0050,.0013),(-.0050,.0013),(-.0058,.00085),
             (-.0060,0.),(-.0058,-.00085)]
    n=len(section);samples=6
    for side,y in [('front',-DY),('back',DY)]:
        offset=len(points)
        for j in range(samples*7+1):
            seg=min(j//samples,6);t=j/samples-seg
            chord=curve[seg+1]-curve[seg];length=np.linalg.norm(chord)
            m0=length*directions[seg];m1=length*directions[seg+1]
            center=(2*t**3-3*t*t+1)*curve[seg]+(t**3-2*t*t+t)*m0+(-2*t**3+3*t*t)*curve[seg+1]+(t**3-t*t)*m1
            axis=6*t*(1-t)*chord+(3*t*t-4*t+1)*m0+(3*t*t-2*t)*m1
            normal=np.array([axis[1],-axis[0]])/np.linalg.norm(axis)
            name=side+'_strap'+str(seg)
            links=[(name,1.)]
            # Blend over the short sewn bend at each native pin.
            blend=max(0.,.5-2.*min(t,1-t))
            if blend:
                other=seg+(-1 if t<.5 else 1)
                neighbour=side+'1' if other not in range(7) else side+'_strap'+str(other)
                links=[(name,1.-blend),(neighbour,blend)]
            for lateral,thickness in section:
                x,z=center+lateral*normal
                vertex((x,y+math.copysign(TAB,y)+thickness,.003+BAND*2-INSET+z),(j/(samples*7),.5+lateral/.012),links)
            if j:
                base=offset+j*n
                faces.extend((base-n+i,base+i,base+(i+1)%n,base-n+(i+1)%n) for i in range(n))
        faces.extend((tuple(offset+i for i in range(n)),tuple(offset+7*samples*n+i for i in reversed(range(n)))))
    rest=np.asarray(points)+BASE
    if s is not None:
        g=mesh(s,path('cotton'),rest[:handle_vertex],faces[:handle_start],UsdShade.Material.Get(s,'/World/looks/tote_cotton'))
        uv(g,coords[:handle_vertex])
        strip_faces=[tuple(i-handle_vertex for i in face) for face in faces[handle_start:]]
        web=mesh(s,path('handle_webbing'),rest[handle_vertex:],strip_faces,UsdShade.Material.Get(s,ROOT+'/Materials/webbing'))
        uv(web,coords[handle_vertex:])
    return sorted(set(k for row in bones for k in row)),rest,bones,weights,handle_vertex

class Skin:
    def __init__(self,s,first):
        # Assembly and runtime share the same rest coordinates, links and mass frames.
        names,rest,bones,weights,split=surface(None)
        self.meshes=[(UsdGeom.Mesh.Get(s,path('cotton')),slice(0,split)),
                     (UsdGeom.Mesh.Get(s,path('handle_webbing')),slice(split,None))]
        self.regions={'cotton':slice(0,split),'handle_webbing':slice(split,None)}
        self.names=names;count=len(rest);influences=max(map(len,bones))
        self.wall_indices,self.wall_weights=wall_coordinates()
        self.bones=np.zeros((count,influences),dtype=np.intp)
        self.weights=np.zeros((count,influences))
        self.local=np.zeros((count,influences,3))
        index={name:i for i,name in enumerate(names)}
        for i,(keys,ws) in enumerate(zip(bones,weights)):
            for j,(k,w) in enumerate(zip(keys,ws)):
                self.bones[i,j]=index[k];self.weights[i,j]=w
                self.local[i,j]=(rest[i]-first[k])*w
        handle=self.regions['handle_webbing']
        self.mean_weights=np.bincount(self.bones[handle].ravel(),weights=self.weights[handle].ravel(),minlength=len(names))/len(rest[handle])
        self.points=np.zeros_like(rest)
        self.temperature=np.zeros(len(rest))
        self.published=None;self.pose_step=None
    def positions(self,positions,rotations,step):
        from scipy.spatial.transform import Rotation
        if self.pose_step!=step:
            rotation=Rotation.from_quat([rotations[k] for k in self.names]).as_matrix()
            origins=np.asarray([positions[k] for k in self.names])
            h=self.regions['handle_webbing'];bones=self.bones[h]
            transformed=np.einsum('nbij,nbj->nbi',rotation[bones],self.local[h])
            self.points[h]=(transformed+origins[bones]*self.weights[h,:,None]).sum(axis=1)
            self.points[self.regions['cotton']]=np.concatenate([np.einsum('ijk,ij->ik',p['xyz'][self.wall_indices],self.wall_weights) for p in self.walls])
            self.pose_step=step
        return self.points
    def update(self,positions,rotations,temperatures,step):
        self.positions(positions,rotations,step)
        fields=np.asarray([temperatures[k] for k in self.names])
        h=self.regions['handle_webbing']
        self.temperature[h]=np.sum(self.weights[h]*fields[self.bones[h]],axis=1)
        self.temperature[self.regions['cotton']]=self.wall_temperatures()
        points=self.points.astype('f')
        if self.published is None or not np.array_equal(points,self.published):
            for mesh,region in self.meshes:
                mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points[region]))
            self.published=points
    def surface_means(self,temperatures):
        values=np.asarray([temperatures[k] for k in self.names])
        temperatures['handle_webbing']=float(self.mean_weights@values)
        temperatures['cotton']=float(self.wall_temperatures().mean())
    def wall_temperatures(self):
        return np.concatenate([np.sum(p['temperature'][self.wall_indices]*self.wall_weights,axis=1) for p in self.walls])

class Binding:
    """Outer binding pays out from an overlap sewn to both floor inserts.

    Wrap a strip around the outside of the measured hinge, using the spare
    length on the undersides when the bag is open. Its mass belongs to the
    inserts. The strip and the two inserts share the same contact envelope.
    """
    def __init__(self, stage):
        from scene import mesh
        from appearance import uv
        self.u=np.linspace(0.,1.,23)
        self.x=np.linspace(-DX,DX,25)
        self.radius=SPINE+.0027
        self.length=.062
        self.last=None
        if stage.GetPrimAtPath(path('binding')):
            self.geom=UsdGeom.Mesh.Get(stage,path('binding'))
            return
        xyz=self.points(np.array(BASE),np.eye(3),0.)
        w=len(self.x)
        faces=[(i,i+w,i+w+1,i+1) for i in range(len(xyz)-w) if i%w<w-1]
        self.geom=mesh(stage,path('binding'),xyz,faces,UsdShade.Material.Get(stage,ROOT+'/Materials/linen'))
        uv(self.geom,[(.756+.221*i/(w-1),.35+.08*f) for f in self.u for i in range(w)])

    def points(self, origin, axes, bend):
        a=max(0.,math.radians(bend))
        t=(self.u-.5)*self.length+.5*self.radius*a
        arc=np.clip(t/self.radius,0.,a)
        excess=t-self.radius*arc
        y=self.radius*np.sin(arc)+excess*np.cos(arc)
        z=SPINE-self.radius*np.cos(arc)+excess*np.sin(arc)
        points=np.stack(np.broadcast_arrays(self.x,y[:,None],z[:,None]),-1).reshape(-1,3)
        return points@axes.T+origin

    def publish(self, plant):
        pts=self.points(plant.p['base'],plant.axes['base'],plant.floor_angle())
        self.geom.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(pts.astype('f')))
