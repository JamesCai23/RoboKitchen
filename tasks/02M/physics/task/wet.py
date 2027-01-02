"""Material coordinates for pulp, tuft fibres, film and free surfaces."""
from .spec import *
from .material import level,jug_plane,jug_radius
import math
from .scene import quads
from pxr import UsdGeom,Sdf,Vt,Gf
PULP='/World/Pulp'
BRISTLE='/World/Brush/Form/Tuft'
FILM='/World/Jug/Form/Film'
POOL='/World/Jug/Form/Pool'
BOWL='/World/Funnel/Form/Reservoir'
JET='/World/Discharge'
OUT='/World/Outlet'
DUMP='/World/Pour'
def repeat(f,n,size):
    return (f+np.arange(n)[:,None,None]*size).reshape(-1,4)
def inset(h):
    return .045-jug_radius(h)
def geo():
    rng=np.random.default_rng(SEED)
    a=np.linspace(-np.pi/2,np.pi/2,10)
    b=np.arange(15)*2*np.pi/15
    ell=np.stack([np.outer(np.cos(a),np.cos(b)),np.outer(np.cos(a),np.sin(b)),np.outer(np.sin(a),np.ones_like(b))],2).reshape(-1,3)
    # Folded citrus-coloured flocs with pinched membranes, ruptured lobes and
    # stretched fibres. Every floc stays within its actual lateral contact hull.
    # Torn juice sacs have a narrow seam and an off-axis crease. Generate
    # the fragments in their own material frames, including veins following
    # the measured surface, before placing them at the solver centres.
    lat=ell[:,2][None,:]
    theta=np.tile(b,len(a))[None,:]
    twist=rng.uniform(-.45,.45,(64,1))*lat
    phase=rng.uniform(-np.pi,np.pi,(64,1))
    seam=(.5+.5*np.cos(theta+phase+twist))**14
    flank=1-.16*seam*(1-lat**2)
    lobe=1+.055*np.cos(3*theta+phase+2*lat)+.032*np.sin(5*theta-phase)
    x=ell[None,:,0]*rng.uniform(.00146,.00158,(64,1))*flank*lobe
    y=ell[None,:,1]*rng.uniform(.00115,.00127,(64,1))*flank*lobe
    x+=.00013*(lat**2-.38)
    y+=.00012*lat
    heading=rng.uniform(0,2*np.pi,(64,1))
    pieces=np.empty((64,len(ell),3))
    pieces[:,:,0]=x*np.cos(heading)-y*np.sin(heading)
    pieces[:,:,1]=x*np.sin(heading)+y*np.cos(heading)
    r=np.linalg.norm(pieces[:,:,:2],axis=2)
    pieces[:,:,:2]*=np.minimum(1,.00160/np.maximum(r,1e-9))[:,:,None]
    pieces[:,:,2]=pad()[:,None]*lat-.00020*seam*(1-lat**2)
    surface=pieces.reshape(64,10,15,3)
    strands=[]
    from .scene import pipe
    for i,fragment in enumerate(surface):
        strand=[]
        for j in range(3):
            column=(i*7+j*5)%15
            path=fragment[3+j%2:9,column].copy()
            # Flatten each exposed fibre along the cell wall. Its endpoints
            # are embedded and the intervening strand follows the fold.
            path[:,:2]*=.976
            path[1:-1,:2]*=1.010
            verts,_=pipe(path,.000064+.000011*((i+j)%3),5)
            rr=np.linalg.norm(verts[:,:2],axis=1,keepdims=True)
            verts[:,:2]*=np.minimum(1,.001647/np.maximum(rr,1e-9))
            strand.append(verts)
        strands.append(np.concatenate(strand))
    fibres=np.stack(strands)
    roots=np.array([(i*.0045,j*.0043) for i in range(-5,6) for j in range(-3,4) if i*i+2*j*j<34])
    xy=np.repeat(roots,11,axis=0)+rng.normal(0,.00056,(len(roots)*11,2))
    a=np.arange(5)*np.pi*.4
    fr=np.linspace(0,1,6)
    hairs=np.empty((len(xy),6,5,3))
    hairs[:,:,:,:2]=xy[:,None,None,:]+np.stack((np.cos(a),np.sin(a)),1)*.000153+fr[None,:,None,None]*rng.normal(0,.00065,(len(xy),1,1,2))
    hairs[:,:,:,2]=.0157-fr[None,:,None]*rng.uniform(.0151,.01567,(len(xy),1,1))
    a=np.arange(384)*np.pi*2/384
    u=np.linspace(0,1,18)[:,None]
    def waviness(N):
        a0=rng.uniform(0,6.28,(N,1))
        A=rng.normal(0,1,(N,1))/np.arange(1,N+1)[:,None]**.78
        y=(A*np.sin(a*np.arange(1,N+1)[:,None]+a0)).sum(0)
        return y/y.std()
    height=.00021+.018/(1+np.exp(4.1*(waviness(19)+.69)))
    height*=np.clip(1+.13*waviness(75),.5,1.55)
    height+=.0035*np.maximum(0,waviness(59))**2
    height+=.017*np.maximum(0,np.cos(a*4+waviness(4)))**12
    thick=(.00012+.000037*waviness(84)+.000033*np.sin(u*9+waviness(9)))*(.25+.75*np.sin(np.pi*u)**.4)
    shape=(height,np.maximum(.000022,thick),u,a)
    return pieces,hairs,shape,fibres
pieces,hairs,shape,fibres=geo()
def coating(grams,retained=None):
    # The substrate is a polygon with 96 sides. Follow the exact chord at
    # each azimuth. Normalize the liquid volume to the remaining mass.
    height,pattern,u,a=shape
    fraction=max(grams,0)/.32 if retained is None else np.repeat(retained,8)
    z=.006+height*u*np.sqrt(fraction)
    wedge=np.pi/96
    wall=(.045-inset(z))*(np.cos(wedge)/np.cos(a%(2*wedge)-wedge))
    dz=np.gradient(z,axis=0);dz[[0,-1]]*=.5
    weights=dz*(2*np.pi/len(a))
    volume=grams/1.10*1.e-6
    axis=None
    if retained is not None:
        volume=column_mass_g*fraction/1.10*1.e-6
        axis=0
    linear=np.sum(weights*wall*pattern,axis=axis)
    quadratic=.5*np.sum(weights*pattern**2,axis=axis)
    scale=2*volume/np.maximum(1.e-20,linear+np.sqrt(np.maximum(0,linear**2-4*volume*quadratic)))
    inner=wall-scale*pattern
    R=np.concatenate((wall,inner[::-1]))
    return np.stack([R*np.cos(a),R*np.sin(a),np.concatenate((z,z[::-1]))],2)
film=coating(.32)
outer=film[:18];inner=film[18:][::-1]
dz=np.gradient(outer[:,:,2],axis=0);dz[[0,-1]]*=.5
column_mass_g=(dz*(np.sum(outer[:,:,:2]**2-inner[:,:,:2]**2,axis=2)*.5)).sum(0)
column_mass_g*=.32/column_mass_g.sum()
sector_mass_g=column_mass_g.reshape(-1,8).sum(1)
sector_height=shape[0].reshape(-1,8).mean(1)
sector_angle=shape[-1].reshape(-1,8).mean(1)
sector_frame=np.stack((np.cos(sector_angle),np.sin(sector_angle)),axis=1)
def free_surface(L):
    # Cross-sections of an inclined circular vessel. Integrate liquid
    # segments along local z, then clip the horizontal surface to both ends.
    local_up=L.rot['Jug'][2]
    c=local_up[2];s=np.linalg.norm(local_up[:2])
    plane=jug_plane(max(0.,L.water-L.bound_ml['Jug']),c,s)
    span=np.linspace(-1.,1.,35)[:,None]
    across=np.linspace(-1.,1.,20)[None,:]
    if s<.02:
        h=plane/c
        rad=.0448-inset(h)
        y=span*rad
        x=across*np.sqrt(np.maximum(0,rad**2-y**2))
        rr=np.hypot(x,y)
        phase=L.travel[0]*4
        z=h-(local_up[0]*x+local_up[1]*y)/c
        z+=.00061*(rr/rad)**18+min(1,L.dose/65)*(.00045*np.sin(rr*570-phase)-.001*np.exp(-rr/.005))
        return np.stack([x,np.broadcast_to(y,x.shape),np.clip(z,.006,.088)],2)
    axis=local_up[:2]/s
    if abs(c)<1.e-6:low,high=.006,.088
    else:
        ends=sorted([(plane-s*.0465)/c,(plane+s*.0465)/c])
        low=max(.006,ends[0]);high=min(.088,ends[1])
    z=low+(high-low)*(.5+.5*span)
    r=.0448-inset(z)
    y=np.clip((plane-c*z)/s,-r,r)
    x=across*np.sqrt(np.maximum(0.,r*r-y*y))
    return np.stack([x*axis[1]+y*axis[0],y*axis[1]-x*axis[0],np.broadcast_to(z,x.shape)],2)
def section(origin,end,radius,phase,s,a,v0):
    # Free jet under gravity. Horizontal momentum is constant. The
    # cross section contracts in proportion to vertical speed.
    org=np.array(origin)
    delta=np.array(end)-org
    v0=max(.01,v0)
    gdz=max(0.,-19.62*delta[2])
    v=np.sqrt(v0*v0+s*gdz)
    t=s*(v0+np.sqrt(v0*v0+gdz))/(v0+v)
    p=org+t*delta
    p[:,2]=org[2]+s[:,0]*delta[2]
    phi=phase-37*t
    w=.074*np.cos(3*a+phi)+.042*np.sin(5*a-phi*.57)+.024*np.cos(2*a+phi*2.3)
    r=radius*np.sqrt(v0/v)*(1+w)
    return p,r
def fluid(origin,end,radius,phase=0,v0=1.):
    # Negative winding around the descending jet gives outward normals.
    a=-np.arange(12)*np.pi/6
    p,r=section(origin,end,radius,phase,np.linspace(0,1,35)[:,None],a,v0)
    # Normalize each polygon's area to the volume flux.
    mean=np.sqrt(np.maximum(1.e-20,3*np.mean(r*np.roll(r,1,axis=1),axis=1)[:,None]/np.pi))
    r*=r.mean(1)[:,None]/mean
    return (p[:,None]+np.stack([r*np.cos(a),r*np.sin(a),r*0],2)).reshape(-1,3)
def airborne_columns(L):
    # Each parcel represents one substep of discharge. Its two boundaries
    # retain the emission point, horizontal velocity, flux and flight time.
    groups={}
    for parcel in L.basin_falling:
        if parcel.rate<=1.e-9:continue
        key=(parcel.name,parcel.branch)
        runs=groups.setdefault(key,[])
        if not runs or parcel.start-runs[-1][-1].start>1.001*H:runs.append([])
        runs[-1].append(parcel)
    surfaces={name:[] for name in ('outlet','pour','overflow')}
    bubbles={name:[] for name in ('outlet','pour')}
    theta=-np.arange(12)*np.pi/6
    for (name,branch),runs in groups.items():
        for parcels in runs:
            knots=[];times=[]
            for p in reversed(parcels):
                for edge in (p.start+H,p.start):
                    age=min(p.duration,max(0.,L.basin_clock-edge))
                    x=p.src[0]+age*p.horizontal[0];y=p.src[1]+age*p.horizontal[1]
                    z=p.src[2]-age*(p.speed+4.905*age)
                    velocity=(*p.horizontal,-p.speed-9.81*age)
                    speed=max(.0001,math.hypot(*velocity))
                    radius=np.sqrt(p.rate*1.e-6/(np.pi*speed))
                    k=np.array([x,y,z,radius,*velocity])
                    if times and abs(age-times[-1])<1.e-10:
                        knots[-1]=(knots[-1]+k)*.5
                    else:
                        times.append(age);knots.append(k)
            if len(times)<2:continue
            knots=np.asarray(knots)
            u=np.linspace(times[0],times[-1],35)
            c=np.column_stack([np.interp(u,times,v) for v in knots.T])
            phase=(L.basin_clock-u)*180.+branch*.81
            w=1+.060*np.cos(3*theta+phase[:,None])+.033*np.sin(5*theta-.57*phase[:,None])
            # Set the polygon area equal to discharge / downward speed.
            w*=np.sqrt(np.pi/(.25*np.sum(w*np.roll(w,1,axis=1),axis=1)))[:,None]
            radius=c[:,3,None]*w
            tangent=c[:,4:]/np.maximum(1.e-9,np.linalg.norm(c[:,4:],axis=1,keepdims=True))
            # Choose one axis for the entire pulse so the section does not
            # twist when its tangent crosses a component threshold.
            seed=np.eye(3)[np.argmin(np.max(abs(tangent),axis=0))]
            side=seed-tangent*(seed*tangent).sum(1)[:,None]
            side/=np.maximum(1.e-9,np.linalg.norm(side,axis=1,keepdims=True))
            across=np.cross(side,tangent)
            rings=c[:,None,:3]+radius[:,:,None]*(np.cos(theta)[:,None]*side[:,None]+np.sin(theta)[:,None]*across[:,None])
            contact=rings[:,:,2]<FLOOR
            if c[-1,2]<=FLOOR+1.e-9:contact[-1]=True
            if contact.any():
                row,col=np.nonzero(contact)
                dt=(FLOOR-rings[row,col,2])/np.minimum(-1.e-6,c[row,6])
                rings[row,col,:2]+=dt[:,None]*c[row,4:6]
                rings[row,col,2]=FLOOR
            surfaces[name].append(cap_jet(rings.reshape(-1,3)))
            if name in bubbles:
                v=np.linspace(times[0],times[-1],48)
                xyz=np.column_stack([np.interp(v,u,col) for col in c.T])
                a=np.arange(48)*2.4+(L.basin_clock-v)*180.
                radial=np.column_stack([np.interp(v,u,col) for col in side.T])*np.cos(a)[:,None]
                radial+=np.column_stack([np.interp(v,u,col) for col in across.T])*np.sin(a)[:,None]
                xyz[:,:3]+=xyz[:,3,None]*radial
                beads=xyz[:,None,:3]+micro*xyz[:,None,3,None]
                beads[:,:,2]=np.maximum(FLOOR,beads[:,:,2])
                bubbles[name].append(beads.reshape(-1,3))
    return surfaces,bubbles

def cap_jet(points):
    # For refractive rays the leading and trailing ends bound the parcel.
    return np.vstack((points,points[:12].mean(0),points[-12:].mean(0)))
rim_ids=np.arange(0,12,2)
rim_fan=np.column_stack((rim_ids,rim_ids+1,(rim_ids+2)%12,np.full(6,420)))
end_fan=rim_fan.copy();end_fan[:,:3]+=34*12;end_fan[:,3]=421
jet_faces=np.vstack((quads(35,12),rim_fan[:,::-1],end_fan))
# Sessile caps on the actual polygonal inner wall. The fitted basal patch
# closes each drop against its substrate and the free surface faces inward.
drop_rings=7
drop_sides=12
drop_tip=drop_rings*drop_sides
drop_edge=np.arange(0,drop_sides,2)
drop_base_faces=np.column_stack((drop_edge,drop_edge+1,(drop_edge+2)%drop_sides,np.full(len(drop_edge),drop_tip+1)))
drop_top_faces=drop_base_faces.copy()
drop_top_faces[:,:3]+=(drop_rings-1)*drop_sides
drop_top_faces[:,3]=drop_tip
drop_faces=np.vstack((quads(drop_rings,drop_sides)[:,::-1],drop_top_faces[:,::-1],drop_base_faces))
drop_tri=np.vstack((drop_faces[:,[0,1,2]],drop_faces[:,[0,2,3]]))
def inner_radius(name,z):
    if name=='Jug':return jug_radius(z)
    return np.interp(z,[.025,.029,.057,.061,.064],[.008,.009,.038,.039,.040])
def cap_points(name,sites,scale):
    a,z,profile=sites
    u,v,w=(profile*scale[:,None,None]).transpose(2,0,1)
    phi=a[:,None]+u/inner_radius(name,z)[:,None]
    h=z[:,None]+v
    step=np.pi/96
    wall=inner_radius(name,h)*(np.cos(step)/np.cos(phi%(2*step)-step))
    radius=wall-w
    return np.stack((radius*np.cos(phi),radius*np.sin(phi),h),2)
def cap_volumes(vertices):
    tri=(vertices-vertices[:,-1:, :])[:,drop_tri]
    a,b,c=tri.transpose(2,0,1,3)
    return np.einsum('ijk,ijk->ij',a,np.cross(b,c)).sum(1)*(1e6/6)
def caps(name,retention):
    rng=np.random.default_rng(622 if name=='Jug' else 316)
    n=85
    angle=rng.uniform(0,2*np.pi,n)
    z=rng.uniform(.012,.049,n) if name=='Jug' else rng.uniform(.033,.053,n)
    theta=rng.uniform(.85,1.43,n)
    size=rng.uniform(.00048,.00134,n)
    stretch=rng.uniform(1.08,1.55,n)
    phase=np.linspace(1,.12,drop_rings)[None,:,None]*theta[:,None,None]
    arc=np.arange(drop_sides)*2*np.pi/drop_sides
    radius=size[:,None,None]/np.sin(theta[:,None,None])
    width=radius*np.sin(phase)
    rise=radius*(np.cos(phase)-np.cos(theta[:,None,None]))
    slope=0. if name=='Jug' else (.038-.009)/(.057-.029)
    metric=math.hypot(1.,slope)
    u=width*np.cos(arc)*(1.-.09*np.sin(arc))/np.sqrt(stretch[:,None,None])
    v=(width*np.sin(arc)*np.sqrt(stretch[:,None,None])-.18*rise)/metric
    w=np.broadcast_to(rise*metric,u.shape)
    profile=np.stack((u,v,w),axis=3).reshape(n,-1,3)
    apex=size*(1.-np.cos(theta))/np.sin(theta)
    tip=np.column_stack((np.zeros(n),-.18*apex/metric,apex*metric))
    profile=np.concatenate((profile,tip[:,None],np.zeros((n,1,3))),axis=1)
    sites=(angle,z,profile)
    volume=cap_volumes(cap_points(name,sites,np.ones(n)))
    if np.any(volume<=0):raise ValueError('Inverted water cap')
    target=volume*(retention/volume.sum())
    scale=np.cbrt(target/volume)
    for _ in range(3):scale*=np.cbrt(target/cap_volumes(cap_points(name,sites,scale)))
    profile*=scale[:,None,None]
    centres=cap_points(name,sites,np.zeros(n))[:,0].copy()
    radii=np.linalg.norm(cap_points(name,sites,np.ones(n))-centres[:,None],axis=2).max(1)
    for i in range(1,n):
        for attempt in range(2000):
            if np.all(np.linalg.norm(centres[:i]-centres[i],axis=1)>radii[:i]+radii[i]+.00025):break
            angle[i]=rng.uniform(0,2*np.pi)
            z[i]=rng.uniform(.012,.049) if name=='Jug' else rng.uniform(.033,.053)
            step=np.pi/96
            r=inner_radius(name,z[i])*np.cos(step)/np.cos(angle[i]%(2*step)-step)
            centres[i]=[r*np.cos(angle[i]),r*np.sin(angle[i]),z[i]]
        else:raise RuntimeError('Could not separate retained droplets on '+name)
    scale=np.ones(n)
    for _ in range(3):scale*=np.cbrt(target/cap_volumes(cap_points(name,sites,scale)))
    profile*=scale[:,None,None]
    return sites,target,centres
drops={name:caps(name,limit) for name,limit in [('Jug',.37),('Funnel',.24)]}
cap_scale=np.linspace(0.,1.,33)
cap_cube_roots={name:np.stack([np.cbrt(np.maximum(0.,cap_volumes(cap_points(name,sites,np.full(len(target),s)))))
                              for s in cap_scale],axis=1) for name,(sites,target,_) in drops.items()}
def wet_caps(name,ml):
    sites,target,_=drops[name]
    table=cap_cube_roots[name];rows=np.arange(len(ml));root=np.cbrt(ml)
    hi=np.clip((table<root[:,None]).sum(1),1,len(cap_scale)-1);lo=hi-1
    mix=np.clip((root-table[rows,lo])/(table[rows,hi]-table[rows,lo]),0.,1.)
    return cap_points(name,sites,cap_scale[lo]+mix*(cap_scale[hi]-cap_scale[lo]))
def author(stage,mesh):
    run=fluid(TIP,(X,Y,FLOOR),.0034)
    overflow=mesh('/World/Overflow',(np.tile(cap_jet(run),(5,1)),repeat(jet_faces,5,422)),'water',True)
    overflow.MakeInvisible()
    for name in [JET,OUT,DUMP]:
        centers=run.reshape(35,12,3).mean(1)[np.linspace(0,34,48).astype(int)]
        mist=mesh(name+'Mist',((centers[:,None]+micro*.0034).reshape(-1,3),repeat(quads(5,6),48,30)),'glint',True)
        mist.MakeInvisible()
    for k,(sites,target,centres) in drops.items():
        vertices=wet_caps(k,target)
        beads=mesh('/World/'+k+'/Form/Beads',(vertices.reshape(-1,3),repeat(drop_faces,len(centres),vertices.shape[1])),'water',True)
        beads.MakeInvisible()
    # Static local envelope/vein meshes keep their ray acceleration data
    # while a single native instancer publishes the 64 measured translations.
    inst=UsdGeom.PointInstancer.Define(stage,PULP)
    targets=[]
    for i in range(len(pieces)):
        path=PULP+'/Fragment'+str(i)
        targets.append(UsdGeom.Xform.Define(stage,path).GetPath())
        meat=('fruit','pith','fruit','juice')[i%4]
        mesh(path+'/Sac',(pieces[i],quads(10,15)),meat)
        index=[];base=0
        for length in (6,5,6):
            index.append(quads(length,5)+base)
            base+=length*5
        mesh(path+'/Veins',(fibres[i],np.vstack(index)),'membrane')
    inst.CreatePrototypesRel().SetTargets(targets)
    inst.CreateProtoIndicesAttr(list(range(len(pieces))))
    inst.CreatePositionsAttr(Vt.Vec3fArray.FromNumpy((seeds()+ORIG['Disk']).astype('f')))
    inst.CreateOrientationsAttr([Gf.Quath(1)]*len(pieces))
    mesh(BRISTLE,(hairs.reshape(-1,3),repeat(quads(6,5),len(hairs),30)),'nylon',True)
    mesh(FILM,(film.reshape(-1,3),quads(36,384,True)),'syrup',True)
    grid=quads(35,20).reshape(34,20,4)[:,:-1].reshape(-1,4)
    # Keep valid local points even when there is no free liquid.
    y,x=np.meshgrid(np.linspace(-.03,.03,35),np.linspace(-.03,.03,20),indexing='ij')
    pool_points=np.stack((x,y,0*x+.006),2).reshape(-1,3)
    mesh(POOL,(pool_points,grid),'waterSurface',True).MakeInvisible()
    for p in [JET,OUT,DUMP]:
        mesh(p,(cap_jet(run),jet_faces),'water',True).MakeInvisible()
    mesh(BOWL,(run,quads(35,12)[:,::-1]),'waterSurface',True).MakeInvisible()
def bubbles():
    t=np.linspace(-np.pi/2,np.pi/2,5);a=np.arange(6)*np.pi/3
    return np.stack([np.outer(np.cos(t),np.cos(a)),np.outer(np.cos(t),np.sin(a)),np.outer(np.sin(t),np.ones_like(a))],2).reshape(-1,3)*[.089,.089,.22]
micro=bubbles()
bubble_faces=repeat(quads(5,6),48,30)
def publish(L):
    if not hasattr(L,'wet_mesh'):
        L.wet_mesh={};L.wet_points={};L.wet_visible={}
    changes=[]
    def write(p,v):
        if p not in L.wet_mesh:L.wet_mesh[p]=UsdGeom.Mesh(L.stage.GetPrimAtPath(p))
        m=L.wet_mesh[p]
        present=v is not None
        if L.wet_visible.get(p)!=present:
            changes.append((m.GetVisibilityAttr(),UsdGeom.Tokens.inherited if present else UsdGeom.Tokens.invisible))
            L.wet_visible[p]=present
        if not present:return
        # A still surface only needs one USD change. Always acquire new
        # camera samples, even when inert material stays at rest.
        v=np.ascontiguousarray(v.reshape(-1,3),dtype='f')
        if p in L.wet_points and np.array_equal(v,L.wet_points[p]):return
        L.wet_points[p]=v
        changes.append((m.GetPointsAttr(),Vt.Vec3fArray.FromNumpy(v)))
    def parts(path,components,faces,original):
        if not components:
            write(path,None)
            return
        count=len(components)
        write(path,np.concatenate(components) if count>1 else components[0])
        if not hasattr(L,'wet_parts'):L.wet_parts={}
        if L.wet_parts.get(path,original)==count:return
        indices=repeat(faces,count,len(components[0])).astype(np.int32).ravel()
        mesh=L.wet_mesh[path]
        changes.append((mesh.GetFaceVertexIndicesAttr(),Vt.IntArray.FromNumpy(indices)))
        changes.append((mesh.GetFaceVertexCountsAttr(),Vt.IntArray.FromNumpy(np.full(len(indices)//4,4,'i4'))))
        L.wet_parts[path]=count
    if not hasattr(L,'pulp_inst'):
        L.pulp_inst=UsdGeom.PointInstancer.Get(L.stage,PULP)
        L.pulp_pos=None
        L.pulp_ori=None
    xyz=np.ascontiguousarray(L.xyz,dtype='f')
    if L.pulp_pos is None or not np.array_equal(xyz,L.pulp_pos):
        changes.append((L.pulp_inst.GetPositionsAttr(),Vt.Vec3fArray.FromNumpy(xyz)))
        L.pulp_pos=xyz.copy()
    # Attached material follows the screen in all three axes. On a free
    # fragment the contact model tracks a centre and a level settling face.
    q=Gf.Matrix3d(L.rot['Disk'].T.tolist()).ExtractRotation().GetQuat()
    ori=np.zeros((len(xyz),4),dtype=np.float16);ori[:,3]=1
    ori[L.free==0]=[*q.GetImaginary(),q.GetReal()]
    if L.pulp_ori is None or not np.array_equal(ori,L.pulp_ori):
        changes.append((L.pulp_inst.GetOrientationsAttr(),Vt.QuathArray.FromNumpy(ori)))
        L.pulp_ori=ori
    if L.press>0 or L.was:
        h=hairs.copy();u=np.linspace(0,1,6)[None,:,None]**2
        diff=h[:, -1,:, :2]+(L.pos['Brush']-L.pos['Disk'])[:2]
        b=np.clip(.046-np.linalg.norm(diff,axis=2),0,.003)/.003
        h[:,:,:,2]+=u*L.press*b[:,None]
        h[:,:,:,1]-=u*L.press*1.2*b[:,None]*np.tanh(L.vel['Brush'][1]*18)
        write(BRISTLE,h)
    L.was=L.press>0
    if L.soil!=getattr(L,'film_g',None):
        write(FILM,coating(L.soil,L.wall_g/sector_mass_g) if L.soil>0 else None)
        L.film_g=L.soil
    seg=L.streams[0]
    mist=None
    if seg:
        org,end,rad=seg
        speed=L.inflight[-1][1] if L.inflight else L.q*1.e-6/(np.pi*rad**2)
        phase=L.travel[0]*2*np.pi
        write(JET,cap_jet(fluid(*seg,phase,speed)))
        fraction=(np.arange(48)*.618+L.travel[0])%1
        a=np.arange(48)*2.4+.34*np.sin(fraction*9)
        center,r=section(*seg,phase,fraction[:,None],a[:,None],speed)
        center[:,:2]+=np.stack([np.cos(a),np.sin(a)],1)*r
        mist=center[:,None]+micro*r[:,None]
    else:write(JET,None)
    write(JET+'Mist',mist)
    surfaces,bubbles=airborne_columns(L)
    for name,path in [('outlet',OUT),('pour',DUMP),('overflow','/World/Overflow')]:
        parts(path,surfaces[name],jet_faces,5 if name=='overflow' else 1)
        if name in bubbles:parts(path+'Mist',bubbles[name],bubble_faces,1)
    for k in ('Jug','Funnel'):
        path='/World/'+k+'/Form/Beads'
        if L.bound_ml[k]>0:
            if not hasattr(L,'published_caps'):L.published_caps={}
            if k not in L.published_caps or not np.array_equal(L.cap_ml[k],L.published_caps[k]):
                write(path,wet_caps(k,L.cap_ml[k]))
                L.published_caps[k]=L.cap_ml[k].copy()
        else:write(path,None)
    if L.cone>L.bound_ml['Funnel']+.001:
        height,radius=level(L.cone,L.gap<.002,L.bound_ml['Funnel'])
        a=np.arange(12)*np.pi/6;r=np.linspace(.00001,radius,35)[:,None]
        ripple=.00039*np.sin(3*a+L.travel[0]*2.4)*r/radius*min(1,L.inlet/70)
        write(BOWL,np.stack([r*np.cos(a),r*np.sin(a),height+ripple],2))
    else:write(BOWL,None)
    write(POOL,free_surface(L) if L.water>L.bound_ml['Jug']+.001 else None)
    # Resolve every prim and attribute before the block. Render one coherent
    # change notice for all material positions and occupancies at this exposure.
    with Sdf.ChangeBlock():
        for attr,value in changes:
            attr.Set(value)
