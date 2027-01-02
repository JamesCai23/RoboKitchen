"""Geometry of the moving menisci, lip, free jet and initial impact patch."""
from functools import lru_cache
import numpy as np
from .model import DOSES, SPOON, HOB, AMBIENT, Z, stock
from .liquid import WET, RHO, RAD, BASE, RIM, SEAL, FLOOR, Y, W, lip
from .physics import rotate_x

COLOR={0:(.60,.77,.83),1:(.76,.42,.037),2:(.79,.69,.49),3:(.70,.295,.046),5:(.070,.009,.002)}
PHI=np.arange(64)*np.pi/32
UV=np.c_[np.cos(PHI),np.sin(PHI)]

def lathe(profile):
    return np.vstack([np.c_[r*UV,np.full(len(UV),z)] for r,z in profile])

def make(art):
    from .geometry import grid_faces, ROOTPATH
    # The elastomer intake disk seats against an annular step during lift.
    profile=[(.013,0),(.0186,0),(SEAL,.00048),(SEAL,.0011),(.019,.0017),
             (.0192,.0204),(.0191,.0209),(.0187,RIM),(.01836,.02082),
             (RAD,.0205),(RAD,.0023),(.0179,.0016),(.017,BASE),(.013,BASE),(.013,0)]
    art.mesh('spoon/cup',lathe(profile),grid_faces(len(profile),64,True),'steel')
    art.rod('spoon/shank',[0,.0185,.019],[.008,.129,.036],.0031,'steel')
    # Variable topology is confined to the native liquid meshes.
    for i in WET:
        key='cup_'+DOSES[i]
        profile=[(.00001,0),(.0203,0),(.021,.0006),(.0212,.019),(.021,.0196),
                 (.0202,.0199),(.0197,.0195),(SEAL,.0184),(SEAL,FLOOR),(.00001,FLOOR)]
        art.mesh(key,lathe(profile)+stock(i),grid_faces(len(profile),64,True),'glass')
        art.lookup[ROOTPATH+'/'+key]=AMBIENT
    for key in ['spoon/inlet','spoon/fill','jet']+['stock_'+DOSES[i] for i in WET]+['impact_'+DOSES[i] for i in WET if i]:
        art.mesh(key,np.zeros((3,3)),[[0,1,2]],'silicone' if key=='spoon/inlet' else 'seasoning',
                 np.zeros((3,3)) if key!='spoon/inlet' else None)

@lru_cache(maxsize=48)
def topology(rows,cols,closed):
    from pxr import Vt
    # Same ordered quads, including the seam only on closed rings.
    p=np.arange(rows*cols,dtype=np.int32).reshape(rows,cols)
    a=p[:-1];b=np.roll(a,-1,axis=1)
    if not closed:a,b=a[:,:-1],b[:,:-1]
    faces=np.stack((a,b,b+cols,a+cols),axis=-1)
    return (Vt.IntArray.FromNumpy(np.full(a.size,4,np.int32)),
            Vt.IntArray.FromNumpy(faces.ravel()))

@lru_cache(maxsize=64)
def tint(i,n):
    from .geometry import vf
    return vf(np.tile(COLOR[i],(n,1)))

def show(art,key,points=None,i=0,C=AMBIENT,closed=True):
    from .geometry import ROOTPATH
    obj=art.obj[key]
    path=ROOTPATH+'/'+key
    art.fields.pop(path,None)
    art.visible(key,points is not None)
    if points is None:return
    rows,cols=points.shape[:2]
    flat=points.reshape(-1,3)
    art.vectors(key,obj.GetPointsAttr(),flat)
    shape=rows,cols,closed
    if art.deformation.get(key)!=shape:
        art.deformation[key]=shape
        counts,indices=topology(*shape)
        obj.GetFaceVertexCountsAttr().Set(counts)
        obj.GetFaceVertexIndicesAttr().Set(indices)
    if key!='spoon/inlet' and art.deformation.get(('color',key))!=(i,len(flat)):
        art.deformation['color',key]=(i,len(flat))
        obj.GetDisplayColorPrimvar().Set(tint(i,len(flat)))
    if np.ndim(C):
        # rings and temperature samples are newly allocated for this flight
        sample=np.repeat(C,cols)
        flat.flags.writeable=sample.flags.writeable=False
        art.fields[path]=(flat,sample)
    else:art.lookup[path]=float(C)

RING=np.linspace(.0001,1.,25)[:,None]
WAVES=.044*np.sin(3*PHI+.3)+.028*np.cos(5*PHI)+.013*np.sin(8*PHI+1)
def disk(center,radius,thickness,phase=0.,ripples=0.):
    r=RING
    s=r*radius*(1+ripples*WAVES)
    z=thickness*(1+.035*r**6+ripples*(.13*np.sin(15*r-phase)*(1-r)**.65-.76*r**15))
    return center+np.stack([s*UV[:,0],s*UV[:,1],np.broadcast_to(z,s.shape)],axis=2)

def fill(ml,theta):
    # A liquid segment in the moving cup, clipped against both the base
    # and open end. Solve the plane height from the remaining volume.
    s,c=np.sin(theta),np.cos(theta)
    low,high=-.05,.05
    for _ in range(26):
        level=(low+high)/2
        depth=np.clip((level-s*Y-min(BASE*c,RIM*c))/max(abs(c),1.e-8),0,RIM-BASE)
        if W@depth<ml*1.e-6:low=level
        else:high=level
    top=min(RAD,(level-min(BASE*c,RIM*c))/max(1.e-8,s))
    y=np.linspace(-RAD+.000001,max(-RAD+.000002,top-.000001),56)[:,None]
    u=np.linspace(-1,1,42)[None,:]
    x=u*np.sqrt(np.maximum(0.,RAD**2-y*y))
    d=np.clip((level-s*y-min(BASE*c,RIM*c))/max(abs(c),1.e-8),0,RIM-BASE)
    edge=np.sqrt((x*x+y*y)/RAD**2)**14
    z=BASE+d if c>=0 else np.where(d>0,RIM,BASE)
    z=np.minimum(RIM,z+.00023*edge)
    return np.stack([x,np.broadcast_to(y,x.shape),z],2)

def jet(art):
    k=art.k
    L=k.liquid
    if not L.flight:
        show(art,'jet')
        return
    parcels=L.flight[::-1]
    i=parcels[0]['i']
    # Material order along the stream, with a free tail after the valve empties.
    p=np.array([a['x'] for a in parcels])
    temp=np.array([a['C'] for a in parcels])
    volume=np.array([a['g']*1.e-6/RHO[i] for a in parcels])
    if k.flow>0 and k.spoon_g>0:
        head=k.p[SPOON]+lip(k.spoon_tilt)
    else:head=p[0]-.0021*parcels[0]['v']
    tail=p[-1]+.0021*parcels[-1]['v']
    if L.contacts:
        tail=np.array(L.contacts[-1]['xyz_m'])
        tail[2]=min(p[-1,2]-.000005,L.level(k,i))
    xyz=np.vstack([head,p,tail])
    lengths=np.maximum(1.e-6,np.linalg.norm(np.diff(xyz,axis=0),axis=1))
    # A dL = dm/rho. Smooth the cross-sectional area over adjacent parcels.
    area=2*volume/np.maximum(.0003,lengths[:-1]+lengths[1:])
    area=np.convolve(np.pad(area,1,mode='edge'),[.2,.6,.2],mode='valid')
    radius=np.sqrt(area/np.pi)
    r=np.r_[radius[0]*(1.04 if k.flow>0 else .025),radius,radius[-1]*(1.32 if L.contacts else .035)]
    r*=np.sqrt(volume.sum()/(np.pi*np.sum(lengths*(r[:-1]**2+r[:-1]*r[1:]+r[1:]**2)/3)))
    tangent=np.gradient(xyz,axis=0)
    tangent/=np.maximum(1.e-9,np.linalg.norm(tangent,axis=1,keepdims=True))
    side=np.cross(tangent,[1.,0,0])
    side/=np.maximum(1.e-9,np.linalg.norm(side,axis=1,keepdims=True))
    across=np.cross(tangent,side)
    phi=PHI[::2][None,:,None]
    rings=xyz[:,None,:]+r[:,None,None]*(np.cos(phi)*side[:,None,:]+np.sin(phi)*across[:,None,:])
    show(art,'jet',rings,i,np.r_[temp[0],temp,temp[-1]])
    normals=np.cross(np.roll(rings,-1,axis=1)-np.roll(rings,1,axis=1),np.gradient(rings,axis=0))
    normals/=np.maximum(1.e-12,np.linalg.norm(normals,axis=2,keepdims=True))
    art.vectors('jet_normals',art.obj['jet'].GetNormalsAttr(),normals.reshape(-1,3))
    if not art.deformation.get('jet_vertex_normals'):
        art.obj['jet'].SetNormalsInterpolation('vertex')
        art.deformation['jet_vertex_normals']=True

def draw(art):
    k=art.k
    L=k.liquid
    i=L.i
    lift=min(.0025,L.press*.058)
    seat=[(.00001,BASE),(.004,BASE),(.009,BASE+lift*.6),(.0132,BASE+lift),(.0132,.00055+lift),(.00001,.00055)]
    if art.deformation.get('inlet_lift')!=lift:
        art.deformation['inlet_lift']=lift
        show(art,'spoon/inlet',lathe(seat).reshape(-1,64,3))
    for j in WET:
        head=L.depth(k,j)
        if art.deformation.get(('depth',j))!=head:
            art.deformation['depth',j]=head
            show(art,'stock_'+DOSES[j],disk(stock(j)+Z*FLOOR,SEAL,head) if head>1.e-7 else None,j)
        if j==0:continue
        patch=None
        if L.pool_g[j]>.0001:
            origin=np.r_[L.xy[j],L.level(k,j)-L.thickness(j)+.00009]
            patch=disk(origin,L.radius[j],L.thickness(j),L.time*59,1.)
        show(art,'impact_'+DOSES[j],patch,j,L.pool_C[j])
    if i is not None and k.action.name==DOSES[i] and k.spoon_g>.00001:
        state=(i,k.spoon_g,k.spoon_tilt)
        if art.deformation.get('fill_state')!=state:
            art.deformation['fill_state']=state
            show(art,'spoon/fill',fill(k.spoon_g/RHO[i],k.spoon_tilt),i,closed=False)
    else:
        # A hidden fill retains its shape and colour. Resolve when visible.
        art.deformation.pop('fill_state',None)
        show(art,'spoon/fill')
    jet(art)
