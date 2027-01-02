"""Size the free surface in the cup frame and reconstruct the falling sheet.
Coordinates in metres. Stock, lip flow and packet velocities come from flow.py.
"""
import numpy as np
from linecontact import lib
from ctypes import c_void_p,c_double
lib.fill_level.argtypes=[c_void_p,c_void_p]+[c_double]*4
lib.fill_level.restype=c_double
from scipy.spatial import ConvexHull
from recipe import DOSES
from shapes import lathe, tube, rings
from flow import vessel_data

GRAMS, R, DENSITY = DOSES['water']
H = vessel_data('water')['height']
BOTTOM = .003
INNER = .93*R
N = 96
A = np.arange(N)*(2*np.pi/N)
XY = INNER*np.c_[np.cos(A),np.sin(A)]
CAGE = np.vstack([np.c_[XY,np.full(N,z)] for z in (BOTTOM,H)])
U = np.r_[np.arange(2*N),np.arange(N)]
V = np.r_[np.roll(np.arange(N),-1),N+np.roll(np.arange(N),-1),N+np.arange(N)]
TINT = [.61,.83,.87]

def jug():
    # Rolled, clear lip. Straight internal wall matches the charge section.
    pairs=[(.00001,0.),(.043,0.),(.048,.001),(.049,.003),(.049,H-.003),
           (.050,H-.0014),(.050,H),(.049,H+.00045),(.0475,H+.00035),
           (INNER+.00006,H),(INNER+.00006,BOTTOM),(.00001,BOTTOM)]
    return lathe(pairs,[[.74,.92,.95]]*len(pairs),N)

def handle():
    a=np.linspace(0.,np.pi,38)
    path=np.c_[-.047-.033*np.sin(a),np.zeros(len(a)),.50*H+.33*H*np.cos(a)]
    return tube(path,.0056,[.66,.86,.88],20)

def charge(grams,rot):
    # Intersect a horizontal half-space with the *interior* polyhedron.
    # Solve for its offset by enclosed volume. This also works beyond 90 deg.
    if grams<=0:return None
    n=rot.inv().apply([0.,0.,1.])
    z=CAGE@n
    left,right=z.min(),z.max()
    target=grams*1.e-6/DENSITY
    rounds=24
    if abs(n[2])>1e-5:
        assert N==96 and XY.flags.c_contiguous and z.flags.c_contiguous
        left=right=lib.fill_level(XY.ctypes.data,z.ctypes.data,left,right,target,n[2])
        rounds=1
    for _ in range(rounds):
        mid=.5*(left+right)
        below=z<mid
        ii=below[U]!=below[V]
        i,j=U[ii],V[ii]
        s=(mid-z[i])/(z[j]-z[i])
        edge=CAGE[i]+(CAGE[j]-CAGE[i])*s[:,None]
        p=np.vstack([CAGE[below],edge])
        hull=ConvexHull(p)
        if hull.volume<target:left=mid
        else:right=mid
    f=hull.simplices.copy()
    rev=np.einsum('ij,ij->i',np.cross(p[f[:,1]]-p[f[:,0]],p[f[:,2]]-p[f[:,0]]),hull.equations[:,:3])<0
    f[rev]=f[rev,::-1]
    return p,f,dict(retained_g=grams,mesh_ml=hull.volume*1.e6,
            level_local_m=mid,level_span_mm=float(np.ptp(edge@n)*1000),
            max_radius_mm=float(np.linalg.norm(p[:,:2],axis=1).max()*1000),
            rim_head_m=float(mid-z[N:].min()),mouth_wet=bool(below[N:].any()))

def sheet(k,fill=None):
    # The packet centres sample a continuous ribbon. Use the same moving
    # downhill rim as the emitter, including tool rotation about its axis.
    packets=[a for a in reversed(k.air) if a[0]=='water']
    if not packets:return None
    path=np.array([a[2] for a in packets])
    dv=np.array([a[1]/DENSITY*1.e-6 for a in packets])
    speed=np.array([np.linalg.norm(a[3]) for a in packets])
    i=k.ti['Cup_water']
    axis=k.tools.rot[i].apply([0.,0.,1.])
    down=np.array([0.,0.,-1.])+axis[2]*axis
    down/=max(1.e-10,np.linalg.norm(down))
    lip=k.tools.xyz[i]+axis*H+R*down
    side=np.cross(axis,down)
    attached=k.stock['water']>0 and k.outflow_g[-1]>0.
    # Infer swept area from Q/v. Use the moving origin near the rim.
    moving=k.tools.vel[i]+np.cross(k.tools.spin[i],lip-k.tools.xyz[i])
    speed=np.maximum(.19,speed)
    if attached:
        speed[0]=max(.19,np.linalg.norm(packets[0][3]-moving))
    radii=np.sqrt(dv/(.0125*np.pi*speed))
    landing=next((q for q in reversed(k.jet_log) if q['lot']=='water' and 'hit_m' in q),None)
    landed=landing is not None and k.t-landing['s']<=.026
    if attached:
        path=np.vstack([lip,path])
        radii=np.r_[radii[0],radii]
    else:
        path=np.vstack([path[0]-packets[0][3]*.005,path])
        radii=np.r_[.12*radii[0],radii]
    if landed:
        # Meet the deforming free surface at the wet footprint. The
        # previous impact is a boundary sample, never another packet.
        contact=np.r_[landing['hit_m'][:2],k.pan.level+min(0.,k.pan.impact_h)-.0006]
        path=np.vstack([path,contact])
        radii=np.r_[radii,1.06*radii[-1]]
    else:
        path=np.vstack([path,path[-1]+packets[-1][3]*.006])
        radii=np.r_[radii,.12*radii[-1]]
    # Smooth substep jitter, leaving both measured boundaries exact.
    path[1:-1]=.25*path[:-2]+.5*path[1:-1]+.25*path[2:]
    radii[1:-1]=.25*radii[:-2]+.5*radii[1:-1]+.25*radii[2:]
    travel=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
    bend=np.exp(-travel/.025) if attached else np.zeros(len(path))
    width=np.minimum(radii*(1.12+1.14*bend),.043)
    if attached:
        if fill is None:fill=charge(k.stock['water'],k.tools.rot[i])[-1]
        wet_depth=max(.0001,fill['rim_head_m']/max(1.e-8,np.linalg.norm(axis[:2])))
        chord=np.sqrt(INNER**2-max(0.,INNER-wet_depth)**2)
        width[0]=min(width[0],chord*.94)
    thick=radii*radii/width
    # A broad crescent at the lip contracts in flight. The arc conforms
    # to the wet rim and turns outside the glass before falling freely.
    tangent=np.gradient(path,axis=0)
    tangent/=np.maximum(1.e-10,np.linalg.norm(tangent,axis=1,keepdims=True))
    outward=np.cross(tangent,side)
    outward/=np.maximum(1.e-10,np.linalg.norm(outward,axis=1,keepdims=True))
    cross=np.cross(outward,tangent)
    a=np.arange(40)*np.pi/20.
    y=width[:,None]*np.cos(a)
    depth=thick[:,None]*np.sin(a)
    arc=np.sqrt(R*R-y*y)-R
    rings_xyz=(path[:,None]+y[...,None]*cross[:,None]+depth[...,None]*outward[:,None]+
               bend[:,None,None]*(arc[...,None]*down+thick[:,None,None]*outward[:,None]))
    if attached:
        # Follow the wet chord from the open mouth around the rolled edge.
        # The innermost section lies on the actual clipped charge. Turn the
        # sheet outwards before it descends past the glass.
        yy=y[0,:,None]
        inner=np.sqrt(INNER**2-yy*yy)
        inlet_thick=np.minimum(2*thick[0],np.maximum(0.,wet_depth-INNER+inner))
        inlet=k.tools.xyz[i]+axis*H+yy*side+(inner-inlet_thick*.5*(1.-np.sin(a[:,None])))*down
        rings_xyz[0]=lip+yy*side+arc[0,:,None]*down+(.0005+depth[0,:,None]+thick[0])*axis
        turn=(inlet+rings_xyz[0])*.5+axis*(.001+.28*thick[0]*(1+np.sin(a[:,None])))
        rings_xyz=np.concatenate([inlet[None],turn[None],rings_xyz])
    points,faces,_=rings(rings_xyz,TINT)
    return points,faces,dict(packets=len(packets),air_g=float(dv.sum()*1.e6),
        attached=bool(attached),lip_m=lip.tolist(),landing=bool(landed),
        path_m=path.tolist(),width_mm=(2000*width).tolist(),
        thickness_mm=(2000*thick).tolist(),pan_level_m=k.pan.level)
