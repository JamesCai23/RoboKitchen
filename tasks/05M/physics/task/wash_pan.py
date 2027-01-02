"""Gravity return below the lower rack, with an open slot in the formed tub."""
import numpy as np
from .spec import ROOM, H

X_MIN, X_MAX = -.711, -.1385
Y_MIN, Y_MAX = -.353, .057
CENTER = -.461
HALF_SLOT = .015
LIP = .123
RECEIVER = .110
SLOPE = .086
PAN_NAMES = ('WashReturnLeft', 'WashReturnRight')
THROAT_NAMES = ('WashThroatLeft', 'WashThroatRight', 'WashThroatHeader')


def height(x):
    return LIP + SLOPE * (np.abs(x - CENTER) - HALF_SLOT)


def install(stage, steel):
    from pxr import UsdGeom, UsdPhysics
    from .scene import bind
    def folded_sheet(name,first,last):
        # Orient a closed folded sheet from its actual world-space vertices.
        n=len(first);points=np.array([*first,*last],dtype=float)
        faces=[list(range(n)),list(range(2*n-1,n-1,-1))]
        for i in range(n):
            j=(i+1)%n;faces.append([i,i+n,j+n,j])
        volume=0.
        for face in faces:
            v=points[face];volume+=np.einsum('ij,j->',np.cross(v[1:-1],v[2:]),v[0])/6.
        if volume<0:faces=[f[::-1] for f in faces]
        mesh=UsdGeom.Mesh.Define(stage,'/World/'+name)
        mesh.CreatePointsAttr(points.tolist());mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
        mesh.CreateFaceVertexIndicesAttr([k for face in faces for k in face])
        mesh.CreateSubdivisionSchemeAttr('none');bind(mesh,steel);UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())

    # The supplied side and top liners stop at x=-.209 m. The closed door's
    # inner return is at x=-.1385 m. Continue the formed tub to that return.
    # The small draw at its mouth ends in an outward folded hem.
    section=[(-.2100,.00030),(-.2090,0.),(-.1460,0.),(-.1420,.00025),
             (-.1390,.00075),(-.13885,.0034),(-.14005,.0034),(-.14016,.00176),
             (-.1422,.00144),(-.1460,.0012),(-.2090,.0012),(-.2100,.00150)]
    for name,side,direction in zip(THROAT_NAMES[:2],(Y_MIN,Y_MAX),(-1.,1.)):
        xy=[(x,side+direction*offset) for x,offset in section]
        folded_sheet(name,[(x,y,.099) for x,y in xy],[(x,y,.7847) for x,y in xy])
    xz=[(x,.7835+offset) for x,offset in section]
    folded_sheet(THROAT_NAMES[2],[(x,Y_MIN-.0012,z) for x,z in xz],
                 [(x,Y_MAX+.0012,z) for x,z in xz])

    def pressing(name, section):
        n = len(section)
        points = [(x, y, z) for y in (Y_MIN, Y_MAX) for x, z in section]
        faces = [list(range(n)), list(range(2*n-1, n-1, -1))]
        for i in range(n):
            j = (i+1) % n
            faces.append([i, i+n, j+n, j])
        mesh = UsdGeom.Mesh.Define(stage, '/World/'+name)
        mesh.CreatePointsAttr(points)
        mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
        mesh.CreateFaceVertexIndicesAttr([k for f in faces for k in f])
        mesh.CreateSubdivisionSchemeAttr('none')
        bind(mesh, steel)
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    for name, outer, lip in zip(PAN_NAMES, (X_MIN,X_MAX), (CENTER-HALF_SLOT,CENTER+HALF_SLOT)):
        # The stainless sheet is folded down at the slot, above the cabinet floor.
        direction = np.sign(outer-lip)
        section = [(outer,height(outer)),(lip,LIP),(lip,LIP-.007),
                   (lip+.0012*direction,LIP-.007),(lip+.0012*direction,LIP-.0012),
                   (outer,height(outer)-.0012)]
        area = sum(x*z1-x1*z for (x,z),(x1,z1) in zip(section,section[1:]+section[:1]))
        pressing(name, section if area>0 else section[::-1])
    # The pickup well remains below the open slot. Fluid joins the lumped
    # pumped volume at the measured receiver section above its bottom.
    left, right = CENTER-HALF_SLOT, CENTER+HALF_SLOT
    for name,a,b,z0,z1 in [('Base',left-.0012,right+.0012,.0990,.1002),
                            ('Left',left-.0012,left,.1002,LIP-.007),
                            ('Right',right,right+.0012,.1002,LIP-.007)]:
        pressing('WashSump/'+name,[(a,z0),(b,z0),(b,z1),(a,z1)])


class ReturnPan:
    def __init__(self):
        self.degrees = np.full(2,ROOM)
        widths = np.array([CENTER-HALF_SLOT-X_MIN,X_MAX-CENTER-HALF_SLOT])
        self.capacity = widths*(Y_MAX-Y_MIN)*np.hypot(1.,SLOPE)*.0012*7850.*495.

    def advance(self,L,P,dt):
        ids = np.flatnonzero((P.ml>0) & (P.pan_time>=0))
        if not len(ids):return
        time=np.minimum(dt,P.pan_time[ids]);P.pan_time[ids]=H
        side=(P.pt[ids,0]>CENTER).astype(int);sign=2*side-1
        acceleration=-sign*9.81*SLOPE/(1.+SLOPE*SLOPE)
        old=P.pt[ids].copy()
        P.v[ids,0]=(P.v[ids,0]+time*acceleration)/(1.+1.4*time)
        P.v[ids,1]/=1.+1.4*time
        P.pt[ids,:2]+=time[:,None]*P.v[ids,:2]
        for axis,lo,hi in [(0,X_MIN,X_MAX),(1,Y_MIN,Y_MAX)]:
            outside=(P.pt[ids,axis]<lo)|(P.pt[ids,axis]>hi)
            P.v[ids[outside],axis]*=-.08
            P.pt[ids,axis]=np.clip(P.pt[ids,axis],lo,hi)
        P.pt[ids,2]=height(P.pt[ids,0]);P.v[ids,2]=sign*SLOPE*P.v[ids,0]
        heat_capacity=P.ml[ids]*4.18
        from .sink import steel_lens
        radius,_=steel_lens(P.ml[ids])
        area=np.pi*radius**2
        coupling=280.*area*time
        total=np.bincount(side,weights=coupling,minlength=2)
        heat=(P.C[ids]-self.degrees[side])*coupling/(1.+coupling/heat_capacity+total[side]/self.capacity[side])
        P.C[ids]-=heat/heat_capacity
        self.degrees+=np.bincount(side,weights=heat,minlength=2)/self.capacity
        self.degrees+=(ROOM-self.degrees)*(-np.expm1(-H/260.))
        lip=CENTER+sign*HALF_SLOT
        crossing=sign*(P.pt[ids,0]-lip)<=0.
        for j in np.flatnonzero(crossing):
            i=ids[j];dx=P.pt[i,0]-old[j,0]
            fraction=float(np.clip((lip[j]-old[j,0])/dx,0.,1.)) if dx else 0.
            origin=old[j]+fraction*(P.pt[i]-old[j]);origin[0]=lip[j];origin[2]=LIP
            P.pan_time[i]=-1.
            P.events.append(('pan_lip',int(P.serial[i]),origin.tolist(),float(P.ml[i])))
            # Track the remaining descent through the finite pickup section in
            # this substep, including a possible contact against its sidewall.
            # Supported lenses store their footprint on steel. On leaving the
            # lip the free element starts at the centroid of that same volume.
            _,depth=steel_lens(P.ml[i])
            P.pt[i]=origin;P.pt[i,2]+=float(depth)/3.
            P.leaving_pan[i]=True
            P.fly(L,i,(1.-fraction)*time[j])

        supported=np.flatnonzero((P.ml>0)&(P.pan_time>=0))
        if len(supported)<2:return
        from scipy.spatial import cKDTree
        xy=P.pt[supported,:2];radius,_=steel_lens(P.ml[supported])
        pairs=cKDTree(xy).query_pairs(2*radius.max(),output_type='ndarray')
        if not len(pairs):return
        a,b=pairs.T
        contact=(np.linalg.norm(xy[a]-xy[b],axis=1)<=radius[a]+radius[b])
        contact&=(xy[a,0]<CENTER)==(xy[b,0]<CENTER)
        parent=np.arange(len(supported))
        def root(j):
            while parent[j]!=j:
                parent[j]=parent[parent[j]];j=parent[j]
            return j
        for a,b in pairs[contact]:
            first,second=root(a),root(b)
            if first==second:continue
            parent[second]=first
            i,j=supported[[first,second]];mi,mj=P.ml[[i,j]];ml=mi+mj
            P.pt[i]+=(mj/ml)*(P.pt[j]-P.pt[i]);P.v[i]+=(mj/ml)*(P.v[j]-P.v[i])
            P.C[i]+=(mj/ml)*(P.C[j]-P.C[i]);P.dishes[i]|=P.dishes[j]
            P.events.append(('pan_merge',int(P.serial[i]),int(P.serial[j]),float(mi),float(mj)))
            P.ml[i]=ml;P.ml[j]=0.;P.pan_time[j]=-1.
