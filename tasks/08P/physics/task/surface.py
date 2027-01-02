"""One cut field per paired cross-section in material coordinates, metres.

Triangles for the wet surfaces are clipped against the measured, irreversible
edge sweep. The uncut rind is welded in world space even when the solver has
a small joint residual. Nothing here writes a rigid pose or a physics proxy.
"""
import numpy as np
from pxr import Vt
from .contact import EDGE, SLOPE, WIDTH, RAIL, SPAN

N=96
def topology():
    i=np.arange(32*N)
    neighbor=i-i%N+(i+1)%N
    return np.vstack((np.c_[i,i+N,neighbor+N],np.c_[i,neighbor+N,neighbor])).astype(np.int32)

TRI=np.ascontiguousarray(topology(),np.int32)
RIM=np.arange(32*N,33*N)
NEXT=np.roll(RIM,-1)

def prepare(b):
    p=b.a.faces[1]
    b.sweep=np.full(len(p),-np.inf)
    b.plane=np.zeros(len(p))
    b.blade=None
    b.free_radius=max(float(np.linalg.norm(a,axis=1).max()) for a in (b.a.faces[1],b.b.faces[0]))
    b.rest_written=False
    b.area=0.
    b.depth=0.
    b.remaining=float(np.ptp(p[:,2]))
    # Reference area in the cutting plane, excluding extra area due to relief.
    u,v,w=p[TRI,1:].transpose(1,0,2)
    v=v-u;w=w-u
    b.weights=.5*np.abs(v[:,0]*w[:,1]-v[:,1]*w[:,0])
    b.total=float(b.weights.sum())
    b.last_gap=0.
    b.partial=False

def measure(b,score):
    from .inline_contact import covered
    # Once every sample has actually crossed, the covered domain is the
    # entire reference triangulation. Use its original reduction order.
    if np.min(score)>=0:return b.total
    return min(b.total,covered(TRI,score,b.weights))

def reference_area(b,score):
    # Exact positive area of the piecewise-linear signed field. For mixed
    # triangles the two ratios locate the intersections on incident edges.
    s=score[TRI]
    plus=s>=0
    count=plus.sum(axis=1)
    area=b.weights[count==3].sum()
    for n in (1,2):
        mask=count==n
        if not np.any(mask):continue
        ds=s[mask]
        lone=plus[mask] if n==1 else ~plus[mask]
        a=ds[lone]
        x,y=ds[~lone].reshape(-1,2).T
        part=(a/(a-x))*(a/(a-y))
        area+=np.dot(b.weights[mask],part if n==1 else 1-part)
    return min(b.total,float(area))

def intersections(d,i,j):
    return (d[i]/(d[i]-d[j]))[:,None]

def mixed_edges(d):
    """Original skin segments crossed by the edge, in circular order."""
    mask=(d[RIM]>=0)!=(d[NEXT]>=0)
    return RIM[mask],NEXT[mask]

def clipped(d):
    from .inline_contact import clipped as clip
    return clip(TRI,d)

def reference_clipped(d):
    pos=d>=0
    inside=pos[TRI]
    count=inside.sum(axis=1)
    f=TRI[count==3]
    # Reuse inserted boundary vertices on adjacent triangles.
    edges={};extra=[]
    for i,j,k in TRI[(count>0)&(count<3)]:
        poly=[]
        for a,b in ((i,j),(j,k),(k,i)):
            if pos[a]:poly.append(a)
            if pos[a]!=pos[b]:
                key=(min(a,b),max(a,b))
                if key not in edges:edges[key]=len(d)+len(edges)
                poly.append(edges[key])
        extra.append(poly[:3])
        if len(poly)==4:extra.append([poly[0],poly[2],poly[3]])
    if extra:f=np.vstack((f,np.asarray(extra,np.int32)))
    ij=np.asarray(list(edges),dtype=np.int32).reshape(-1,2)
    return f,ij[:,0],ij[:,1]

def v3(x):
    return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(x,np.float32))

def faces(mesh,idx,counts,commit):
    commit(mesh.GetFaceVertexIndicesAttr(),Vt.IntArray.FromNumpy(np.ascontiguousarray(idx,np.int32).ravel()))
    commit(mesh.GetFaceVertexCountsAttr(),Vt.IntArray.FromNumpy(np.ascontiguousarray(counts,np.int32)))

def profile(k,b):
    """Surface positions of both lips and their common crack front.

    The local elastic indentation is the unilateral obstacle displacement of
    the blade, recovered on withdrawal apart from a fine residual incision.
    """
    j=b.i
    rot=k.axes[j:j+2]
    pos=k.pos[j:j+2]
    orig=(b.a.faces[1],b.b.faces[0])
    if not b.intact:
        # A complete section outside the blade's strictly enclosing slab
        # is undeformed. Avoid a world/local round-trip and USD topology
        # churn there. Both sides can re-enter at any later substep.
        if b.blade is None:return orig,None
        Q=k.axes[k.knife]
        x=(pos-k.pos[k.knife])@Q
        r=b.free_radius
        inside=((abs(x[:,0]-EDGE[b.blade])<.006+r)&(abs(x[:,1])<SPAN+r)
                &(x[:,2]>-r)&(x[:,2]<RAIL+r))
        if not np.any(inside):return orig,None
    rest=[p@r.T+t for p,r,t in zip(orig,rot,pos)]
    if b.intact:
        common=.5*(rest[0]+rest[1])
        # Suppress relief at the cutting edge. Each lip meets its mate
        # exactly along the advancing front, including inserted rim samples.
        n=rot[0,:,0]+rot[1,:,0]
        n/=np.linalg.norm(n)
        anchor=.5*(pos[0]+rot[0,:,0]*b.a.h+pos[1]-rot[1,:,0]*b.b.h)
        height=(common-anchor)@n
        front=common+(b.plane-height)[:,None]*n
        mix=np.clip(b.sweep/.002,0,1)[:,None]
        centre=front+mix*(common-front)
        residual=.00016*np.clip(b.sweep/.004,0,1)[:,None]*n
        lips=[centre-residual,centre+residual]
        untouched=b.sweep<0
        for p in lips:p[untouched]=common[untouched]
    else:
        lips=rest
        front=None
    if b.blade is not None:
        Q=k.axes[k.knife]; steel=k.pos[k.knife]+EDGE[b.blade]*Q[:,0]
        for sign,p in zip((-1,1),lips):
            loc=(p-steel)@Q
            z=loc[:,2]
            active=(abs(loc[:,0])<.006)&(z>0)&(z<RAIL)&(abs(loc[:,1])<SPAN)&(b.sweep>=0)
            width=np.minimum(z*SLOPE,WIDTH/2)
            dist=np.where(active,np.maximum(0,width-sign*loc[:,0]),0.)
            p+=sign*dist[:,None]*Q[:,0]
    return [(p-t)@r for p,t,r in zip(lips,pos,rot)],front

def sync(k,write=False,commit=None):
    """Solve unbroken rings and exposed boundaries for inspection and RTX."""
    if commit is None:commit=lambda attr,data:attr.Set(data)
    stock=k.a.food
    # Only active rims modify the local elastic fields. All 44 pieces
    # still receive their actual PhysX transforms and surface temperatures.
    skin=[b.rind.copy() for b in stock]
    if write:
        normal=[b.normals.copy() for b in stock]
        inserts=[[] for _ in stock]
    for b in k.a.bonds:
        j=b.i
        if not b.nicked:
            # Fixed-joint chains are continuous during wash and handling.
            if not write:continue
            p=skin[j][-N:]@k.axes[j].T+k.pos[j]
            q=skin[j+1][:N]@k.axes[j+1].T+k.pos[j+1]
            mid=.5*(p+q)
            skin[j][-N:]=(mid-k.pos[j])@k.axes[j]
            skin[j+1][:N]=(mid-k.pos[j+1])@k.axes[j+1]
        else:
            coord,front=profile(k,b)
            skin[j][-N:]=coord[0][RIM]
            skin[j+1][:N]=coord[1][RIM]
            if b.intact:
                f,i,l=clipped(b.sweep)
                ratio=intersections(b.sweep,i,l)
                edge=front[i]+ratio*(front[l]-front[i])
                s,t=mixed_edges(b.sweep)
                alpha=intersections(b.sweep,s,t)
                outer=front[s]+alpha*(front[t]-front[s])
            else:
                f=TRI
            for off,body in enumerate((b.a,b.b)):
                m=j+off
                side=1-off
                points=coord[off]
                pigment=body.pigments[side]
                if b.intact:
                    points=np.vstack((points,(edge-k.pos[m])@k.axes[m]))
                    pigment=np.vstack((pigment,pigment[i]+ratio*(pigment[l]-pigment[i])))
                    if write:
                        inserts[m].append((side,s-RIM[0],alpha,(outer-k.pos[m])@k.axes[m]))
                body.rendered_ends[side]=points[np.unique(f)] if b.intact else points
                if write and not (b.rest_written and coord[0] is b.a.faces[1]):
                    mesh=body.section_mesh[side]
                    commit(mesh.GetPointsAttr(),v3(points))
                    commit(mesh.GetDisplayColorPrimvar(),v3(pigment))
                    faces(mesh,f if side else f[:,::-1],np.full(len(f),3),commit)
            if write:b.rest_written=coord[0] is b.a.faces[1]
            gap=np.linalg.norm(
                skin[j][-N:]@k.axes[j].T+k.pos[j]-skin[j+1][:N]@k.axes[j+1].T-k.pos[j+1],axis=1)
            b.last_gap=float(np.max(gap))
            b.uncut_gap=float(np.max(gap[b.sweep[RIM]<0],initial=0.))
        if write and b.intact:
            weld=b.sweep[RIM]<0
            if not hasattr(b,'weld_normal'):
                avg=normal[j][-N:]+normal[j+1][:N]
                b.weld_normal=avg/np.maximum(np.linalg.norm(avg,axis=1,keepdims=True),1.e-10)
            avg=b.weld_normal
            normal[j][-N:][weld]=avg[weld]
            normal[j+1][:N][weld]=avg[weld]
    for m,body in enumerate(stock):
        pts=skin[m]
        # Distribute the strain from the lip into neighbouring skin rings.
        # At the opposite end the weight is exactly zero.
        u=body.rind[:,0]
        for side,sl in ((0,slice(0,N)),(1,slice(-N,None))):
            diff=pts[sl]-body.rind[sl]
            if not np.any(diff):continue
            if not hasattr(body,'weights'):body.weights={}
            if side not in body.weights:
                dist=abs(u-u[sl.start])
                w=np.clip(1-dist/.009,0.,1.)**2
                w[sl]=0.
                rows=np.flatnonzero(w)
                body.weights[side]=(rows,w[rows,None],rows%N)
            rows,w,index=body.weights[side]
            pts[rows]+=w*diff[index]
        body.rendered=pts
        if not write:continue
        col=body.skin_color
        norm=normal[m]
        new=[]
        for side,indices,alpha,outer in inserts[m]:
            start=len(pts)
            a=indices+(len(body.rind)-N if side else 0)
            b=(indices+1)%N+(len(body.rind)-N if side else 0)
            pts=np.vstack((pts,outer))
            norm=np.vstack((norm,norm[a]+alpha*(norm[b]-norm[a])))
            col=np.vstack((col,col[a]+alpha*(col[b]-col[a])))
            for z,idx in enumerate(indices):
                row=int(idx)+(len(body.quads)-N if side else 0)
                new.append((row,3 if side else 1,start+z))
        # Unchanged free solids retain the identical native vertex buffer.
        # Soil pigment writes stay independent of this geometry shortcut.
        if not new and not body.previous_extra and getattr(body,'rest_skin',False) and np.array_equal(pts,body.rind) and np.array_equal(norm,body.normals):
            continue
        body.rest_skin=not new and np.array_equal(pts,body.rind) and np.array_equal(norm,body.normals)
        mesh=body.skin_mesh
        if new or body.previous_extra:
            counts=np.full(len(body.quads),4)
            idx=body.quads.ravel()
            for row,corner,vertex in sorted(new,reverse=True):
                counts[row]+=1
                idx=np.insert(idx,4*row+corner,vertex)
            faces(mesh,idx,counts,commit)
        body.previous_extra=len(new)
        commit(mesh.GetPointsAttr(),v3(pts))
        commit(mesh.GetNormalsAttr(),v3(norm))
        commit(body.paint,v3(col))
