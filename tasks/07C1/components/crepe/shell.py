"""Material coordinates, local bend stencils, quadrature and sensor interpolation."""
import numpy as np
from scipy.spatial import Delaunay,cKDTree
from scipy.sparse import csr_matrix

def net():
    ring=np.arange(56)*np.pi/28
    xy=np.array([(i/10,j/10) for i in range(-10,11) for j in range(-10,11)
                 if i*i+j*j<=84]+list(zip(np.cos(ring),np.sin(ring))))
    tri=Delaunay(xy)
    tree=cKDTree(xy)
    edges=sorted(tree.query_pairs(.151))
    for t in tri.simplices:
        for i,j in zip(t,np.roll(t,1)):
            p=tuple(sorted((i,j)))
            if p not in edges:edges.append(p)
    # A three-point second material derivative in the interior. Irregular
    # margin nodes use an affine extrapolation from their inner neighbours,
    # so a rigid rotation never excites a bend spring.
    bend=[]
    for i,q in enumerate(xy):
        for span,k in [(.1,.22),(.2,.095),(.3,.026)]:
            for d in [[span,0],[0,span]]:
                dist,idx=tree.query([q-d,q+d])
                if max(dist)<.0001:
                    bend.append([i,*idx,i,.5,.5,0,k])
        if np.linalg.norm(q)>.664:
            near=np.argsort(np.linalg.norm(xy-.82*q,axis=1))
            pool=[j for j in near if j!=i and np.linalg.norm(xy[j])<np.linalg.norm(q)-.018][:6]
            best=None
            for a in range(len(pool)):
                for b in range(a+1,len(pool)):
                    for c in range(b+1,len(pool)):
                        ids=[pool[a],pool[b],pool[c]]
                        mat=np.c_[xy[ids],np.ones(3)]
                        if abs(np.linalg.det(mat))<.005:continue
                        w=np.linalg.solve(mat.T,np.r_[q,1.])
                        score=w@w+20*np.sum((xy[ids]-q)**2)
                        if best is None or score<best[0]:best=(score,[i,*ids,*w,.24])
            if best:bend.append(best[1])
    edge=np.array([[i,j,np.linalg.norm(xy[i]-xy[j])] for i,j in edges])
    return xy,tri,tree,edge,np.array(bend)

def weights(tri,coords):
    # Only the very narrow scalloped selvage extends beyond the inscribed
    # perimeter polygon. Continue the strain of its outermost facet.
    q=np.asarray(coords).reshape(-1,2)
    cells=tri.find_simplex(q)
    out=cells<0
    cells[out]=tri.find_simplex(q[out]*.96)
    assert np.all(cells>=0)
    a=tri.transform[cells]
    b=np.einsum('ijk,ik->ij',a[:,:2],q-a[:,2])
    w=np.c_[b,1-b.sum(axis=1)]
    return csr_matrix((w.ravel(),tri.simplices[cells].ravel(),np.arange(0,3*len(q)+1,3)),shape=(len(q),len(tri.points)))

def normals(xyz,coords):
    # coords are longitudinal and compressed across the rim. Keep the
    # derivative in the transverse direction at fixed material longitude.
    n=np.cross(np.gradient(xyz,axis=0),np.gradient(xyz,axis=1))
    return n/np.maximum(1e-15,np.linalg.norm(n,axis=2,keepdims=True))
