"""Irregular wet remnants with uniform density within a piece, in metres."""
from math import pi, sin, cos
import numpy as np
from .spec import S, SCRAPS, MASS

def signed_power(x,p):
    return np.copysign(abs(x)**p,x)

def shell(i,rng):
    # Triangulated continuous surface. Whole scraps have no exposed cuts.
    # Elongated fibres, flakes and rounded pieces vary in taper and aspect.
    n,m=26,16
    a,b,c=[(1.42,.74,.75),(1.,.9,1.),(1.28,1.07,.53),
           (1.38,.8,.94),(.82,.97,.92)][i%5]
    a,b,c=np.array([a,b,c])*rng.uniform(.89,1.1,3)
    p=rng.uniform(.58,1.1)
    th=rng.uniform(0,2*pi);bend=rng.uniform(-.24,.24)
    phase=rng.uniform(0,2*pi,5)
    v=[(0.,0.,-c)];f=[]
    for j in range(1,m):
        u=pi*(j/m-.5)
        z=signed_power(sin(u),p)
        for k in range(n):
            t=k*2*pi/n
            r=cos(u)**p*(1+cos(u)*(.145*sin(3*t+phase[0]+u)+.064*sin(6*t-5*u+phase[1])+.037*cos(10*t+3*u+phase[2])))
            x=a*r*signed_power(cos(t),p)
            y=b*(r*signed_power(sin(t),p)*(1+.21*x)+bend*x*x)
            w=c*(z+.106*r*cos(4*t+phase[4]+2*u)+.13*x)
            v.append((x*cos(th)-y*sin(th),x*sin(th)+y*cos(th),w))
            d=1+(j-1)*n+k;e=1+(j-1)*n+(k+1)%n
            if j==1:f.append([0,e,d])
            else:f.extend([[d-n,e-n,e],[e,d,d-n]])
            if j==m-1:f.append([d,e,1+(m-1)*n])
    v.append((0.,0.,c))
    v=np.asarray(v);tri=v[np.asarray(f)]
    dv=np.einsum('ij,ij->i',tri[:,0],np.cross(tri[:,1],tri[:,2]))/6
    volume=dv.sum()
    assert volume>0
    centroid=np.einsum('i,ij->j',dv,tri.sum(axis=1))/(4*volume)
    rho=(1050.,1010.,978.,1090.,1030.)[i%5]
    v=(v-centroid)*(MASS[SCRAPS[i]]/(rho*volume))**(1/3)
    return v,f,rho

def portions():
    rng=np.random.default_rng(303)
    from scipy.spatial import ConvexHull
    def separate(a,b):
        for q in (a,b):
            tangents=q-np.roll(q,1,axis=0)
            normals=tangents[:,::-1]*[1,-1]
            normals/=np.linalg.norm(normals,axis=1)[:,None]
            A=a@normals.T;B=b@normals.T
            if np.any(A.min(0)-B.max(0)>.00085) or np.any(B.min(0)-A.max(0)>.00085):return True
        return False
    occupied=[]
    shapes=[shell(i,rng) for i in range(len(SCRAPS))]
    for i in sorted(range(len(shapes)),key=lambda j:-np.ptp(shapes[j][0],axis=0).max()):
        v,f,rho=shapes[i]
        boundary=v[ConvexHull(v[:,:2]).vertices,:2]
        for attempt in range(5000):
            p=rng.uniform(-.023,.023,2)
            if np.linalg.norm(p+boundary,axis=1).max()>.0282:continue
            if all(separate(p+boundary,q) for q in occupied):break
        else:raise ValueError('loose scrap clearance')
        occupied.append(p+boundary)
        pos=np.array(S)+[p[0],p[1],.00518-v[:,2].min()]
        yield i,pos,v,f,rho

def contact_polytope(vertices):
    """Enclose a wet fragment with a small set of tangent support planes."""
    import trimesh
    from scipy.spatial import ConvexHull, HalfspaceIntersection
    surface=ConvexHull(vertices)
    hull=trimesh.Trimesh(vertices,surface.simplices,process=False)
    normals=list(np.vstack([np.eye(3),-np.eye(3)]))
    for _ in range(27):
        axes=np.asarray(normals)
        bounds=np.max(vertices@axes.T,axis=0)
        planes=np.column_stack((axes,-bounds))
        corners=HalfspaceIntersection(planes,np.zeros(3)).intersections
        # Add a supporting plane at the point nearest the least accurate
        # outer corner. All tissue lies on the material side of every plane.
        nearest,distance,_=trimesh.proximity.closest_point(hull,corners)
        i=int(np.argmax(distance))
        if len(normals)>=32 or distance[i]<.00012:break
        normals.append((corners[i]-nearest[i])/distance[i])
    cooked=ConvexHull(corners)
    faces=cooked.simplices.copy()
    tri=corners[faces]
    reverse=np.einsum('ij,ij->i',np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),cooked.equations[:,:3])<0
    faces[reverse]=faces[reverse,::-1]
    return corners,faces
