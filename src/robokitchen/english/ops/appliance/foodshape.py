"""Load-bearing cold-stock skins and package folds, in local metres."""
import math
import numpy as np

def convex(stage,body,name,points,faces,colors):
    """Cook the same rendered surface as one convex collider."""
    from pxr import UsdPhysics as P,UsdGeom as G
    from ..shape import mesh
    points=np.array(points)
    normals=np.zeros_like(points)
    for face in faces:
        a,b,c=points[list(face[:3])]
        unit=np.cross(b-a,c-a)
        unit/=max(1.e-15,np.linalg.norm(unit))
        normals[list(face)]+=unit
    normals/=np.maximum(1.e-15,np.linalg.norm(normals,axis=1))[:,None]
    item=mesh(stage,body,name,points.tolist(),faces,colors)
    item.CreateNormalsAttr(normals.tolist())
    item.SetNormalsInterpolation(G.Tokens.vertex)
    P.CollisionAPI.Apply(item.GetPrim())
    P.MeshCollisionAPI.Apply(item.GetPrim()).CreateApproximationAttr('convexHull')
    try:
        from pxr import PhysxSchema
    except ImportError:
        return item
    surf=PhysxSchema.PhysxCollisionAPI.Apply(item.GetPrim())
    surf.CreateContactOffsetAttr(.00045)
    surf.CreateRestOffsetAttr(0.)
    return item


def rings(count,levels):
    """Outward oriented faces. Rings increase CCW and upward."""
    faces=[list(reversed(range(count)))]
    for i in range(levels-1):
        for j in range(count):
            p=i*count+j
            q=i*count+(j+1)%count
            faces.append([p,q,q+count,p+count])
    faces.append(list(range((levels-1)*count,levels*count)))
    return faces


def egg(stage,body,index,*,carrier=False):
    # Flat 12 mm seat on the wide end. All local extents include the broad
    # and narrow poles, so the reported centre is the geometric midpoint.
    sections=((-24.5,6.),(-23.,9.8),(-19.,14.3),(-14.,17.4),(-8.,19.4),(-3.,20.),
              (3.,19.6),(9.,18.2),(14.,15.7),(19.,12.),(22.,8.3),(24.,4.4),(24.5,1.3))
    points=[]
    shades=[]
    for z,r in sections:
        for j in range(16):
            phi=j*math.pi/8
            radius=r*.001*(1.05 if carrier else 1.)
            height=(z+24.5)*.051/49. if carrier else z*.001
            points.append((radius*math.cos(phi),radius*math.sin(phi),height))
            v=.947+.042*math.cos(index*2.39)+.010*math.sin(z*4.9+1.24*j)
            shades.append((.826*v,.602*v,.372*v))
    return convex(stage,body,'shell',points,rings(16,len(sections)),shades)


def gable(stage,body,ink):
    """An extruded folded milk carton. The 4 mm seam rests on the ridge."""
    from ..shape import mesh
    from pxr import UsdPhysics as P
    yz=((-36,156),(36,156),(2,179.5),(-2,179.5))
    pts=[(x*.001,y*.001,z*.001) for x in (-36.,36.) for y,z in yz]
    faces=[[3,2,1,0],[4,5,6,7]]+[[j,(j+1)%4,4+(j+1)%4,j+4] for j in range(4)]
    roof=mesh(stage,body,'gable',pts,faces,[ink]*len(pts))
    P.CollisionAPI.Apply(roof.GetPrim())
    P.MeshCollisionAPI.Apply(roof.GetPrim()).CreateApproximationAttr('convexHull')


def napa(stage,p):
    """Layered leaves curling around a trimmed stem.

    All visible blades, stems and lower bearing patch are part of the one mesh
    cooked as the convex envelope. Small flutes are not separate colliders.
    """
    from ..shape import mesh
    from pxr import UsdPhysics as P,UsdGeom as G
    pts,faces,col,normals=[],[],[],[]
    def emit(x,y,z,rgb):
        pts.append((x,y,z))
        col.append(rgb)
    # Local X runs from the stem towards the frilled tips. The central ribs
    # follow the curvature rather than passing through the skin as rods.
    nx,ny=42,20
    for j in range(11):
        base=len(pts)
        a0=j*math.tau/11
        for i in range(nx+1):
            u=i/nx
            for k in range(ny+1):
                v=k*2/ny-1
                phase=j*1.855
                phi=a0+.079*math.sin(phase+5*u)+(.342+.045*u)*v
                tip=(.0044*math.sin(10*v+phase)+.002*math.sin(18*v+phase))*u**6
                x=-.0975+u*(.1885+.0022*math.cos(phase))-.007*u**3*v**2+tip
                size=math.sqrt(max(.002,1.-((x-.009)/.111)**2))*(.77+.22*min(u*2,1.))
                vein=math.exp(-(v/(.36-.21*u))**2)
                branches=math.exp(-(math.sin(31*u-2.4*abs(v)+phase)*5.1)**2)
                frill=(.5*math.sin(25*u+12*v+phase)+.37*math.sin(49*u-24*v+phase)+.13*math.sin(78*u+29*v))
                size*=.941+.025*vein+.020*branches+.043*u*frill+.045*(u+.09)*abs(v)**4
                size=min(1.,size)
                y=.062*size*math.sin(phi)
                z=max(0.,.051+.069*size*math.cos(phi))
                green=(.224+.051*math.sin(phase),.409+.057*math.sin(phase),.063)
                pale=(.819,.822,.607)
                f=min(1.,(1-u)**2*.72+vein*(1.-.56*u)+branches*.21)
                tint=(.97+.11*frill)*(.96+.09*math.sin(phase))
                color=tuple((g*(1.-f)+b*f)*tint for g,b in zip(green,pale))
                emit(x,y,z,color)
        for i in range(nx):
            for k in range(ny):
                a=base+i*(ny+1)+k
                faces.append([a,a+ny+1,a+ny+2,a+1])
        grid=np.array(pts[base:]).reshape(nx+1,ny+1,3)
        normal=np.cross(np.gradient(grid,axis=0),np.gradient(grid,axis=1))
        normal/=np.maximum(np.linalg.norm(normal,axis=2,keepdims=True),1.e-12)
        normals.extend(normal.reshape(-1,3).tolist())
    # Close the stem side and the tip. The freshly cut face is perpendicular
    # to the leaf direction. The tip face is recessed under the frills.
    for side,x,ry,rz in ((-1.,-.0975,.013,.0145),(1.,.092,.032,.036)):
        base=len(pts)
        for j in range(24):
            a=math.tau*j/24
            emit(x,ry*math.cos(a),.051+rz*math.sin(a),(.762,.704,.468) if side<0 else (.194,.365,.069))
            normals.append((side,0.,0.))
        f=list(range(base,base+24))
        faces.append(f[::-1] if side<0 else f)
    # A broad, flat patch where the lower leaves rest on the shelf.
    base=len(pts)
    for j in range(24):
        a=math.tau*j/24
        emit(.008+.043*math.cos(a),.022*math.sin(a),0.,(.326,.486,.126))
        normals.append((0.,0.,-1.))
    faces.append(list(range(base,base+24))[::-1])
    # Fit the individual crinkles into the declared whole-head envelope
    # before cooking. The lowest contact patch remains at local Z zero.
    raw=np.asarray(pts)
    factors=np.array([.195,.124,.120])/np.ptp(raw,axis=0)
    coords=(raw-raw.min(axis=0))*factors-[.0975,.062,0.]
    ns=np.asarray(normals)/factors
    ns/=np.maximum(np.linalg.norm(ns,axis=1,keepdims=True),1.e-12)
    leaves=mesh(stage,p,'leafContact',coords.tolist(),faces,col)
    leaves.CreateNormalsAttr(ns.tolist())
    leaves.SetNormalsInterpolation(G.Tokens.vertex)
    P.CollisionAPI.Apply(leaves.GetPrim())
    P.MeshCollisionAPI.Apply(leaves.GetPrim()).CreateApproximationAttr('convexHull')
    return leaves


def loaf(stage,p):
    """A single 210 by 80 by 79 mm collision crust and seated sesame grains."""
    from pxr import UsdGeom as G,Gf
    from scipy.spatial import ConvexHull
    # The base is load-bearing and the crown is part of the very same hull.
    levels=[(0.,94.,31.),(4.,100.,36.),(13.,104.,39.),(30.,105.,40.),
            (46.,104.,39.),(57.,101.,36.),(68.,94.,30.),(75.,76.,21.),(79.,41.,7.)]
    pts=[]
    colors=[]
    for z,rx,ry in levels:
        for i in range(24):
            a=math.tau*i/24
            def power(x):
                return math.copysign(abs(x)**.741,x)
            pts.append((.001*rx*power(math.cos(a)),.001*ry*power(math.sin(a)),.001*z))
            toasted=(z/79.)**2
            tone=.94+.095*math.sin(4.3*i+.5*z)+.034*math.cos(6*i-.22*z)
            colors.append(tuple(tone*v for v in (.619-.230*toasted,.286-.158*toasted,.081-.050*toasted)))
    convex(stage,p,'crust',pts,rings(24,len(levels)),colors)
    equations=ConvexHull(pts).equations
    faces=equations[equations[:,2]>.001]
    grains=[]
    for i in range(38):
        x=(i%13-6)*.013+.002*math.sin(i*4.5)
        y=.012*(i//13-1)+.004*math.sin(9.2*i)
        z=min(-(faces[:,0]*x+faces[:,1]*y+faces[:,3])/faces[:,2])
        pos=(x,y,float(z)-.00014)
        seed=G.Sphere.Define(stage,p.GetPath().AppendChild('sesame%d'%i))
        seed.CreateRadiusAttr(1.)
        t=seed.AddTranslateOp()
        t.Set(Gf.Vec3d(*pos))
        seed.AddRotateZOp().Set(float(i*137.508))
        seed.AddScaleOp().Set(Gf.Vec3f(.0037,.00125,.00074))
        seed.CreateDisplayColorAttr([(.867,.670,.360)])
        grains.append((t,pos))
    return grains
