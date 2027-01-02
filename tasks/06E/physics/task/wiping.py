"""Finite wet nap on actual upward, load-bearing surfaces. SI except grams and mm."""
import numpy as np
from scipy.spatial import ConvexHull
from scene import BLADE, SEAT, CLOTH, G, H, PAD_HALF, REST

def cross3(a,b):
    # Both arguments are 3-D simulation vectors with no broadcast axes.
    x,y,z=a
    u,v,w=b
    return np.array((y*w-z*v,z*u-x*w,x*v-y*u))

def surfaces(stage):
    # Integrate over collision faces. No sites in slots, on the rising neck,
    # past the shoulder radius or in the channels between stone ribs.
    sites, shapes = [], []
    for head in (True, False):
        points, labels = [], []
        if head:
            for name in ['Edge','Shoulder']+['Web%d'%i for i in range(4)]:
                path = BLADE+'/'+name
                v = np.array(G.Mesh.Get(stage,path).GetPointsAttr().Get(),float)
                # Upper envelope of the same convex hull PhysX cooks.
                planes = ConvexHull(v).equations
                top = planes[planes[:,2]>1.e-6]
                nx,ny = (10,2) if name in ('Edge','Shoulder') else (2,10)
                lo, hi = v.min(0), v.max(0)
                u = (np.arange(nx)+.5)/nx
                w = (np.arange(ny)+.5)/ny
                for x in lo[0]+u*(hi[0]-lo[0]):
                    for y in lo[1]+w*(hi[1]-lo[1]):
                        z = np.min(-(top[:,[0,1,3]]@[x,y,1.])/top[:,2])
                        if (planes@np.array([x,y,z,1.])).max()>1.e-8:continue
                        points.append([x,y,z]);labels.append(path)
        else:
            for i in range(9):
                path = SEAT+'/rib'+str(i)
                prim = stage.GetPrimAtPath(path)
                center = np.array(prim.GetAttribute('xformOp:translate').Get())
                half = np.array(prim.GetAttribute('xformOp:scale').Get())*.5
                for y in np.linspace(-.965,.965,13):
                    points.append(center+half*[0,y,1]);labels.append(path)
        sites.append(np.array(points))
        shapes.append(np.array(labels))
    return sites, shapes

def brush(L,events):
    # Contact reports give pre-solve manifolds. Use the measured end pose
    # for occupied nap, and the actual rigid-body twists at each manifold.
    A,B = L.frames[:2]
    head,pad = L.pose[:2,:3]
    center = (pad-head)@A
    L.rear_mm = float(1e3*(center[1]+np.abs(B.T@A[:,1])@PAD_HALF))
    L.wipe_pairs=[]
    L.wipe_delta=np.zeros(2)
    L.removed=np.zeros(2)
    load=np.zeros(2);work=np.zeros(2)
    for a,b,c,d,point,n,j,sep in events:
        if a==CLOTH:other,part,nap,s=b,d,c,1.
        elif b==CLOTH:other,part,nap,s=a,c,d,-1.
        else:continue
        if nap!=CLOTH+'/terry':continue
        if other==BLADE and part in L.bearing_shapes:
            ix=0;normal=A[:,2]
            if L.rear_mm>=38.:continue
        elif other==SEAT and part in L.ribs:
            ix=1;normal=np.array([0.,0.,1.])
        else:continue
        # A shape label alone is insufficient. Reject side, bottom, grazing,
        # penetrating and unloaded reports. Orient normals by impulse on pad.
        force=(s/H)*np.array(j)
        N=float(force@normal)
        if (N<=1.e-7 or not -.0005<=sep<=.00036 or
            abs(np.dot(n,normal))<.965 or B[:,2]@normal<.995):continue
        q=(point-pad)@B
        if abs(q[2]+PAD_HALF[2])>.00085:continue
        if ix==0:
            x,y,z=(point-head)@A
            if abs(x)>.0284 or not -.0484<=y<=.038 or not -.00115<z<.00085:continue
        elif abs(point[2]-REST[2]-.010)>.00055:continue
        v=L.vel[1]+cross3(L.omega[1],point-pad)
        if ix==0:v-=L.vel[0]+cross3(L.omega[0],point-head)
        speed=float(np.linalg.norm(v-(v@normal)*normal))
        load[ix]+=N
        work[ix]+=N*H*speed
        L.wipe_pairs.append([part,point,N,speed,sep])
    for ix in np.flatnonzero(load):
        pts=L.grease_sites[ix]
        local=((pts@A.T+head if ix==0 else pts+REST)-pad)@B
        # Match the weave hem. Pile can follow 0.65 mm of local relief.
        u,v=(np.abs(local[:,:2])/PAD_HALF[:2]).T
        touch=(u<=1-.045*v**12)&(v<=1-.04*u**12)&(np.abs(local[:,2]+PAD_HALF[2])<=.00065)
        if not touch.any():continue
        L.wipe+=load[ix]
        # g per normal-load metre. Finite capillary delivery, no impact pulse.
        dose=min(L.pad_water,.70*work[ix],.25*H)
        if dose>0:
            L.water_T[ix]=(L.film_water[ix]*L.water_T[ix]+dose*L.temp[1])/(L.film_water[ix]+dose)
            L.capacity[1]-=dose*4.18
            L.pad_water-=dose;L.wipe_delta[ix]=dose
            L.water_sites[ix][touch]+=dose/touch.sum()
            L.film_water[ix]=L.water_sites[ix].sum()
            L.rinse_flow+=dose/H
        wet=min(1.,L.pad_water/4.)
        removed=L.grease[ix][touch]*(-np.expm1(-work[ix]*(12+24*wet)))
        L.grease[ix][touch]-=removed
        L.removed[ix]=removed.sum()
        L.oil[ix]=L.grease[ix].sum();L.oil[2]+=L.removed[ix]
        L.wipe_slide+=work[ix]
