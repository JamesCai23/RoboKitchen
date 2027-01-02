"""One cross section for the Porcelain, physical contact, descent and seating checks."""
import numpy as np
from .material import PLATE

N=96
BED=.82*.137
RIM=.137
RISE=.016
# The island top is at .933 m. The foot ring reaches it from .941 m.
PROFILE=[(BED,0.),(RIM,RISE),(.1385,.01645),(.1396,.0159),(.140,.0146),
         (.1396,.0136),(.115,-.0038),(.087,-.0048),(.085,-.008),(.080,-.008),
         (.079,-.0048)]
STEP=2*np.pi/N

def geometry():
    a=np.arange(N)*STEP
    rings=[np.column_stack((r*np.cos(a),r*np.sin(a),np.full(N,z))) for r,z in PROFILE]
    v=np.vstack(([0.,0.,0.],*rings,[0.,0.,PROFILE[-1][1]]))
    faces=[]
    for j in range(N):
        u=j+1
        b=(j+1)%N+1
        faces.append((0,u,b))
        for _ in range(len(rings)-1):
            faces.extend([(u,u+N,b+N),(u,b+N,b)])
            u+=N
            b+=N
        faces.append((len(v)-1,b,u))
    return v,np.array(faces)

def height(x,y):
    # Apothem of each planar sector, expressed in the profile's radius units.
    angle=np.remainder(np.arctan2(y,x),STEP)-STEP/2
    radius=np.hypot(x,y)*np.cos(angle)/np.cos(STEP/2)
    return np.maximum(0.,radius-BED)*RISE/(RIM-BED)

def gaps(w):
    # The flat + ramp surface is convex out to the lip. Its worst vertical
    # clearance over each hull therefore occurs on one of the actual vertices.
    mm=[]
    for p,r,h in zip(w.pose,w.rot,w.hull):
        v=h@r.T+(p[:3]-PLATE)
        x,y,z=v.T
        mm.append([np.min(z-height(x,y)),RIM-np.max(np.hypot(x,y))])
    return np.asarray(mm)

def seat_glaze(local,pose,rotation):
    """A deformable syrup surface at the ceramic. Only the coating and soft
    tissue vertices yield. The rigid collision geometry and pose stay intact.
    """
    centre=pose[:3]-PLATE
    if centre[2]>.113 or np.linalg.norm(centre[:2])>.18:return local
    pos=local@rotation.T+centre
    x,y,z=pos.T
    on_ceramic=np.hypot(x,y)<RIM
    # Inside the inscribed circle the plate is exactly flat.
    h=np.zeros_like(z)
    ramp=(x*x+y*y)>(BED*np.cos(STEP/2))**2
    h[ramp]=height(x[ramp],y[ramp])
    # A thin film conforms to the nearest plate facets under compression.
    # The smooth transition is confined to the last ~0.1 mm of approach.
    gap=z-h
    compressed=.000012+.000031*np.logaddexp(0.,(gap-.000012)/.000031)
    return local+np.where(on_ceramic,compressed-gap,0.)[:,None]*rotation[2]
