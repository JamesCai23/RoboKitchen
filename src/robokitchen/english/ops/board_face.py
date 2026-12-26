"""A continuous milled juice channel and longitudinal bamboo fibre in board space.

The 0.85 mm channel is below the resolution of the brush proxy. The rigid
contact surface follows the land. Stains are tied to the scrub-work estimate.
"""
import math
import numpy as np
from .shape import mesh,material
from .finishes import profile,skin

def board(s,node,i):
    from pxr import UsdGeom
    rng=np.random.default_rng(148+i)
    # Monotonic concentric sections in metres. No coplanar cap over the channel.
    rings=[]
    for w,h,r,z in [(.1115,.0635,.012,-.007),(.114,.066,.0145,-.006),(.1145,.0665,.015,-.004),
                    (.1145,.0665,.015,.004),(.1138,.0658,.0143,.006),(.1115,.0635,.012,.007),
                    (.104,.056,.011,.007),(.1033,.0553,.0103,.00685),(.102,.054,.009,.00615),
                    (.100,.052,.007,.00615),(.099,.051,.006,.00685),(.0983,.0503,.0053,.007)]:
        xy=profile(w,h,r)
        rings.append(np.column_stack([xy,np.full(len(xy),z)]))
    c=np.array([[.50,.302,.144],[.435,.25,.105]][i])
    colors=np.vstack([(c*(.73 if j in (8,9) else .97)*rng.uniform(.955,1.045,(len(q),1))) for j,q in enumerate(rings)])
    edge=skin(s,node,'Bamboo',rings,appearance=None,caps=False,colours=colors.tolist())
    edge.CreateFaceVertexCountsAttr(list(edge.GetFaceVertexCountsAttr().Get())+[len(rings[0])])
    edge.CreateFaceVertexIndicesAttr(list(edge.GetFaceVertexIndicesAttr().Get())+list(reversed(range(len(rings[0])))))
    # Rounded central field, small density changes at laminate boundaries.
    u=np.linspace(-1.,1.,96);y=np.linspace(-.0503,.0503,127)
    xmax=.093+np.sqrt(np.maximum(0.,.0053**2-np.maximum(0.,abs(y)-.045)**2))
    x=np.outer(xmax,u);yy=y[:,None]+0.*x
    wave=yy+.00055*np.sin(43*x+64*yy)+.00031*np.cos(23*x+182*yy)
    tone=(1.+.049*np.sin(wave*2305.)+.041*np.sin(wave*882.+x*63)+.024*rng.normal(size=x.shape))
    tone+=rng.uniform(-.078,.078,14)[np.floor((yy+.053)/.008).astype(int)]
    tone[::10]*=.935
    points=np.stack([x,yy,0.*x+.007],axis=2)
    k=(np.arange(x.size).reshape(x.shape)[:-1,:-1]).ravel()
    faces=np.stack([k,k+1,k+len(u)+1,k+len(u)],axis=1)
    surface=mesh(s,node,'LongFibre',points.reshape((-1,3)).tolist(),faces.tolist(),(tone.reshape(-1,1)*c).tolist())
    surface.CreateNormalsAttr([(0.,0.,1.)]);surface.SetNormalsInterpolation(UsdGeom.Tokens.constant)

def spot(s,node,j,x,y):
    # Smooth uneven pools. Drop volume is only illustrative of the surface film.
    t=np.arange(21)*math.tau/21
    base=.0032+.0012*(j%4)
    p=base*(1.+.19*np.cos(t*3+j)+.08*np.sin(t*4))
    xy=np.stack([1.32*p*np.cos(t),.79*p*np.sin(t)],axis=1)
    rings=[np.column_stack([xy*scale+[x,y],np.full(len(t),z)]) for scale,z in
          [(1.,.00703),(.98,.00708),(.84,.00714),(.55,.00724),(.17,.00728)]]
    return skin(s,node,'Rapeseed%d'%j,rings,(.47,.226,.027),'glaze')
