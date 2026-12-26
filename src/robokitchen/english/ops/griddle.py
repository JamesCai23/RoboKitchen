"""06E only. All load-bearing surfaces below are their own visible colliders."""
from __future__ import annotations

import math
import numpy as np
from .shape import mesh,material

REVISION='pierced-steel-v1'
WIDTH=.056
BLADE_HALF=WIDTH*.5
LAND=.035
CHANNEL=.0308
DECK=.0108
TOP=.022
ENTRY=.0141
CRUMB_PITCH=.0165
SLOTS=((-14.4,2.5,-22.,15.),(0.,2.8,-27.,20.),(14.4,2.5,-22.,15.))
STEEL=(.368,.386,.401)
IRON=(.027,.033,.037)
GLAZE=(.749,.729,.64)


def contact(g):
    """Cook the same visible points as an individual convex PhysX shape."""
    from pxr import UsdPhysics as U
    p=g.GetPrim()
    U.CollisionAPI.Apply(p).CreateCollisionEnabledAttr(True)
    U.MeshCollisionAPI.Apply(p).CreateApproximationAttr('convexHull')
    try:
        from pxr import PhysxSchema as X
    except ImportError:
        return g
    api=X.PhysxCollisionAPI.Apply(p)
    api.CreateContactOffsetAttr(.00045)
    api.CreateRestOffsetAttr(0.)
    return g


def prism(stage,node,name,xy,bottom,top,c=STEEL,look='satinTurner',rough=.254,metal=.846):
    """Convex polygon in millimetres, with planar bottom and top."""
    q=np.array(xy,dtype=float)
    if np.sum(q[:,0]*np.roll(q[:,1],-1)-q[:,1]*np.roll(q[:,0],-1))<0:
        q=q[::-1]
    lo,hi=[np.full(len(q),h) if not callable(h) else h(q[:,1]) for h in (bottom,top)]
    pts=.001*np.vstack((np.column_stack([q,lo]),np.column_stack([q,hi])))
    m=len(q)
    f=[tuple(reversed(range(m))),tuple(range(m,2*m))]
    f.extend((j,(j+1)%m,(j+1)%m+m,j+m) for j in range(m))
    item=mesh(stage,node,name,pts.tolist(),f,[c]*len(pts))
    material(stage,item,look,c,rough,metal)
    return contact(item)


def box(x0,x1,y0,y1):
    return [(x0,y0),(x1,y0),(x1,y1),(x0,y1)]


def arc(x,y,r,start,end,n):
    a=np.linspace(start,end,n)*math.pi/180
    return list(zip(x+r*np.cos(a),y+r*np.sin(a)))


def blank():
    """Exact convex partition of the *metal* around three closed pierced slots.

    No solid occurs in the aperture. Each semicircular slot end is partitioned
    into four convex trapezoids, with common edges between adjacent facets.
    The cutting edge is continuous and thins from 2.60 mm to 0.85 mm.
    """
    tip=[(-28.,-35.),*arc(-21.,-41.,7.,180,270,9),*arc(21.,-41.,7.,270,360,9),(28.,-35.)]
    yield 'Edge',tip,lambda y:-.45+(y+48.)*(1.75/13.)
    left=-28.
    for i,(x,r,y0,y1) in enumerate(SLOTS):
        yield 'Web%d'%i,box(left,x-r,-35.,27.),1.3
        left=x+r
        for j,(sign,y,edge) in enumerate([(-1.,y0,-35.),(1.,y1,27.)]):
            arcpts=arc(x,y,r,180.,180.-sign*180.,5)
            for k,((a,b),(c,d)) in enumerate(zip(arcpts,arcpts[1:])):
                yield 'Aperture%d_%d_%d'%(i,j,k),[(a,edge),(c,edge),(c,d),(a,b)],1.3
    yield 'Web3',box(left,28.,-35.,27.),1.3
    heel=[(-28.,27.),(28.,27.),*arc(15.,27.,13.,6.,90.,12),*arc(-15.,27.,13.,90.,174.,12)]
    yield 'Shoulder',heel,1.3


def paddle(stage,node):
    from .finishes import grain,lathe
    for label,xy,t in blank():
        prism(stage,node,label,xy,-1.3,t)
    # Cold-bent transition, a sequence of contiguous, tapered steel sections.
    bends=[(38.,14.,0.),(42.,12.,.75),(45.,11.,3.),(51.,9.5,13.),(61.,8.,33.),(68.,8.,42.),(72.,8.,44.),(83.,7.,44.)]
    for i,((y,r,z),(v,s,w)) in enumerate(zip(bends,bends[1:])):
        slope=(w-z)/(v-y)
        t=1.30*math.sqrt(1.+slope*slope)
        prism(stage,node,'Rise%d'%i,[(-r,y),(r,y),(s,v),(-s,v)],
              lambda q:z+(q-y)*slope-t,lambda q:z+(q-y)*slope+t)
    # A gently rounded walnut grip is bored for the steel tang. Keep rivets.
    knots=[(.070,.0087,.006),(.073,.0104,.008),(.077,.0110,.009),
           (.152,.0113,.0096),(.196,.0112,.0095),(.202,.010,.0084),
           (.205,.0075,.006),(.207,.003,.0026),(.2074,.0006,.0005)]
    t=np.linspace(knots[0][0],knots[-1][0],44)
    x,y,z=np.array(knots).T
    handle=grain(stage,node,'BlackWalnut',[((0,0,u),np.interp(u,x,y),np.interp(u,x,z)) for u in t])
    handle.AddTranslateOp().Set((0,0,.044))
    handle.AddRotateXOp().Set(-90.)
    contact(handle)
    for i,p in enumerate((.091,.140,.187)):
        h=.044+np.interp(p,x,z)
        lathe(stage,node,'Pin%d'%i,0,p,[(.0027,h-.001),(.0028,h),(.00235,h+.00028),(.00001,h+.00028)],(.57,.41,.215),'copper')


def rounded(stage,node,label,x,y,a,b,r,z0,z1,c,finish='glaze',bevel=.0008):
    """Rolled exterior edges. Convex rounded rectangle, cooked from its own skin."""
    from .finishes import profile,skin
    bevel=min(bevel,.48*(z1-z0),.40*r)
    rings=[]
    for height,shrink in [(z0,bevel),(z0+bevel,0.),(z1-bevel,0.),(z1,bevel)]:
        pt=profile(a-shrink,b-shrink,r-shrink,n=5)
        rings.append(np.column_stack([pt+[x,y],np.full(len(pt),height)]))
    return contact(skin(stage,node,label,rings,c,finish))


def deck(stage,node,xs,dark):
    """Ribbed cast iron and two plates with small oval raised lands for lifting."""
    from .finishes import profile,skin
    shade=IRON if dark else GLAZE
    finish='patina' if dark else 'glaze'
    half=.173 if dark else .0655
    rounded(stage,node,'ComalSteel' if dark else 'Stoneware',0.,0.,.175,half,.017,.00025,DECK,shade,finish,.0024)
    if not dark:
        # A fired-in celadon pinstripe at the rim, never a support plane.
        q=profile(.1723,half-.0027,.0143)
        loops=[np.column_stack([q*d,np.full(len(q),DECK+z)]) for d,z in [(1.,.00002),(.994,.00009),(.988,.00002)]]
        skin(stage,node,'Celadon',loops,(.018,.175,.149),'glaze',False)
    for i,x in enumerate(xs):
        for side,s in enumerate((-1,1)):
            if dark:
                # The blade travels inside a 61.6 mm channel. The two raised
                # iron ridges still carry the tortilla near its outside edge.
                rounded(stage,node,'Rail%d_%d'%(i,side),x+s*LAND,-.016,.0042,.141,.0041,
                        DECK-.0003,TOP,(.044,.047,.050),finish,.00105)
                rounded(stage,node,'Grill%d_%d'%(i,side),x+s*.048,-.016,.0024,.141,.0023,
                        DECK-.0003,TOP-.0005,(.044,.047,.050),finish,.00086)
            else:
                # Shallow oval moulding stays inside the tortilla footprint.
                a=np.linspace(0,math.tau,36,endpoint=False)
                levels=[(DECK-.0003,1.),(.0179,.965),(.0207,.8),(.02165,.649),(TOP,.51)]
                loops=[np.column_stack([x+s*LAND+.0042*d*np.cos(a),-.0049+.019*d*np.sin(a),
                        np.full(len(a),h)]) for h,d in levels]
                contact(skin(stage,node,'Petal%d_%d'%(i,side),loops,(.744,.719,.643),'glaze'))


def crumb(stage,node,index):
    """Loose, flat-bottomed food fragment. Its visible hull is the collider."""
    from .finishes import skin
    rng=np.random.default_rng(42+index)
    a=np.arange(10)*math.tau/10.
    q=np.column_stack([np.cos(a),np.sin(a)])*rng.uniform(.94,1.025,(10,1))
    rings=[]
    for h,w in [(-.004,.7),(-.002,.96),(.001,1.),(.003,.83),(.004,.43)]:
        rings.append(np.column_stack([q*.005*w,np.full(10,h)]))
    cols=(rng.uniform(.54,1.1,(50,1))*[.588,.258,.075]).tolist()
    return contact(skin(stage,node,'ToastedEdge',rings,appearance=None,colours=cols))
