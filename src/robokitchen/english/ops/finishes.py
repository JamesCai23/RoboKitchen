"""Swept utensil skins and glazed dinnerware attached to the same dynamic actors."""
import math
import numpy as np
from .shape import mesh,material

def hide(node):
    from pxr import UsdGeom as G,UsdPhysics as U
    for p in node.GetChildren():
        if p.HasAPI(U.CollisionAPI) or p.IsA(G.Cylinder) or p.IsA(G.Cube):
            G.Imageable(p).MakeInvisible()

def skin(stage,node,name,loops,c=(.36,.38,.41),appearance='alloy',caps=True,colours=None):
    from pxr import UsdGeom
    pts=np.array(loops)
    m,n,_=pts.shape
    faces=[]
    for j in range(m-1):
        for i in range(n):
            a=j*n+i;b=j*n+(i+1)%n
            faces.append((a,b,b+n,a+n))
    if caps:faces.extend([tuple(reversed(range(n))),tuple(range(n*(m-1),n*m))])
    colors=[c]*(n*m) if colours is None else colours
    obj=mesh(stage,node,name,pts.reshape(-1,3).tolist(),faces,colors)
    # Smoothed normals around the rim preserve the bevel highlight.
    v=np.cross(np.roll(pts,-1,1)-np.roll(pts,1,1),np.gradient(pts,axis=0))
    v/=np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-10)
    obj.CreateNormalsAttr(v.reshape(-1,3).tolist());obj.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    if appearance:
        rough,metal={'alloy':(.231,.83),'glaze':(.204,.015),'patina':(.53,.58),'copper':(.276,.75),'rubber':(.42,.03)}[appearance]
        material(stage,obj,appearance+''.join(str(int(255*f)) for f in c),c,rough,metal)
    return obj

def circle(n=56):
    a=np.arange(n)*math.tau/n
    return np.column_stack([np.cos(a),np.sin(a)])
def profile(x,y,r,n=10):
    return np.vstack([np.array([sx*(x-r),sy*(y-r)])+r*np.array([math.cos(u),math.sin(u)]) for j,(sx,sy) in enumerate([(1,1),(-1,1),(-1,-1),(1,-1)]) for u in np.linspace(j*math.pi/2,(j+1)*math.pi/2,n)])
def lathe(stage,node,name,x,y,rings,c,a='glaze',*,caps=True):
    q=circle(72)
    return skin(stage,node,name,[np.column_stack([q*r+[x,y],np.full(len(q),z)]) for r,z in rings],c,a,caps=caps)
def bevel(stage,node,name,pos,full,r=.003,b=.00055,c=(.345,.365,.385),finish='alloy'):
    x,y,h=np.array(full)*.5
    b=min(b,.65*h,.36*r)
    rings=[]
    for z,d in [(-h,b),(-h+.28*b,.28*b),(-h+b,0),(h-b,0),(h-.28*b,.28*b),(h,b)]:
        p=profile(x-d,y-d,r-d)
        rings.append(np.column_stack([p,np.full(len(p),z)])+pos)
    return skin(stage,node,name,rings,c,finish)

def grain(stage,node,name,path):
    # Tangential walnut grain built in handle coordinates. No camera-space overlay.
    rng=np.random.default_rng(86)
    n=96
    t=np.linspace(0,math.tau,n,endpoint=False)
    loops=[];colors=[]
    for j,(p,q,r) in enumerate(path):
        x,y,z=p;u=j/len(path)
        v=np.sign(np.cos(t))*np.abs(np.cos(t))**.72
        w=np.sign(np.sin(t))*np.abs(np.sin(t))**.72
        wave=31.*v+6*w+.7*np.sin(4*u+v)+.4*np.sin(13*u+2*v)
        f=.88+.11*np.sin(wave)+.055*np.sin(2*wave+.32)+.04*rng.uniform(-1.,1.,n)+.043*np.sin(30*v+4*u)
        colors.extend(np.column_stack([.32*f,.115*f**1.61,.035*f**1.86]).tolist())
        loops.append(np.column_stack([x+v*q,y+w*r,np.full(n,z)]))
    return skin(stage,node,name,loops,appearance=None,colours=colors)

def paddle(stage,node):
    # Task-local metalwork is both the rendered surface and collision geometry.
    from .griddle import paddle as make_paddle
    make_paddle(stage,node)

def tray(stage,node,xs,dark=False):
    hide(node)
    y=.173 if dark else .0655
    c=(.044,.051,.058) if dark else (.78,.735,.639)
    a='patina' if dark else 'glaze'
    loops=[]
    for shrink,h in [(.013,.0004),(.010,.001),(.002,.008),(.0004,.013),(0.,.016),(.002,.017),(.004,.016),(.006,.014),(.011,.013),(.014,.0127)]:
        if dark:h=min(.011,h)
        q=profile(.175-shrink,y-shrink,.019-shrink*.55)
        loops.append(np.column_stack([q,np.full(len(q),h)]))
    skin(stage,node,'RolledEdge',loops,c,a)
    if not dark:
        q=profile(.173,.0635,.018)
        skin(stage,node,'Celadon',[np.column_stack([q*d,np.full(len(q),z)]) for d,z in [(1.,.01703),(.991,.01716),(.987,.01703)]],(.019,.175,.146),'glaze',False)
    for i,x in enumerate(xs):
        for j,dx in enumerate([-.021,.021]):
            loops=[]
            for w,h in [(.0068,.009 if dark else .012),(.0049,.014),(.0033,.018),(.0028,.0208),(.002,.02176),(.0006,.022)]:
                q=profile(w,.121 if dark else .047,w*.85)
                loops.append(np.column_stack([q[:,0]+x+dx,q[:,1]-(.026 if dark else 0.),np.full(len(q),h)]))
            skin(stage,node,'Flute%d%d'%(i,j),loops,c,a)
def crumb(stage,node,i):
    hide(node)
    rng=np.random.default_rng(42+i)
    q=circle(15)
    loops=[]
    for h,w in [(-.004,.55),(-.002,1.),(.001,.91),(.003,.71),(.004,.27)]:
        loops.append(np.column_stack([q*.005*w*rng.uniform(.68,1.18,(15,1)),h+rng.uniform(-.0005,.0005,15)]))
    skin(stage,node,'ToastedEdge',loops,appearance=None,colours=(rng.uniform(.54,1.1,(75,1))*[.588,.258,.075]).tolist())
