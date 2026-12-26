"""Session-authored irregular cut surfaces with matching collision hulls."""
import numpy as np
from .bodies import vectors
from .wet.geometry import configure

PROFILE={
    ('06C1',2):'chicken',('10C3',3):'yam',('03C3',2):'egg',('05C2',0):'new potato',
    ('06C3',0):'beef',('01C2',2):'chicken'
}

def shape(p,seed,kind):
    from robokitchen.english.cook.bridge.mesh import _surface
    rng=np.random.default_rng(seed+92)
    theta=np.linspace(0.,2.*np.pi,36,endpoint=False)
    uv=np.c_[np.cos(theta),np.sin(theta)]
    edge=.067 if kind in ('chicken','beef') else .027
    if kind in ('yam','beef','chicken'):
        uv=np.sign(uv)*np.abs(uv)**(.52 if kind=='chicken' else .29)
        uv*=.786
    wave=rng.normal(0,1,4)
    uv*=1+edge*np.cos(theta[:,None]*4+wave[0])
    skin=[]
    for h in np.linspace(-1,1,17):
        w=max(.05,(1-abs(h)**(4 if kind in ('yam','beef') else 2))**(.36 if kind in ('yam','beef') else .5))
        ring=np.c_[uv*w,np.full(len(uv),h)]
        ring[:,0]+=.08*h*wave[1]*w
        ring[:,2]+=np.sin(theta*5+wave[2])*.022*w
        skin.append(ring)
    v,f=_surface(np.array(skin))
    v=v/np.max(np.linalg.norm(v,axis=1))*p.radius
    if kind=='egg':
        v[:,2]*=.77
    n=.962+.044*np.sin(v[:,0]*1390+v[:,2]*631)*np.cos(v[:,1]*462)+rng.normal(0,.024,len(v))
    if kind=='egg':
        n[:]=1.
    return v,f,n

def install(stage,p,origin,seed,kind,usd):
    from robokitchen.english.cook.bridge.native import body
    from pxr import UsdGeom as G
    v,f,n=shape(p,seed,kind)
    kg=p.grams*.001
    root=body(stage,p.name,origin,np.eye(3),kg,[v],(v,f))
    configure(root,kg,(0,0,0),(.4*kg*p.radius**2,)*3,usd)
    p.xyz=v
    p.original=(v,f)
    p.form=kind
    p.tint=n
    p.color=G.Mesh(root.GetChild('surface')).CreateDisplayColorPrimvar('vertex')
    paint(p)

def paint(p):
    v,f=p.original
    p.xyz=v
    rgb=np.tile(np.asarray(p.rgb),(len(v),1))
    if p.form=='chicken':
        rgb+=p.set_frac*(np.array([.926,.812,.669])-rgb)
    elif p.form=='beef':
        rgb+=p.set_frac*(np.array([.449,.249,.141])-rgb)
    elif p.form=='egg':
        rgb[:]=[.867,.805,.65]+p.set_frac*np.array([.116,.157,.25])
        yolk=(v[:,2]>.54*p.radius)
        rgb[yolk]=[.985,.569,.066]
    elif p.form=='yam':
        rgb[:]=[.937,.56,.143]
        rgb+=p.set_frac*np.array([.031,-.127,-.062])
    elif p.form=='spinach':
        from .surface import upload
        rgb[:]=[.246,.492,.137]+p.wilt*np.array([-.113,-.227,-.063])
        p.xyz=v*np.array([1.-.11*p.wilt,1.-.15*p.wilt,1.-.42*p.wilt])
        upload(p.leaf,p.xyz,f,np.clip(rgb*p.tint[:,None],0.,1.)**2.2)
        p.field=np.full(len(v),p.C)
        return
    elif p.form=='new potato':
        rgb[:]=[.803,.634,.375]
    coating=getattr(p,'curry_tint',0.)
    if coating>0.:
        w=np.clip(coating*(.83+.28*np.sin(v[:,0]*230+v[:,2]*201)),0.,.91)[:,None]
        rgb=(1.-w)*rgb+w*np.array([.904,.358,.064])
    rgb=rgb*(1-p.brown)+np.array([.342,.142,.065])*p.brown
    p.color.Set(vectors(np.clip(rgb*p.tint[:,None],0.,1.)**2.2))


def leaf_patch(stage,p,origin,seed,usd):
    """Folded leaves share a rigid collision core, with heat-driven shrinkage."""
    from robokitchen.english.cook.bridge.native import body
    from pxr import UsdGeom as G
    from robokitchen.english.cook.bridge.mesh import _surface
    rng=np.random.default_rng(seed+847)
    a=np.linspace(0,2*np.pi,32,endpoint=False)
    rings=[]
    for z in np.linspace(-1.,1.,12):
        w=np.sqrt(max(.0001,1-z**2))
        rings.append(np.c_[np.cos(a)*w,np.sin(a)*w,np.full(len(a),z)])
    hull,_=_surface(np.asarray(rings))
    hull*=p.radius*np.array([.92,.92,.73])
    triangles=[]; vertices=[]; tone=[]
    # Coordinates run from petiole to tip and across the curled blade.
    s,v=np.meshgrid(np.linspace(0,1,20),np.linspace(-1.,1.,13))
    k=np.arange(s.size).reshape(s.shape)
    a,b,c,d=(x.ravel() for x in (k[:-1,:-1],k[:-1,1:],k[1:,:-1],k[1:,1:]))
    faces=np.vstack([np.c_[a,b,d],np.c_[a,d,c]])
    s,v=s.ravel(),v.ravel()
    for j in range(6):
        theta=rng.uniform(-.7,.7)+seed*.85
        x=1.84*(s-.48)
        y=.68*v*(.032+np.sin(np.pi*s)**.63)*(1.18-.42*s)
        y+=.06*np.sin(8*s+j)
        z=.215*(j-2.6)+.134*v*v+.076*np.sin(5*x+j)
        z+=.027*np.sin(26*s-4*abs(v))+.053*np.clip(abs(v)-.78,0,1)*np.cos(45*s)
        vertices.append(np.c_[x*np.cos(theta)-y*np.sin(theta),y*np.cos(theta)+x*np.sin(theta),z]*p.radius)
        triangles.append(faces+j*len(x))
        veins=np.exp(-(v/.088)**2)+.44*np.maximum(0,np.cos(31*s-5*abs(v)))**15
        tone.append(.79+.27*rng.random()+.30*veins+.026*rng.normal(size=len(v)))
    v,f=np.vstack(vertices),np.vstack(triangles)
    kg=p.grams*.001
    root=body(stage,p.name,origin,np.eye(3),kg,[hull],(v,f))
    configure(root,kg,(0,0,0),(.35*kg*p.radius*p.radius,)*3,usd)
    p.xyz,p.original,p.form=v,(v,f),'spinach'
    p.tint=np.concatenate(tone)
    p.leaf=G.Mesh(root.GetChild('surface'))
    p.leaf.CreateDoubleSidedAttr(True)
    p.color=p.leaf.CreateDisplayColorPrimvar('vertex')
    p.wilt=0.
    paint(p)
