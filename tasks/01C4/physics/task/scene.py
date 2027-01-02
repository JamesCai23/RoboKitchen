"""One rooted food lot, SI authoring and contact frames. No runtime pose writes."""
import numpy as np,math,json
from pathlib import Path
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as Rot
from pxr import Usd,UsdGeom,UsdShade,UsdPhysics,Gf,Vt,Sdf
pi=np.pi; X=np.array([1.,0.,0.]);Y=np.roll(X,1);Z=np.roll(Y,1)
O=np.array([-1.605,-1.418,.91])
N=12
SUBSTEPS=16
EDGE_HALF=.055
WORK=Path(__file__).parent
P=np.array([-.106,.411,.066])
D=np.array([-.113,1.198,.000])
C=np.array([.122,.004,.120])
W=.010
B=.019
ROOT=np.array([-.077,-.004,B])
FOODS=[f'round{i:02}'for i in range(N)]
DOSES={'water':.100,'sugar':.006,'salt':.00035,'consomme':.0008}
TARE={k:.069 for k in DOSES}
TIPS=np.array([[x,0.,0.] for x in (-.006,-.002,.002,.006)])
RAKE_Z=.032
R=np.array([.01155+.00875*(i/N)**.81+.00027*np.sin(i*.9)for i in range(N+1)])
# Coordinates represent a cut rooted in the same tube, including the near and far vascular rings.
T=np.linspace(0,2*pi,113)
def radius(i,t=T):
    return R[i]*(1+.016*np.cos(3*t+i*.085)+.009*np.cos(7*t-i*.123)+.005*np.cos(17*t+.21*i))
def rot(v):return Rot.from_rotvec(v).as_matrix()
HOME=rot(Y*pi/2)
def origin(i):
    return ROOT+np.array([(i-5.5)*W,0.,.5*(R[i]+R[i+1])+.00045])
def rm(i):return .5*(R[i]+R[i+1])
def join(parts):
    pts=[];faces=[];rgb=[];gloss=[];n=0
    for p,f,c,r in parts:
        pts.append(p);faces.append(f+n);n+=len(p)
        rgb.append(np.broadcast_to(c,p.shape));gloss.append(np.broadcast_to(r,len(p)))
    return np.concatenate(pts),np.concatenate(faces),np.concatenate(rgb),np.concatenate(gloss)
def tri(n,k):
    j=np.arange(n*k).reshape(n,k)[:-1,:-1].ravel()
    return np.vstack([np.stack((j,j+k,j+k+1),1),np.stack((j,j+k+1,j+1),1)]).astype('i4')
def patch(p,c,r=.3,rev=False):
    ps=np.array(p);f=tri(*ps.shape[:2])
    return ps.reshape(-1,3),f[:,::-1] if rev else f,np.broadcast_to(c,ps.shape).reshape(-1,3),np.broadcast_to(r,ps.shape[:2]).ravel()
def loft(profile,c,rough=.3,n=81,stretch=(1.,1.),move=(0,0,0)):
    t=np.linspace(0,2*pi,n)
    r,h=np.asarray(profile).T;r=r[:,None]
    v=np.stack((stretch[0]*r*np.cos(t),stretch[1]*r*np.sin(t),h[:,None]+0.*t),2)
    return patch(v+move,c,rough,True)
def stem(points,r,c,rough=.3,n=17,squash=1.):
    v=np.asarray(points,dtype=float);a=np.gradient(v,axis=0);a/=np.linalg.norm(a,axis=1)[:,None]
    b=np.cross(a,Z if abs(a[0,2])<.88 else X)
    b/=np.maximum(1.e-9,np.linalg.norm(b,axis=1)[:,None]);d=np.cross(a,b)
    t=np.linspace(0,2*pi,n)[None,:,None];r=np.broadcast_to(r,len(v))[:,None,None]
    return patch(v[:,None]+r*(np.cos(t)*b[:,None]+squash*np.sin(t)*d[:,None]),c,rough,True)
def chunk(lo,hi):
    return np.where(np.indices((2,2,2)).reshape(3,-1).T,hi,lo).astype(float)
def norm(p,f):
    a,b,c=p[f].transpose(1,0,2);n=np.cross(b-a,c-a)
    out=np.stack([np.bincount(f.ravel(),weights=np.repeat(q,3),minlength=len(p))for q in n.T],1)
    lens=np.linalg.norm(out,axis=1);out[lens<1e-14]=Z
    return out/np.linalg.norm(out,axis=1)[:,None]
def arr(v):return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(v,'f4'))
def ints(v):return Vt.IntArray.FromNumpy(np.ascontiguousarray(v,'i4').ravel())
def shade(s,key,metal,opacity=1.):
    base='/Glaze/Looks/'+key
    mat=UsdShade.Material.Define(s,base)
    surf=UsdShade.Shader.Define(s,base+'/Surface');surf.CreateIdAttr('UsdPreviewSurface')
    FT=Sdf.ValueTypeNames
    for name,typ,var,arg in [('displayColor','float3',FT.Color3f,'diffuseColor'),('roughness','float',FT.Float,'roughness')]:
        read=UsdShade.Shader.Define(s,base+'/'+name);read.CreateIdAttr('UsdPrimvarReader_'+typ)
        read.CreateInput('varname',FT.String).Set(name)
        surf.CreateInput(arg,var).ConnectToSource(read.CreateOutput('result',var))
    surf.CreateInput('metallic',FT.Float).Set(metal)
    surf.CreateInput('ior',FT.Float).Set(1.42)
    if key=='Root':
        surf.CreateInput('clearcoat',FT.Float).Set(.27)
        surf.CreateInput('clearcoatRoughness',FT.Float).ConnectToSource(read.GetOutput('result'))
    if opacity<1:surf.CreateInput('opacity',FT.Float).Set(opacity)
    mat.CreateSurfaceOutput().ConnectToSource(surf.CreateOutput('surface',FT.Token))
    return mat
def shape(s,path,m,style='Root'):
    p,f,c,r=m
    g=UsdGeom.Mesh.Define(s,path);g.CreateSubdivisionSchemeAttr('none');g.CreateDoubleSidedAttr(True)
    g.CreatePointsAttr().Set(arr(p))
    g.CreateNormalsAttr().Set(arr(norm(p,f)));g.SetNormalsInterpolation('vertex')
    g.CreateExtentAttr().Set(arr([p.min(0),p.max(0)]))
    g.CreateFaceVertexCountsAttr().Set(ints(np.full(len(f),3)));g.CreateFaceVertexIndicesAttr().Set(ints(f))
    api=UsdGeom.PrimvarsAPI(g)
    api.CreatePrimvar('displayColor',Sdf.ValueTypeNames.Color3fArray,'vertex').Set(arr(np.broadcast_to(c,p.shape)))
    api.CreatePrimvar('roughness',Sdf.ValueTypeNames.FloatArray,'vertex').Set(Vt.FloatArray.FromNumpy(np.ascontiguousarray(np.broadcast_to(r,len(p)),'f4')))
    UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(UsdShade.Material.Get(s,'/Glaze/Looks/'+style))
    return g
def hull(s,path,pts):
    h=ConvexHull(pts);ids,f=np.unique(h.simplices.ravel(),return_inverse=True)
    v=pts[ids];f=f.reshape(-1,3);a,b,c=v[f].transpose(1,0,2)
    w=(np.cross(b-a,c-a)*h.equations[:,:3]).sum(1)<0;f[w]=f[w,::-1]
    g=UsdGeom.Mesh.Define(s,path);g.MakeInvisible();g.CreateSubdivisionSchemeAttr('none')
    g.CreatePointsAttr().Set(arr(v));g.CreateFaceVertexCountsAttr().Set(ints(np.full(len(f),3)));g.CreateFaceVertexIndicesAttr().Set(ints(f))
    UsdPhysics.CollisionAPI.Apply(g.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(g.GetPrim()).CreateApproximationAttr('convexHull')
def volume(m):
    p,f,*_=m;a,b,c=p[f].transpose(1,0,2)
    return abs(float((np.cross(a,b)*c).sum()/6))
class Section:
    def __init__(self,i):
        self.i=i
        self.R=rm(i)
        self.u=np.linspace(0,1,25)[:,None]
        self.rad=np.linspace(.00008,1,51)[:,None]
        self.skin=.00056
        # Each stroke shaves a broad, slightly skewed facet. Widths and
        # depths are independent at the two cut ends of this section.
        rng=np.random.default_rng(12151+i)
        u=self.u
        shave=np.zeros((len(u),len(T)))
        for t in rng.uniform(0,2*pi,rng.integers(7,13)):
            along=u-rng.random()
            angle=T-t+rng.uniform(-.19,.19)*along
            gap=(1.-np.cos(angle))/(1.-math.cos(rng.uniform(.17,.50)))
            depth=rng.uniform(.00006,.00037)*(1.+rng.uniform(-.5,.5)*along)
            shave=np.maximum(shave,depth*np.maximum(0.,1.-gap)**1.16)
        self.shave=shave-shave.mean()
        self.tool_marks=np.zeros_like(shave)
        # Faint longitudinal scoring in the newly exposed cortex.
        for t in rng.uniform(0,2*pi,38):
            frequency=rng.uniform(.025,.082)
            dist=T-t+rng.uniform(-.11,.11)*(u-.5)
            self.tool_marks+=np.exp(-2.*(1.-np.cos(dist))/frequency**2)*rng.uniform(-1.,1.)*np.sin(pi*u)
        self.edge=[]
        for j in (i,i+1):
            # A narrow variable shoulder, wider where the edge was nicked.
            w=.00033+.00012*np.sin(3*T+j)+.000068*np.cos(8*T-j*.44)
            for t in rng.uniform(0,2*pi,rng.integers(2,6)):
                w+=rng.uniform(.00009,.00042)*np.exp((np.cos(T-t)-1.)/.012)
            self.edge.append(w)
        self.rim=self.outline()
        self.ends=[self.face(i),self.face(i+1)]
    def outline(self):
        i=self.i;u=self.u;t=T
        r=(1-u)*radius(i)+u*radius(i+1)
        z=(u-.5)*W+0*t
        phase=11.3*i+z*1090+2.3*np.cos(6*t)+.35*np.sin(27*t)
        crease=np.exp(-np.square(.5+.5*np.cos(phase))*190)*(.34+.66*np.cos(t*7)**4)
        pits=.00016*crease*np.sin(pi*u)
        pts=np.stack(((r-pits)*np.cos(t)-(R[i]+u*(R[i+1]-R[i])-self.R),(r-pits)*np.sin(t),z),2)
        tone=1.-.44*crease+.079*np.sin(48*t+i*.61+z*140)+.024*np.cos(21*t)
        rgb=tone[:,:,None]*[.76,.133,.029]+crease[:,:,None]*[.03,.038,.015]
        return patch(pts,rgb,.46+.10*crease,True)
    def face(self,j):
        rho=self.rad
        t=T
        r=radius(j)*rho
        dr=R[j]-self.R
        z=(j-self.i-.5)*W
        # Continuous eccentric pith and an irregular cambium. Both new
        # faces sample the same boundary j, independent of cut order.
        cx=.092*np.cos(.42*j)+.034*np.cos(.91*j)
        cy=.069*np.sin(.59*j)
        x=rho*np.cos(t)-cx;y=rho*np.sin(t)-cy
        theta=np.arctan2(y,x)
        normrad=np.hypot(x,y)*(1+.085*np.sin(theta*3+j*.59)+.069*np.cos(theta*2-j*.36)
                              +.036*np.cos(theta*8+j*.31)+.017*np.sin(15*theta+.57*j))
        # Seed by cut plane so facing sections share all pores and striae.
        rng=np.random.default_rng(8673+j)
        mottling=grainfield=np.zeros_like(x)
        for scale in (5.,10.,21.,37.,59.,74.,116.):
            dx,dy=rng.normal(size=2)
            mottling=mottling+np.sin(scale*(dx*x+dy*y)+rng.uniform(0,2*pi))*.26
            grainfield=grainfield+.27*np.cos(scale*(.75*x+.47*y)+rng.normal()+.43*mottling)
        ring=.37+.034*np.sin(3*theta+j*.51)+.071*np.sin(j*.49)+.024*np.sin(j*1.18)+.014*mottling
        profile=normrad-ring
        bundles=np.zeros_like(x)
        for az in rng.uniform(-pi,pi,rng.integers(27,52)):
            offset=(theta-az)+profile*rng.uniform(-.44,.44)
            bundles+=rng.uniform(.23,1.)*np.exp((np.cos(offset)-1)/rng.uniform(.0005,.0032))
        vascular=np.exp(-(profile/(.039+.012*np.sin(7*theta+j)))**2)*(.27+.54*bundles)
        rays=bundles*np.exp(-((profile-.038)/.16)**2)
        core=1/(1+np.exp(32*profile))
        noise=rng.normal(size=x.shape)
        noise[:,-1]=noise[:,0]
        # Blade draw leaves discontinuous scoring and minute torn pores.
        pores=np.maximum(0.,noise-1.07)*(.19+.44*core+.23*rays)
        fibre=rays-.5+.42*mottling
        rough=.317+.047*mottling+.018*grainfield+.041*pores
        # Cross-cut xylem, wetter vascular boundary and irregular outer cortex.
        # Keep each plane's seeded grain shared by both adjacent rounds.
        haze=np.clip(.45+.25*mottling+.09*grainfield,0,1)
        edge=np.clip((rho-.76)/.24,0.,1.)**2
        sap=np.clip(vascular+.36*rays,0,1)
        color=np.array([.77,.109,.013])+core[:,:,None]*[.036,.073,.008]
        color+=sap[:,:,None]*[.114,.098,.019]+haze[:,:,None]*[.04,.021,.002]
        color-=edge[:,:,None]*[.112,.042,.004]
        rough=np.clip(rough-.073*sap+.045*edge,.19,.58)
        color*=1.+(.041*fibre+.023*noise+.056*grainfield-.15*pores+.024*np.cos(j*.93))[:,:,None]
        grain=.000032*(.49*noise+mottling+grainfield-1.34*pores)*np.sin(pi*rho)**.67
        pts=np.stack((r*np.cos(t)-dr,r*np.sin(t),z+grain),2)
        return patch(pts,np.clip(color,.002,1.),rough,j==self.i)
    def pieces(self,peeled=0.,soft=0.,film=0.,tracks=None,layer=None):
        i=self.i
        raw=self.rim
        q=np.clip((peeled*2*pi-T)*23,0,1)
        def recess(p,x):
            x=x.reshape(-1,1)
            p=p.copy()
            p[:,:2]-=x*self.skin*np.tile(np.stack([np.cos(T),np.sin(T)],1),(len(p)//len(T),1))
            p[:,2]*=(1-.026*soft)
            return p
        p,f,c,r=raw
        u=self.u
        coverage=np.broadcast_to(q,self.shave.shape)
        rr=recess(p,coverage)
        # A rounded transition at both ends. Use identical displacements at
        # shared vertices to keep the cap and the curved wall watertight.
        low,high=self.edge
        shaving=coverage*(self.shave+.000037*self.tool_marks)
        bend=(.47+.53*soft)*coverage
        wallr=shaving+bend*(low*(1-u)**16+high*u**16)
        wallz=bend*(low*(1-u)**9-high*u**9)
        def recess_edge(p,r,z):
            p-=np.stack((r*np.cos(T),r*np.sin(T),-z),2).reshape(-1,3)
        recess_edge(rr,wallr,wallz)
        shade=.96+.031*self.tool_marks+.021*np.sin(7*T+i+u*2)-self.shave*91.
        grain=.039*np.sin(27*T+.37*i+u*.85)+.031*np.cos(12*T-u+i*.64)
        grain+=.052*self.tool_marks-.049*((2*u-1)**6)
        shaved=(shade+grain)[:,:,None]*[.678,.099,.010]+c.reshape(len(u),-1,3)*.087
        cc=c+(shaved.reshape(-1,3)-c)*coverage.ravel()[:,None]
        m=[(rr,f,cc,r+coverage.ravel()*(.285+.021*self.tool_marks.ravel()-r))]
        for side,(p,f,c,r) in enumerate(self.ends):
            rho=self.rad
            surface=recess(p,q*rho**4)
            idx=-1 if side else 0
            recess_edge(surface,wallr[idx]*rho**10,wallz[idx]*rho**24)
            if side and tracks is not None and tracks.work.any():
                c=c.copy()
                for tip,cut,e,slip in zip(tracks.holes,tracks.cut,tracks.strain,tracks.slip):
                    if cut<=0:continue
                    dist2=((surface[:,:2]-tip)**2).sum(1)
                    dent=np.exp(-dist2/(.00044+min(.00024,.06*slip))**2)
                    surface[:,2]-=min(.00037,.08*cut)*dent+.46*e*np.exp(-dist2/.00116**2)
                    c*=1.-.32*dent[:,None]
            m.append((surface,f,c,r))
        p,f,c,r=join(m)
        # The optical surface of the syrup replaces the dry air interface.
        # Thickness moves vertices along the local normal and changes the
        # specular lobe. No duplicate cap or coincident transparent skin.
        wet=0.
        if layer is not None:
            inner,outer,edge,under=layer
            rho=self.rad
            u=self.u
            shoulder=np.clip((rho-.29)/.58,0,1)
            top=inner.mean()+(inner-inner.mean())*np.minimum(1.,rho*3.)
            top+=shoulder*(outer-inner)
            base=under.mean()+(under-under.mean())*np.minimum(1.,rho*3.)
            # Local ridges at pores in the exposed tissue and the meniscus.
            texture=np.sin(T*5+i+.83*np.sin(8*T)+rho*15)*np.cos(2*T-17*rho)
            top*=1.+.16*texture*np.sin(pi*rho)
            rim=edge*(.83+.28*np.cos(2*pi*u))+.3*u**5*outer
            height=np.concatenate((rim,base,top),axis=0).ravel()
            wet=1.-np.exp(-height/.000052)
            # A rounded shoulder joins the curved, moist edge to the face.
            meniscus=(outer*1.4+edge*.38)*rho**9
            cap=np.minimum(1.,top/.000065)
            topZ=top+meniscus-.000085*cap*rho**23
            lowZ=-base
            wallZ=u**7*topZ[-1]+(1.-u)**7*lowZ[-1]
            dr=np.concatenate((rim,rim[:1]*rho**15,rim[-1:]*rho**15),axis=0)
            # Shallow flutes left by the peeler vary along the tapered root.
            flute=(.000046*np.sin(5*T+i*.62)+.000031*np.cos(11*T-i*.36))
            dr+=soft*flute*np.vstack((np.ones_like(u),rho**6,rho**6))
            p[:,:2]+=np.stack((dr*np.cos(T),dr*np.sin(T)),2).reshape(-1,2)
            p[:,2]+=np.concatenate((wallZ,lowZ,topZ),axis=0).ravel()
        c=np.clip(c*(1+soft*np.array([.018,-.23,-.36]))*np.asarray(1.-wet*.075).reshape(-1,1),.002,1.)
        return p,f,c,np.clip(r*(1-.61*wet)-.017*soft,.092,.68)
    def block(self):
        a=np.linspace(0,2*pi,37)[:-1]
        return np.concatenate([np.stack([radius(k,a)*np.cos(a)-(R[k]-self.R),radius(k,a)*np.sin(a),a*0+z],1)
              for k,z in [(self.i,-.0049),(self.i+1,.0049)]])
def pan():
    body=loft([(.0001,0),(.100,0),(.109,.002),(.115,.009),(.121,.027),(.124,.068),(.123,.071),(.120,.071),(.119,.068),(.116,.026),(.110,.011),(.104,.006),(.0001,.006)],[.021,.022,.025],.215,113)
    lip=loft([(.119,.068),(.119,.071),(.121,.072),(.123,.071),(.124,.068)],[.305,.28,.261],.16,113)
    h=stem([[.115,0,.042],[.149,0,.057],[.189,.002,.064],[.255,.008,.074],[.287,.01,.081],[.298,.01,.082]],[.007,.009,.012,.015,.014,.001],[.024,.021,.019],.28,27,.72)
    return join([body,lip,h])
def glasslid():
    lid=loft([(.0001,.026),(.025,.026),(.055,.024),(.095,.017),(.117,.007),(.118,.003),(.116,.002),(.095,.014),(.055,.021),(.0001,.023)],[.56,.685,.733],.091,113)
    handle=loft([(.0001,.026),(.015,.026),(.018,.028),(.016,.032),(.022,.037),(.025,.05),(.024,.054),(.019,.058),(.001,.059)],[.018,.016,.019],.29,49)
    rim=loft([(.116,.005),(.116,.000),(.124,.000),(.125,.006),(.124,.009),(.117,.009),(.116,.005)],[.344,.29,.238],.18,113)
    return lid,handle,rim
def dish():
    return loft([(.0001,0),(.076,0),(.102,.003),(.124,.021),(.127,.025),(.126,.027),(.123,.027),(.113,.021),(.095,.009),(.084,.006),(.0001,.006)],[.94,.88,.805],.19,105,(1.09,.87))
def herb():
    # One inferred flat parsley-like sprig. A forked petiole carries
    # three lobed blades, each with its own venation and asymmetric margin.
    foot=np.array([-.002,-.018,.00066])
    joint=foot+[-.0006,.009,.00095]
    parts=[stem([foot,foot+[-.0007,.004,.00026],joint],
                [.00054,.00043,.00036],[.061,.172,.009],n=12)]
    for j,(heading,length,width,rise) in enumerate([(-1.01,.0135,.0065,.001),
                       (-.135,.0171,.0075,.0024),(.89,.0141,.0069,.00025)]):
        a=np.array([np.sin(heading),np.cos(heading),0.])
        b=np.cross(a,Z)
        p=joint+a*[.0063,.0085,.0054][j]+Z*[.0005,.0014,.0006][j]
        parts.append(stem([joint,(p+joint)*.5-Z*.0003,p],
                        [.00033,.00028,.00018],[.044,.142,.006],n=12))
        l=np.linspace(.0001,.99995,62)[:,None]
        u=np.linspace(-1.,1.,26)
        # Basal taper and discrete, rounded fingertips. The indentations
        # on one side do not form matching waves on the other.
        rng=np.random.default_rng(78+j)
        vein=np.zeros((len(l),len(u)))
        form=1.+.08*u*np.sin(l*5.+j)
        for sign in (-1,1):
            for notch in (.345,.577,.738):
                centre=notch+rng.uniform(-.046,.046)
                form-=np.maximum(0,sign*u)**2*rng.uniform(.29,.54)*np.exp(-((l-centre)/.039)**2)
                along=l-centre+.206-.14*abs(u)-.107*u*u
                vein+=(sign*u>0)*(1.-abs(u))**.6*np.exp(-(along/.014)**2)
        breadth=width*np.sin(pi*l**1.21)**.62*(1.16-.53*l)*form
        x=p+(length*l-.0023*u*u*breadth/width)[:,:,None]*a
        x+=(breadth*u+.00086*np.sin(4.2*l)*l)[:,:,None]*b
        mid=np.exp(-(u/.103)**2)
        x[:,:,2]+=rise*l+.0012*np.sin(4.7*l)+breadth/width*(
                .00089*u*np.cos(4*l+heading)-.00082*u*u+.00014*mid+.00008*vein)
        hue=.86+.083*np.sin(j+3*l+u)+.037*rng.normal(size=vein.shape)
        col=hue[:,:,None]*[.019,.108,.006]+(.53*mid+.25*vein)[:,:,None]*[.047,.049,.009]
        parts.append(patch(x,col,.42-.05*mid,True))
    return join(parts)

def fork_steel():
    """A single forged blank. Four tapered sections share three slot ends
    and become one full-width neck. Dimensions below in mm, tip frame."""
    pts=[];faces=[]
    def vertex(x,y,z):
        pts.append((x,y,z))
        return len(pts)-1
    def bridge(a,b):
        # Each contour runs left to right on -Y, right to left on +Y.
        for u,v,w,q in zip(a,a[1:]+a[:1],b[1:]+b[:1],b):
            if u!=v:faces.append((u,v,w))
            if w!=q:faces.append((u,w,q))
    u=np.array([-1.,-.983,-.93,-.82,-.65,-.44,-.22,0,.22,.44,.65,.82,.93,.983,1.])
    n=len(u)
    def ring(x,y,h,z):
        return [vertex(a,b-c,z) for a,b,c in zip(x,y,h)]+[
                vertex(a,b+c,z) for a,b,c in zip(x[::-1],y[::-1],h[::-1])]
    # From the rounded tip through the working length and into the
    # widened roots. The last 0.62 mm form semicircular slot ends.
    joint=[]
    for i,xx in enumerate(TIPS[:,0]*1000):
        prev=[vertex(xx,0.,0.)]*(2*n)
        rows=[(.08,.203,.2),(.21,.289,.283),(.34,.319,.31),
              (2.,.4125,.4125),(5.,.58125,.58125),(8.,.75,.75),
              (12.,.89,.84),(17.,1.015,.895),(22.,1.15,.938),(26.,1.25,.98),
              (29.,1.32,1.),(31.38,1.38,1.035)]
        for phi in np.linspace(0,pi/2,9)[1:-1]:
            rows.append((31.38+.62*np.sin(phi),2.-.62*np.cos(phi),1.04))
        for z,half,thick in rows:
            outer=np.interp(z,[0,8,17,26,31.38,32],[.3,.75,1.14,1.64,1.954,2.])
            l=outer if i==0 and z>8 else half
            r=outer if i==3 and z>8 else half
            x=xx+.5*(r-l+(r+l)*u)
            bend=max(0.,(z-8.)/24.)
            y=bend**1.65*(3.1+.66*(x/8)**2)
            # Mill a rounded bevel on the two faces of each tine.
            shape=np.sqrt(1.-.986*u**2)
            flat=np.clip((z-8.)/22.,0.,1.)
            side=np.where(u<0,i==0,i==3)
            inner=np.clip((z-29.)/3.,0.,1.)
            bevel=np.where(side,np.sqrt(1.-.92*(abs(x)/8)**14),
                           (1.-inner)*np.sqrt(1.-.88*u**8)+inner)
            h=thick*((1.-flat)*shape+flat*bevel)
            row=ring(x,y,h,z)
            bridge(prev,row)
            prev=row
        joint.append(prev)
    span=np.concatenate([np.linspace(-1.,1.,5)[i]+(u[:-1]+1.)*.25 for i in range(4)]+[np.ones(1)])
    count=len(span)
    # The shoulder, waist and handle are sections of the same surface.
    for z,width,bend,camber,thickness in [
        (32,8,3.1,.66,1.04),(33.4,8.04,3.42,.66,1.10),(35,7.94,3.78,.63,1.18),
        (37,7.52,4.16,.54,1.26),(40,6.42,4.69,.41,1.34),(44,4.8,5.22,.28,1.46),
        (48,3.76,5.57,.17,1.55),(53,3.35,5.77,.09,1.62),(61,3.12,6.12,.06,1.69),
        (72,3.34,7.46,.09,1.81),(88,3.85,11.25,.12,1.85),(110,4.88,17.86,.18,1.96),
        (134,6.52,25.12,.22,2.08),(149,7.53,29.12,.26,2.11),(155,7.61,30.62,.28,2.04),
        (158,7.05,31.26,.22,1.92),(160,6.05,31.65,.15,1.74),(161.6,4.25,31.85,.09,1.41),
        (162.6,2.43,31.97,.04,.91),(162.96,.74,32,0,.31)]:
        h=thickness*(1.+.234*np.clip((z-40.)/21.,0.,1.))*np.sqrt(1.-.92*span**(14 if z<40 else 6))
        row=ring(span*width,bend+camber*span**2,h,z)
        if z==32:
            # Shared indices on BOTH faces and across each slot wall.
            for i,tip in enumerate(joint):
                start=i*(n-1)
                bridge(tip,row[start:start+n]+row[2*count-start-n:2*count-start])
        else:bridge(prev,row)
        prev=row
    bridge(prev,[vertex(0.,32.,163.)]*(2*count))
    p=np.asarray(pts)*.001
    return p,np.asarray(faces,dtype='i4'),[.56,.566,.552],.16

def fork_hulls(mesh):
    # Lower 8 mm are exclusively handled by the four puncture contacts.
    p=mesh[0]
    for x in TIPS[:,0]:
        yield p[(p[:,2]>=.008)&(p[:,2]<=RAKE_Z)&(abs(p[:,0]-x)<.002001)]
    for a,b in [(RAKE_Z,.040),(.040,.053),(.053,.072),(.072,.110),(.110,.163)]:
        yield p[(p[:,2]>=a-1e-9)&(p[:,2]<=b+1e-9)]

def tools(name):
    steel=[.446,.449,.427]
    if name=='knife':
        v=np.array([[-.106,.016],[-.084,.0055],[-EDGE_HALF,0],[.066,0],[.074,.003],[.077,.044],[.014,.045],[-.036,.042],[-.082,.032],[-.106,.016]])
        pts=np.array([np.c_[v[:,1]*k,v] for k in [-.022,.022]])
        v1=pts[0];v2=pts[1]
        f=np.array([[0,i,i+1] for i in range(1,8)])
        blade=join([patch(pts,steel,.13), (v1,f,steel,.14),(v2,f[:,::-1],steel,.14)])
        handle=stem([[0,.064,.035],[0,.105,.036],[0,.16,.033],[0,.198,.03],[0,.209,.031]],[.007,.011,.01,.012,.002],[.026,.022,.021],.27,21)
        return {'edge':(blade,'Steel'),'grip':(handle,'Linen')}
    if name=='peeler':
        blade=stem([[0,0,-.009],[0,0,.009]],.00069,steel,.14,n=15,squash=.24)
        brace=stem([[0,0,-.01],[.013,0,-.013],[.024,0,0],[.013,0,.013],[0,0,.01]],.0019,steel,.14)
        grip=stem([[.02,0,0],[.034,0,0],[.087,-.001,0],[.113,.003,.001]],[.003,.009,.011,.001],[.079,.171,.127],.21)
        return {'edge':(join([blade,brace]),'Steel'),'grip':(grip,'Linen')}
    if name=='spoon':
        t=np.linspace(0,2*pi,35)
        b=np.linspace(.0001,pi,24)[:,None]
        g=np.stack([.014*np.cos(t)*np.sin(b),.004*np.sin(t)*np.sin(b)+.006*np.cos(b)**2,.021+.021*np.cos(b)+0*t],2)
        ladle=patch(g,[.76,.697,.538],.24)
        handle=stem([[0,0,.033],[0,.007,.051],[0,.021,.135],[0,.037,.199],[0,.037,.203]],[.004,.004,.006,.007,.0001],[.72,.622,.458],.3)
        return {'utensil':(join([ladle,handle]),'Linen')}
    if name=='fork':
        return {'steel':(fork_steel(),'Steel')}
# An integral shallow named ear rests across the outside edge of each
# ceramic bowl. Dimensions are local millimetres. Front stays near the
# viewer of the board, and is never adjusted for a camera or a cup pose.
def rim_name(k,r,h):
    spec=json.loads((WORK/'names.json').read_text())[k]
    rise=.10
    tangent=np.array([1.,0.,0.])
    up=np.array([0.,math.sqrt(1.-rise*rise),-rise])
    normal=np.cross(tangent,up)
    # Inner edge is on the porcelain annulus, clear of the food aperture.
    inner=np.array([0.,.00050-r,h+.00045])
    def local(xy,z=0.):
        xy=np.asarray(xy)
        return inner+.001*(xy[...,0:1]*tangent+(xy[...,1:2]-.5*spec['height'])*up+z*normal)
    colors=np.array([[.868,.813,.685],[.003,.009,.014],[.128,.205,.201],[.46,.422,.350]])
    points=[];codes=[]
    for code,a,b,c in spec['face']:
        points.append(local([a,b,c]))
        codes.append(code)
    top=local(spec['outline'])
    back=local(spec['outline'],-1.18)
    center=local([0.,0.],-1.18)
    for j in range(len(top)):
        points.extend([[center,back[j],back[j-1]],
                        [back[j-1],back[j],top[j]],
                        [top[j],top[j-1],back[j-1]]])
        codes.extend([3,3,3])
    p=np.asarray(points).reshape(-1,3)
    f=np.arange(len(p),dtype=np.int32).reshape(-1,3)
    c=colors[np.repeat(codes,3)]
    return p,f,c,.47

RAD={'water':.034,'sugar':.022,'salt':.016,'consomme':.017}
HT={'water':.048,'sugar':.024,'salt':.021,'consomme':.022}
SRC={'water':[-.219,-.109,B],'sugar':[-.116,-.129,B],'salt':[-.046,-.120,B],'consomme':[.024,-.127,B]}
def vessel(name):
    r,h=RAD[name],HT[name]
    bowl=loft([(.0001,0),(r*.82,0),(r,.004),(r+.001,h),(r-.001,h),(r-.001,.004),(r-.003,.003),(.0001,.003)],[.72,.682,.628],.139,57)
    if name=='water':
        arc=np.linspace(0,pi,30)
        handle=stem(np.stack([r+.022*np.sin(arc),0*arc,h*.49+h*.34*np.cos(arc)],1),.0033,[.56,.64,.69],.1,n=14)
        marks=[stem([[.004,-r-.0006,i],[.011,-r-.0006,i]],.00037,[.245,.071,.043],n=6)for i in np.arange(.009,h,.006)]
        return {'glass':(join([bowl,handle]),'Glass'),'ticks':(join(marks),'Linen')}
    return {'porcelain':(bowl,'Linen'),'nameplate':(rim_name(name,r,h),'Linen')}
COLS={'water':[.523,.685,.751],'salt':[.91,.904,.869],'sugar':[.91,.846,.743],'consomme':[.56,.248,.044]}
DENSITY={'water':1000,'salt':1100,'sugar':800,'consomme':640}
def fill(k,mass):
    r=RAD[k]-.00115
    return r,mass/(DENSITY[k]*pi*r*r)
def cup_inertia(k,mass):
    # Equivalent cylindrical contents about the vessel's reference frame.
    r,h=fill(k,mass)
    return disk(TARE[k],RAD[k],HT[k])+disk(mass,r,h)
def charge(k,mass):
    r,h=fill(k,mass)
    t=np.linspace(0,2*pi,55);u=np.linspace(.00001,1,18)[:,None]
    q=np.cos(827*u+t)*np.sin(11*t+77*u)
    z=.003+h+u**9*.00046+0*t
    if k!='water':z+=.0006*q+h*.62*(.5-u*u)
    a=np.stack([r*u*np.cos(t),r*u*np.sin(t),z],2)
    return patch(a,(1+.13*q[:,:,None])*COLS[k],.11 if k=='water' else .38)
def barrel(r,low,hi):
    a=np.arange(36)*pi/18
    return np.vstack([np.c_[np.cos(a)*r,np.sin(a)*r,a*0+z]for z in [low,hi]])
def walls(r1,r2,z0,z1,z2,z3,count=36):
    t=np.arange(count+1)*2*pi/count
    p=np.stack([np.c_[a*np.cos(t),a*np.sin(t),t*0+v]for a,v in [(r1,z0),(r1,z1),(r2,z2),(r2,z3)]])
    return [p[:,i:i+2,:].reshape(-1,3)for i in range(count)]
def disk(m,r,h):
    return m*np.array([(3*r*r+h*h)/12]*2+[r*r*.5])
def generate():
    dest=WORK/'reset.usdc'
    s=Usd.Stage.CreateNew(str(dest))
    UsdGeom.SetStageMetersPerUnit(s,1);UsdGeom.SetStageUpAxis(s,'Z')
    s.SetDefaultPrim(UsdGeom.Xform.Define(s,'/Glaze').GetPrim())
    for args in [('Root',0),('Steel',.85),('Linen',0),('Glass',.03,.30),('Broth',0,.37),('Water',0,.47),('Vapour',0,.175)]:shade(s,*args)
    meta={}
    def make(name,loc,objects,contacts,mass=None,J=None,frame=np.eye(3)):
        path='/Glaze/'+name
        xf=UsdGeom.Xform.Define(s,path)
        xf.AddTranslateOp().Set(Gf.Vec3d(*map(float,O+loc)))
        quat=Rot.from_matrix(frame).as_quat()
        xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(float(quat[3]),Gf.Vec3d(*map(float,quat[:3]))))
        if mass is not None:
            UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim())
            a=UsdPhysics.MassAPI.Apply(xf.GetPrim())
            a.CreateMassAttr(mass);a.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float,J)))
            a.CreateCenterOfMassAttr(Gf.Vec3f(0.,0.,0.));a.CreatePrincipalAxesAttr(Gf.Quatf(1.,Gf.Vec3f(0.)))
            meta[name]=dict(mass=mass,J=np.asarray(J).tolist(),start=np.asarray(loc).tolist(),frame=frame.tolist())
        for k,(m,style)in objects.items():shape(s,path+'/'+k,m,style)
        for i,points in enumerate(contacts):hull(s,path+'/contact_'+str(i),points)
    root=[Section(i)for i in range(N)]
    vs=np.array([volume(a.pieces())for a in root])
    density=.100/vs.sum()
    for i,a in enumerate(root):
        mass=vs[i]*density
        p,f,c,r=a.pieces()
        # The only exposed ends are the two actual terminal faces.
        L=len(a.rim[1]);G=len(a.ends[0][1])
        f=np.concatenate([f[:L],f[L:L+G]if i==0 else f[0:0],f[L+G:]if i==N-1 else f[0:0]])
        make(FOODS[i],origin(i),{'tissue':((p,f,c,r),'Root')},[a.block()],mass,disk(mass,a.R,.010),HOME)
        meta[FOODS[i]]['peel_mass']=mass-volume(a.pieces(1.02))*density
    # Rounded end-grain cutting board with real surface crown and dark edge.
    x=np.linspace(-.287,.287,343);y=np.linspace(-.18,.18,156)
    x,y=np.meshgrid(x,y,indexing='ij')
    g=1230*y+3*np.sin(25*x+8*y)+1.4*np.sin(59*y+117*x)+.55*np.cos(201*x)
    hue=.88+.054*np.sin(g)+.108*np.sin(g*.214)+.064*np.sin(g*.064)+.034*np.sin(g*3+244*x)
    groove=np.exp(-((np.maximum(abs(x)/.287,abs(y)/.18)-.937)/.018)**2)
    p=np.stack((x,y,B-.0019*groove+.000018*np.sin(g)),2)
    plank=patch(p,(hue-.18*groove)[:,:,None]*[.361,.151,.052],.45)
    side=[];outline=np.array([[-.287,-.18],[.287,-.18],[.287,.18],[-.287,.18],[-.287,-.18]])
    side=patch(np.array([np.c_[outline,outline[:,1]*0+h]for h in(0,B)]),[.301,.123,.041],.48,True)
    make('board',np.zeros(3),{'walnut':(join([plank,side]),'Linen')},[chunk([-.287,-.18,0],[.287,.18,B])])
    make('pan',P,{'black':(pan(),'Linen')},[barrel(.105,0,.006),*walls(.104,.122,.002,.006,.055,.071)])
    # The actual counter panel supports the porcelain and all its contents.
    ceramic=dish()
    tare=volume(ceramic)*2300.
    make('plate',D,{'porcelain':(ceramic,'Linen')},[barrel(.092,0,.006)*[1.09,.87,1],*[w*[1.09,.87,1]for w in walls(.085,.124,.002,.006,.021,.026)]],
         tare,disk(tare,.125,.027))
    glass,knob,rim=glasslid()
    make('lid',P+[0,.384,.001],{'glass':(glass,'Glass'),'knob':(knob,'Linen'),'lip':(rim,'Steel')},
         [barrel(.122,0,.006)],.338,disk(.338,.119,.028))
    for k in DOSES:
        m=TARE[k]+DOSES[k];base=np.asarray(SRC[k])
        make(k,base,{**vessel(k),'charge':(charge(k,DOSES[k]),'Water' if k=='water' else 'Linen')},
          [barrel(RAD[k],0,HT[k])],m,cup_inertia(k,DOSES[k]))
        meta[k]['tare_kg']=TARE[k]
    make('herb_sprig',np.array([.155,-.130,B]),{'sprig':(herb(),'Linen')},[herb()[0]],.0006,disk(.0006,.024,.004))
    specs={'knife':([-.238,-.015,.098],.149,[.071,.021,.065],[chunk([-.005,.076,.023],[.005,.194,.045])]),
       'peeler':(C+X*.039,.046,[.02,.047,.047],[chunk([.025,-.006,-.006],[.09,.006,.006])]),
       'spoon':([.217,.111,B],.043,[.089,.089,.015],[tools('spoon')['utensil'][0][0][:35*24]])}
    for name,(loc,m,rad,shapepts)in specs.items():make(name,np.asarray(loc),tools(name),shapepts,m,m*np.square(rad))
    fork=tools('fork')
    steel=fork['steel'][0]
    make('fork',D+[.206,-.01,.001],fork,fork_hulls(steel),.046,.046*np.square([.072,.072,.012]))
    meta['fork'].update(volume_m3=volume(steel),tip_m=TIPS.tolist(),shoulder_z_m=RAKE_Z)
    # The sharpened land seats exactly on the plank. Rigid stops apply to
    # the board and utensils. The two-way cohesive solver owns edge vs food.
    edge=UsdGeom.Cube.Define(s,'/Glaze/knife/land')
    edge.CreateSizeAttr(2.)
    edge.AddTranslateOp().Set(Gf.Vec3d(0.,0.,.003))
    edge.AddScaleOp().Set(Gf.Vec3f(.00013,EDGE_HALF,.003))
    edge.MakeInvisible()
    UsdPhysics.CollisionAPI.Apply(edge.GetPrim())
    pairs=UsdPhysics.FilteredPairsAPI.Apply(s.GetPrimAtPath('/Glaze/knife'))
    pairs.CreateFilteredPairsRel().SetTargets([Sdf.Path('/Glaze/'+k) for k in FOODS])
    (WORK/'bodies.json').write_text(json.dumps(meta,indent=1))
    s.GetRootLayer().Save()
    print('Dynamic bodies',len(meta),'effective kg/m3',density,'peelings kg',sum(x.get('peel_mass',0.)for x in meta.values()))
