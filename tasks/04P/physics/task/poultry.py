"""Triangulated fillets and paired nonplanar section surfaces, in SI units."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter,map_coordinates
from PIL import Image
from pxr import UsdGeom as U,UsdShade as S,Sdf,Gf,Vt
from .scene import mesh

DENSITY=1050.
TARGET=(.159,.176)
THETA=np.arange(96)*2*np.pi/96
def support_vertices(points, refine_tip=False):
    # Directions concentrate near the two support planes. The true outer
    # vertices remain in the native hull after reduction for PhysX cooking.
    angles=np.arange(24)*2*np.pi/24
    polar=np.deg2rad([5,16,34,58,90,122,146,164,175])[:,None]
    x=np.sin(polar)*np.cos(angles);y=np.sin(polar)*np.sin(angles)
    z=np.broadcast_to(np.cos(polar),x.shape)
    directions=np.vstack((np.stack((x,y,z),axis=-1).reshape(-1,3),[0.,0.,1.],[0.,0.,-1.]))
    selected=points[np.unique(np.argmax(points@directions.T,axis=0))]
    if refine_tip:
        # Once severed the rounded end can roll onto an oblique face between
        # the old support directions. Bound the missed surface in all directions
        # using vertices of the actual solid, retaining the blade corridor.
        from scipy.spatial import ConvexHull
        candidates=points[ConvexHull(points).vertices]
        while len(selected)<124:
            planes=ConvexHull(selected).equations
            outside=(candidates@planes[:,:3].T+planes[:,3]).max(axis=1)
            if outside.max()<.000075:break
            selected=np.vstack((selected,candidates[outside.argmax()]))
    return selected
def profile(t,theta,lot):
    p=lot*.93+.27
    bulge=np.maximum(.00001,np.sin(np.pi*t))**(.48+.23*t)*(1.21-.46*t)
    bulge*=1+.095*np.exp(-((t-.24-lot*.07)/.19)**2)-.055*np.exp(-((t-.78)/.10)**2)
    wrap=lambda angle:np.arctan2(np.sin(angle),np.cos(angle))
    # The medial lobe swells alongside the cranial third. Its cleft fades
    # toward the tendon. Each station carries this same contour into the cut.
    lobe=np.exp(-((t-.36-.09*lot)/.26)**2)
    crest=.13*lobe*np.exp(-(wrap(theta-2.27-.13*np.sin(6*t+p))/.44)**2)
    cleft=.115*lobe*np.exp(-(wrap(theta-1.84-.23*np.sin(5*t+p))/.16)**2)
    warp=1+crest-cleft+.043*np.cos(3*theta+4*t+p)+.022*np.sin(7*theta-3*t+p)
    ridge=.012*np.sin(12*theta+10*t+p)*np.sin(np.pi*t)
    warp+=ridge+.021*np.cos(5*theta-14*t+p)
    y=(.036+lot*.002)*bulge*np.cos(theta)*warp+.0068*np.sin(4.7*t+p)+.003*t**3
    # Flatten the ventral muscle against its resting bed while leaving
    # the dorsal lobes, medial groove and blunt end intact.
    height=np.maximum(0.,1+np.sin(theta)*warp)
    z=.0165*bulge*height**1.09+.00065*(1-t)
    x=(t-.5)*(.139+.008*lot)+.00115*bulge*np.sin(3*theta+2*t+p)
    return np.stack(np.broadcast_arrays(x,y,z),axis=-1)

def volume(points,faces):
    t=points[faces]
    return abs(np.einsum('ij,ij->i',t[:,0],np.cross(t[:,1],t[:,2])).sum())/6

def geometry(lo,hi,lot,scale=1.,resolution=None):
    if resolution is None:resolution=max(5,round((hi-lo)*160)+1)
    ts=np.linspace(lo,hi,resolution);rings=profile(ts[:,None],THETA[None,:],lot)*scale
    points=list(rings.reshape(-1,3));uv=[];tris=[];n=len(THETA)
    for j in range(len(ts)-1):
        for i in range(n):
            k=(i+1)%n;a=j*n+i;b=j*n+k;c=b+n;d=a+n
            tris.extend(((a,b,c),(a,c,d)))
            coord=[(ts[j],i/n*.532),(ts[j],(i+1)/n*.532),(ts[j+1],(i+1)/n*.532),(ts[j+1],i/n*.532)]
            uv.extend([coord[q] for q in (0,1,2,0,2,3)])
    for t,outer,edge in [(lo,rings[0],0),(hi,rings[-1],(len(ts)-1)*n)]:
        center=outer.mean(0)
        # Both children use this exact radial displacement field at the interface.
        ring0=list(range(edge,edge+n))
        def tex(point):
            # Follow the slow fan of bundles along the loin. Both sides of
            # a fracture address the same fibres, different cuts vary.
            return (.502+.044*np.sin(t*7+lot)+(point[1]/scale)/.122,
                    .765+.026*np.cos(t*9+lot)+(point[2]/scale-.016)/.123)
        for fraction in (.85,.65,.45,.25,.08):
            layer=center+(outer-center)*fraction
            layer[:,0]+=.00048*scale*(1-fraction)*fraction*np.sin(THETA*7+t*29)
            new=list(range(len(points),len(points)+n));points.extend(layer)
            for i in range(n):
                k=(i+1)%n
                for tri in [(ring0[i],new[i],new[k]),(ring0[i],new[k],ring0[k])]:
                    tri=tuple(reversed(tri)) if edge!=0 else tri
                    tris.append(tri);uv.extend(tex(points[q]) for q in tri)
            ring0=new
        cp=len(points);points.append(center)
        for i in range(n):
            tri=(ring0[i],cp,ring0[(i+1)%n])
            if edge!=0:tri=tri[::-1]
            tris.append(tri);uv.extend(tex(points[q]) for q in tri)
    return np.asarray(points),np.asarray(tris),np.asarray(uv,'f')

def anatomy(lot):
    # A fixed longitudinal discretisation. Neither tare nor requested mass
    # enters this mesh, its constitutive law, or its fracture locations.
    points,faces,_=geometry(0.,1.,lot,resolution=60)
    scale=(TARGET[lot]/(DENSITY*volume(points,faces)))**(1/3)
    # Use the supplied 12 mm tool-spine width as the axial mesh length scale.
    length=(.139+.008*lot)*scale
    cells=int(np.ceil(length/.012))
    return scale,np.linspace(0.,1.,cells+1).tolist()

def select_portion(mass_g,target_g):
    """Choose an estimated cut interval; independently weigh the released cut."""
    cumulative=np.r_[0.,np.cumsum(mass_g)]
    candidates=[]
    for a in range(len(mass_g)):
        for b in range(a+1,len(mass_g)+1):
            if a==0 and b==len(mass_g):continue
            estimate=cumulative[b]-cumulative[a]
            cuts=int(a>0)+int(b<len(mass_g))
            candidates.append((abs(estimate-target_g),cuts,a,b,estimate))
    _,_,a,b,estimated=min(candidates)
    return a,b,float(estimated)

def texmaterial(s,name,tex,roughness=.33,detail=None):
    m=S.Material.Define(s,'/Finishes/'+name);sh=S.Shader.Define(s,str(m.GetPath())+'/Surface')
    sh.CreateIdAttr('UsdPreviewSurface');sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(roughness)
    st=S.Shader.Define(s,str(m.GetPath())+'/UV');st.CreateIdAttr('UsdPrimvarReader_float2')
    st.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
    tx=S.Shader.Define(s,str(m.GetPath())+'/Texture');tx.CreateIdAttr('UsdUVTexture')
    tx.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(tex)))
    tx.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(),'result')
    sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(),'rgb')
    if detail:
        for role,file in detail.items():
            layer=S.Shader.Define(s,str(m.GetPath())+'/'+role.title())
            layer.CreateIdAttr('UsdUVTexture')
            layer.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(file)))
            layer.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('raw')
            layer.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(),'result')
            if role=='normal':
                layer.CreateInput('scale',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2,2,2,1))
                layer.CreateInput('bias',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1,-1,-1,0))
                sh.CreateInput(role,Sdf.ValueTypeNames.Normal3f).ConnectToSource(layer.ConnectableAPI(),'rgb')
            else:sh.GetInput('roughness').ConnectToSource(layer.ConnectableAPI(),'r')
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
    return m
def atlas(file,lot):
    rng=np.random.default_rng(4117+lot);h,w=768,1024
    y,x=np.mgrid[:h,:w];u=x/w;v=1-y/h
    n=rng.standard_normal((h,w))
    fine=gaussian_filter(n,(1.5,7));coarse=gaussian_filter(n,(15,28))*70
    mottling=gaussian_filter(n,(7,13))*32
    # Short, irregular fascicular tracks bend with the material coordinates.
    # Perimysium disappears between connected patches across the broad end.
    tracks=gaussian_filter(n,(1.1,19))-gaussian_filter(n,(4.5,26))
    tracks/=max(tracks.std(),1e-8)
    offset=9*np.sin(7*u+5*v+lot)+4.2*np.sin(12*u-9*v)+2.6*coarse
    sampled=map_coordinates(tracks,[y+offset,x],order=1,mode='reflect')
    grain=np.maximum(0.,np.tanh(.79*sampled))**2*np.clip(.67+.28*mottling,.12,1.15)
    fascia=np.clip((gaussian_filter(n,(2.6,22))*37-.67)*1.6,0.,1.)*np.clip(.52+.36*coarse,0,1)
    # Strand groups change direction and density with the broad lobe.
    # Independent fields give a broken, pale connective web and darker
    # longitudinal valleys without stamping a repeated line pattern.
    def field(sy,sx):
        a=gaussian_filter(rng.standard_normal((h,w)),(sy,sx))
        return a/a.std()
    def warp(a):
        return map_coordinates(a,[y+offset+16*np.sin(4*u+lot+v*2),x],order=1,mode='reflect')
    bundle=warp(field(3.3,33))
    thread=warp(field(.79,13))
    web=warp(field(1.7,46))
    pearly=np.clip((web-.82)*.93,0,1)*np.clip(.58+.33*mottling,0,1)
    channels=np.clip((-bundle-.43)*.87,0,1)
    bloom=field(9,20)
    outer=(np.array([226,167,154])+lot*np.array([-4,-6,-2])+coarse[:,:,None]*[6,9,8]
           +grain[:,:,None]*[15,22,20]+fascia[:,:,None]*[16,24,22]+thread[:,:,None]*[4,6,5]
           +pearly[:,:,None]*[28,46,43]-channels[:,:,None]*[10,19,14]+bloom[:,:,None]*[4,7,8])
    sites=rng.uniform([-.05,-.05],[1.05,1.05],(2100,2))
    q=np.stack((u+.013*np.sin(20*v+lot)+.004*field(6,8),
                v*2.7+.034*np.sin(18*u+lot)+.008*field(8,11)),-1)
    tree=cKDTree(sites*[1,2.7]);dist,idx=tree.query(q.reshape(-1,2),k=2)
    border=np.exp(-((dist[:,1]-dist[:,0])/.0036)**2).reshape(h,w)
    value=rng.normal(0,7,len(sites))[idx[:,0]].reshape(h,w)
    border*=np.clip(.53+.30*field(6,9),.05,1)
    pores=field(.9,1.65)
    seams=np.exp(-np.square((field(13,26)+.10*pores)/.14))*np.clip(.56+.33*bloom,0,1)
    cut=(np.array([211,139,130])+value[:,:,None]+border[:,:,None]*[24,39,38]
         +pores[:,:,None]*[6,7,7]+seams[:,:,None]*[32,56,51]+bloom[:,:,None]*[7,11,10])
    Image.fromarray(np.clip(np.where((v>.535)[:,:,None],cut,outer),0,255).astype('u1')).save(file)
    surface=v<=.535
    # Resolved grain below a tenth of a millimetre. Wet fibre valleys
    # give narrower highlights than the surrounding exposed muscle.
    relief=np.where(surface,.000085*grain+.000066*fascia+.000034*thread+.00011*pearly-.00012*channels,
                    .000068*border+.000037*value/7+.000018*pores+.000062*seams)+.000015*fine
    dy,dx=np.gradient(relief)
    du=np.where(surface,.142,.122)/w;dv=np.where(surface,.34,.123)/h
    normals=np.stack((-dx/du,dy/dv,np.ones_like(relief)),axis=2)
    normals/=np.linalg.norm(normals,axis=2,keepdims=True)
    normal_file=file.with_stem(file.stem+'Normal')
    Image.fromarray(np.rint((normals+1)*127.5).astype('u1')).save(normal_file)
    damp=np.clip(.48+.52*mottling,0,1)
    rough=np.where(surface,.31-.085*grain-.05*fascia-.068*damp-.043*channels+.023*thread,
                   .24+.075*border-.027*value/7+.015*pores)+.015*coarse
    rough_file=file.with_stem(file.stem+'Roughness')
    Image.fromarray(np.rint(rough.clip(.14,.43)*255).astype('u1')).save(rough_file)
    return dict(normal=normal_file,roughness=rough_file)

def add(s,p,geom,m,interval,lot):
    pts,faces,uv=geom
    # Keep one optical ID per exposed surface. The two registered cut-face
    # nodes retain their buried core temperatures until the physical cut.
    each_cap=11*len(THETA)
    outer=len(faces)-2*each_cap
    for name,lo,hi in [('Muscle',0,outer),('SectionLeft',outer,outer+each_cap),('SectionRight',outer+each_cap,len(faces))]:
        ids,local=np.unique(faces[lo:hi].reshape(-1),return_inverse=True)
        g=mesh(s,p+'/'+name,pts[ids],local.reshape(-1,3),m)
        U.PrimvarsAPI(g).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,U.Tokens.faceVarying).Set(Vt.Vec2fArray.FromNumpy(uv[3*lo:3*hi]))
        if name=='Muscle':
            ring_count=outer//(2*len(THETA))+1
            t=np.linspace(*interval,ring_count)[ids//len(THETA)]
            theta=THETA[ids%len(THETA)]
            circum=profile(t,theta+.0001,lot)-profile(t,theta-.0001,lot)
            axial=profile(np.minimum(1.,t+.0001),theta,lot)-profile(np.maximum(0.,t-.0001),theta,lot)
            normal=np.cross(circum,axial)
            normal/=np.maximum(1e-20,np.linalg.norm(normal,axis=1,keepdims=True))
            g.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normal.astype('f')))
            g.SetNormalsInterpolation(U.Tokens.vertex)

def fascia(stage,path,lo,hi,lot,scale,center,material):
    """Continuous thin epicellular sheets split at the same anatomical sections."""
    pts=[];faces=[]
    # A branching fan of perimysium on the thick end thins into discrete
    # remnants along the grain. Branches follow measured surface coordinates.
    ribbons=[(.07,.65,1.96,.15,-.55),(.13,.37,2.04,.043,.77),(.22,.51,1.79,.051,-.98),
             (.29,.54,1.71,.033,.64),(.39,.70,1.58,.046,-.78),(.70,.92,1.35,.039,-.24),
             (.12,.34,.82,.063,-.58),(.53,.66,.62,.026,.24),(.34,.48,2.56,.032,-.44)]
    for j,(begin,end,angle,width,bend) in enumerate(ribbons):
        left,right=max(lo,begin),min(hi,end)
        if left>=right:continue
        ts=np.linspace(left,right,max(4,int((right-left)*100)))
        along=(ts-begin)/(end-begin)
        a=angle+bend*along+.046*np.sin(15*ts+j)+.11*np.sin(4.2*ts+lot)+.019*np.sin(85*ts+2*j)
        w=width*np.maximum(0,np.sin(np.pi*along))**.8*(.55+.21*np.sin(51*ts+j)+.16*np.cos(131*ts+lot))
        start=len(pts)
        for t,phi,d in zip(ts,a,w):
            for v in (-1,0,1):
                ph=phi+v*d
                q=profile(t,ph,lot)*scale-center
                q+=np.array([0,np.cos(ph),np.sin(ph)])*(.000085+.00012*(1-abs(v)))
                pts.append(q)
        for z in range(len(ts)-1):
            for i in (0,1):
                n=start+3*z+i
                faces.append((n,n+1,n+4,n+3))
    if faces:mesh(stage,path+'/Fascia',pts,faces,material)

def fascicles(stage,path,lo,hi,lot,scale,center,materials):
    """Volumetric fascicles follow the same material coordinates across every section."""
    rng=np.random.default_rng(883+lot)
    buckets=[([],[]) for _ in materials]
    for j in range(46):
        phi=rng.uniform(0,2*np.pi);rho=np.sqrt(rng.uniform(.01,.89))
        radius=rng.uniform(.00023,.00078);aspect=rng.uniform(.52,1.18)
        twist=rng.uniform(-.31,.31);offset=rng.uniform(-.00125,.00125)
        pts,faces=buckets[j%len(materials)]
        start=len(pts);samples=14;sides=7
        for t in np.linspace(lo,hi,samples):
            angle=phi+twist*(t-.4)+.075*np.sin(5*t+phi)
            perimeter=profile(t,angle,lot)*scale
            across=profile(t,THETA,lot).mean(axis=0)*scale
            pos=across+rho*(perimeter-across)-center
            taper=np.sqrt(max(.00001,np.sin(np.pi*t)))
            pos[0]+=offset*taper
            for q in range(sides):
                a=2*np.pi*q/sides
                pts.append(pos+np.array([0,radius*taper*np.cos(a),radius*taper*aspect*np.sin(a)]))
        for row in range(samples-1):
            for q in range(sides):
                a=start+row*sides+q;b=start+row*sides+(q+1)%sides
                faces.append([a,b,b+sides,a+sides])
        # The end discs retain material/lineage on both sides of the parting surface.
        faces.extend([list(range(start+sides-1,start-1,-1)),
                      list(range(start+(samples-1)*sides,start+samples*sides))])
    for j,(pts,faces) in enumerate(buckets):
        mesh(stage,path+'/Fascicles'+str(j),pts,faces,materials[j])
