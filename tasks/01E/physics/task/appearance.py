"""Task surface detail built in material coordinates at reset."""
import math
import numpy as np
from pxr import UsdGeom as G, UsdShade as Sh, Sdf, Gf, Vt
from spec import *

def texmat(s,m,file,normal=None,roughness=None):
    sh=Sh.Shader.Get(s,m.GetPath().AppendChild('surface'))
    uv=Sh.Shader.Define(s,m.GetPath().AppendChild('uv'))
    uv.CreateIdAttr('UsdPrimvarReader_float2');uv.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
    for channel,filename in [('diffuseColor',file),('normal',normal),('roughness',roughness)]:
        if not filename:continue
        tex=Sh.Shader.Define(s,m.GetPath().AppendChild(channel))
        tex.CreateIdAttr('UsdUVTexture');tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(filename)))
        tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(),'result')
        tex.CreateInput('wrapS',Sdf.ValueTypeNames.Token).Set('repeat')
        tex.CreateInput('wrapT',Sdf.ValueTypeNames.Token).Set('repeat')
        tex.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB' if channel=='diffuseColor' else 'raw')
        if channel=='normal':
            tex.CreateInput('scale',Sdf.ValueTypeNames.Float4).Set((2,2,2,1))
            tex.CreateInput('bias',Sdf.ValueTypeNames.Float4).Set((-1,-1,-1,0))
        if channel=='roughness':
            sh.CreateInput(channel,Sdf.ValueTypeNames.Float).ConnectToSource(tex.ConnectableAPI(),'r')
        else:
            kind=Sdf.ValueTypeNames.Normal3f if channel=='normal' else Sdf.ValueTypeNames.Color3f
            sh.CreateInput(channel,kind).ConnectToSource(tex.ConnectableAPI(),'rgb')

def uv(mesh,coords,interp='vertex'):
    v=G.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,interp)
    v.Set(Vt.Vec2fArray.FromNumpy(np.asarray(coords,'f')))

def glaze(s,material,crock,lip,profile,folder):
    from PIL import Image
    from scipy.ndimage import gaussian_filter
    rz=np.asarray(profile);distance=np.linalg.norm(np.diff(rz,axis=0),axis=1)
    along=np.r_[0,np.cumsum(distance)]/distance.sum()
    h,w=384,768
    v=(1.-(np.arange(h)+.5)/h)[:,None]
    z=np.interp(v[:,0],along,rz[:,1])[:,None]
    rim=np.clip((z-.043)/.006,0.,1.)
    # The narrow unglazed bearing ring runs between the foot's two bevels.
    foot=np.clip((v-along[2])/.004,0.,1.)*np.clip((along[7]-v)/.004,0.,1.)
    body=np.asarray(crock)[None,None,:];edge=np.asarray(lip)[None,None,:]
    color=body+(edge-body)*rim[:,:,None]
    color=color*(1-foot[:,:,None])+np.array([.40,.29,.19])*foot[:,:,None]
    rng=np.random.default_rng(SEED+67);grain=rng.normal(size=(h,w))
    cloud=gaussian_filter(grain,(4.,11.),mode=('nearest','wrap'));cloud/=cloud.std()
    mineral=np.clip(-grain-2.35,0.,2.)
    linear=np.clip(color*(1.+(.016*cloud-.052*mineral+.008*grain)[:,:,None]),0.,1.)
    srgb=np.where(linear<=.0031308,linear*12.92,1.055*linear**(1/2.4)-.055)
    Image.fromarray(np.uint8(np.rint(srgb*255))).save(folder/'bowl_glaze.png')
    roughness=np.clip(.23+.015*cloud+.47*foot,.16,.79)
    Image.fromarray(np.uint8(np.rint(255*roughness))).save(folder/'bowl_roughness.png')
    texmat(s,material,folder/'bowl_glaze.png')
    tex=Sh.Shader.Define(s,material.GetPath().AppendChild('glaze_roughness'))
    tex.CreateIdAttr('UsdUVTexture');tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(folder/'bowl_roughness.png')))
    tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(Sh.Shader.Get(s,material.GetPath().AppendChild('uv')).ConnectableAPI(),'result')
    tex.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('raw')
    tex.CreateInput('wrapS',Sdf.ValueTypeNames.Token).Set('repeat')
    sh=Sh.Shader.Get(s,material.GetPath().AppendChild('surface'))
    sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).ConnectToSource(tex.ConnectableAPI(),'r')

def grocery_finish(key,index,noise,field,pores,color):
    from scipy.ndimage import gaussian_filter
    h,w=noise.shape
    latitude=(.5-(np.arange(h)+.5)/h)[:,None]*math.pi
    parallel=np.maximum(.15,np.cos(latitude))
    shell=key.startswith('egg')
    radius=.020 if shell else .029
    polar_radius=.025 if shell else .029
    # Match the painted material to the same longitude and latitude as the skin mesh.
    du=math.tau*radius*parallel/w
    dv=math.pi*np.hypot(radius*np.sin(latitude),polar_radius*np.cos(latitude))/h
    fine=gaussian_filter(noise,.56,mode=('reflect','wrap'))
    if shell:
        rng=np.random.default_rng(SEED+430+index)
        sites=rng.random((h,w))<(.0011+.00027*(index%3))*parallel*(1.-.34*np.sin(latitude))
        flecks=gaussian_filter(sites.astype(float),(1.55,1.05),mode=('reflect','wrap'))
        pigment=np.minimum(flecks*10.,1.)*(13.+3.*(index%3))
        color-=pigment[:,:,None]*np.array([1.,1.22,1.08])
        height=(7.*fine-11.*pores)*1e-6
        rough=.56+.025*field+.070*pores+.022*fine
    else:
        height=(3.6*fine-1.4*pores)*1e-6
        rough=.295+.031*field+.018*fine+.017*np.sin(latitude)**4
    # Image rows descend as material v increases upward. Longitude wraps at the seam.
    nx=-(np.roll(height,-1,axis=1)-np.roll(height,1,axis=1))/(2.*du)
    ny=np.gradient(height,axis=0)/dv
    normal=np.stack((nx,ny,np.ones_like(height)),-1)
    normal/=np.linalg.norm(normal,axis=2,keepdims=True)
    return normal,np.clip(rough,.18,.84)

def stem_attachment(s,key,index,folder):
    from PIL import Image
    from scipy.ndimage import gaussian_filter
    from scene import material
    n=96
    v,u=np.mgrid[:n,:n]
    u=(u+.5)/n-.5
    v=.5-(v+.5)/n
    radius=np.hypot(u,v)
    angle=np.arctan2(v,u)
    rng=np.random.default_rng(SEED+730+index)
    grain=gaussian_filter(rng.normal(size=(n,n)),.52)
    cork=np.exp(-(radius/.245)**2)
    vessels=np.exp(-12.*np.sin((5.+index%3)*angle+.6*index+2.4*radius)**2)
    vessels*=np.clip(radius/.075,0.,1.)*np.exp(-(radius/.32)**4)
    color=np.array([123.,106.,63.])+cork[:,:,None]*np.array([42.,26.,17.])
    color+=(grain*8.-vessels*27.)[:,:,None]*np.array([1.,.81,.55])
    texture=folder/(key+'_scar.png')
    Image.fromarray(np.rint(np.clip(color,0.,255.)).astype('u1')).save(texture)
    patch=material(s,'attachment_'+key,(.29,.22,.12),.74)
    texmat(s,patch,texture)
    return patch

def photograph_materials(s,mat,asset_dir):
    from PIL import Image
    from scipy.ndimage import gaussian_filter
    from scene import material
    from pathlib import Path
    rng=np.random.default_rng(SEED)
    n=512
    y,x=np.mgrid[:n,:n]
    for i,(key,base,scatter,contrast) in enumerate([('egg'+str(j),c,2.1,2.8) for j,c in enumerate([(211,178,140),(218,188,157),(196,154,114),(226,204,178),(209,166,128),(218,181,148)])]+[('tomato'+str(j),c,2.,5.5) for j,c in enumerate([(193,48,24),(173,41,23),(208,65,29),(182,45,25)])]+[('loaf',(166,105,56),6.,8.)]):
        noise=rng.normal(size=(n,n));field=gaussian_filter(noise,10,mode='wrap');field/=field.std()
        pores=np.maximum(0,-noise-1.2)
        col=np.array(base)+((field*contrast+noise*scatter-pores*(20 if key.startswith('egg') else 7))[:,:,None])*np.array([1.,.76,.54])
        if key=='loaf':
            xx=(x/n-.5)*.214;angle=(y/n-.5)*math.tau
            yy=.039*np.cos(angle);zz=.034+.045*np.sin(angle)
            split=score_depth(xx,yy,zz)/.00165
            browned=np.clip((zz-.044)/.035,0,1)
            speck=np.maximum(0,-gaussian_filter(noise,.6)-.75)
            col+=split[:,:,None]*np.array([42.,44.,36.])-browned[:,:,None]*np.array([7.,9.,7.])-speck[:,:,None]*np.array([43.,29.,19.])
        if key.startswith('tomato'):
            fruit_index=TOMATOES.index(key)
            angle=x*math.tau/n
            shoulder=np.exp(-(y/n/.108)**2)*(.68+.32*np.cos((5+fruit_index%3)*angle+fruit_index))
            col+=shoulder[:,:,None]*np.array([12.,14.,-3.])
        rough_path=None
        if key=='loaf':
            gy,gx=np.gradient(gaussian_filter(noise,.65)+pores*.4)
            norm=np.stack([-gx*.16,gy*.16,np.ones_like(gx)],-1)
            norm/=np.linalg.norm(norm,axis=2,keepdims=True)
        else:
            norm,rough=grocery_finish(key,i,noise,field,pores,col)
            rough_path=asset_dir/(key+'_rough.png')
            Image.fromarray(np.rint(255*rough).astype('u1')).save(rough_path)
        Image.fromarray(np.clip(col,0,255).astype('u1')).save(asset_dir/(key+'.png'))
        Image.fromarray(np.rint((norm*.5+.5)*255).astype('u1')).save(asset_dir/(key+'_n.png'))
        mat[key]=material(s,'surface_'+key,(.5,.4,.3),.55 if key.startswith('egg') else .31 if key.startswith('tomato') else .77)
        texmat(s,mat[key],asset_dir/(key+'.png'),asset_dir/(key+'_n.png'),rough_path)
        if key in TOMATOES:
            mat[key+'_scar']=stem_attachment(s,key,TOMATOES.index(key),asset_dir)
    y,x=np.mgrid[:48,:512]
    weave=(2.7*np.cos(x*math.pi+.5*np.sin(y*1.1))+3.2*np.cos(y*1.8+.4*np.sin(x*.8))
           +rng.normal(0,1.7,x.shape))
    seam=((abs(y-5)<1.5)|(abs(y-42)<1.5))*np.maximum(0,np.cos(x*math.pi/5))*18.
    web=np.clip(np.array([43.,79.,68.])+(weave+seam)[:,:,None],0,255).astype('u1')
    Image.fromarray(web).save(asset_dir/'handle_webbing.png')
    texmat(s,mat['webbing'],asset_dir/'handle_webbing.png')

def produce(s,k,i,mat):
    from scene import mesh,vec,bind,collide
    from pxr import UsdPhysics as P
    egg=k in EGGS
    rings,around=28,60
    v=[];st=[];faces=[]
    for j in range(rings+1):
        phi=-math.pi*.5+.001+j*(math.pi-.002)/rings
        t=math.sin(phi);r=math.cos(phi)
        for h in range(around+1):
            a=2*math.pi*h/around
            if egg:
                radius=.020*r*(1-.095*t+.006*math.cos(3*a+i)*r)
                z=.025*t
            else:
                radius=.029*r*(1+.055*math.cos((5+i%3)*a+i)*(.24+.76*t*t))
                z=.029*t-.0048*max(0.,t)**9+.0018*math.cos(5*a+i)*r*t**4
            v.append([radius*math.cos(a),radius*math.sin(a),z]);st.append((h/around,j/rings))
            if j and h:
                idx=j*(around+1)+h;faces.append((idx-around-2,idx-around-1,idx,idx-1))
    scale=np.array([1+.017*math.sin(2*i),1.,1+.028*math.cos(i)]) if egg else np.array([1+.032*math.sin(i),1.,.92+.043*math.cos(i)])
    v=np.asarray(v)*scale
    native=s.GetPrimAtPath(path(k)+'/shell')
    P.CollisionAPI(native).CreateCollisionEnabledAttr(False)
    from scipy.spatial import ConvexHull
    shell=v[ConvexHull(v).vertices]
    # Preserve the skin's support extrema within the native convex polygon
    # limit. Add the currently least well represented actual surface point.
    chosen=list(dict.fromkeys([*shell.argmin(0),*shell.argmax(0)]))
    while len(chosen)<126:
        planes=ConvexHull(shell[chosen]).equations
        distance=(shell@planes[:,:3].T+planes[:,3]).max(1)
        chosen.append(int(np.argmax(distance)))
    hull_points=shell[chosen];hull=ConvexHull(hull_points)
    hull_faces=[]
    for tri,plane in zip(hull.simplices,hull.equations):
        a,b,c=map(int,tri);p0,p1,p2=hull_points[tri]
        hull_faces.append((a,b,c) if np.cross(p1-p0,p2-p0)@plane[:3]>0 else (a,c,b))
    proxy=mesh(s,path(k)+'/shell_contact',hull_points,hull_faces,None)
    proxy.MakeInvisible();collide(proxy)
    P.MeshCollisionAPI(proxy.GetPrim()).CreateApproximationAttr('convexHull')
    native.SetActive(False)
    g=mesh(s,path(k)+'/surface',v,faces,mat[k]);uv(g,st)
    if egg:egg_interior(s,k,v,faces)
    if not egg:
        # The shoulders and lower pulp share the same convex native contact envelope.
        for child in s.GetPrimAtPath(path(k)).GetChildren():
            if child.GetName().startswith('leaf'):child.SetActive(False)
        # Lay the corky stem attachment onto triangles of this fruit's crown.
        # Retain the barycentric attachments so the scar follows skin pressure.
        from scipy.spatial import Delaunay
        crown=np.arange((rings-3)*(around+1),len(v)).reshape(4,around+1)[:,:-1].ravel()
        crown_xy=v[crown,:2]
        scar_xy=[(0.,0.)];relief=[.00036];scar_faces=[]
        for ring,(radius,rise) in enumerate([(.0011,.00032),(.0026,.00017),(.0042,.00006)]):
            for h in range(36):
                a=h*math.tau/36
                rr=radius*(1+.24*math.cos((5+i%3)*a+i))*(.94+.04*i)
                scar_xy.append((rr*math.cos(a)*scale[0],rr*math.sin(a)*scale[1]))
                relief.append(rise*(1+.22*math.sin(3*a+i)))
                ix=1+ring*36+h;next_ix=1+ring*36+(h+1)%36
                scar_faces.append((0,ix,next_ix) if ring==0 else (ix-36,ix,next_ix,next_ix-36))
        xy=np.asarray(scar_xy);tri=Delaunay(crown_xy);cells=tri.find_simplex(xy)
        if np.any(cells<0):raise ValueError('Scar extends outside tomato crown')
        T=tri.transform[cells];ab=np.einsum('nij,nj->ni',T[:,:2],xy-T[:,2])
        weights=np.column_stack((ab,1-ab.sum(axis=1)))
        ids=crown[tri.simplices[cells]]
        scar=np.einsum('nij,ni->nj',v[ids],weights);scar[:,2]+=relief
        g=mesh(s,path(k)+'/stalk_scar',scar,scar_faces,mat[k+'_scar'])
        uv(g,.5+xy/.012)
        prim=g.GetPrim()
        prim.CreateAttribute('skin:triangles',Sdf.ValueTypeNames.Int3Array).Set(Vt.Vec3iArray.FromNumpy(ids.astype('i')))
        prim.CreateAttribute('skin:weights',Sdf.ValueTypeNames.Float3Array).Set(Vt.Vec3fArray.FromNumpy(weights.astype('f')))

def wood_panel(s,p,c,size,material):
    """Rounded laminated panels with real rolled edges and aligned material coordinates."""
    from scene import mesh,collide
    from scipy.spatial import ConvexHull
    h=np.asarray(size)/2
    r=min(.003,min(h)*.55)
    direction=np.array([(x,y,z) for x in (-1,0,1) for y in (-1,0,1) for z in (-1,0,1) if (x,y,z)!=(0,0,0)],float)
    direction/=np.linalg.norm(direction,axis=1)[:,None]
    pts=np.array([np.array([i,j,k])*(h-r)+d*r for i in (-1,1) for j in (-1,1) for k in (-1,1) for d in direction])
    hull=ConvexHull(pts)
    faces=[];st=[]
    for tri,plane in zip(hull.simplices,hull.equations):
        idx=tri.tolist()
        if np.dot(np.cross(pts[idx[1]]-pts[idx[0]],pts[idx[2]]-pts[idx[0]]),plane[:3])<0:idx.reverse()
        faces.append(idx)
        dim=np.argmax(np.abs(plane[:3]));u,v=[i for i in range(3) if i!=dim]
        st.extend([((pts[ix,u]+c[u])*3.3,(pts[ix,v]+c[v])*4.1) for ix in idx])
    g=mesh(s,p,pts+c,faces,material)
    uv(g,st,'faceVarying');collide(g)

def egg_interior(s,k,v,faces):
    """Albumen restrained by the membrane and a distinct yolk inside the intact shell."""
    from scene import mesh,material
    albumen=material(s,'egg_membrane',(.52,.43,.26),.31)
    yolk=material(s,'egg_yolk',(.78,.29,.022),.36)
    v=np.asarray(v)
    mesh(s,path(k)+'/membrane',v*.981,faces,albumen)
    g=G.Sphere.Define(s,path(k)+'/yolk')
    g.CreateRadiusAttr(.012);g.AddTranslateOp().Set(Gf.Vec3d(0.,0.,-.002))
    Sh.MaterialBindingAPI.Apply(g.GetPrim()).Bind(yolk)

def fissure(g,rest,point,energy):
    """Open connected shell faces around the measured impact. The membrane remains intact."""
    from pxr import Vt
    rings,around=28,60
    normal=point/max(1e-12,np.linalg.norm(point))
    latitude=math.asin(np.clip(normal[2],-1,1))
    center=int(round((latitude+math.pi/2)/math.pi*rings))
    azimuth=math.atan2(normal[1],normal[0])%math.tau
    col=int(np.clip(round(around*azimuth/math.tau),2,around-3))
    span=int(np.clip(2+energy/.00065,3,8))
    lo=max(1,min(rings-3,center-span))
    hi=min(rings-1,max(lo+2,center+span))
    opening=min(.0018,.00045+.17*energy)
    points=rest.tolist()
    face_index=np.asarray(g.GetFaceVertexIndicesAttr().Get()).reshape((-1,4)).copy()
    cracked_area=0.
    for j in range(lo,hi+1):
        ix=j*(around+1)+col
        tangent=np.array([-rest[ix,1],rest[ix,0],0.])
        tangent/=max(1e-12,np.linalg.norm(tangent))
        w=math.sin(math.pi*(j-lo)/(hi-lo))
        edge=opening*w*(.85+.15*math.cos(j*2.1))
        points[ix]=(rest[ix]-.5*tangent*edge).tolist()
        new=len(points);points.append((rest[ix]+.5*tangent*edge).tolist())
        for row in (j-1,j):
            face=row*around+col
            if 0<=face<len(face_index):face_index[face,face_index[face]==ix]=new
        if j>lo:cracked_area+=np.linalg.norm(rest[ix]-rest[ix-around-1])*.00033
    g.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.asarray(points,'f')))
    g.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(face_index.astype('i').ravel()))
    # Vertex UVs follow each duplicated lip.
    st=G.PrimvarsAPI(g).GetPrimvar('st');old=np.array(st.Get())
    st.Set(Vt.Vec2fArray.FromNumpy(np.concatenate([old,old[[j*(around+1)+col for j in range(lo,hi+1)]]]).astype('f')))
    return {'opening_m':opening,'fracture_area_m2':float(cracked_area),'impact_normal_local':normal.tolist(),'available_J':energy}

def score_depth(x,y,z):
    """Shallow expansion fissures on the upper baked crust, in metres."""
    ridge=np.zeros_like(np.asarray(x,dtype=float))
    for pos,skew,length in [(-.065,.48,.032),(-.022,.62,.040),(.024,.57,.039),(.066,.38,.029)]:
        dx=x-pos-skew*y-.0012*np.sin(155*y+pos*31.)
        ridge+=np.exp(-((dx/.0029)**2+(y/length)**6))
    return .00165*np.clip((z-.049)/.025,0,1)*np.minimum(1,ridge)

def refine_loaf(g,baseline):
    from scipy.interpolate import CubicSpline,PchipInterpolator
    around=96
    rings=baseline.reshape(-1,24,3)
    knots=np.linspace(0,1,25);u=np.arange(around)/around
    circle=CubicSpline(knots,np.concatenate((rings,rings[:,:1]),axis=1),bc_type='periodic',axis=1)(u)
    zs=np.linspace(0,.079,34)
    contours=PchipInterpolator(rings[:,0,2],circle,axis=0)(zs)
    v=contours.reshape(-1,3);x,y,z=v.T.copy()
    v[:,2]-=score_depth(x,y,z)
    # Real shape irregularity follows the baked skin and stays below 0.5 mm.
    texture=np.sin(292*x+21*y)*np.sin(249*y-42*x)*np.clip((z-.015)/.04,0,1)
    v[:,2]+=.00038*texture
    faces=[tuple(range(around-1,-1,-1))]
    for j in range(len(zs)-1):
        faces.extend((j*around+i,j*around+(i+1)%around,(j+1)*around+(i+1)%around,(j+1)*around+i) for i in range(around))
    faces.append(tuple(range((len(zs)-1)*around,len(zs)*around)))
    # Unwrap around the LONG axis so that the crown and sides both retain surface area in UV space.
    coordinates=np.stack(((x+.107)/.214,(np.arctan2((v[:,2]-.034)/.045,y/.039)/math.tau+.5)),axis=1)
    st=[]
    for f in faces:
        uvface=coordinates[list(f)].copy()
        if np.ptp(uvface[:,1])>.5:uvface[uvface[:,1]<.5,1]+=1
        st.extend(uvface)
    g.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(v.astype('f')))
    g.GetFaceVertexCountsAttr().Set([len(f) for f in faces]);g.GetFaceVertexIndicesAttr().Set([i for f in faces for i in f])
    g.GetNormalsAttr().Block()
    g.GetDisplayColorAttr().Set([(0.44,.21,.065)]);g.GetDisplayColorPrimvar().SetInterpolation('constant')
    g.CreateSubdivisionSchemeAttr('none');uv(g,st,'faceVarying')

def seed_surface(s,loaf):
    """Batch the original sesame shapes at their original material-space attachment sites."""
    from scene import mesh,material
    pts=[];faces=[]
    for seed in list(loaf.GetPrim().GetChildren()):
        if not seed.GetName().startswith('sesame'):continue
        sphere=G.Sphere(seed);radius=float(sphere.GetRadiusAttr().Get())
        matrix=np.array(G.Xformable(seed).GetLocalTransformation())
        local=[]
        for j in range(8):
            phi=-math.pi/2+math.pi*j/7.
            for i in range(12):
                a=math.tau*i/12
                local.append((radius*math.cos(phi)*math.cos(a),radius*math.cos(phi)*math.sin(a),radius*math.sin(phi),1.))
        transformed=(np.asarray(local)@matrix)[:,:3];offset=len(pts);pts.extend(transformed.tolist())
        for j in range(7):
            faces.extend((offset+j*12+i,offset+j*12+(i+1)%12,offset+(j+1)*12+(i+1)%12,offset+(j+1)*12+i) for i in range(12))
        seed.SetActive(False)
    return mesh(s,path('loaf')+'/seed_coat',pts,faces,material(s,'seed_kernel',(.76,.59,.36),.58))
