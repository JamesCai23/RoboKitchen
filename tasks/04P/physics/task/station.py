from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from pxr import Usd,UsdGeom as U,UsdPhysics as P,UsdShade as S,Gf,Sdf,Vt
from . import scene as sc,poultry

LETTERS='AB'
CODES=('K41','M73')
DATES=('27 DEC 26','29 DEC 26')
BOX_X=(-.269,.269)
PACK_X=(-.119,.119)
PACK_Y=.512
PACK_STAGE=.204
PACK_H=.051
PAN_H=.003
SINK=(-.278,.188)
CUT=(-.014,.036)
MAT_TOP=sc.TOP+.009
LOADS={}
SPOTS={}
CONFIG={}
ENVELOPES={}
GRASPS={}
CENTRE={}
INERTIA={}
BODY_INERTIA={}
GRIP_ARMS={}
def labeltex(file,i,source):
    im=Image.new('RGB',(512,192),'#eee9d7');d=ImageDraw.Draw(im)
    def font(sz):
        try:return ImageFont.truetype('DejaVuSans-Bold.ttf',sz)
        except OSError:return ImageFont.load_default(size=sz)
    d.rectangle((0,0,22,192),fill=('#306f65','#a74f35')[i])
    d.text((38,3),'CHILLED   /   '+('SOURCE' if source else 'SAMPLE'),font=font(25),fill='#3b4340')
    d.text((34,19),CODES[i],font=font(91),fill='#172421',stroke_width=0)
    d.text((291,64),'USE BY',font=font(26),fill='#273535')
    d.text((35,102),DATES[i],font=font(75),fill='#273535')
    im.save(file)
def decal(s,p,xyz,w,h,m,upright=False):
    x,y,z=xyz
    if upright:pts=[(x-w/2,y,z),(x+w/2,y,z),(x+w/2,y-.0018,z+h),(x-w/2,y-.0018,z+h)]
    else:pts=[(x-w/2,y-h/2,z),(x+w/2,y-h/2,z),(x+w/2,y+h/2,z),(x-w/2,y+h/2,z)]
    g=sc.mesh(s,p,pts,[[0,1,2,3]],m)
    U.PrimvarsAPI(g).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,U.Tokens.vertex).Set([(0,0),(1,0),(1,1),(0,1)])
def rigid(s,k,xyz,m):
    SPOTS[k]=np.asarray(xyz);LOADS[k]=m
    return sc.root(s,k,xyz,m)
def plate(s,p,w,d,h,mat):
    sc.slab(s,p+'/Surface',w,d,h,mat,min(.009,d*.15))
    sc.box(s,p+'/Contact',(0,0,h/2),(w-.003,d-.003,h),collision=True,hidden=True)
def cover(s,p,w,d,h,film,rim):
    border=.0045
    rings=[sc.ring(w,d,.009,0),sc.ring(w,d,.009,h),sc.ring(w-2*border,d-2*border,.005,h),
           sc.ring(w-2*border,d-2*border,.005,0)]
    n=len(rings[0]);faces=[]
    for j in range(4):
        for i in range(n):
            u=(i+1)%n;v=(j+1)%4
            faces.append([j*n+i,j*n+u,v*n+u,v*n+i])
    sc.mesh(s,p+'/SealRim',sum(rings,[]),faces,rim)
    window=sc.ring(w-2*border+.0002,d-2*border+.0002,.005,h-.00010)
    sc.mesh(s,p+'/Membrane',window,[list(range(n))],film)
    sc.box(s,p+'/FilmContact',(0,0,h-.00010),(w-2*border,d-2*border,.00020),collision=True,hidden=True)
    for side in (-1,1):
        sc.box(s,p+'/RimX'+str(side+1),(side*(w-border)/2,0,h/2),(border,d-.012,h),collision=True,hidden=True)
        sc.box(s,p+'/RimY'+str(side+1),(0,side*(d-border)/2,h/2),(w-.012,border,h),collision=True,hidden=True)
def scale_displays(s,finishes,out):
    image=Image.new('RGB',(512,480),'#a8bca4');draw=ImageDraw.Draw(image)
    font=ImageFont.truetype('DejaVuSans-Bold.ttf',74)
    draw.text((7,37),'NET g',fill='#1c332a',font=font)
    draw.text((7,268),'TARE g',fill='#1c332a',font=font)
    draw.text((321,67),'HOLD',fill='#304537',font=ImageFont.truetype('DejaVuSans-Bold.ttf',38))
    imagefile=out/'ScaleLegend.png';image.save(imagefile)
    ink=poultry.texmaterial(s,'ScaleLegend',imagefile,.48)
    glass=sc.material(s,'LCDGlass',(.46,.59,.50),.30)
    for L in LETTERS:
        root=U.Xform.Define(s,'/World/Scale'+L+'/Display')
        # Keep the active glass in front of the housing. The front edge
        # rests on the cart and a sloped rear rail bears against the housing.
        display_y,display_z=-.0885,.0128
        root.AddTranslateOp().Set(Gf.Vec3d(0.,display_y,display_z))
        root.AddRotateXOp().Set(32.)
        incline=np.deg2rad(32.)
        rail=[]
        for x in (-.047,.047):
            for y in (-.072,-.0706):
                underside=display_z+(y-display_y)*np.tan(incline)-.0015/np.cos(incline)
                rail.extend([(x,y,.018),(x,y,underside)])
        sc.mesh(s,'/World/Scale'+L+'/DisplayMount',rail,
                [[0,4,6,2],[1,3,7,5],[0,1,5,4],[2,6,7,3],[0,2,3,1],[4,5,7,6]],finishes['Black'])
        path=str(root.GetPath())
        sc.box(s,path+'/Housing',(0,0,0),(.110,.043,.003),finishes['Black'])
        sc.box(s,path+'/Face',(0,0,.00165),(.106,.039,.0005),glass)
        decal(s,path+'/Legend',(-.032,0,.002),.039,.037,ink)
def moulded_properties(prim,key):
    def triangles(faces):
        return np.asarray([(face[0],face[i],face[i+1]) for face in faces for i in range(1,len(face)-1)])
    cover=key.startswith(('Cover','Lid'))
    name='SealRim' if cover else ('Surface' if key.startswith('Label') else 'Moulding')
    mesh=U.Mesh(prim.GetChild(name))
    points=np.asarray(mesh.GetPointsAttr().Get(),'d')
    sizes=np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    faces=np.split(np.asarray(mesh.GetFaceVertexIndicesAttr().Get()),np.cumsum(sizes[:-1]))
    components=[sc.solid_properties(points,triangles(faces),1100.)]
    if cover:
        # Integrate both sides of the physical 0.20 mm film and the solid
        # seal rails. The additional raised lid grip tabs sit on the rails.
        window=np.asarray(U.Mesh(prim.GetChild('Membrane')).GetPointsAttr().Get(),'d');n=len(window)
        film=np.vstack((window-[0,0,.0001],window+[0,0,.0001]))
        sides=[[i,(i+1)%n,(i+1)%n+n,i+n] for i in range(n)]
        closed=[list(range(n-1,-1,-1)),list(range(n,2*n))]+sides
        components.append(sc.solid_properties(film,triangles(closed),920.))
        rim_top=points[:,2].max()
        for child in prim.GetChildren():
            if not child.GetName().startswith('Tab'):continue
            local=np.asarray(U.Xformable(child).GetLocalTransformation())
            dims=np.linalg.norm(local[:3,:3],axis=1);centre=local[3,:3].copy()
            dims[2]=centre[2]+dims[2]/2-rim_top
            if dims[2]<=0:continue
            centre[2]=rim_top+dims[2]/2;kg=float(1100*np.prod(dims))
            components.append((kg,centre,np.diag(kg*(dims@dims-dims**2)/12)))
    total=sum(m for m,c,I in components)
    centre=sum(m*c for m,c,I in components)/total
    tensor=np.zeros((3,3))
    for mass,c,I in components:
        r=c-centre;tensor+=I+mass*((r@r)*np.eye(3)-np.outer(r,r))
    return centre,tensor*(LOADS[key]/total)

def contact_materials(stage):
    specs={'Muscle':(.43,.29,.015),'Board':(.62,.46,.02),'Polymer':(.32,.23,.045),
           'Steel':(.23,.16,.055),'Textile':(.59,.43,.015),'ColdShelf':(.35,.23,.025)}
    materials={}
    for name,(static,dynamic,bounce) in specs.items():
        m=S.Material.Define(stage,'/ContactMaterials/'+name);law=P.MaterialAPI.Apply(m.GetPrim())
        law.CreateStaticFrictionAttr(static);law.CreateDynamicFrictionAttr(dynamic);law.CreateRestitutionAttr(bounce)
        materials[name]=m
    for prim in Usd.PrimRange(stage.GetPrimAtPath('/World')):
        if not prim.HasAPI(P.CollisionAPI):continue
        key=str(prim.GetPath()).split('/')[2]
        if key.startswith('Meat'):material='Muscle'
        elif key=='Mat':material='Board'
        elif key=='Cloth':material='Textile'
        elif key.startswith(('Pack','Cover','Label','Box','Lid')) or key=='KnifeRest':material='Polymer'
        else:material='Steel'
        S.MaterialBindingAPI.Apply(prim).Bind(materials[material],materialPurpose='physics')
    for name in ('Panel_1152','Panel_1153'):
        prim=stage.GetPrimAtPath('/Kitchen/ColdWall/'+name)
        if prim and prim.HasAPI(P.CollisionAPI):
            S.MaterialBindingAPI.Apply(prim).Bind(materials['ColdShelf'],materialPurpose='physics')
def build(s,finishes,refs,out):
    LOADS.clear();SPOTS.clear();CONFIG.clear();ENVELOPES.clear()
    scale_displays(s,finishes,out)
    for i,L in enumerate(LETTERS):
        k='Box'+L;xyz=(BOX_X[i],.025,sc.TOP+.00015)
        s.GetPrimAtPath(sc.path(k)).GetAttribute('xformOp:translate').Set(Gf.Vec3d(*xyz))
        SPOTS[k]=np.array(xyz);LOADS[k]=sc.MASS[k]
    p=sc.root(s,'Mat',(CUT[0],CUT[1],sc.TOP))
    plate(s,p,.318,.137,.009,finishes['Mat'])
    p=sc.root(s,'WashBasin',(*SINK,sc.TOP))
    sc.tub(s,p,.124,.182,.028,finishes['Steel'])
    sc.slab(s,p+'/Water',.117,.173,.018,sc.material(s,'WashWater',(.56,.70,.68),.08,.06,.57))
    for k,(a,child,mass,xyz) in {
        'Knife':('portion_knife0','PortionKnife0',.361,(.277,.189,sc.TOP+.0001)),
        'Cloth':('mat_cloth','MatCloth',.165,(*SINK,sc.TOP+.0102))}.items():
        p=rigid(s,k,xyz,mass)
        prim=s.GetPrimAtPath(p)
        prim.GetReferences().AddReference(str((refs/('runtime/assets/en_04p_'+a+'/model.usdc')).resolve()),'/Asset/'+child)
        # Keep external material targets from the complete model as well.
        look=U.Xform.Define(s,'/Looks_'+k)
        look.GetPrim().GetReferences().AddReference(str((refs/('runtime/assets/en_04p_'+a+'/model.usdc')).resolve()),'/Asset/Looks')
        if k=='Knife':
            edge=s.GetPrimAtPath(p+'/edge');edge.SetActive(False)
            pts=[(x,y,z) for y in (-.049,.049) for x,z in [(-.00013,0),(.00013,0),(.002,.0378),(-.002,.0378)]]
            g=sc.mesh(s,p+'/Blade',pts,[[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]],finishes['Steel'])
            P.CollisionAPI.Apply(g.GetPrim());P.MeshCollisionAPI.Apply(g.GetPrim()).CreateApproximationAttr('convexHull')
            for part,mat in [('Spine','Steel'),('Grip','Black')]:
                S.MaterialBindingAPI.Apply(s.GetPrimAtPath(p+'/'+part)).Bind(finishes[mat])
    bundles=[sc.material(s,'Fibre'+str(j),c,.25+.04*j) for j,c in enumerate([
        (.68,.35,.32),(.64,.29,.27),(.74,.42,.39)])]
    membrane=sc.material(s,'Fascia',(.83,.69,.64),.28)
    skin_shader=S.Shader(s.GetPrimAtPath('/Finishes/Fascia/Surface'))
    skin_shader.CreateInput('clearcoat',Sdf.ValueTypeNames.Float).Set(.31)
    skin_shader.CreateInput('clearcoatRoughness',Sdf.ValueTypeNames.Float).Set(.19)
    dock=sc.root(s,'KnifeRest',(.277,.189,sc.TOP))
    for side in (-1,1):
        for end in (-1,1):
            sc.box(s,dock+'/Guide%d%d'%(side+1,end+1),(side*.0147,end*.032,.024),
                   (.006,.008,.048),finishes['Resin'],True)
    for i,L in enumerate(LETTERS):
        x=PACK_X[i]
        w=.172;d=.112
        for k,source in [('Source',True),('Copy',False)]:
            f=out/(k+L+'.png');labeltex(f,i,source);finishes[k+L]=poultry.texmaterial(s,k+L,f,.62)
        p=rigid(s,'Pack'+L,(x,PACK_Y,sc.SHELF+.00018),.046+i*.004)
        sc.tub(s,p,w,d,PACK_H,finishes['Resin'])
        decal(s,p+'/Batch',(0,-d/2-.0006,.007),.106,.037,finishes['Source'+L],True)
        p=rigid(s,'Cover'+L,(x,PACK_Y,sc.SHELF+PACK_H+.00023),.013+i*.001)
        cover(s,p,w+.001,d+.001,.002,finishes['Film'],finishes['Resin'])
        decal(s,p+'/Original',(-.037,0,.0022),.079,.030,finishes['Source'+L])
        p=rigid(s,'Label'+L,(x+.038,PACK_Y,sc.SHELF+PACK_H+.00255),.002)
        plate(s,p,.073,.034,.0008,finishes['Paper'])
        decal(s,p+'/Ink',(0,0,.00085),.071,.032,finishes['Copy'+L])
        # The loose lids lie on the cart in front of the balance housing.
        # On the second cell the larger lid leaves 10.5 mm behind it and
        # 6.5 mm before the cart's front edge, clear throughout vertical pickup.
        # The outboard offset also clears the tilted scale display and bezel.
        lid_x=(-.285,.285)[i]
        p=rigid(s,'Lid'+L,(lid_x,-.298,sc.TOP+.00014),.013+.003*i)
        cover(s,p,.113+.011*i,.085+.006*i,.003,finishes['Film'],finishes['Box'])
        # Opal stiffener around a clear inspection window.
        for n,sign in enumerate([-1,1]):
            sc.box(s,p+'/Tab'+str(n),(sign*(.054+.0055*i),0,.0018),(.004,.067+.006*i,.0036),finishes['Box'])
        scale,bounds=poultry.anatomy(i)
        f=out/('Tissue'+L+'.png');detail=poultry.atlas(f,i)
        mat=poultry.texmaterial(s,'Muscle'+L,f,.275,detail)
        origin=np.array([x,PACK_Y,sc.SHELF+.0024])
        centers=[];flank_sites=[]
        for j,(lo,hi) in enumerate(zip(bounds,bounds[1:])):
            pts,faces,uv=poultry.geometry(lo,hi,i,scale)
            center=(pts.min(0)+pts.max(0))*.5
            centers.append(center);pts-=center
            from scipy.spatial import ConvexHull
            key='Meat'+L+str(j)
            kg,CENTRE[key],BODY_INERTIA[key]=sc.solid_properties(pts,faces,poultry.DENSITY)
            ENVELOPES[key]=pts[ConvexHull(pts).vertices].copy()
            p=rigid(s,key,origin+center,kg)
            if j<len(bounds)-2:
                face=pts[np.unique(faces[-11*len(poultry.THETA):])]+center
                edge=poultry.profile(hi,poultry.THETA,i)*scale;mid=edge.mean(0)
                targets=mid+.65*(edge[[7,39,70]]-mid)
                distances=np.linalg.norm(face[:,None,:]-targets[None,:,:],axis=2)
                flank_sites.append(face[np.argmin(distances,axis=0)])

            poultry.add(s,p,(pts,faces,uv),mat,(lo,hi),i)
            poultry.fascia(s,p,lo,hi,i,scale,center,membrane)
            poultry.fascicles(s,p,lo,hi,i,scale,center,bundles)
            # Each narrow material section has a convex native interior,
            # leaving the blade clearance for the cohesive response.
            rr=pts.copy()
            if j>0:
                start=poultry.profile(lo,poultry.THETA,i)[:,0].mean()*scale-center[0]
                rr[:,0]=np.maximum(rr[:,0],start+.00245)
            if j<len(bounds)-2:
                end=poultry.profile(hi,poultry.THETA,i)[:,0].mean()*scale-center[0]
                rr[:,0]=np.minimum(rr[:,0],end-.00245)
            rr=poultry.support_vertices(rr,refine_tip=(key=='MeatB0'))
            hull=ConvexHull(rr)
            g=sc.mesh(s,p+'/Proxy0',rr,hull.simplices)
            g.CreateVisibilityAttr('invisible')
            P.CollisionAPI.Apply(g.GetPrim());P.MeshCollisionAPI.Apply(g.GetPrim()).CreateApproximationAttr('convexHull')
        anchors=[]
        for t in bounds[1:-1]:
            section=poultry.profile(t,poultry.THETA,i)*scale
            mid=section.mean(axis=0)
            anchors.append(mid+.63*(section[[7,39,70]]-mid))
        sections=[poultry.profile(b,poultry.THETA,i)*scale for b in bounds[1:-1]]
        for j,sites in enumerate(anchors):
            joint=P.FixedJoint.Define(s,'/World/Bonds/'+L+str(j))
            joint.CreateBody0Rel().SetTargets([sc.path('Meat'+L+str(j))])
            joint.CreateBody1Rel().SetTargets([sc.path('Meat'+L+str(j+1))])
            joint.CreateLocalPos0Attr(Gf.Vec3f(*(sites.mean(0)-centers[j])))
            joint.CreateLocalPos1Attr(Gf.Vec3f(*(sites.mean(0)-centers[j+1])))
            joint.CreateCollisionEnabledAttr(False)
            joint.CreateJointEnabledAttr(True)
        CONFIG[L]=dict(scale=scale,bounds=bounds,centers=np.array(centers),anchors=np.array(anchors),
            flank_sites=flank_sites,planes=[q[:,0].mean() for q in sections],top=[q[:,2].max() for q in sections],
            bottom=[q[:,2].min() for q in sections],
            span_y=[(q[:,1].min(),q[:,1].max()) for q in sections],
            mass_estimate_g=[1000*LOADS['Meat'+L+str(j)] for j in range(len(centers))])
    for k in LOADS:
        if k.startswith('Meat'):
            shape=ENVELOPES[k]
            # Opposing contact pads follow the actual lateral tissue contour.
            lo=shape[np.argmin(shape[:,1])];hi=shape[np.argmax(shape[:,1])]
            sites=np.array([lo,hi]);com=CENTRE[k]
        else:
            if k=='Knife':half,mid,z,cz=.0105,0.,.054,.038
            elif k=='Cloth':half,mid,z,cz=.036,0.,.003,0.
            elif k.startswith('Pack'):half,mid,z,cz=.085,0.,.035,.016
            elif k.startswith('Box'):
                j=LETTERS.index(k[-1]);half,mid,z,cz=.055+.0055*j,0.,sc.BOX_HEIGHT[j]*.80,sc.BOX_HEIGHT[j]*.36
            elif k.startswith('Cover'):half,mid,z,cz=.0864,-.012,.001,.001
            elif k.startswith('Lid'):half,mid,z,cz=.0564+.0055*(k[-1]=='B'),0.,.0015,.0015
            else:half,mid,z,cz=.0363,-.008,.0004,.0004
            sites=np.array([[-half,mid,z],[half,mid,z]])
            com=np.array([0.,0.,cz])
        prim=s.GetPrimAtPath(sc.path(k))
        moulded=k.startswith(('Pack','Box','Lid','Cover','Label'))
        if moulded:com,BODY_INERTIA[k]=moulded_properties(prim,k)
        GRASPS[k]=sites;CENTRE[k]=com
        props=P.MassAPI(prim);props.CreateCenterOfMassAttr(Gf.Vec3f(*com))
        bounds=U.BBoxCache(0,['default','render']).ComputeUntransformedBound(prim).ComputeAlignedRange()
        dims=np.array(bounds.GetSize());diag=LOADS[k]*(dims@dims-dims**2)/12
        GRIP_ARMS[k]=np.clip(.3*dims[:2],[.001,.001],[.021,.028])
        axes=Gf.Quatf(1.)
        if moulded:
            # Reflection symmetry about both midplanes makes the package
            # body axes its principal axes.
            diag=np.diag(BODY_INERTIA[k])
            if np.max(np.abs(BODY_INERTIA[k]-np.diag(diag)))>2e-10:raise ValueError('Asymmetric package '+k)
        elif k.startswith('Meat'):
            from scipy.spatial.transform import Rotation
            diag,basis=np.linalg.eigh(BODY_INERTIA[k])
            if diag.min()<=0.:raise ValueError('Non-positive tissue inertia for '+k)
            if np.linalg.det(basis)<0:basis[:,0]*=-1
            quat=Rotation.from_matrix(basis).as_quat()
            axes=Gf.Quatf(float(quat[3]),Gf.Vec3f(*quat[:3]))
        else:
            diag=np.maximum(diag,1e-9)
            BODY_INERTIA[k]=np.diag(diag)
        INERTIA[k]=diag
        props.CreateDiagonalInertiaAttr(Gf.Vec3f(*diag))
        props.CreatePrincipalAxesAttr(axes)
    contact_materials(s)
    return s
