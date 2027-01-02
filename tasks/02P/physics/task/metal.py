"""Kitchen metalwork in metres. The inspection panes are sealed into real openings."""
from math import pi,sin,cos,sqrt
import numpy as np
from scipy.spatial import Delaunay
from pxr import UsdGeom,UsdShade,UsdPhysics,UsdLux,Gf,Sdf,Vt
from spec import *
def mat(s,name,rgb,metal,rough,opacity=1.,ior=1.5):
    m=UsdShade.Material.Define(s,'/World/Prep/Materials/'+name)
    sh=UsdShade.Shader.Define(s,m.GetPath().AppendChild('Surface'));sh.CreateIdAttr('UsdPreviewSurface')
    for key,typ,val in [('diffuseColor','Color3f',Gf.Vec3f(*rgb)),('metallic','Float',metal),('roughness','Float',rough),('opacity','Float',opacity),('ior','Float',ior)]:
        sh.CreateInput(key,getattr(Sdf.ValueTypeNames,typ)).Set(val)
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
    return m
def transmitting(m,tint,ior,rough,depth):
    sh=UsdShade.Shader.Define(m.GetPrim().GetStage(),m.GetPath().AppendChild('OpticalGlass'))
    sh.SetSourceAsset(Sdf.AssetPath('OmniGlass.mdl'),'mdl')
    sh.SetSourceAssetSubIdentifier('OmniGlass','mdl')
    for key,typ,value in [('glass_color','Color3f',Gf.Vec3f(*tint)),('glass_ior','Float',ior),('frosting_roughness','Float',rough),('depth','Float',depth),('thin_walled','Bool',False)]:
        sh.CreateInput(key,getattr(Sdf.ValueTypeNames,typ)).Set(value)
    sh.CreateOutput('out',Sdf.ValueTypeNames.Token)
    m.CreateSurfaceOutput('mdl').ConnectToSource(sh.ConnectableAPI(),'out')
def bind(p,m):
    UsdShade.MaterialBindingAPI.Apply(p).Bind(m)
def mesh(s,path,pts,faces,m):
    g=UsdGeom.Mesh.Define(s,path)
    g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(pts,dtype='f')))
    g.CreateFaceVertexCountsAttr([len(f) for f in faces]);g.CreateFaceVertexIndicesAttr(np.concatenate(faces).tolist())
    g.CreateSubdivisionSchemeAttr('none');g.CreateDoubleSidedAttr(True)
    bind(g.GetPrim(),m);return g
def lathe(s,path,profile,angles,m):
    pts=[(r*cos(a),r*sin(a),z) for a in angles for r,z in profile]
    n=len(profile)
    faces=[[i*n+j,(i+1)*n+j,(i+1)*n+j+1,i*n+j+1] for i in range(len(angles)-1) for j in range(n-1)]
    return mesh(s,path,pts,faces,m)
def tube(s,path,centers,r,m,n=14):
    c=np.array(centers);t=np.gradient(c,axis=0);t/=np.linalg.norm(t,axis=1)[:,None]
    ref=np.eye(3)[np.argmin(abs(t).sum(axis=0))]
    b=np.cross(t,ref);b/=np.linalg.norm(b,axis=1)[:,None];a=np.cross(b,t)
    ang=np.arange(n)*2*pi/n
    pts=(c[:,None,:]+r*(a[:,None,:]*np.cos(ang)[None,:,None]+b[:,None,:]*np.sin(ang)[None,:,None])).reshape(-1,3)
    faces=[[i*n+j,i*n+(j+1)%n,(i+1)*n+(j+1)%n,(i+1)*n+j] for i in range(len(c)-1) for j in range(n)]
    g=mesh(s,path,pts,faces,m)
    normals=(a[:,None,:]*np.cos(ang)[None,:,None]+b[:,None,:]*np.sin(ang)[None,:,None]).reshape(-1,3)
    g.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.astype('f')))
    g.SetNormalsInterpolation('vertex')
    return g

def bent_handle(s,path,segments,radius,material):
    rods=[]
    for name in segments:
        shape=UsdGeom.Cylinder.Get(s,path+'/'+name)
        xf=shape.GetLocalTransformation()
        half=shape.GetHeightAttr().Get()*.5
        ends=[np.array(xf.Transform(Gf.Vec3d(0,0,z))) for z in (-half,half)]
        rods.append(ends);UsdGeom.Imageable(shape).MakeInvisible()
    if min(np.linalg.norm(rods[0][0]-v) for v in rods[1])<min(np.linalg.norm(rods[0][1]-v) for v in rods[1]):
        rods[0].reverse()
    for a,b in zip(rods,rods[1:]):
        if np.linalg.norm(a[1]-b[1])<np.linalg.norm(a[1]-b[0]):b.reverse()
    knots=[rods[0][0],*[(a[1]+b[0])*.5 for a,b in zip(rods,rods[1:])],rods[-1][1]]
    line=[knots[0]]
    for prev,mid,nxt in zip(knots,knots[1:],knots[2:]):
        u,v=prev-mid,nxt-mid
        trim=min(radius*1.35,np.linalg.norm(u)*.38,np.linalg.norm(v)*.38)
        a=mid+trim*u/np.linalg.norm(u);b=mid+trim*v/np.linalg.norm(v)
        line.extend((1-t)**2*a+2*(1-t)*t*mid+t*t*b for t in np.linspace(0,1,8))
    line.append(knots[-1])
    tube(s,path+'/Bent'+segments[0],line,radius,material,24)

def plate(s,path,r,holes,z,thickness,m,domed=False):
    xy=[];rings=[]
    for x,y,rad,n in [(0,0,r,128),*holes]:
        idx=len(xy);ang=np.arange(n)*2*pi/n
        xy.extend(zip(x+rad*np.cos(ang),y+rad*np.sin(ang)));rings.append(np.arange(idx,idx+n))
    if domed:
        for frac in np.arange(.10,.99,.10):
            for a in np.arange(60)*2*pi/60:
                x,y=r*frac*cos(a),r*frac*sin(a)
                if all((x-hx)**2+(y-hy)**2>(hr+.001)**2 for hx,hy,hr,_ in holes):xy.append((x,y))
    xy=np.array(xy);tri=Delaunay(xy).simplices
    centers=xy[tri].mean(axis=1)
    keep=np.ones(len(tri),bool)
    for x,y,rad,n in holes:keep&=((centers-[x,y])**2).sum(axis=1)>(rad*np.cos(pi/n))**2
    tri=tri[keep];n=len(xy);h=z+(.022*(1-(xy**2).sum(1)/r**2)**1 if domed else np.zeros(n))
    pts=np.vstack((np.column_stack((xy,h)),np.column_stack((xy,h-thickness))))
    faces=list(tri)+list(tri[:,::-1]+n)
    for ring in rings:
        for i,j in zip(ring,np.roll(ring,-1)):faces.append([i,j,j+n,i+n])
    return mesh(s,path,pts,faces,m)
# Single-line die engravings wrapped on the cylindrical vessel wall.
GLYPH={'0':[[(0,1),(.7,1),(.7,0),(0,0),(0,1)]],
       '1':[[(.05,.8),(.38,1),(.38,0)]],
       '2':[[(0,.82),(.1,1),(.6,1),(.7,.84),(.68,.62),(0,0),(.7,0)]],
       '3':[[(0,.93),(.16,1),(.65,.96),(.7,.68),(.45,.5),(.7,.34),(.68,.09),(.48,0),(0,.04)]],
       '4':[[(.54,0),(.54,1),(0,.32),(.74,.32)]],
       '5':[[(.68,1),(.06,1),(0,.52),(.48,.56),(.7,.4),(.67,.12),(.5,0),(0,.03)]],
       '6':[[(.67,.94),(.39,1),(.1,.76),(0,.31),(.11,.05),(.5,0),(.69,.16),(.68,.42),(.48,.55),(.03,.46)]],
       '7':[[(0,1),(.7,1),(.20,0)]],
       '8':[[(.15,.5),(0,.7),(.05,.93),(.34,1),(.62,.94),(.7,.69),(.53,.50),(.11,.48),(0,.30),(.11,.05),(.35,0),(.64,.09),(.7,.31),(.53,.50)]],
       '9':[[(.04,.04),(.33,0),(.58,.23),(.7,.71),(.61,.93),(.35,1),(.05,.9),(0,.64),(.16,.5),(.63,.55)]],
       'm':[[(0,0),(0,.62),(.04,.41),(.20,.62),(.35,.55),(.35,0)],[(.35,.38),(.52,.62),(.68,.54),(.68,0)]],
       'L':[[(0,1),(0,0),(.68,0)]], ' ':[]}
def engrave(s,path,caption,r,angle,z,h,ink):
    pts=[];faces=[]
    for n,ch in enumerate(caption):
        for stroke in GLYPH[ch]:
            for (x,y),(u,v) in zip(stroke,stroke[1:]):
                d=np.array([u-x,v-y]);normal=np.array([-d[1],d[0]])*.055/max(1e-9,np.linalg.norm(d))
                corners=np.array([(x,y),(u,v),(u,v),(x,y)])+np.outer([1,1,-1,-1],normal)
                idx=len(pts)
                for a,b in corners:
                    theta=angle+(n*.96+a)*h/r
                    pts.append([r*cos(theta),r*sin(theta),z+b*h])
                faces.append([idx+3,idx+2,idx+1,idx])
    mesh(s,path,pts,faces,ink)
def workpieces(s,box):
    steel=mat(s,'SpunSteel',(.44,.49,.52),.84,.24)
    frost=mat(s,'FrostedEtch',(.84,.86,.87),.04,.48)
    dark=mat(s,'EtchedSteel',(.12,.13,.14),.65,.35)
    satin=mat(s,'PickledSatinInterior',(.53,.57,.59),.46,.50)
    glass=mat(s,'Borosilicate',(.73,.90,.90),.02,.07,.18,1.47)
    clear=mat(s,'Water',(.38,.72,.80),.03,.08,.52,1.333)
    transmitting(glass,(.999,.9998,.9996),1.47,.008,.0002)
    water_shader=UsdShade.Shader.Define(s,clear.GetPath().AppendChild('ClearWater'))
    water_shader.SetSourceAsset(Sdf.AssetPath('OmniSurfacePresets.mdl'),'mdl')
    water_shader.SetSourceAssetSubIdentifier('OmniSurface_ClearWater','mdl')
    water_shader.CreateInput('specular_reflection_ior',Sdf.ValueTypeNames.Float).Set(1.333)
    water_shader.CreateInput('specular_reflection_roughness',Sdf.ValueTypeNames.Float).Set(.025)
    water_shader.CreateOutput('out',Sdf.ValueTypeNames.Token)
    clear.CreateSurfaceOutput('mdl').ConnectToSource(water_shader.ConnectableAPI(),'out')
    opal=mat(s,'OpalLightGuide',(.65,.71,.70),.02,.58)
    # Eased stone profile with a continuous planar UV map on the working face.
    stone=UsdShade.Material.Get(s,'/World/Finish/quartz')
    collider=s.GetPrimAtPath('/World/Prep/Board');UsdGeom.Imageable(collider).MakeInvisible()
    pts=[];faces=[]
    for inset,z in ((.003,TOP-.036),(0.,TOP-.033),(0.,TOP-.002),(.0006,TOP-.0007),(.002,TOP)):
        for sx,sy,begin in ((1,1,0),(-1,1,90),(-1,-1,180),(1,-1,270)):
            for a in np.radians(np.linspace(begin,begin+90,12)):
                pts.append((sx*.678+(.017-inset)*cos(a),-1.025+sy*.278+(.017-inset)*sin(a),z))
    n=48
    for j in range(4):
        for q in range(n):
            u=(q+1)%n;faces.append((j*n+q,j*n+u,(j+1)*n+u,(j+1)*n+q))
    faces.extend([list(range(n-1,-1,-1)),list(range(4*n,5*n))])
    top=mesh(s,'/World/Prep/BoardStone',pts,faces,stone)
    uv=UsdGeom.PrimvarsAPI(top).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'vertex')
    uv.Set([(float((x+.695)/1.39),float((y+1.32)/.59)) for x,y,z in pts])
    for k in ('shell','MouthGlass'):
        bind(s.GetPrimAtPath(PATH['jug']+'/'+k),glass)
    for k in ('a','b'):
        base=PATH[k];r=R[k];ir=INSERT[k];rim=LIP[k]
        s.GetPrimAtPath(base+'/vessel').SetActive(False)
        for side in range(2):
            bent_handle(s,base,['ear'+str(side)+str(j) for j in range(5)],.0073,steel)
            UsdGeom.Imageable(s.GetPrimAtPath(base+'/grip'+str(side))).MakeInvisible()
        # Front gauge spanning 25 degrees, flanged into the stainless wall.
        center=-pi/2;half=.69
        full=np.linspace(0,2*pi,145);front=np.linspace(center-half,center+half,19)
        rest=np.linspace(center+half,center+2*pi-half,137)
        outer=r+.005
        # Radial tool marks in the wetted floor follow the constant metal
        # thickness. Their micrometre-scale relief remains on the substrate.
        floor_profile=[(.00001,.001),(r-.004,.001),(outer,.006),(outer,.010),(r,.010),(r,.008)]
        rr=np.linspace(r-.00012,.00001,421)
        for radius in rr:
            relief=.000012*sin(radius*2*pi/.00121)+.000004*cos(radius*2*pi/.00074)
            floor_profile.append((radius,.008+relief))
        # The basal land follows the same ground bore as the sight glass;
        # the lowest 2 mm of pane is captured in the opaque foot casting.
        ground_angles=np.arctan2(bore_section(k)[1][:,1],bore_section(k)[1][:,0])%(2*pi)
        base_angles=np.r_[np.sort(ground_angles),min(ground_angles)+2*pi]
        bottom=lathe(s,base+'/Base',floor_profile,base_angles,steel)
        points=np.array(bottom.GetPointsAttr().Get()).reshape(len(base_angles),len(floor_profile),3)
        theta=(base_angles+pi)%(2*pi)-pi
        relief=bore_radius(k,theta)-r
        for v,(radius,zz) in enumerate(floor_profile[4:],start=4):
            points[:,v,:2]*=(1+relief/radius*np.clip((radius-r+.003)/.003,0,1))[:,None]
        bottom.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points.reshape(-1,3).astype('f')))
        # A sealed rear light port illuminates the lower chamber through the
        # liquid. Its wet face is flush with the original bore, as is the
        # front gauge. The unchanged wall colliders back both pressure seals.
        rear_mid=pi/2;rear_half=.53;low,high=.010,.061
        rest=np.unique(np.r_[rest,rear_mid-rear_half,rear_mid+rear_half])
        profile=[(outer,low),(outer,high),(outer,rim-.004),(r,rim-.004),(r,high),(r,low)]
        points=[(rr*cos(a),rr*sin(a),z) for a in rest for rr,z in profile]
        faces=[];inside=[]
        for i,(a0,a1) in enumerate(zip(rest,rest[1:])):
            port=abs((a0+a1)/2-rear_mid)<rear_half
            for j in range(5):
                if port and j in (0,4):continue
                if j>=3:inside.append(len(faces))
                faces.append([6*i+j,6*(i+1)+j,6*(i+1)+j+1,6*i+j+1])
        wall=mesh(s,base+'/Wall',points,faces,steel)
        for shape,indices in [(bottom,[i*(len(floor_profile)-1)+j for i in range(len(base_angles)-1) for j in range(5,len(floor_profile)-1)]),(wall,inside)]:
            subset=UsdShade.MaterialBindingAPI(shape).CreateMaterialBindSubset('InnerFinish',indices)
            bind(subset.GetPrim(),satin)
        arc=rest[abs(rest-rear_mid)<=rear_half+1e-10]
        lathe(s,base+'/RearSightPane',[(r+.002,low),(r+.002,high),(r,high),(r,low),(r+.002,low)],arc,glass)
        lathe(s,base+'/RearDiffuser',[(r+.007,low),(r+.007,high),(r+.003,high),(r+.003,low),(r+.007,low)],arc,opal)
        lathe(s,base+'/RearLampCase',[(r+.003,low-.001),(r+.008,low-.001),(r+.009,low+.001),
                                     (r+.009,high-.001),(r+.008,high+.001),(r+.003,high+.001)],arc,dark)
        # Illuminate the dry-side backing across its curved surface. The
        # source sits in the side rail and does not face the inspection lens.
        lamp=UsdLux.DiskLight.Define(s,base+'/RearIlluminator')
        lamp.CreateRadiusAttr(.0035);lamp.CreateIntensityAttr(1900.)
        lamp.CreateColorAttr(Gf.Vec3f(.96,.99,1.))
        eye=Gf.Vec3d(-r*sin(rear_half),(r+.003)*cos(rear_half),(low+high)/2)
        lamp.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye,Gf.Vec3d(.014,r+.004,.029),Gf.Vec3d(0,0,1)).GetInverse())
        z=sight_mark(k)
        # Curved inset borosilicate pane, ground only under the caption. The
        # uninterrupted right side lets the real liquid edge cross the etch.
        front=bore_section(k)[0]
        outer_glass=r+.0022
        profile=[(outer_glass,.008),(outer_glass,z-.00022),(outer_glass,z),(outer_glass,z+.00022),
                 (outer_glass,.085),(r,.085),(r,.008),(outer_glass,.008)]
        pane=lathe(s,base+'/Gauge',profile,front,glass)
        points=np.array(pane.GetPointsAttr().Get()).reshape(len(front),len(profile),3)
        # The inner faces of one narrow sector form real longitudinal prisms.
        # Their interface reflects at 45 degrees when dry and transmits when
        # wetted. Both media use constant indices at every point in the run.
        points[:,5:7,:2]*=(bore_radius(k,front)/r)[:,None,None]
        arc_pos=(front-center)*r
        spans=[np.flatnonzero((arc_pos>=lo)&(arc_pos<=hi)) for lo,hi in ((-.044,.0012),(.0253,.034))]
        engraved=[int(i) for span in spans for i in span[:-1]]
        points[np.concatenate(spans),2,:2]*=(outer_glass-.00018)/outer_glass
        pane.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points.reshape(-1,3).astype('f')))
        last=len(profile)*(len(front)-1)
        idx=list(pane.GetFaceVertexIndicesAttr().Get());counts=list(pane.GetFaceVertexCountsAttr().Get())
        cap=list(range(len(profile)-1))
        pane.GetFaceVertexIndicesAttr().Set(idx+cap+[last+j for j in reversed(cap)])
        pane.GetFaceVertexCountsAttr().Set(counts+[len(cap),len(cap)])
        etched=[i*(len(profile)-1)+j for i in engraved for j in (1,2)]
        subset=UsdShade.MaterialBindingAPI(pane).CreateMaterialBindSubset('GroundLine',etched)
        bind(subset.GetPrim(),frost)
        # Two fixed grazing illuminators in the upper side seals light the
        # matte lower wall and return light through the gauge even after seating.
        for sign in (-1,1):
            lamp=UsdLux.DiskLight.Define(s,base+('/SightLeft' if sign<0 else '/SightRight'))
            lamp.CreateRadiusAttr(.009);lamp.CreateIntensityAttr(6800.)
            lamp.CreateColorAttr(Gf.Vec3f(.97,.986,1.))
            eye=Gf.Vec3d(sign*r*.53,-r*.80,.079)
            lamp.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye,Gf.Vec3d(-sign*r*.26,r*.59,.024),Gf.Vec3d(0,0,1)).GetInverse())
        lathe(s,base+'/GaugeHeader',[(outer,.085),(outer,rim-.004),(r,rim-.004),(r,.085)],front,steel)
        for j,a in enumerate((front[0],front[-1])):
            tube(s,base+'/Weld'+str(j),[(outer*cos(a),outer*sin(a),zz) for zz in (.01,.085)],.0017,steel)
        engrave(s,base+'/CalibratedVolume',('300' if k=='a' else '425')+' mL',outer_glass+.00005,center-.041/r,z+.001,.0055,frost)
        # Three stamped stainless tabs carry the basket on its rolled edge.
        # Each convex contact is the same geometry as the physical lug.
        high=SEAT+.036
        for j,alpha in enumerate((3.,120.,215.)):
            angles=np.radians(np.linspace(alpha-7.,alpha+7.,7))
            outline=[(r+.00025,high-.003),(ir-.0058,high-.002),(ir-.006,high-.0004),(ir-.0059,high),(r+.00025,high)]
            name='BasketSeat' if j==0 else 'BasketSeat'+str(j)
            lug=lathe(s,base+'/'+name,outline,angles,steel)
            n=len(outline);last=n*(len(angles)-1)
            idx=list(lug.GetFaceVertexIndicesAttr().Get());counts=list(lug.GetFaceVertexCountsAttr().Get())
            lug.GetFaceVertexIndicesAttr().Set(idx+list(range(n))+list(range(last+n-1,last-1,-1)))
            lug.GetFaceVertexCountsAttr().Set(counts+[n,n])
            UsdPhysics.CollisionAPI.Apply(lug.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(lug.GetPrim()).CreateApproximationAttr('convexHull')
        base=PATH['i'+k]
        for p in s.GetPrimAtPath(base).GetChildren():
            if p.GetName().startswith('bar'):p.SetActive(False)
            if p.GetName().startswith('foot'):
                UsdGeom.Imageable(p).MakeInvisible()
                old=UsdGeom.Xformable(p).GetLocalTransformation().ExtractTranslation()
                foot=lathe(s,base+'/Pressed'+p.GetName(),[(.0042,.0001),(.0048,.0012),(.003,.0035),(.0027,.027),(.0058,.033),(.0068,.036)],full,steel)
                foot.AddTranslateOp().Set(Gf.Vec3d(old[0],old[1],0))
        holes=[]
        for j,frac in enumerate((.0,.18,.35,.52,.69,.85)):
            count=max(1,int(2*pi*frac*ir/.014))
            for a in (np.arange(count)+j*.39)*2*pi/count:
                holes.append((ir*frac*cos(a),ir*frac*sin(a),.0029 if j else .0036,10))
        plate(s,base+'/SteamPlate',ir-.001,holes,.038,.002,steel)
        for j,a in enumerate(np.arange(16)*2*pi/16):
            # Narrow underside tabs match the continuous rolled basket perimeter.
            p=box(s,base+'/Rest'+str(j),((ir-.003)*cos(a),(ir-.003)*sin(a),.037),(.004,.006,.002))
            UsdGeom.Imageable(p).MakeInvisible()
        base=PATH['l'+k]
        bent_handle(s,base,['ear'+str(j) for j in range(5)],.005,steel)
        for name in ('dome','plug','vent'):s.GetPrimAtPath(base+'/'+name).SetActive(False)
        plate(s,base+'/PressedLid',r+.011,[(.039,-.044,.0037,24)],.002,.001,steel,True)
        # The underside locates inside the mouth when centred. A cocked
        # cover can carry its weight on just one sector of this descending lip.
        skirt=r-.002
        # Three shallow stampings on the rolled skirt keep a parked lid from
        # rocking. Its optical edge and the native convex sectors share vertices.
        profile=[(r+.008,0),(r+.008,.002),(skirt,.002),(skirt,-.0127),(skirt-.0008,-.013),(skirt-.0015,-.0122),(skirt-.0015,.001)]
        lip=lathe(s,base+'/LocatingLip',profile,full,steel)
        rim_points=np.array(lip.GetPointsAttr().Get()).reshape(len(full),len(profile),3)
        relief=.0009*(1-np.cos(3*full))
        rim_points[:,3:6,2]+=relief[:,None]
        lip.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(rim_points.reshape(-1,3).astype('f')))
        for j in range(24):
            segment=rim_points[6*j:6*j+7,2:7].reshape(-1,3)
            faces=[[5*i+k,5*(i+1)+k,5*(i+1)+k+1,5*i+k+1] for i in range(6) for k in range(4)]
            proxy=mesh(s,base+'/Lip'+str(j),segment,faces,steel)
            proxy.MakeInvisible();UsdPhysics.CollisionAPI.Apply(proxy.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(proxy.GetPrim()).CreateApproximationAttr('convexHull')
        s.GetPrimAtPath(base+'/lowerDisk').SetActive(False)
        s.GetPrimAtPath(base+'/domeSupport').SetActive(False)
        # Convex shell patches follow the actual punched dome, leaving the vent open.
        dome=UsdGeom.Mesh.Get(s,base+'/PressedLid');v=np.array(dome.GetPointsAttr().Get())
        idx=list(dome.GetFaceVertexIndicesAttr().Get());counts=list(dome.GetFaceVertexCountsAttr().Get())
        groups={};start=0
        for count in counts:
            face=idx[start:start+count];start+=count;xy=v[face,:2].mean(0)
            key=tuple(np.floor(xy/.043).astype(int))
            if np.linalg.norm(xy-[.039,-.044])<.048:
                key+=('vent',int(np.floor((np.arctan2(xy[1]+.044,xy[0]-.039)+pi)*6/pi))%12)
            groups.setdefault(key,[]).append(face)
        for n,faces in enumerate(groups.values()):
            used=np.unique(np.concatenate(faces));remap={old:i for i,old in enumerate(used)}
            g=mesh(s,base+'/ShellContact'+str(n),v[used],[[remap[a] for a in f] for f in faces],steel)
            g.MakeInvisible();UsdPhysics.CollisionAPI.Apply(g.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(g.GetPrim()).CreateApproximationAttr('convexHull')
        for j,a in enumerate(np.arange(24)*2*pi/24):
            rad=r+.0038
            pr=box(s,base+'/Bearing'+str(j),(rad*cos(a),rad*sin(a),.001),(.0075,2*rad*np.tan(pi/24),.002))
            x=UsdGeom.Xformable(pr);x.AddRotateZOp(opSuffix='heading').Set(np.degrees(a))
            ops=x.GetOrderedXformOps();x.SetXformOpOrder([ops[0],ops[2],ops[1]])
            UsdGeom.Imageable(pr).MakeInvisible()
    base=PATH['jug']
    # The packet print already contains calibrated 50 mL divisions and
    # 200 mL captions. Preserve its original geometry and single scale.
    ink=mat(s,'GraduationEnamel',(.66,.86,.88),.015,.50)
    bind(s.GetPrimAtPath(base+'/VolumePrint'),ink)
    # Handle centreline with a broad bridge and a clear hanging eye.
    from scipy.interpolate import PchipInterpolator
    points=np.array([[-.056,.096],[-.075,.100],[-.094,.094],[-.097,.081],[-.093,.060],[-.083,.039],[-.060,.031]])
    t=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))];xz=PchipInterpolator(t,points)(np.linspace(0,t[-1],48))
    tube(s,base+'/LoopHandle',[(x,0,z) for x,z in xz],.006,glass)
    for j,(x,z) in enumerate(points[1:-1]):
        p=box(s,base+'/HandleContact'+str(j),(x,0,z),(.012,.012,.010))
        UsdGeom.Imageable(p).MakeInvisible()
    # Two rails support the outer handle bridge and an annular shoe seats the base.
    x,y,z=RACK
    # The peg is open at its front end so the loop can be threaded axially.
    pr=box(s,'/World/Prep/RackPost',(x-.076,y+.053,TOP+.047),(.011,.010,.094));bind(pr,steel)
    pin=UsdGeom.Cylinder.Define(s,'/World/Prep/RackPin')
    pin.CreateAxisAttr('Y');pin.CreateRadiusAttr(.0038);pin.CreateHeightAttr(.074)
    pin.AddTranslateOp().Set(Gf.Vec3d(x-.076,y+.021,TOP+.0922))
    UsdPhysics.CollisionAPI.Apply(pin.GetPrim());bind(pin.GetPrim(),steel)
    pr=box(s,'/World/Prep/RackSole',(x,y,TOP+.0005),(.095,.093,.001));bind(pr,dark)
    for k in ('a','b','jug'):
        g=mesh(s,PATH[k]+'/Water',[(0,0,0),(.001,0,0),(0,.001,0)],[[0,1,2]],clear)
    mesh(s,'/World/Prep/Jet',[(0,0,0),(.001,0,0),(0,.001,0)],[[0,1,2]],clear)
