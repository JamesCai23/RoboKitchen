"""Contact-supported placement, spray-arm sweep and the door/pump interlock."""
import math
from collections import deque
import numpy as np
from pxr import Gf,Usd,UsdGeom as U,UsdPhysics as P,Sdf
from .spec import *

def install(s,steel,pad):
    from .scene import block,bind,shell,material
    from . import wash_pan
    wash_pan.install(s,steel)
    # The front basket stays in the factory cabinet. Tines support the inclined
    # plates on its lower wires. Each plate enters its own accessible slot.
    for j,y in enumerate([-.233,-.086]):
        for lane,dy in enumerate([-.033,.012]):
            for end,x in enumerate([-.501,-.406]):
                c=U.Capsule.Define(s,f'/World/LowerTines/Pin{j}{lane}{end}')
                c.CreateRadiusAttr(.0028);c.CreateHeightAttr(.129)
                c.AddTranslateOp().Set(Gf.Vec3d(x,y+dy,.317))
                c.AddRotateXOp().Set(-12.)
                bind(c,pad);P.CollisionAPI.Apply(c.GetPrim())
    for j,x in enumerate([-.481,-.423]):
        cross=U.Cylinder.Define(s,'/World/LowerTines/Cross'+str(j))
        cross.CreateAxisAttr('Y');cross.CreateRadiusAttr(.003);cross.CreateHeightAttr(.376)
        cross.AddTranslateOp().Set(Gf.Vec3d(x,-.148,.247));bind(cross,steel);P.CollisionAPI.Apply(cross.GetPrim())
    # A 0.10 mm unloaded seal gap closes before the factory hinge stop.
    block(s,'/World/Strike/Seal',(-.14510,-.15,.764),(.013,.033,.019),pad)
    P.RevoluteJoint.Get(s,'/World/washerDoor/joint').CreateLowerLimitAttr(-.8)
    a=U.Xform.Define(s,PATHS['sprayArm']);a.AddTranslateOp().Set(Gf.Vec3d(*ARM))
    P.RigidBodyAPI.Apply(a.GetPrim());m=P.MassAPI.Apply(a.GetPrim());m.CreateMassAttr(.086);m.CreateCenterOfMassAttr(Gf.Vec3f(0))
    impeller=material(s,'MouldedImpeller',(.32,.34,.33),.41,ior=1.49)
    mesh=shell(s,PATHS['sprayArm']+'/Hub',[(.001,-.014),(.018,-.014),(.023,-.008),(.020,.005),(.011,.009),(.001,.009)],impeller)
    P.CollisionAPI.Apply(mesh.GetPrim())
    P.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('convexHull')
    # A tapered, low-profile elliptical impeller with rolled peripheral seam.
    pts=[];faces=[]
    for i in range(41):
        x=(i/20-1)*ARM_RADIUS
        width=.004+.014*math.sqrt(max(0.,1-(x/ARM_RADIUS)**2))
        for j in range(16):
            t=2*pi*j/16
            pts.append((x,.018*(x/ARM_RADIUS)**3+width*math.cos(t),ARM_HALF_Z*math.sin(t)))
        if i:
            for j in range(16):faces.append(((i-1)*16+j,(i-1)*16+(j+1)%16,i*16+(j+1)%16,i*16+j))
    # Each transverse ring is ordered around the +X axis. Include both tip
    # faces and use adjacent formed sections for the curved blade contact.
    ring=np.arange(16,dtype='i')
    counts=[4]*len(faces)+[16,16]
    corners=np.r_[np.ravel(faces),ring[::-1],40*16+ring]
    blade=U.Mesh.Define(s,PATHS['sprayArm']+'/Blade')
    blade.CreatePointsAttr(pts);blade.CreateFaceVertexCountsAttr(counts)
    blade.CreateFaceVertexIndicesAttr(corners.tolist())
    blade.CreateSubdivisionSchemeAttr('none');bind(blade,impeller)
    face_rows=np.asarray(faces).reshape(40,16,4)
    for start in range(0,40,5):
        section=U.Mesh.Define(s,PATHS['sprayArm']+'/BladeContact'+str(start//5))
        section.CreatePointsAttr(pts[start*16:(start+6)*16])
        section.CreateFaceVertexCountsAttr([4]*80+[16,16])
        indices=np.r_[face_rows[start:start+5].ravel()-start*16,ring[::-1],5*16+ring]
        section.CreateFaceVertexIndicesAttr(indices.tolist())
        section.CreateSubdivisionSchemeAttr('none');section.MakeInvisible()
        P.CollisionAPI.Apply(section.GetPrim())
        P.MeshCollisionAPI.Apply(section.GetPrim()).CreateApproximationAttr('convexHull')
    from .surfaces import physical_material,wedge
    polymer=physical_material(s,'NozzlePolymerContact',.36,.25,.08)
    port_profile=[(NOZZLE_RADIUS,0.),(.0029,0.),(.0028,.001),(.00245,.0039),(.0021,.0048),
                  (NOZZLE_MOUTH_RADIUS,.0048),(NOZZLE_RADIUS,.00471),(NOZZLE_RADIUS,.0012)]
    for i,(point,direction) in enumerate(zip(NOZZLE_BASES,NOZZLE_DIRS)):
        path=PATHS['sprayArm']+'/Nozzle'+str(i)
        nozzle=shell(s,path,port_profile,impeller,32,closed_profile=True)
        nozzle.AddTranslateOp().Set(Gf.Vec3d(*point))
        rot=Gf.Rotation(Gf.Vec3d(0,0,1),Gf.Vec3d(*direction))
        nozzle.AddOrientOp(U.XformOp.PrecisionDouble).Set(rot.GetQuat())
        for section in range(NOZZLE_WALL_SECTORS):
            wedge(s,path+'/Wall'+str(section),section*2*pi/NOZZLE_WALL_SECTORS,pi/NOZZLE_WALL_SECTORS,port_profile,polymer)
    joint=P.RevoluteJoint.Define(s,PATHS['sprayArm']+'/joint')
    joint.CreateBody1Rel().SetTargets([a.GetPath()]);joint.CreateAxisAttr('Z');joint.CreateLocalPos0Attr(Gf.Vec3f(*ARM))
    a.GetPrim().AddAppliedSchema('PhysxRigidBodyAPI')
    a.GetPrim().CreateAttribute('physxRigidBody:angularDamping',Sdf.ValueTypeNames.Float,False).Set(.15)
    # Programme scale engraved on fascia. The packet defines a physical setting,
    # but leaves its name open. The 72-degree factory stop is marked NORMAL.
    import PIL.Image as Image
    from PIL import ImageDraw,ImageFont
    from pxr import UsdShade as Sh
    from pathlib import Path
    file=Path(s.GetRootLayer().realPath).parent/'programme.png'
    im=Image.new('RGB',(680,210),(48,53,52));d=ImageDraw.Draw(im)
    try:font=ImageFont.truetype('DejaVuSans.ttf',96)
    except OSError:font=ImageFont.load_default()
    d.text((30,50),'NORMAL',font=font,fill=(231,231,215))
    im.save(file)
    lab=U.Mesh.Define(s,'/World/ProgrammeMark')
    lab.CreatePointsAttr([(-.045,-.28,.816),(-.045,-.164,.816),(-.045,-.164,.852),(-.045,-.28,.852)])
    lab.CreateFaceVertexCountsAttr([4]);lab.CreateFaceVertexIndicesAttr([0,1,2,3]);lab.CreateSubdivisionSchemeAttr('none')
    U.PrimvarsAPI(lab).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,U.Tokens.vertex).Set([(0,0),(1,0),(1,1),(0,1)])
    m=material(s,'Legend',(.8,.8,.8),.5)
    st=Sh.Shader.Define(s,m.GetPath().AppendChild('UV'));st.CreateIdAttr('UsdPrimvarReader_float2');st.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
    tex=Sh.Shader.Define(s,m.GetPath().AppendChild('Ink'));tex.CreateIdAttr('UsdUVTexture');tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(file)));tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(),'result')
    Sh.Shader.Get(s,m.GetPath().AppendChild('Surface')).GetInput('diffuseColor').ConnectToSource(tex.ConnectableAPI(),'rgb');bind(lab,m)
    # A fascia pilot is fed by the delivery-pressure switch. Its lens and
    # bezel stay on the panel at reset and during open-door interlock tests.
    bezel=material(s,'PilotSeal',(.035,.038,.033),.49)
    lamp=material(s,'WashPilot',(.044,.088,.039),.24)
    for name,radius,x,depth,finish in [('Bezel',.0048,-.0449,.0024,bezel),('Lens',.00355,-.0435,.0021,lamp)]:
        c=U.Cylinder.Define(s,'/World/WashIndicator/'+name)
        c.CreateAxisAttr('X');c.CreateRadiusAttr(radius);c.CreateHeightAttr(depth)
        c.AddTranslateOp().Set(Gf.Vec3d(x,-.157,.833));bind(c,finish)
    Sh.Shader.Get(s,lamp.GetPath().AppendChild('Surface')).CreateInput('emissiveColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0))
    # A physical tick at the 72-degree index (X axis, positive rotation).
    ink=material(s,'ProgrammeInk',(.79,.46,.125),.36)
    for stop in (0.,24.,46.,SWITCH):
        theta=math.radians(stop)
        radius=.0315
        index=block(s,'/World/ProgrammeIndex/Stop'+str(round(stop)),
                    (-.045,-.312-radius*math.sin(theta),.829+radius*math.cos(theta)),
                    (.001,.0023,.008 if stop==SWITCH else .0045),ink if stop==SWITCH else pad,collision=False)
        ops=index.GetOrderedXformOps()
        turn=index.AddRotateXOp();turn.Set(stop);index.SetXformOpOrder([ops[0],turn,ops[1]])

class Machine:
    def __init__(self,stage):
        from .pump import Pump
        self.pump=Pump()
        self.pilot=False;self.pilot_C=ROOM
        self.profiles=[]
        for k in BODIES:
            child=next(p for p in stage.GetPrimAtPath(PATHS[k]).GetChildren() if p.GetName() in ('Porcelain','Tumbler','SpunSteel'))
            pts=np.array(U.Mesh(child).GetPointsAttr().Get())
            rings=pts.reshape(-1,120 if k.startswith('b') else 96,3)
            self.profiles.append((np.linalg.norm(rings[:,:,:2],axis=2).max(1),rings[:,0,2].copy()))
        # Rotate the actual blade and hub through 360 degrees. Each enclosing
        # cylinder bounds the corresponding entire mesh at every turn angle.
        self.envelopes=[]
        for name in ('Blade','Hub',*('Nozzle'+str(i) for i in range(4))):
            m=U.Mesh.Get(stage,PATHS['sprayArm']+'/'+name)
            vertices=np.asarray(m.GetPointsAttr().Get())
            local=np.asarray(m.GetLocalTransformation())
            vertices=vertices@local[:3,:3]+local[3,:3]
            self.envelopes.append((np.linalg.norm(vertices[:,:2],axis=1).max(),vertices[:,2].min(),vertices[:,2].max()))
        bounds=U.BBoxCache(0,[U.Tokens.default_])
        fixed=[]
        from .wash_pan import THROAT_NAMES
        for root in ('washer','LowerTines','WashSideLight','WashReturnLeft','WashReturnRight','WashSump',*THROAT_NAMES):
            fixed_root=stage.GetPrimAtPath('/World/'+root)
            if not fixed_root:continue
            for prim in Usd.PrimRange(fixed_root):
                if not prim.HasAPI(P.CollisionAPI):continue
                box=bounds.ComputeWorldBound(prim).ComputeAlignedRange()
                lo,hi=np.asarray(box.GetMin()),np.asarray(box.GetMax())
                radial=np.linalg.norm(np.maximum(0,np.maximum(lo[:2]-ARM[:2],ARM[:2]-hi[:2])))
                for radius,bottom,top in self.envelopes:
                    gap=math.hypot(max(0.,radial-radius),max(0.,lo[2]-ARM[2]-top,ARM[2]+bottom-hi[2]))
                    fixed.append((gap,str(prim.GetPath())))
        self.fixed_clearance,self.fixed_limiter=min(fixed)
        self.limiter=self.fixed_limiter
        self.mat=set();self.upper=set();self.lower=set();self.floor_contact=np.zeros(8,bool)
        self.turn=self.turn_min=self.turn_max=0.
        self.sweep=self.flow=self.circulated=0.;self.glass_inside=0
        self.latch=False;self.arm_blocked=False;self.arm_contact=False;self.latch_age=1.
        self.probe=deque(maxlen=10);self.stall=False
        self.plate_seat=deque(maxlen=SUB)
        self.probe_measurement=dict(applied_Nms=0.,opposing_Nms=0.,travel_rad=0.)
    def clearance_to_load(self,poses,up):
        gap,limiter=self.fixed_clearance,self.fixed_limiter
        for i,(profile,z) in enumerate(self.profiles):
            offset=poses[i,:3]-ARM
            radial=math.hypot(offset[0],offset[1])
            tilt=math.sqrt(max(0.,1.-up[i]*up[i]))
            extent=profile+abs(z)*tilt
            radial_lo=max(0.,radial-float(extent.max()))
            if radial_lo>self.envelopes[0][0]+gap:continue
            mid=offset[2]+z*up[i]
            lo=(mid-profile*tilt).min()
            hi=(mid+profile*tilt).max()
            for radius,bottom,top in self.envelopes:
                dist=math.hypot(max(0.,radial_lo-radius),max(0.,lo-top,bottom-hi))
                if dist<gap:gap,limiter=dist,PATHS[BODIES[i]]
        return gap,limiter
    def measure_clearance(self,poses,up):
        gap,self.limiter=self.clearance_to_load(poses,up)
        self.clearance=1000.*gap
        self.arm_blocked=gap<.006

    def update(self,L,contacts,seal_impulse):
        self.mat,self.upper,self.lower=set(),set(),set()
        self.floor_contact[:]=False
        self.measure_clearance(L.p,L.axes[:8,2,2])
        self.glass_inside=0
        for i,k in enumerate(BODIES):
            p=L.p[i,:3]
            paths=L.support[k]
            touched=lambda prefix:any(other.startswith(prefix) for other in paths)
            if i<2 and touched('/World/Mat/'):self.mat.add(k)
            if -.71<p[0]<-.18 and -.34<p[1]<.045:
                if .13<p[2]<.78 and i<2:self.glass_inside+=1
                rods=[int(path[15:]) for path in paths if path.startswith('/World/washer/p') and path[15:].isdigit()]
                if any(750<=j<=797 for j in rods) and i in range(2,6):self.upper.add(k)
                self.floor_contact[i]=any(702<=j<=721 for j in rods) or touched('/World/LowerTines/Cross')
                if (any(702<=j<=749 for j in rods) or touched('/World/LowerTines/')) and i>=6:self.lower.add(k)
        # Sample the contacts on every native fetch. A stiff wire can supply
        # its normal impulse on just one of the two substeps of a control.
        plate=L.support['p1']
        high='/World/washer/p757' in plate
        low=any(p.startswith('/World/LowerTines/Pin00') for p in plate)
        self.plate_seat.append((high,low))
        arm=PATHS['sprayArm']
        hit=any(math.hypot(*e[6])>1.e-6 for e in contacts)
        self.arm_contact=(self.arm_contact or hit) and self.arm_blocked
        ang=L.w[ARM_I,2]
        if not self.arm_blocked:self.stall=False
        if self.arm_blocked and L.free_probe_torque>0.:
            # Positive yaw is the direction of the applied checking couple.
            # PhysX reports the impulse on actor0. Resolve its opposite on actor1.
            centre=L.p[ARM_I,:2];resisting=0.
            for a,b,ca,cb,pt,n,j,sep in contacts:
                dx,dy=np.asarray(pt[:2])-centre
                resisting+=(dx*j[1]-dy*j[0])*(-1. if a==arm else 1.)
            self.probe.append((H*L.free_probe_torque,resisting,H*abs(ang)))
            if len(self.probe)==self.probe.maxlen:
                applied,opposed,travel=np.sum(self.probe,axis=0)
                self.probe_measurement=dict(applied_Nms=float(applied),opposing_Nms=float(opposed),travel_rad=float(travel))
                self.stall=bool(applied>.00075 and opposed>.45*applied and travel<.12)
        else:self.probe.clear()
        if self.arm_blocked:
            self.turn=self.turn_min=self.turn_max=self.sweep=0.
        elif abs(L.angles[1])>60.:
            self.turn+=ang*H
            self.turn_min=min(self.turn_min,self.turn);self.turn_max=max(self.turn_max,self.turn)
            self.sweep=self.turn_max-self.turn_min
        latch_now=seal_impulse>1.e-6
        self.latch_age=0 if latch_now else self.latch_age+H
        self.latch=self.latch_age<.075 and abs(L.angles[1])<=2.
        valve=self.latch and abs(SWITCH-L.angles[2])<=3 and not self.arm_contact
        self.pump.advance(L,valve)
        self.flow=float(self.pump.outlet_step.sum()/H)
        if self.pump.head>.22:self.pilot=True
        if self.pump.head<.12:self.pilot=False
        self.pilot_C+=H*(.017*float(self.pilot)-.026*(self.pilot_C-ROOM))/.48
        self.circulated+=self.flow*H
