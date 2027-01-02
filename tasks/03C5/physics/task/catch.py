"""Gravity bolt on the front rail of the assigned range, metres and newtons."""
from pxr import UsdGeom, UsdPhysics, UsdShade, PhysxSchema, Gf
import numpy as np

# Frame at zero ends at x=-1.261 and z=.794. The lowered bolt overlaps
# the upper 14 mm vertically, with 2 mm play in front of the frame.
mount=(-1.252,-.909,.800)
path='/World/GravityBolt'
def part(stage,name,center,size,finish):
    cube=UsdGeom.Cube.Define(stage,name)
    cube.CreateSizeAttr(1.)
    cube.AddTranslateOp().Set(Gf.Vec3d(*center))
    cube.AddScaleOp().Set(Gf.Vec3f(*size))
    mat=UsdShade.Material.Get(stage,'/World/Surfaces/'+finish)
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat)
    return cube.GetPrim()

class Catch:
    def __init__(self,stage,door):
        self.door=door
        self.power=True
        self.raised=False
        self.peak=0.;self.first=None;self.work=0.;self.count=0
        bolt=UsdGeom.Xform.Define(stage,path)
        bolt.AddTranslateOp().Set(Gf.Vec3d(*mount))
        UsdPhysics.RigidBodyAPI.Apply(bolt.GetPrim())
        UsdPhysics.MassAPI.Apply(bolt.GetPrim()).CreateMassAttr(.185)
        rb=PhysxSchema.PhysxRigidBodyAPI.Apply(bolt.GetPrim())
        rb.CreateSolverPositionIterationCountAttr(28)
        rb.CreateSolverVelocityIterationCountAttr(8)
        PhysxSchema.PhysxContactReportAPI.Apply(bolt.GetPrim()).CreateThresholdAttr(0.)
        frame=part(stage,path+'/tongue',(0.,0.,0.),(.014,.021,.040),'polish')
        UsdPhysics.CollisionAPI.Apply(frame)
        PhysxSchema.PhysxCollisionAPI.Apply(frame).CreateContactOffsetAttr(.0008)
        PhysxSchema.PhysxCollisionAPI.Apply(stage.GetPrimAtPath('/World/OvenDoor/frame')).CreateContactOffsetAttr(.0009)
        # Visual sleeve over the prismatic guide. No second constraint.
        for j,y in enumerate((-.9225,-.8955)):
            part(stage,'/World/Range/guide'+str(j),(-1.255,y,.824),(.028,.005,.044),'charcoal')
        part(stage,'/World/Range/strap',(-1.241,-.909,.824),(.005,.030,.044),'steel')
        slide=UsdPhysics.PrismaticJoint.Define(stage,path+'/guide')
        slide.CreateBody1Rel().SetTargets([bolt.GetPath()])
        slide.CreateLocalPos0Attr(Gf.Vec3f(*mount))
        slide.CreateLocalPos1Attr(Gf.Vec3f(0.))
        slide.CreateAxisAttr('Z')
        slide.CreateLowerLimitAttr(0.)
        slide.CreateUpperLimitAttr(.034)
        self.lift=UsdPhysics.DriveAPI.Apply(slide.GetPrim(),'linear')
        self.lift.CreateTargetPositionAttr(.031)
        self.lift.CreateTargetVelocityAttr(0.)
        self.lift.CreateStiffnessAttr(0.)
        self.lift.CreateDampingAttr(0.)
        self.lift.CreateMaxForceAttr(0.)
        self.previous_z=mount[2]
        self.last_vel=0.
        self.events=[]
    def attach(self,view):
        self.pin=view.create_rigid_body_view(path)
        self.z=float(self.pin.get_transforms()[0,2])
        self.contact_error=None
        try:
            self.touch=view.create_rigid_contact_view(path,filter_patterns=[])
        except Exception as exc:
            self.contact_error=repr(exc)
            print('Bolt force readback unavailable',self.contact_error,flush=True)
    @staticmethod
    def set_power(drv,params):
        for attr,v in zip((drv.GetStiffnessAttr(),drv.GetDampingAttr(),drv.GetMaxForceAttr()),params):
            attr.Set(v)
    def before(self,requested,angle):
        # Lift against gravity before pulling. On the return stroke, hold
        # clear of the frame until the upper corner passes behind the pin.
        raise_it=requested>0 or (self.raised and angle>.0019)
        if self.raised!=raise_it:
            self.raised=raise_it
            self.set_power(self.lift,(5200.,62.,16.) if raise_it else (0.,0.,0.))
        need=raise_it or self.z>.8015
        if self.power!=need:
            self.power=need
            self.set_power(self.door,(74.,4.8,46.) if need else (0.,0.,0.))
        return requested if self.z>.821 else 0.
    def sample(self,angle,omega,tick,dt):
        self.z=float(self.pin.get_transforms()[0,2])
        vz=float(self.pin.get_velocities()[0,2])
        gap=-1.259-(-1.32+.059*np.cos(angle)+.665*np.sin(angle))
        overlap=.129+.665*np.cos(angle)-.059*np.sin(angle)-(self.z-.020)
        load=0.
        if overlap>0 and gap<.003 and self.contact_error is None:
            try:
                load=abs(float(np.asarray(self.touch.get_net_contact_forces(dt)).reshape(-1,3)[0,0]))
            except Exception as exc:
                self.contact_error=repr(exc)
        if load>.01:
            if self.first is None:self.first=tick
            self.count+=1
        self.peak=max(self.peak,load)
        if self.raised:
            self.work+=max(0.,np.clip(5200*(.831-self.previous_z)-62*self.last_vel,-16,16)*(self.z-self.previous_z))
        self.events=[]
        if self.last_vel<-.06 and abs(vz)<.02 and self.z<.801:
            self.events.append([0.,-.185*self.last_vel,.0925*self.last_vel**2,-.752,'bolt seat'])
        self.previous_z=self.z;self.last_vel=vz
        return dict(pin_z_m=self.z,pin_v_m_s=vz,frame_gap_m=gap,overlap_m=overlap,omega_rad_s=omega,
                    door_drive_limit_Nm=46. if self.power else 0.,lift_limit_N=16. if self.raised else 0.,
                    pin_work_J=self.work,contact_N=load,first_contact_tick=self.first,
                    contact_samples=self.count,max_contact_N=self.peak,contact_error=self.contact_error)
