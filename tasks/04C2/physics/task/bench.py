"""Physical cutting-board support. PhysX owns the board. Food forces are SI."""
from .model import BOARD, axis, N, G, world, np, norm
from pxr import UsdGeom as Geom, UsdPhysics as Physics, Gf, Vt
NAME='/Kitchen/Board'
CENTER=(-.15,.004,0.)
ORIGIN=world(CENTER)
MASS=.735

def prepare(stage):
    from pxr import PhysxSchema
    p=board_geometry(stage)
    PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr().Set(0.)

def board_geometry(stage):
    p=stage.GetPrimAtPath(NAME)
    if p.HasAPI(Physics.RigidBodyAPI):raise RuntimeError('new composition required')
    board=Geom.Mesh(p)
    points=np.asarray(board.GetPointsAttr().Get())-ORIGIN
    if abs(float(points[:,2].min()))>2e-6 or abs(float(points[:,2].max())-BOARD)>2e-6:
        raise RuntimeError('board calibration')
    # Re-express existing mesh in its local base frame once before PhysX attachment.
    board.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points,dtype='f4')))
    board.CreateExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.array([points.min(0),points.max(0)],'f4')))
    Geom.Xformable(p).AddTranslateOp().Set(Gf.Vec3d(*ORIGIN))
    Physics.RigidBodyAPI.Apply(p)
    m=Physics.MassAPI.Apply(p)
    m.CreateMassAttr(MASS)
    m.CreateCenterOfMassAttr(Gf.Vec3f(0.,0.,BOARD/2))
    dx,dy,dz=.224,.324,BOARD
    m.CreateDiagonalInertiaAttr(Gf.Vec3f(*(MASS/12.*v for v in (dy**2+dz**2,dx**2+dz**2,dx**2+dy**2))))
    m.CreatePrincipalAxesAttr(Gf.Quatf(1.))
    hull=Geom.Cube.Define(stage,NAME+'/Bearing')
    hull.CreateSizeAttr(1.)
    hull.CreatePurposeAttr('guide')
    hull.MakeInvisible()
    hull.AddTranslateOp().Set(Gf.Vec3d(0.,0.,BOARD/2))
    hull.AddScaleOp().Set(Gf.Vec3f(.213,.309,BOARD))
    Physics.CollisionAPI.Apply(hull.GetPrim())
    return p

def matrix(pose):
    x,y,z,w=pose[3:]
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def on_board(pose,point):
    # Local coordinates in culinary frame, expressed in world XYZ after rotation.
    v=(point[1]-CENTER[1],CENTER[0]-point[0],point[2])
    return np.asarray(pose[:3])+matrix(pose)@v

def loads(s,h):
    for i in range(2):
        # Areas of flesh still supported on the board. Peel mass leaves sector by sector.
        total=0.
        moment=np.zeros(2)
        for j in range(N):
            b=s.b[f'B{i}c{j}']
            if b.support in ('Board','counter') and b.mass>0:
                total+=b.mass
                moment+=b.mass*b.p[:2]
        for k in range(4):
            b=s.b[f'B{i}p{k}']
            if s.front[i,k]<1:
                total+=b.mass
                moment+=b.mass*b.p[:2]
        if total>0:yield 'B'+str(i),(*map(float,moment/total),BOARD),G*total
    # Explicit staggered interface, return the previous substep's contact impulse.
    if s.board_load>0:
        yield 'Knife',(*map(float,s.b['Knife'].p[:2]),BOARD),min(14.,s.board_load/h)

class Board:
    def __init__(self,sim,sid,eng,read):
        import carb
        from pxr import PhysicsSchemaTools
        self.vector=carb.Float3
        self.handle=int(PhysicsSchemaTools.sdfPathToInt(NAME))
        self.sim,self.sid,self.eng,self.read=sim,sid,eng,read
        self.pose=read(eng,NAME)
        self.commands=[]
    def pre(self,s,h):
        self.commands=[]
        for who,point,f in loads(s,h):
            pos=on_board(self.pose,point)
            force=(0.,0.,-float(f))
            self.sim.apply_force_at_pos(self.sid,self.handle,self.vector(*force),self.vector(*map(float,pos)),'Force')
            self.commands.append((who,point,pos,force))
    def post(self,s,h):
        nxt=self.read(self.eng,NAME)
        R=matrix(nxt)
        error=np.asarray(nxt[:3])-ORIGIN
        if norm(error)>.003 or norm(R[:,2]-[0.,0.,1.])>.008:
            raise RuntimeError(('board moved beyond small-deflection contact model',nxt))
        reports=[]
        for who,p,x,f in self.commands:
            x2=on_board(nxt,p)
            torque=np.cross(x-on_board(self.pose,(CENTER[0],CENTER[1],BOARD*.5)),f)
            reports.append(dict(source=who,point_m=x.tolist(),force_N=f,moment_about_com_Nm=torque.tolist(),
                                work_J=float((x2-x)@f),dt=h))
        self.pose=nxt
        s.board_delta=np.array([-error[1],error[0],error[2]])
        s.board_gradient=np.array([R[1,2],-R[0,2]])/R[2,2]
        return dict(pose=nxt,com_m=on_board(nxt,(CENTER[0],CENTER[1],BOARD*.5)).tolist(),wrenches=reports)
