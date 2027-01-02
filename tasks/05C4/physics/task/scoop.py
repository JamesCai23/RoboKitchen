"""Wide, thin-lipped serving spoon. Geometry and flux share a pan-frame lip.
SI, except the ingredient counters in grams. Estimated discharge coefficients.
"""
import math
import numpy as np
from shapes import rotation

BACK, FRONT = -.036, .036
GAUGE, WALL = .00034, .017
def width(y):
    t = (y-BACK)/(FRONT-BACK)
    return .036 + .0045*np.sin(np.pi*t) - .012*(1-t)**7

Y = np.linspace(BACK, FRONT, 49)
DY = Y[1]-Y[0]
MID = Y[:-1]+DY*.5
AREA = 2*width(MID)*DY
DX = 2*width(FRONT)/48
LIP = np.column_stack(((np.arange(48)-23.5)*DX, np.full(48,FRONT), np.full(48,GAUGE)))

def shell():
    # Inner bed, rolled cheeks and outside return. The three-sided bowl
    # tapers to sheet thickness at the leading edge.
    a = width(Y)
    side = GAUGE+(WALL-GAUGE)*np.minimum(1.,(FRONT-Y)/.022)**.7
    x = np.stack([-a-.0005,-a-.0005,-a-.00022,-a,-a,a,a,a+.00022,a+.0005,a+.0005,-a-.0005],1)
    z = np.stack([0*a,side-.00017,side,side-.00012,0*a+GAUGE,
                  0*a+GAUGE,side-.00012,side,side-.00017,0*a,0*a],1)
    p = np.stack([x,np.broadcast_to(Y[:,None],x.shape),z],2)
    def grid(p):
        j=np.arange(p.shape[0]*p.shape[1]).reshape(p.shape[:2])
        first=j[:-1,:-1].ravel()
        other=first+j.shape[1]
        return p.reshape(-1,3),np.vstack([np.stack((first,first+1,other),1),np.stack((other,first+1,other+1),1)])
    v,tri=grid(p)
    # Front and rear ends of the stamped sheet.
    for base,sign in ((0,1),(len(v)-x.shape[1],-1)):
        for poly in ((0,1,2,3,4),(0,4,5,9),(9,5,6,7,8)):
            for k in range(2,len(poly)):
                tri=np.vstack([tri,base+np.array([poly[0],poly[k-1],poly[k]])[::sign]])
    # Rounded heel, joined at the rear of the tray.
    t=np.linspace(0,2*np.pi,45)
    rings=np.array([(0.,0.,0.),(.0242,.0006,0.),(.0242,.0006,.0167),
                    (.024,.00042,.017),(.0239,.00022,.0167),(0.,0.,.0167)])
    heel=np.stack(np.broadcast_arrays(rings[:,0,None]*np.cos(t),
                   BACK-.00025+rings[:,1,None]*np.sin(t),rings[:,2,None]),2)
    pts,faces=grid(heel)
    return np.vstack([v,pts]),np.vstack([tri,faces+len(v)])

def steel(part):
    if part==0:
        # High gooseneck clears the real skillet wall during the sweep.
        p=np.array([[-178,100,0,0],[-176,100,9,3],[-142,99,9,3],
                    [-96,93,6,2],[-75,85,5,2],[-61,68,5,2],
                    [-49,37,5,2],[-41,20,6,2],[-36,14,7,2]],float)*.001
        t=np.linspace(0,2*np.pi,25)
        v=np.stack(np.broadcast_arrays(p[:,2,None]*np.sin(t),p[:,0,None],p[:,1,None]+p[:,3,None]*np.cos(t)),2)
        a=np.arange(v.shape[0]*len(t)).reshape(-1,len(t))[:-1,:-1].ravel()
        b=a+len(t)
        tri=np.vstack([np.stack((a,b+1,b),1),np.stack((a,a+1,b+1),1)])
        v=v.reshape(-1,3)
    else:v,tri=shell()
    return np.column_stack([v,np.tile([.71,.74,.77],(len(v),1))]).astype('f'),tri.astype('i')

def volume(counter):
    return 1.e-6*sum(m/({'oil':.92,'soy_sauce':1.17}.get(k,1.)) for k,m in counter.items())

def level(cubic, slope):
    # Local depth above the floor at the lip, signed for partial wetting.
    drop=(FRONT-MID)*slope
    lo=-drop.max()
    hi=cubic/AREA.sum()-drop.min()
    for _ in range(23):
        v=(lo+hi)*.5
        if AREA@np.maximum(0.,v+drop)<cubic:lo=v
        else:hi=v
    return .5*(lo+hi)

def pan_surface(world, xy):
    # Same footprint and taper as sensor.cpp. Clip at the contact line,
    # including the facets of the 120-sector, 32-ring liquid mesh.
    vessel=world.pos(world.zone)
    _,fill,pin,depth,dx,dy=world.film_shape(world.zone)
    bed=vessel[2]+(.007 if world.zone=='pan' else .005)
    x,y=(xy-vessel[:2]-[dx,dy]).T
    theta=np.arctan2(y,x)
    step=np.pi/60
    a=np.floor(theta/step)*step
    radius=.103 if world.zone=='pan' else .080
    def edge(t):
        shape=.48*np.sin(3*t+.7)+.31*np.sin(5*t-1.2)+.21*np.cos(9*t+.3)
        return np.maximum(1.e-12,radius*np.sqrt(fill*(1.+pin*shape)))
    # Barycentric coordinates on the two rays of each sector.
    u=np.hypot(x,y)/np.sin(step)
    r=u*(np.sin(a+step-theta)/edge(a)+np.sin(theta-a)/edge(a+step))
    f=np.clip(r*32,0.,32.)
    i=np.minimum(31.,np.floor(f))
    h=1.-.99*((1.-(f-i))*(i/32)**8+(f-i)*((i+1)/32)**8)
    return bed+np.where(r<=1.,depth*h,0.)

def transfer(world, old, dt):
    world.scoop={}
    p=world.pos('spoon')
    full=sum(world.spoon.values())
    delta=p[:2]-world.burner
    if not full and (delta@delta>.17**2 or p[2]>world.pos(world.zone)[2]+.060):return
    R=rotation(*p[3:])
    lip=p[:3]+LIP@R.T
    prev=old[:3]+LIP@rotation(*old[3:]).T
    top=pan_surface(world,lip[:,:2])
    wet=np.maximum(0.,top-lip[:,2])
    area=DX*wet.sum()
    # Actual sweep velocity into the mouth, relative to the quasi-static pool.
    # The outward discharge uses the same head and aperture as the intake.
    speed=(lip-prev)@R[:,1]/dt
    slope=R[2,1]/max(.1,R[2,2])
    carried=volume(world.spoon)
    inside=level(carried,slope) if full else 0.
    head=wet-max(0.,inside)*R[2,2]
    pressure=2*9.81*head+speed*np.abs(speed)
    forward=max(0.,R[2,2])
    incoming=.82*forward*DX*np.sum(wet*np.sqrt(np.maximum(0.,pressure)))
    pool=volume(world.pool)
    capacity=AREA@np.maximum(0.,WALL-GAUGE-(MID-BACK)*max(0.,slope))
    dv=min(pool,max(0.,capacity-carried),incoming*dt)
    gained=out=0.
    if dv>0:
        for k,m in world.pool.copy().items():
            dm=m*(dv/pool)
            world.pool[k]-=dm
            world.spoon[k]+=dm
            gained+=dm
        world.spoon_C=(full*world.spoon_C+gained*min(world.pt,104.))/(full+gained)
        from lens import names
        tool=names.index('spoon')
        # Entrained fluid initially has zero horizontal momentum in the
        # fixed pan. Capture inelastically before the next actuator step.
        m=world.inertia_mass[tool]
        dm=.001*gained
        impulse=-world.v[tool,:3]*(dm*m/(m+dm))
        world.v[tool,:3]+=impulse/m
        world.J[tool,:3]+=impulse
        world.event('entrainment_Ns',impulse.tolist())
        world.sound('pour',lip[:,0].mean(),gained*.08)
        world.event('scoop',world.zone,gained,area,float(wet.max()))
    elif carried>0 and inside>0:
        # Broad-crested lip. Gravity drainage continues until the meniscus
        # retreats behind the lip. Forward pitch exposes more liquid.
        aperture=min(WALL-GAUGE,inside)
        flux=.63*DX*aperture*np.sqrt(np.maximum(0.,-pressure))
        flow=flux.sum()
        fraction=min(1.,dt*flow/carried)
        if fraction>0:
            point=lip.mean(axis=0)
            discharged={}
            for k,m in world.spoon.copy().items():
                dm=m*fraction
                if dm<=0:continue
                world.spoon[k]-=dm
                out+=dm
                discharged[k]=dm
            if np.linalg.norm(point[:2]-world.burner)<(.088 if world.zone=='bowl' else .11):
                # Flux returned during the low sweep, in the original vessel.
                for k,dm in discharged.items():world.flow.append([k,dm,*point,0.])
            else:
                world.dressing.launch(world,lip,flux,discharged,aperture)
                world.sound('pour',point[0],out*.045)
            world.event('lip_out',out,point.tolist())
    world.scoop=dict(lip_z_m=lip[:,2].min(),surface_z_m=top.max(),
        depth_m=wet.max(),submerged_m2=area,sweep_m_s=speed.mean(),roll_rad=p[3],
        inlet_m3_s=incoming,received_g=gained,discharged_g=out,held_g=sum(world.spoon.values()),
        pan_g=sum(world.pool.values()),capacity_ml=capacity*1.e6)

class SpoonFilm:
    """Free surface in the moving spoon's frame, using the flux solver level."""
    def __init__(self, stage, station):
        from pxr import UsdGeom, UsdShade, Sdf, Vt
        mesh=UsdGeom.Mesh.Define(stage,station+'/spoon/CarriedFilm')
        self.points=mesh.CreatePointsAttr()
        self.visibility=mesh.CreateVisibilityAttr('invisible')
        self.shown=False
        self.u=np.linspace(-1.,1.,19)[None,:]
        self.t=np.linspace(0.,1.,41)[:,None]
        idx=np.arange(self.t.size*self.u.size).reshape(self.t.size,-1)
        a=idx[:-1,:-1].ravel()
        b=a+self.u.size
        faces=np.vstack([np.stack([a,a+1,b],1),np.stack([b,a+1,b+1],1)]).astype('i')
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces),3,'i')))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
        mesh.CreateSubdivisionSchemeAttr('none')
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateDisplayColorPrimvar('constant').Set(Vt.Vec3fArray([(.117,.045,.012)]))
        mesh.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.zeros((idx.size,3),'f')))
        mat=UsdShade.Material(stage.GetPrimAtPath(station+'/Looks/SkilletFilm'))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
        api=UsdGeom.PrimvarsAPI(mesh)
        self.optics=api.CreatePrimvar('liquidOptics',Sdf.ValueTypeNames.Float3,'constant')
        self.thickness=api.CreatePrimvar('meniscusDepth',Sdf.ValueTypeNames.FloatArray,'vertex')

    def update(self, w):
        from pxr import Vt, Gf
        ml=volume(w.spoon)
        shown=ml>1.e-10
        if shown!=self.shown:
            self.visibility.Set('inherited' if shown else 'invisible')
            self.shown=shown
        if not shown:return
        q=w.pos('spoon')
        slope=math.tan(q[3])
        h=level(ml,slope)
        lo,hi=BACK,FRONT
        if slope>1.e-8:hi=min(hi,FRONT+h/slope)
        if slope<-1.e-8:lo=max(lo,FRONT+h/slope)
        y=lo+self.t*(hi-lo)
        x=(width(y)-.00008)*self.u
        depth=np.maximum(0.,h+(FRONT-y)*slope)
        z=GAUGE+depth+.00026*self.u**12*np.minimum(1.,depth/.0004)
        p=np.stack(np.broadcast_arrays(x,y,z),2)
        self.points.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(p.reshape(-1,3),'f')))
        total=sum(w.spoon.values())
        colourant=(w.spoon['soy_sauce']+.38*w.spoon['chuck_steak'])/total
        self.optics.Set(Gf.Vec3f(float(depth.max()),float(colourant),float(w.spoon['salted_butter']/total)))
        relative=np.broadcast_to(depth/max(1.e-9,depth.max()),x.shape).ravel()
        self.thickness.Set(Vt.FloatArray.FromNumpy(relative.astype('f')))
