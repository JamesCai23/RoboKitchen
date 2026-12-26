"""A pressure-fed oil brush for the chicken step of the Caesar salad.

The 14 g allocation is carried in two equal capillary charges. Bristle
compression and tangential displacement are read from PhysX, never inferred
from the planned stroke. No transfer is allowed on an unsupported piece.
"""
from math import hypot,exp,isfinite
import numpy as np
from scipy.spatial.transform import Rotation

BRUSH='ENBastingBrush'
PARK=(-.807,.046,.920)
MASS=.176
R=.018
HALF=.0045
CHARGE=7.
HEAT=1.92
NAME=('ENFry00','ENFry01')
ALLOCATION={'08C3.L02':14.,'08C3.L03':370.}


def impulse(row,a,b):
    return row['contacts_Ns'].get('/'.join(sorted((a,b))),0.)


# Uniform grid on the nominal exposed surface, in local meat coordinates.
# It detects rubbing the same small patch repeatedly to empty the reservoir.
_x,_y=np.meshgrid(np.linspace(-.034,.034,21),np.linspace(-.068,.068,41))
_grid=np.c_[_x.ravel(),_y.ravel()]
_grid=_grid[np.linalg.norm(_grid/[.035,.069],axis=1)<1.]


class Wetting:
    def __init__(self):
        self.grams=[0.,0.]
        self.path=[0.,0.]
        self.impulse=[0.,0.]
        self.samples=[0,0]
        self.points=[[],[]]
        self.deposited=np.zeros((2,len(_grid)))
        self.coverage=[0.,0.]
        self.first_hot=None
        self.reached=None
        self.last=None
        self.early_heat=False
        self.current=[0.,0.]
        self.max_load=[0.,0.]

    @property
    def ready(self):
        return all(self.covered(i) for i in range(2))

    def covered(self,i):
        return (self.grams[i]>6.995 and self.path[i]>=.145 and self.samples[i]>=20
                and self.coverage[i]>=.60)

    def step(self,row,dt):
        self.current=[0.,0.]
        if self.first_hot is None and row['power_W']>.1:
            self.first_hot=row['t']
            self.early_heat=not self.ready
        if self.first_hot is not None or self.ready:
            return
        pose=row['tools'][BRUSH]
        center=pose['xyz_m']
        rot=Rotation.from_quat(pose['quat']).as_matrix()
        if self.last is not None and hypot(*(np.subtract(center,self.last['center'])))>.042:
            raise ValueError('brush position jump')
        nxt=dict(center=center,edges={})
        fixture=row.get('fixture')
        for i,n in enumerate(NAME):
            J=impulse(row,n,BRUSH)
            if (not fixture or fixture['body']!=BRUSH or fixture['peak_N']<=0.
                    or J<=0. or dt<=0. or impulse(row,n,'ENMix')<=0.):
                continue
            p=row['pieces'][1+i]
            frame=Rotation.from_quat(p['quat']).as_matrix()
            if p['nz']<.98 or np.dot(rot[:,2],frame[:,2])<.955:
                continue
            x,y,z=np.subtract(center,p['xyz'])@frame
            force=J/dt
            if ((x/.035)**2+(y/.069)**2>1. or abs(z-.017)>.0025 or
                    not .005<=force<=4.0 or not all(map(isfinite,(x,y,z,force)))):
                continue
            nxt['edges'][i]=(x,y)
            self.current[i]=force
            self.max_load[i]=max(self.max_load[i],force)
            prev=self.last and self.last['edges'].get(i)
            if prev is None:
                continue
            ds=hypot(x-prev[0],y-prev[1])
            if ds>.012:
                raise ValueError('unsupported brush slip speed')
            if ds<.00008:
                continue
            self.impulse[i]+=J
            self.samples[i]+=1
            self.path[i]+=ds
            # Saturating squeeze response. The 31 g/m coefficient represents
            # a metered bristle head. It is a task model, not a fitted claim.
            dg=min(CHARGE-self.grams[i],31.*ds*(1.-exp(-force/.046)))
            if dg>0.:
                inside=((_grid-[x,y])**2).sum(axis=1)<=R*R
                self.deposited[i,inside]+=dg/inside.sum()
                self.coverage[i]=float(np.mean(self.deposited[i]>.05*CHARGE/len(_grid)))
                self.points[i].append((float(x),float(y),float(dg)))
                self.grams[i]+=dg
        self.last=nxt
        if self.ready:
            self.reached=row['t']

    def snapshot(self):
        return dict(path_m=list(self.path),meat_oil_g=list(self.grams),brush_g=14.-sum(self.grams),
                    wetted_area_fraction=list(self.coverage),pressure_N=list(self.current),impulse_Ns=list(self.impulse),
                    stroke_samples=list(self.samples),coated_s=self.reached,
                    first_power_s=self.first_hot,peak_pressure_N=list(self.max_load))

    def valid(self):
        return self.ready and not self.early_heat and self.first_hot is not None and self.reached<self.first_hot


def install(stage,usd_only):
    from robokitchen.english.cook.bridge.native import body
    from pxr import UsdGeom
    from ..bodies import vectors
    from .kitchen import cylinder,loft
    from .fry_skin import configure
    # A short palm applicator with an olive oil reservoir and a ring of
    # visible silicone tufts. Collision uses the compressed flat footprint.
    arrays=[loft([(.017,-.0015),(.018,.001),(.017,.006),(.014,.009),
                  (.013,.019),(.011,.023),(.007,.024)])]
    bristles=loft([(.0015,-.0045),(.0018,-.004),(.002,.001)])
    for a in np.arange(18)*np.pi/9:
        arrays.append((bristles[0]+[.015*np.cos(a),.015*np.sin(a),0.],bristles[1]))
    offsets=np.cumsum([0]+[len(v) for v,_ in arrays[:-1]])
    v=np.vstack([v for v,_ in arrays])
    f=np.vstack([tri+k for (_,tri),k in zip(arrays,offsets)])
    obj=body(stage,BRUSH,PARK,np.eye(3),MASS,[cylinder(R,-HALF,.006),cylinder(.014,.005,.024)],(v,f))
    tint=np.tile([.026,.125,.162],(len(v),1))
    tint[v[:,2]>.006]=[.62,.384,.033]
    tint[v[:,2]>.019]=[.097,.156,.148]
    tint[len(arrays[0][0]):]=[.762,.446,.087]
    UsdGeom.Mesh(obj.GetChild('surface')).CreateDisplayColorPrimvar('vertex').Set(vectors(tint))
    configure(obj,usd_only)
    if usd_only:
        return
    from pxr import UsdPhysics as P,UsdShade,PhysxSchema as X
    slide=UsdShade.Material.Define(stage,'/World/ENBrushSlip')
    m=P.MaterialAPI.Apply(slide.GetPrim())
    m.CreateStaticFrictionAttr(.09)
    m.CreateDynamicFrictionAttr(.043)
    m.CreateRestitutionAttr(0.)
    X.PhysxMaterialAPI.Apply(slide.GetPrim()).CreateFrictionCombineModeAttr('min')
    UsdShade.MaterialBindingAPI.Apply(obj.GetChild('shape_0')).Bind(slide,materialPurpose='physics')
    X.PhysxCollisionAPI.Apply(obj.GetChild('shape_1')).CreateContactOffsetAttr(.0003)


def paint(p,points):
    """Accumulate transferred mass on the local surface in material coordinates."""
    if not points:
        return None
    if not hasattr(p,'wet_density'):
        p.wet_density=np.zeros(len(p.xyz))
        p.wet_count=0
    if len(points)>p.wet_count:
        for x,y,dg in points[p.wet_count:]:
            r2=((p.xyz[:,:2]-[x,y])**2).sum(axis=1)
            p.wet_density+=np.exp(-(r2/.019**2)**1.5)*dg
        p.wet_count=len(points)
        p.wet=(1.-np.exp(-p.wet_density*1.12))*p.side
        if hasattr(p,'coat_mesh'):
            p.wet_doses=points
            coating(p)
    return p.wet[:,None]


def apply(t):
    from ..plans.oven import TrayGrip
    # Charges are thermally accounted for as they transfer. A constant
    # gross tool inertia is used for the loaded brush over this 14 g range.
    g=TrayGrip(t,BRUSH,MASS,R)
    g.record=lambda:dict(body=BRUSH,peak_N=g.peak,cap_N=g.cap,force_N=g.net/g.n,moment_Nm=g.torque/g.n)
    wet=t.plan.model.wet
    for i,n in enumerate(NAME):
        p=t.pos(n)
        r=float(t.plan.dish.height)*.5
        z=float(p[2]+r+HALF-.005)
        g.move(t,[np.r_[g.goal[:2],1.065],p+[-.014,-.04,.117],
                  [p[0]-.014,p[1]-.04,z+.014],[p[0]-.014,p[1]-.04,z]],'brush_contact')
        for j in range(7):
            x=(-.014,.014,.014,-.014)[j%4]
            y=.040*(-1.)**j
            p=t.pos(n)
            g.move(t,[[p[0]+x,p[1]+y,p[2]+r+HALF-.005]],'rub_olive_oil')
            if j==0:
                t.capture(f'brush{i}','prep')
            if wet.covered(i):
                break
        g.move(t,[np.r_[g.goal[:2],1.065]],'brush_lift')
        if not wet.covered(i):
            raise RuntimeError(f'insufficient measured oil transfer {n} {wet.grams[i]:.3f} g')
    g.move(t,[np.r_[PARK[:2],1.065],np.array(PARK)],'brush_return')
    t.wait(.45,'brush_release')
    if not wet.ready:
        raise RuntimeError('incomplete oil rub')
    t.capture('oiled','prep')


def skin(stage,p,faces):
    """Register a separate thin optical surface, without a second collider."""
    from pxr import UsdGeom,UsdShade,Sdf,Gf
    mesh=UsdGeom.Mesh.Define(stage,'/World/'+p.name+'/OliveOil')
    mesh.CreateSubdivisionSchemeAttr().Set('none')
    mesh.CreateDoubleSidedAttr().Set(True)
    mesh.MakeInvisible()
    mat=UsdShade.Material.Define(stage,'/World/ENOliveOil')
    sh=UsdShade.Shader.Define(stage,'/World/ENOliveOil/Surface')
    sh.CreateIdAttr('UsdPreviewSurface')
    sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.254,.185,.038))
    for key,value in [('roughness',.085),('opacity',.23),('ior',1.466)]:
        sh.CreateInput(key,Sdf.ValueTypeNames.Float).Set(value)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    p.coat_mesh=mesh
    p.top_faces=faces[np.min(p.side[faces],axis=1)>.99]
    p.film_g=0.


def coating(p):
    """Normalize a local gloss layer to the measured deposited oil volume."""
    from ..surface import upload
    selected=p.top_faces[p.wet[p.top_faces].min(axis=1)>.014]
    if not len(selected):
        return
    ids,indices=np.unique(selected,return_inverse=True)
    triangles=indices.reshape(-1,3)
    v=p.xyz[ids].copy()
    a,b,c=v[triangles].transpose(1,0,2)
    areas=np.abs(np.cross(b-a,c-a)[:,2])*.5
    weight=p.wet[ids]
    volume=float(areas@weight[triangles].mean(axis=1))
    if volume<=0.:
        return
    # Use the vertical integral over the represented surface footprint.
    target=sum(z[-1] for z in p.wet_doses)*.001/920.
    height=weight*(target/volume)
    p.film_g=float(areas@height[triangles].mean(axis=1))*920.*1000.
    v[:,2]+=height
    upload(p.coat_mesh,v,triangles,np.tile([.254,.185,.038],(len(v),1)))
    p.coat_mesh.MakeVisible()
