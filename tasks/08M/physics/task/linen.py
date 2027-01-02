"""08M cotton surface and sewn stripes on the original supported dry pad."""
import numpy as np
from pxr import UsdGeom,Vt
from .wet import normalise

def array(a):
    return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a,dtype=np.float32))

def relief(x,y):
    # Long folds under a finer, crossed yarn relief with two raised hems.
    ripple=.00040*np.cos(183*x+1.3*np.sin(73*y))+.00023*np.sin(304*y+103*x)
    tuft=.000074*np.sin(3114*x+18*y)*np.cos(3047*y-39*x)
    hem=.00035*np.exp(-((abs(y)-.0350)/.00089)**2)
    wrinkle=.00048*np.exp(-((x+.014+.006*np.sin(64*y))/.0035)**2)
    return .007+ripple+hem+tuft+wrinkle

# The same source cloth has separate meshes for upper and lower plies.
# Both end on a shared fold. The gripped side is softer and bears the
# raised ridges. The lower ply transmits floor reaction to the fold.
NX,NY=161,145

def sheet(m,strip):
    raw=np.array(m.GetPointsAttr().Get(),dtype=float)
    lo=raw.min(axis=0);hi=raw.max(axis=0)
    nx,ny=(7,143) if strip else (NX,NY)
    inset=0. if strip else .0012
    x,y=np.meshgrid(np.linspace(lo[0]+inset,hi[0]-inset,nx),np.linspace(lo[1]+inset,hi[1]-inset,ny))
    if not strip:
        for a,b,half in ((x,y,.0368),(y,x,.0403)):
            a*=1.-.055*np.maximum(0.,(abs(b)-half+.0038)/.0038)**2
    z=relief(x,y)+(.00019 if strip else 0.)
    xyz=np.stack((x,y,z),axis=-1).reshape(-1,3)
    v=np.arange(nx*ny).reshape(ny,nx);i=v[:-1,:-1].ravel()
    faces=np.column_stack((i,i+1,i+nx+1,i+nx))
    rim=np.r_[v[0],v[1:,-1],v[-1,-2::-1],v[-2:0:-1,0]]
    return xyz,faces,rim

def stitches(top,quads,xyz):
    # Solve the original material coordinates of each stripe vertex on
    # the two triangles per upper quad. Keep these same yarn anchors when
    # the cloth shears, wets and recovers after the applied load ends.
    from scipy.spatial import cKDTree
    faces=quads[:,[[0,1,2],[0,2,3]]].reshape(-1,3)
    ref=top[faces,:2]
    _,indices=cKDTree(ref.mean(1)).query(xyz[:,:2],k=10)
    tri=ref[indices]
    origin=tri[:,:,0]
    a=tri[:,:,1]-origin;b=tri[:,:,2]-origin
    disp=xyz[:,None,:2]-origin
    cross=lambda u,v:u[...,0]*v[...,1]-u[...,1]*v[...,0]
    area=cross(a,b)
    x=cross(disp,b)/area;y=cross(a,disp)/area
    valid=(x>=-1.e-9)&(y>=-1.e-9)&(x+y<=1.+1.e-9)
    assert np.all(np.any(valid,axis=1))
    row=np.arange(len(xyz));col=np.argmax(valid,axis=1)
    ix=faces[indices[row,col]]
    coef=np.column_stack(((1.-x-y)[row,col],x[row,col],y[row,col]))
    u,v=np.meshgrid(np.linspace(-1.,1.,7),np.linspace(-1.,1.,143))
    # Micro-clearance at the stitching line avoids coincident triangles.
    crown=.000006+.000184*np.sqrt((1.-u**4)*(1.-v**48))
    return ix,coef.astype(np.float32),crown.ravel().astype(np.float32)

def loops(offset,count,n):
    v=offset+np.arange(count*n).reshape(count,n)
    return [np.column_stack((a,b,np.roll(b,-1),np.roll(a,-1)))for a,b in zip(v[:-1],v[1:])]

def hems(top):
    # Sewn perimeter in material coordinates. A common, undulating inner
    # crease links the two rounded sides. Keep the bottom at the physical
    # sole plane. The narrow changes at the edge follow the woven yarns.
    d=np.roll(top,-1,axis=0)-np.roll(top,1,axis=0)
    normal=normalise(np.column_stack((d[:,1],-d[:,0],np.zeros(len(d)))))
    x,y,h=top.T
    pucker=np.sin(225*x+134*y+.91*np.sin(78*x+141*y))
    stitch=np.sin(1890*x+1760*y+.71*np.sin(81*x-110*y))
    slow=np.cos(88*x-101*y+.37*np.cos(54*x+43*y))
    fold=-.00154+.00054*pucker+.00033*slow+.000078*stitch
    def curve(f,w,z0,z1,part):
        out=top.copy()
        patch=np.sin(2.8*f+part+.72*np.sin(377*x+164*y))
        offset=w*(.00114+.00012*pucker+.000065*stitch+.000098*patch)
        out+=offset[:,None]*normal
        out[:,2]=z0+f*(z1-z0)
        # Rolled seams have texture across the apparent thickness too.
        out[:,2]+=.000060*stitch*np.sin(np.pi*f)
        return out
    upper=[curve(f,w,fold,h,1.) for f,w in ((.982,.44),(.93,.78),(.84,.94),(.77,1.0),
        (.65,.98),(.54,1.0),(.42,.99),(.31,1.0),(.23,.96),(.14,.92),(.070,.76),(.018,.41),(0.,0.))]
    lower=[upper[-1]]+[curve(f,w,-.007,fold,-1.) for f,w in ((.979,.45),(.925,.75),(.834,.94),(.71,1.0),
        (.56,.98),(.42,1.0),(.29,.97),(.17,.93),(.07,.72),(.024,.46),(0.,0.))]
    return upper,lower

def topology(m,faces):
    quads=np.vstack(faces)
    m.GetFaceVertexCountsAttr().Set([4]*len(quads))
    m.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.asarray(quads.ravel(),dtype=np.int32)))
    m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)

def edge_normals(rings):
    along=np.roll(rings,-1,axis=1)-np.roll(rings,1,axis=1)
    return normalise(np.cross(np.gradient(rings,axis=0),along))

class Cotton:
    def __init__(self,s,path):
        self.layers=[]
        self.compression=None
        self.witness=None
        rng=np.random.default_rng(8065)
        layers={k:UsdGeom.Mesh(s.GetPrimAtPath(path+'/'+k))for k in
                ('Layer0','Layer1','Stripe0','Stripe1','Stripe2','Stripe3')}
        top,faces,self.boundary=sheet(layers['Layer1'],False)
        upper,lower=hems(top[self.boundary])
        n=len(self.boundary)
        self.anchors={}
        self.dimensions={'Layer1':(NX,NY)}
        for part,m in layers.items():
            dry=np.array(m.GetDisplayColorAttr().Get()[0])
            if part=='Layer0':
                # Preserve the original sole and body dimensions. Only the
                # two visible layers are changed. The attached rigid contact
                # prim remains the supplied DryPad/pad.
                points=np.vstack(lower)
                sides=loops(0,len(lower),n)
                m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
                counts=m.GetFaceVertexCountsAttr();indices=m.GetFaceVertexIndicesAttr()
                end=len(points)
                i=np.arange(end-n,end)
                base=np.column_stack((i,np.full(n,end),np.roll(i,-1)))
                counts.Set([4]*(n*(len(lower)-1))+[3]*n)
                indices.Set(Vt.IntArray.FromNumpy(np.r_[np.vstack(sides).ravel(),base.ravel()].astype(np.int32)))
                points=np.vstack((points,[0.,0.,-.007]))
            elif part=='Layer1':
                points=np.vstack([top,*upper])
                seam=len(top)+np.arange(n)
                start=np.column_stack((self.boundary,seam,np.roll(seam,-1),np.roll(self.boundary,-1)))
                topology(m,[faces,start,*loops(len(top),len(upper),n)])
            else:
                points,quads,_=sheet(m,True)
                topology(m,[quads])
                self.dimensions[part]=(7,143)
                self.anchors[part]=stitches(top,faces,points)
            x,y=points[:,0],points[:,1]
            # Vary both warp and weft around the joined edge.
            band=np.maximum(abs(x)/.0415,abs(y)/.038)
            side=np.clip((band-.925)/.065,0.,1.)
            warp=np.sin(3180*x+.54*np.sin(121*y)+side*2740*points[:,2])
            weft=np.cos(3270*y+.67*np.sin(79*x)-side*3060*points[:,2])
            scale=(1.+.095*warp+.088*weft+.086*warp*weft+rng.normal(0.,.058,len(points)))
            tone=dry*scale.clip(.65,1.31)[:,None]
            uv=np.clip((points[:,:2]+[.0415,.038])*[12/.083,10/.076],[0.,0.],[11.999999,9.999999])
            a,b=uv.astype(int).T
            dx,dy=(uv-np.floor(uv)).T
            idx=a*11+b
            ix=np.column_stack((idx,idx+11,idx+1,idx+12))
            coeff=np.column_stack(((1-dx)*(1-dy),dx*(1-dy),(1-dx)*dy,dx*dy))
            pv=m.GetDisplayColorPrimvar();pv.SetInterpolation(UsdGeom.Tokens.vertex)
            pv.Set(array(tone))
            saturation=.016*(1.+.10*warp+.10*weft+
                         .205*np.sin(409*x+117*y)*np.cos(381*y-183*x))
            # Geometric coefficients are fixed in the cloth, so the folds
            # travel with the same fibres during pickup and release.
            z=np.clip((points[:,2]+.007)/.014,0.,1.12)
            ridge=np.exp(-((x-.020-.005*np.sin(93*y))/.0055)**2)
            crease=np.exp(-((x+.003+.004*np.sin(86*y))/.0042)**2)
            valley=np.exp(-((x-.003+.004*np.sin(86*y))/.0039)**2)
            roll=(.00096*ridge-.00041*np.exp(-((x-.029)/.0052)**2)
                  +.00111*crease-.00067*valley)
            crimp=np.sin(251*x+148*y+.64*np.sin(196*y))
            drag=.00166*z*(1.-(x/.0415)**2)
            # Compression differs through the thickness and varies with
            # yarn packing. The bottom is fixed, and the faces of the
            # two edge rolls share deformation at the joining crease.
            compliance=np.clip(z,0.,1.)**1.19*(1.+.083*crimp)
            bow=(4.*z*np.maximum(0.,1.-z))*(.00043*crimp+.00032*crease-.00018*ridge)
            flare=.00058*(y/.038)*z*(.68+.32*crimp)
            # Match the float32 surface representation submitted to USD.
            data=tuple(np.ascontiguousarray(v,dtype=np.float32) for v in
                       (points,tone,coeff,saturation,z,roll,drag,compliance,bow,flare))
            self.layers.append((part,m,pv,data[0],data[1],ix,*data[2:]))
            xyz=data[0].copy()
            self.attach(part,xyz,top)
            self.write(part,m,xyz)
        self.witness=dict(absorbed_ml=0.,compression_mm=0.,peak_darkening=0.)
    def attach(self,part,xyz,top):
        if part not in self.anchors:return
        ix,c,rise=self.anchors[part]
        xyz[:]=np.einsum('nk,nkj->nj',c,top[ix])
        xyz[:,2]+=rise
    def write(self,part,m,xyz):
        n=len(self.boundary)
        if part=='Layer0':
            side=edge_normals(xyz[:-1].reshape(-1,n,3))
            ng=np.vstack([side.reshape(-1,3),[0.,0.,-1.]])
        else:
            nx,ny=self.dimensions[part]
            top=xyz[:nx*ny].reshape(ny,nx,3)
            ng=normalise(np.cross(np.gradient(top,axis=1),np.gradient(top,axis=0))).reshape(-1,3)
            if part=='Layer1':
                rings=np.vstack([xyz[self.boundary],xyz[nx*ny:]]).reshape(-1,n,3)
                side=edge_normals(rings)
                ng[self.boundary]=normalise(ng[self.boundary]+side[0])
                ng=np.vstack((ng,side[1:].reshape(-1,3)))
        m.GetNormalsAttr().Set(array(ng))
        m.GetPointsAttr().Set(array(xyz))
        m.GetExtentAttr().Set(array([[col.min()for col in xyz.T],[col.max()for col in xyz.T]]))
    def sync(self,fluid):
        if fluid.wet==0. and fluid.pad==0. and not self.compression:return
        self.compression=dz=float(min(.0026,.00114*fluid.wet))
        # The first moments of a linear pressure field on a rectangular
        # sole are one third of the corresponding normalized coefficients.
        gx,gy=np.clip(3.*fluid.pressure_xy/[.0415,.038],-.55,.55)
        slide=float(1.13*np.tanh(fluid.slip/.239)*min(1.,fluid.wet/1.8))
        gx,gy=float(gx),float(gy)
        retained=np.asarray(fluid.wicking,dtype=np.float32).ravel()
        peak=0.;most=0.;thickness_mm=0.
        n=len(self.boundary)
        loaded_top=None
        for part,m,pv,points,tone,ix,coeff,saturation,z,roll,drag,compliance,bow,flare in self.layers:
            x,y=points[:,0],points[:,1]
            uptake=0.
            if fluid.pad>0:
                local=np.einsum('ij,ij->i',retained[ix],coeff)
                uptake=1.-np.exp(-(local/saturation)**1.85)
                strength=.864 if part=='Layer0' else .81
                wet=tone*(1.-strength*uptake[:,None]*np.array([.944,.976,1.],dtype=np.float32))
                pv.Set(array(wet))
                if part=='Layer1':peak=float((strength*uptake).max())
            xyz=points.copy()
            pressure=np.clip(1.+gx*x/.0415+gy*y/.038,.49,1.51)
            xyz[:,0]+=slide*drag*(1.-.19*uptake)
            xyz[:,1]+=flare*(abs(slide)*pressure+.15*uptake)
            normal=dz*compliance*pressure*(1.+.067*uptake)
            # Loaded fibres on the damp side resist tangential folding more
            # strongly. The fixed crease can still roll under the dry side.
            bend=slide*(roll*z+bow)*(1.-.27*uptake)
            delta=bend-normal-.00071*uptake*z
            xyz[:,2]+=delta
            if part=='Layer1':loaded_top=xyz
            self.attach(part,xyz,loaded_top)
            self.write(part,m,xyz)
            if part=='Layer0':
                seam=xyz[:n]
                lower=1000.*float(np.median(seam[:,2]+.007))
                sole_error=1000.*float(np.max(abs(xyz[-n-1:,2]+.007)))
            elif part=='Layer1':
                gap=1000.*float(np.max(np.linalg.norm(seam-xyz[-n:],axis=1)))
                assert gap<1.e-6
                most=-1000.*float(delta.min())
                thickness_mm=1000.*(.007+float(np.median(xyz[:NX*NY,2])))
                depression=1000.*np.percentile(-delta[:NX*NY],[5,50,95])
                edge_span=1000.*float(np.ptp(seam[:,2]))
        self.witness=dict(absorbed_ml=fluid.pad,compression_mm=1000*dz,peak_darkening=peak,
               peak_deflection_mm=most,thickness_mm=thickness_mm,pressure_xy_m=fluid.pressure_xy,
               slip_m_s=fluid.slip,shear_scale=slide,hem_gap_mm=gap,fold_height_span_mm=edge_span,
               lower_ply_median_mm=lower,sole_error_mm=sole_error,compression_quantiles_mm=depression)
