"""CPU RGB, foreground centikelvin, instance and metric depth from one optical projection."""
from pxr import Usd,UsdGeom as Geom, UsdShade as S
from .physics import *
import ctypes as ct, subprocess, os, shutil
from functools import lru_cache
def compile_renderer(folder):
    lib=Path(folder).resolve()/'optics.so'
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-ffast-math','-fopenmp','-fPIC','-shared',str(ROOT/'optics.cpp'),'-o',str(lib)],check=True)
    return ct.CDLL(str(lib))
def environment(stage=None):
    if stage is None:stage=Usd.Stage.Open(str(ROOT/'kitchen.usda'))
    assert stage.GetPrimAtPath('/World/room')
    cache=Geom.BBoxCache(0,['default','render'])
    xf=Geom.XformCache(0)
    for prim in stage.Traverse():
        path=str(prim.GetPath())
        if path.startswith('/World/Recovery/'):continue
        if path.startswith("/World/compost/base_") and path[-1] in "012" and len(path)==len("/World/compost/base_0"):continue
        if prim.GetTypeName() not in ('Cube','Mesh','Cylinder') or path.split('/')[2] in ('basin','tap','water','faucet','drying_rack'):continue
        if Geom.Imageable(prim).ComputeVisibility()=='invisible':continue
        bb=cache.ComputeWorldBound(prim).ComputeAlignedRange()
        a,b=bb.GetMin(),bb.GetMax()
        if b[0]<.04 or a[0]>1.8 or a[2]>1.48 or b[2]<.69 or b[1]<-.10 or a[1]>.75:continue
        mat=S.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        material=(.4,.37,.3,.56,0,1)
        if mat:
            sh=mat.ComputeSurfaceSource()[0]
            if sh:
                params={i.GetBaseName():i.Get() for i in sh.GetInputs()}
                col=params.get('diffuseColor')
                if col is not None:material=(*col,params.get('roughness',.5),params.get('metallic',0),1)
        if prim.IsA(Geom.Mesh):
            g=Geom.Mesh(prim)
            v=np.array(g.GetPointsAttr().Get())
            ind=np.array(g.GetFaceVertexIndicesAttr().Get())
            sizes=np.array(g.GetFaceVertexCountsAttr().Get())
            ids=np.cumsum(sizes)-sizes
            f=np.concatenate([np.stack([ix,ix+j,ix+j+1],axis=1) for j in range(1,max(sizes)-1) if len(ix:=ids[sizes>=j+2])])
            f=ind[f]
        else:
            if prim.IsA(Geom.Cube):m=trimesh.creation.box([Geom.Cube(prim).GetSizeAttr().Get()]*3)
            else:
                g=Geom.Cylinder(prim)
                m=trimesh.creation.cylinder(g.GetRadiusAttr().Get(),g.GetHeightAttr().Get(),sections=48)
                if g.GetAxisAttr().Get()!='Z':
                    m.apply_transform(trimesh.geometry.align_vectors([0,0,1],np.eye(3)['XYZ'.index(g.GetAxisAttr().Get())]))
            v,f=m.vertices,m.faces
        T=np.array(xf.GetLocalToWorldTransform(prim))
        v=v@T[:3,:3]+T[3,:3]
        # Split normals on hard furniture edges.
        mesh=trimesh.Trimesh(v,f,process=False)
        face=np.repeat(mesh.face_normals,3,0)
        smooth=mesh.vertex_normals[f].reshape(-1,3)
        use=(face*smooth).sum(1)>.94
        face[use]=smooth[use]
        yield (path,material,v[f].reshape(-1,3),face)
def scene(s=None):
    if s is None:s=Usd.Stage.Open(str(ROOT/'kitchen.usda'))
    for key,(path,mat) in json.loads((ROOT/'regions.json').read_text()).items():
        g=Geom.Mesh(s.GetPrimAtPath(path))
        n=np.asarray(g.GetNormalsAttr().Get())
        v=np.asarray(g.GetPointsAttr().Get())
        f=np.asarray(g.GetFaceVertexIndicesAttr().Get())
        col=np.asarray(g.GetDisplayColorPrimvar().Get())
        yield path.split('/')[-2],mat,np.c_[v,n,col],f,int(key)
def view(s,kind=None):
    # Camera cuts change only viewpoint. The same state and geometry drive every view.
    t=s.tick
    if not kind:
        if t<28:kind='wide'
        elif t<527:kind='pick'
        elif t<554:kind='lift'
        elif t<578:kind='carry'
        elif t<623:kind='cup'
        elif t<646:kind='carry'
        elif t<704:kind='lift'
        elif t<790:kind='outlet'
        elif t<837:kind='side'
        elif t<900:kind='finish'
        elif t<1000:kind='food'
        elif t<1045:kind='wide'
        elif t<1104:kind='flow'
        elif t<1140:kind='wide'
        elif t<1180:kind='cup'
        elif t<1200:kind='outlet'
        elif t<1206:kind='food'
        elif t<1214:kind='valve'
        else:kind='wide'
    if kind=='pick':
        i=min(7,(t-28)//61)
        p=s.d.body(names[i]).xipos
        if t in range(78,91):
            return [*p+[.151,.022,.088],*p,.143]
        return [*p+[.055,-.205,.324],*p,.29]
    return dict(wide=[.845,-.59,2.09,.845,.288,.94,1.53],
      valve=[1.109,.303,1.248,.783,.58,1.082,.493],
      lift=[.711,-.15,1.54,.72,.282,.907,.80],
      carry=[1.018,-.26,1.75,1.018,.26,1.018,.97],
      outlet=[.534,.105,.936,.72,.282,.719,.239],
      flow=[.470,.015,1.058,.775,.368,.765,.596],
      cup=[1.244,-.098,1.519,1.296,.206,1,.412],
      food=[.995,.057,1.474,.992,.255,.945,.335],
      side=[.951,-.024,1.14,.992,.255,.954,.286],
      raw=[.455,.086,.885,.456,.19,.761,.117],
      finish=[.986,-.131,1.887,.986,.272,.90,.943])[kind]
class Camera:
    def __init__(self,folder,stage=None):
        self.lib=compile_renderer(folder)
        self.paths=json.loads((ROOT/'regions.json').read_text());self.slices={};self.vertices=[];self.faces=[];self.entries={};self.labels={}
        count=0
        def add(v,f,k,beads=False):
            nonlocal count
            anchor = np.zeros((len(v), 3))
            axis = np.zeros_like(anchor)
            if beads:
                # Each pinned bead has six rings of eight samples. Interpolate
                # between their centroids to find the plane of its skin anchor.
                rings = v[:, :3].reshape(-1, 6, 8, 3)
                bottom = rings[:, 0].mean(axis=1)
                top = rings[:, -1].mean(axis=1)
                fraction = -np.sin(-.95) / (np.sin(1.55) - np.sin(-.95))
                centers = bottom + fraction * (top - bottom)
                anchor = np.repeat(centers, 48, axis=0)
                direction = top - bottom
                axis = np.repeat(direction / np.linalg.norm(direction, axis=1)[:, None], 48, axis=0)
            self.vertices.append(np.c_[v,np.full(len(v),k),anchor,axis])
            self.faces.append(f.reshape(-1)+count)
            count+=len(v)
        for body,mat,v,f,k in scene(stage):
            self.entries[k]=(body,mat);self.labels[k]=[body,mat]
            self.slices[k]=slice(count,count+len(v))
            add(v,f,k,beads=mat == 'Film')
        next_id=len(self.labels)+1
        self.room={}
        for i,(path,mat,v,n) in enumerate(environment(stage),next_id):
            self.room[i]=(path,mat);self.labels[i]=[path,'environment']
            add(np.c_[v,n,np.tile(mat[:3],(len(v),1))],np.arange(len(v)),i)
        self.vertices=np.vstack(self.vertices).astype('f')
        self.faces=np.concatenate(self.faces).astype('i')
        self.params=np.zeros((len(self.labels)+1,28),'f')
        for k,(path,mat) in self.room.items():
            self.params[k,:9]=np.eye(3).ravel()
            self.params[k,12:17]=[*mat[3:6],22,9 if 'grain_' in path else 17 if 'towel' in path else 18 if 'sponge' in path else 16]
        # Independent raster scratch and depth buffers. Each lane owns its loaded object.
        dup=Path(folder).resolve()/'optics_b.so'
        shutil.copyfile(self.lib._name,dup)
        self.lanes=[self.lib,ct.CDLL(str(dup))]
        for lane in self.lanes:lane.render.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int]+[ct.c_void_p]*8
        # Resolve materials and addresses once for this fixed mesh inventory.
        # The input to expose is still the measured state at this exact tick.
        self.fixed=[]
        self.mobile=[]
        self.ids={}
        self.skin=[]
        self.wet_tools=[]
        self.by_name={}
        for k,(body,mat) in self.entries.items():
            p=self.params[k];p[:9]=np.eye(3).ravel()
            if body=='Jet':p[9:12]=J
            p[12:15]=mats[mat][3:]
            p[16]=dict(Water=1,Jet=2,Film=3,Skin=4,Stem=5,Base=6,Leaf=7,Steel=8,Veil=10,Marrow=11,Gills=12,Joint=13,Chrome=19,Glaze=20,Inside=20,Celadon=20,Vein=7).get(mat,0)
            self.by_name.setdefault(body,[]).append(k)
            if body not in ('Water','Jet'):
                self.mobile.append(k)
                self.ids[k]=body
            if body in names:
                i=names.index(body)
                idx=tissue.index(mat) if mat in tissue else 2
                self.skin.append((k,i,idx,int(idx in (3,4,5))))
                p[21]=i
            else:
                self.fixed.append((k,body))
                if body in ('Basket','Colander'):self.wet_tools.append((k,body))
                label=self.paths[str(k)][0].split('/')[-1]
                if label in ('Spray','Return'):p[16]=14 if label=='Spray' else 15
        self.mobile=np.array(self.mobile)
        self.skin=np.array(self.skin).T
        self.cap_scales=np.array([1/(.0365*shape(i)[0][2])**2 for i in range(len(names))])
        self.owner=None
    def temperatures(self, s):
        values = self.params[:, 15].astype(np.float64)
        k, i, idx, _ = self.skin
        values[k] = s.temps[i, idx]
        for region, body in self.fixed:
            values[region] = s.temp[body]
        return values

    def expose(self,s,kind=None):
        d=s.d
        if self.owner is not s.m:
            self.indices=np.array([s.bodies[self.ids[k]] for k in self.mobile])
            self.owner=s.m
        a=self.params
        a[self.mobile,:9]=d.xmat[self.indices]
        a[self.mobile,9:12]=d.xpos[self.indices]
        a[self.by_name['Water'],9:12]=D+[0,0,s.h]
        k,i,idx,contact=self.skin
        a[k,22:28]=s.patch[i]
        a[k,15]=s.temps[i,idx]
        a[k,17]=s.film[i,contact]
        a[k,18]=s.squeeze[i]
        a[k,19]=s.damage[i]
        a[k,20]=s.flex[i]
        for k,body in self.fixed:a[k,15]=s.temp[body]
        for k,body in self.wet_tools:a[k,17]=s.hardware_wet[body]
        cam=view(s,kind)
        config=np.array([*cam,s.h,s.impact,s.q,s.d.time,s.wave,s.drip,s.gap,s.free,s.hydraulic["sill_m"]],dtype='f')
        caps=np.column_stack((d.xpos[s.ids]+d.xmat[s.ids,2::3]*.019,self.cap_scales))
        config=np.r_[config,caps.ravel(),s.well/WELL_ML,s.hydraulic['inner_head_m'],s.hydraulic['bypass_m2']/(pi*THROAT**2),s.hydraulic['head_m'],s.hydraulic['rim_capacity_ml_s'],s.parcels.binding.ravel()].astype('f')
        jet=np.interp(np.linspace(0,1,85),np.linspace(0,1,len(s.flight)+1),[s.inflow,*reversed(s.flight)]).astype("f")
        return self.params.copy(),config,jet,cam
    def deformed(self,params,config,jet,cam):
        """Exact same local field as rasterization. For USD display and contact diagnostics."""
        count=self.slices[max(self.entries)].stop
        out=np.empty((count,6),'f')
        self.lib.deform_all(ct.c_void_p(self.vertices.ctypes.data),count,
            *(ct.c_void_p(x.ctypes.data) for x in (params,config,jet,out)))
        return {k:out[sl] for k,sl in self.slices.items()}
