"""Read-only projection of cores17 oil onto the wood, nylon and spun dish, in metres."""
import numpy as np
from scipy.ndimage import map_coordinates
from pxr import UsdGeom as G, Vt, Sdf, UsdShade
from station import PATH, BOARDS
from surfaces import XY, GROOVE, BOARD_Y, relief, mesh, surface

M3_PER_G = 1.e-6 / .915
BRUSH = PATH['AmberBrush'] + '/WickedOil'
DISH = PATH['ServingDish'] + '/ContactOil'


def define(stage):
    # Composite the clear coat over the same registered timber. Damp its pore
    # normals and diffuse return where oil fills the grain, retaining the wood UV.
    for i, name in enumerate(BOARDS):
        mat = UsdShade.Material.Define(stage, f'/World/OilCoat{i}')
        mat.GetPrim().GetReferences().AddInternalReference(f'/World/BoardWood{i}')
        root = str(mat.GetPath())
        sh = UsdShade.Shader.Get(stage, root + '/Shader')
        for key, value in dict(roughness=.235, clearcoat=.19,
                               clearcoatRoughness=.19, ior=1.47).items():
            sh.GetInput(key).Set(value)
        tint = np.array([.60, .55, .47]) * ([.75,.83,.87] if i else 1.)
        tex = UsdShade.Shader.Get(stage, root + '/Diffuse')
        tex.CreateInput('scale', Sdf.ValueTypeNames.Float4).Set((*map(float,tint),1.))
        normal = UsdShade.Shader.Get(stage, root + '/normal')
        normal.GetInput('scale').Set((.84,.84,2.,1.))
        normal.GetInput('bias').Set((-.42,-.42,-1.,0.))
        for face in range(2):
            patch = mesh(stage, PATH[name] + f'/Oil{face}', np.empty((0,3)), [], mat)
            G.PrimvarsAPI(patch).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, 'vertex')
    # The nylon underneath supplies the colour of the wet fibre. Olive-gold
    # absorption in the thicker meniscus is viewed against dark blued steel.
    nylon = surface(stage, 'OilOnNylon', (.49,.245,.058), .205, 0., .43, .87, 1.47)
    steel = surface(stage, 'OilOnSteel', (.265,.134,.026), .135, .06, .48, .58, 1.47)
    mesh(stage, BRUSH, np.empty((0,3)), [], nylon)
    mesh(stage, DISH, np.empty((0,3)), [], steel)


def noise(rng, x, y, dx, dy):
    """Aperiodic interpolated noise at physical length scales on the support."""
    u, v = (x-x.min())/dx, (y-y.min())/dy
    knots = rng.normal(size=(int(u.max())+4, int(v.max())+4))
    return map_coordinates(knots, (u+1,v+1), order=3)


def publish(target, points, indices):
    xyz = np.ascontiguousarray(points, dtype='f')
    target.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(xyz))
    target.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(indices), indices.shape[1], 'i')))
    target.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.ascontiguousarray(indices.ravel(),'i')))
    if len(xyz):
        target.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.array([xyz.min(0),xyz.max(0)])))


class Film:
    """One connected height field with irregular free boundaries, no per-site disks."""
    def __init__(self, stage, path, xs, ys, board=None, face=0):
        self.obj = G.Mesh.Get(stage,path)
        self.board, self.sign = board, 1-2*face
        self.uv = G.PrimvarsAPI(self.obj).GetPrimvar('st') if board is not None else None
        self.x, self.y = (a.ravel() for a in np.meshgrid(xs,ys))
        self.area = np.outer(np.gradient(ys),np.gradient(xs)).ravel()
        a = np.arange(self.x.size,dtype='i').reshape(len(ys),-1)[:-1,:-1].ravel()
        b = a+len(xs)
        self.tris = np.vstack([np.stack([a,a+1,b+1],1),np.stack([a,b+1,b],1)])
        self.last = None
        self.stats = {}

    def draw(self, h, grams):
        # Clip triangles to a thin meniscus, not a grid-aligned on/off mask.
        # Film below 4 microns at every sample is optically absorbed by the pores.
        cut = 4.e-6
        ids = np.flatnonzero(h>cut)
        self.stats = dict(g=float(grams), area_mm2=0., peak_um=0.)
        if not len(ids):
            publish(self.obj,np.empty((0,3)),np.empty((0,3),'i'))
            if self.uv is not None:self.uv.Set(Vt.Vec2fArray())
            return
        inside = h[self.tris]>cut
        count = inside.sum(1)
        lookup = np.empty(len(h),'i')
        lookup[ids] = np.arange(len(ids))
        faces = [lookup[self.tris[count==3]]]
        xyz = [np.column_stack([self.x[ids],self.y[ids],h[ids]])]
        n = len(ids)
        for k in (1,2):
            keep = count==k
            tri = self.tris[keep]
            if not len(tri):continue
            # Rotate so the single inside (or outside) vertex comes first.
            j = np.argmax(inside[keep]==(k==1),axis=1)
            a,b,c = np.take_along_axis(tri,(j[:,None]+[0,1,2])%3,axis=1).T
            def edge(v):
                t = (cut-h[a])/(h[v]-h[a])
                return np.column_stack([self.x[a]+t*(self.x[v]-self.x[a]),
                                        self.y[a]+t*(self.y[v]-self.y[a]),np.full(len(t),cut)])
            xyz.extend([edge(b),edge(c)])
            u = n+np.arange(len(tri),dtype='i')
            v = u+len(tri)
            n += 2*len(tri)
            if k==1:
                faces.append(np.column_stack([lookup[a],u,v]))
            else:
                faces.extend([np.column_stack([u,lookup[b],lookup[c]]),
                              np.column_stack([u,lookup[c],v])])
        x,y,z = np.vstack(xyz).T
        tri = np.vstack(faces)
        a,b,c = tri.T
        area = .5*((x[b]-x[a])*(y[c]-y[a])-(y[b]-y[a])*(x[c]-x[a]))
        volume = np.sum(area*(z[a]+z[b]+z[c]))/3.
        if volume>0:z *= grams*M3_PER_G/volume
        self.stats.update(area_mm2=float(area.sum()*1e6),peak_um=float(z.max()*1e6))
        if self.board is not None:
            st = np.column_stack([x*3.9+.5+self.board*.31,y*5.2+.5+self.sign*.16])
            self.uv.Set(Vt.Vec2fArray.FromNumpy(st.astype('f')))
            base = np.interp(y,BOARD_Y,relief(BOARD_Y))
        else:
            # Spun_001 inner flat, bounded inside the r=59.28 mm break in slope.
            base = .008
        publish(self.obj,np.column_stack([x,y,self.sign*(base+z)]),tri[:,::self.sign])


class BoardFilm(Film):
    def __init__(self,stage,i,f):
        # Include every vertex row of the actual relief so no triangle bridges a groove.
        rows = BOARD_Y[np.abs(BOARD_Y)<=.062]
        ys = np.sort(np.concatenate([rows]+[(1-t)*rows[:-1]+t*rows[1:] for t in (1/3,2/3)]))
        super().__init__(stage,PATH[BOARDS[i]]+f'/Oil{f}',np.linspace(-.1,.1,169),ys,i,f)
        rng = np.random.default_rng(8170+i*2+f)
        x,y = self.x,self.y
        warp = y+.004*noise(rng,x,y,.044,.036)
        grain = (.46+.86*noise(rng,x,warp,.032,.011)+.53*noise(rng,x,warp,.012,.0034)
                 +.23*noise(rng,x,warp,.005,.0015))
        edge = np.clip((.1-np.abs(x))/.018,0,1)*np.clip((.062-np.abs(y))/.014,0,1)
        smear = edge*np.maximum(0,grain)**1.32
        # Overlap neighbouring support functions. Normalize each independently
        # so channel and flat oil remain driven by their own measured reservoirs.
        basis = []
        for (u,v),groove in zip(XY,GROOVE):
            dx,dy = (.018,.0031) if groove else (.019,.012)
            w = np.exp(-.5*(((x-u)/dx)**2+((y-v)/dy)**2))
            w *= smear+edge*(.25 if groove else .035)
            basis.append(w*M3_PER_G/np.sum(self.area*w))
        self.basis = np.array(basis)

    def update(self,oil):
        if self.last is not None and np.array_equal(oil,self.last):return
        self.last = oil.copy()
        self.draw(oil@self.basis,oil.sum())


class TransferView:
    """Read every post-fetch transfer, including those between two exposures."""
    def __init__(self, stage, nylon):
        self.boards = {(i,f):BoardFilm(stage,i,f) for i in range(2) for f in range(2)}
        self.brush = G.Mesh.Get(stage,BRUSH)
        self.dish = Film(stage,DISH,np.linspace(-.058,.058,145),np.linspace(-.039,.039,99))
        x,y = self.dish.x,self.dish.y
        rng = np.random.default_rng(8174)
        self.warp = .0016*noise(rng,x,y,.011,.007)+.0006*noise(rng,x,y,.003,.003)
        self.flat = np.clip((.058-np.hypot(x,y))/.004,0,1)
        self.density = np.zeros_like(x)
        self.centres = nylon.reshape(-1,3,5,3)[:,2,:,:2].mean(1)
        self.load = np.zeros(len(self.centres))
        self.rise = rng.uniform(.77,1.17,len(self.load))
        self.dish_last = self.brush_last = None
        self.deposits = 0

    def observe(self,p):
        m = p.material
        for event in m.history:
            if event[0]=='brush':
                _,i,f,g,work,bank,local,_ = event
                world = p.p[i]+p.rot[i]@local
                point = (world-p.p[2])@p.rot[2]
                # Concentrate uptake on the bank in contact. Adjacent fibres wick
                # some of that load. Keep the measured total as sole authority.
                dx,dy = (self.centres-point[:2]).T
                w = np.exp(-.5*((dx/.009)**2+(dy/.0034)**2))
                w += .16*np.exp(-.5*((dx/.017)**2+(dy/.010)**2))
                self.load += g*w/w.sum()
            elif event[0]=='dish oil':
                _,g,world = event
                local = (world-p.p[4])@p.rot[4]
                x,y = self.dish.x-local[0], self.dish.y-local[1]
                # Spread on the dish from the measured contact in material coordinates.
                r = np.hypot(x/1.25,y)+self.warp
                w = self.flat*np.maximum(0.,1.-(r/.023)**2)**1.45
                self.density += g*w/np.sum(w*self.dish.area)
                self.deposits += 1
        if self.load.sum()>0:self.load *= m.brush_g/self.load.sum()

    def fibres(self,points):
        # Use the same five-sided rings and axial deformation as the live nylon.
        # Compute the annular cross-section from the retained volume per fibre.
        keep = self.load>1e-8
        g = self.load[keep]
        a = points.reshape(-1,3,5,3)[keep].astype(float)
        if not len(g):
            publish(self.brush,np.empty((0,3)),np.empty((0,4),'i'))
            return
        rise = self.rise[keep]*.015*(g/(g+.001))**.55
        # Section changes smoothly from a small meniscus to the wicking front.
        t = np.array([0.,.08,.38,.76,.94,1.])
        profile = np.array([.68,1.28,1.19,.89,.48,.04])
        h = rise[:,None]*t
        level = a[:,2,:,2].mean(1)
        mid = a[:,1,:,2].mean(1)-level
        u = h/mid[:,None]
        lo = np.minimum(1,u)[:,:,None,None]
        hi = np.maximum(0,(h-mid[:,None])/(.0115-level-mid)[:,None])[:,:,None,None]
        rings = (1-lo)*a[:,2,None]+(lo-hi)*a[:,1,None]+hi*a[:,0,None]
        radial = rings[:,:,:,:2]-rings[:,:,:,:2].mean(2,keepdims=True)
        r = np.linalg.norm(radial,axis=3,keepdims=True)
        area = g[:,None]*M3_PER_G*profile/(rise[:,None]*np.sum(np.diff(t)*(profile[1:]+profile[:-1])*.5))
        rings[:,:,:,:2] += radial*(np.sqrt(1+area[:,:,None,None]/(2.5*np.sin(2*np.pi/5)*r*r))-1)
        j = np.arange(rings.size//3,dtype='i').reshape(-1,len(t),5)[:,:-1]
        k = np.roll(j,-1,2)
        publish(self.brush,rings.reshape(-1,3),np.stack([j,k,k+5,j+5],-1).reshape(-1,4))

    def sync(self,view,m,moved):
        for key,field in self.boards.items():field.update(m.oil[key])
        if m.brush_g!=self.brush_last or (moved and m.brush_g>0):
            self.fibres(np.asarray(view.nylon.Get()))
            self.brush_last = m.brush_g
        if m.dish_g!=self.dish_last:
            self.dish.draw(self.density*M3_PER_G,m.dish_g)
            self.dish_last = m.dish_g

    def sample(self):
        return dict(board=[[self.boards[i,f].stats for f in range(2)] for i in range(2)],
                    nylon_g=float(self.load.sum()), dish=self.dish.stats, contacts=self.deposits)
