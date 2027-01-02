"""Fine-scale maize and damp linen. Generated once at stage composition."""
import numpy as np
from PIL import Image
from pxr import UsdGeom as G,UsdShade as S,Gf,Sdf,Vt
def noise(rng,n,size):
 im=Image.fromarray(rng.normal(128,38,(n,n)).clip(0,255).astype('uint8'))
 return (np.asarray(im.resize((size,size),Image.Resampling.BICUBIC),dtype=float)-128)/55.
def grain(stage,out,i,paths,underside):
 size=512;rng=np.random.default_rng(60600+i);yy,xx=np.mgrid[:size,:size]/size
 upper=[];rough=[];normals=[]
 for face in range(2):
  speck=noise(rng,368,size);medium=noise(rng,48,size);large=noise(rng,10,size)
  warm=.14*medium+.20*large+.09*speck
  marks=np.zeros_like(xx)
  for _ in range(108):
   x,y=rng.random(2);sx,sy=rng.uniform(.003,.033,2);jitter=.25*medium+.08*speck
   rr=((xx-x)/sx)**2+((yy-y)/sy)**2
   marks+=rng.uniform(.42,.98)*np.clip(1.15-rr*.47+jitter,0,1)
  marks=np.clip(marks,0,1);husk=np.clip(.65*medium+.63*speck-.55,0,.55)
  # Broken hull flecks, open pores and the darker cores of the toast have
  # irregular boundaries on both the contact face and the upper face.
  pores=np.clip((.70*speck+.47*medium-.56)*2.6,0,1)
  char=np.clip((marks-.52+.19*medium+.16*speck)*2.7,0,1)
  tone=np.array([200,158,92])[None,None,:]*(1+warm[:,:,None]*.31)
  tone+=husk[:,:,None]*[28,23,16]-marks[:,:,None]*[99,104,74]
  tone-=char[:,:,None]*[35,31,22]+pores[:,:,None]*[26,26,19]
  # Toast follows raised bubble crowns. Fine relief is resolved by a
  # tangent-space normal texture on the same articulated maize surfaces.
  x=.098*(xx-.5);y=.098*(.5-yy)
  blister=np.maximum(0.,np.cos(238*x+41*y+i)*np.cos(187*y-53*x-.8*i))**5
  edge=np.clip((np.hypot(x,y)-.024)/.020,0.,1.)**2
  crown=blister*(1.-edge)
  flakes=noise(rng,175,size)
  tone-=np.clip(crown*(.8+.3*medium),0,1)[:,:,None]*[33,43,34]
  tone+=np.clip(flakes,-1.2,1.2)[:,:,None]*[7.5,6.0,4.]
  relief=.000042*speck+.000075*flakes+.00011*medium+.00009*crown-.000035*marks-.000055*pores
  dv,du=np.gradient(relief,.098/size)
  normal=np.stack((-du,dv,np.ones_like(du)),axis=-1)
  normal/=np.linalg.norm(normal,axis=-1,keepdims=True)
  normals.append(np.rint(127.5*(1+normal)).astype('u1'))
  upper.append(tone.clip(0,255).astype('u1'));rough.append(np.clip(163+30*medium+14*speck+20*marks,84,221).astype('u1'))
 dst=out/('corn%d.png'%i);Image.fromarray(np.concatenate(upper,axis=1)).save(dst)
 nd=out/('normal%d.png'%i);Image.fromarray(np.concatenate(normals,axis=1)).save(nd)
 rd=out/('rough%d.png'%i);Image.fromarray(np.concatenate(rough,axis=1)).save(rd)
 from scene import material,bind
 m=material(stage,'/Kitchen/Grain'+str(i),(.75,.53,.23),.61);surface=S.Shader.Get(stage,m.GetPath().AppendChild('Surface'))
 coord=S.Shader.Define(stage,m.GetPath().AppendChild('UV'));coord.CreateIdAttr('UsdPrimvarReader_float2');coord.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
 surface.CreateInput('normal',Sdf.ValueTypeNames.Normal3f)
 for name,path,target,output,typ in [('Albedo',dst,'diffuseColor','rgb',Sdf.ValueTypeNames.Float3),('Rough',rd,'roughness','r',Sdf.ValueTypeNames.Float),('Normal',nd,'normal','rgb',Sdf.ValueTypeNames.Float3)]:
  tex=S.Shader.Define(stage,m.GetPath().AppendChild(name));tex.CreateIdAttr('UsdUVTexture');tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(path.resolve())))
  tex.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB' if name=='Albedo' else 'raw')
  tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(coord.ConnectableAPI(),'result')
  if name=='Rough':tex.CreateInput('bias',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-.065,-.065,-.065,0.))
  if name=='Normal':
   tex.CreateInput('scale',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2.,2.,2.,1.))
   tex.CreateInput('bias',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1.,-1.,-1.,0.))
  tex.CreateOutput(output,typ);surface.GetInput(target).ConnectToSource(tex.ConnectableAPI(),output)
 for path in paths:
  mesh=G.Mesh.Get(stage,path+'/BlisteredMaize');pts=np.array(mesh.GetPointsAttr().Get())
  faces=np.asarray(mesh.GetFaceVertexCountsAttr().Get())
  indices=np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
  starts=np.r_[0,np.cumsum(faces[:-1])]
  # Keep the original underside identity when its curled edge rises above
  # the center plane. Rim faces sample locally within one texture tile.
  lower=np.add.reduceat(underside[path][indices].astype(int),starts)*2>=faces
  u=(pts[indices,0]/.098+.5+np.repeat(lower,faces))*.5
  uv=np.column_stack((u,pts[indices,1]/.098+.5)).astype('f')
  G.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'faceVarying').Set(Vt.Vec2fArray.FromNumpy(uv))
  bind(mesh.GetPrim(),m)
def linen(stage,body):
 from scene import material,bind
 # Rounded folded napkin with a rolled hem and interlaced loop relief.
 n=81;m=73;u,v=np.meshgrid(np.linspace(-1,1,n),np.linspace(-1,1,m))
 x=.0485*u*(1-.045*v**12);y=.050*v*(1-.04*u**12)
 z=.00765+.00068*np.sin(84*u)*np.cos(91*v)+.00044*np.sin(14*u+7*v)+.00055*(u**16+v**16)
 top=np.stack((x,y,z),axis=-1).reshape(-1,3);bottom=top.copy();bottom[:,2]=-.008
 points=np.vstack([top,bottom]);a=np.arange(n*m).reshape(m,n)
 faces=np.stack([a[:-1,:-1],a[:-1,1:],a[1:,1:],a[1:,:-1]],axis=-1).reshape(-1,4)
 edge=np.r_[a[0,:],a[1:,-1],a[-1,-2::-1],a[-2:0:-1,0]];neighbor=np.roll(edge,-1)
 sides=np.stack([neighbor,edge,edge+n*m,neighbor+n*m],axis=-1)
 faces=np.vstack((faces,faces[:,::-1]+n*m,sides))
 g=G.Mesh.Define(stage,body+'/Weave');g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype('f')));g.CreateFaceVertexCountsAttr([4]*len(faces));g.CreateFaceVertexIndicesAttr(faces.ravel().tolist());g.CreateSubdivisionSchemeAttr('none')
 col=.59+.05*np.sin(206*u)*np.cos(199*v);col[:,:,] *=1-.57*((abs(u)>.73)&(abs(u)<.79))
 colors=np.stack((col*.89,col*.78,col*.57),axis=-1).reshape(-1,3)
 g.CreateDisplayColorPrimvar('vertex').Set(Vt.Vec3fArray.FromNumpy(np.vstack((colors,colors*.88)).astype('f')))
 for child in stage.GetPrimAtPath(body).GetChildren():
  if child!=g.GetPrim() and child.IsA(G.Gprim):G.Imageable(child).MakeInvisible()


class Beads:
 """Pinned capillary water on the webs. Remaining mass is a thin film."""
 def __init__(self,stage,plant):
  from scene import BLADE,material,bind
  self.mesh=g=G.Mesh.Define(stage,BLADE+'/DampFilm')
  g.CreateSubdivisionSchemeAttr('none')
  m=material(stage,'/Kitchen/WaterOnSteel',(.21,.255,.27),.045,.16)
  sh=S.Shader.Get(stage,m.GetPath().AppendChild('Surface'))
  sh.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(1.333)
  sh.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(.68)
  bind(g.GetPrim(),m)
  rng=np.random.default_rng(6069)
  self.select=np.flatnonzero([('/Web' in p) for p in plant.site_shapes[0]])
  self.base=plant.grease_sites[0][self.select].copy()
  self.base[:,:2]+=rng.uniform([-.00039,-.0012],[.00039,.0012],(len(self.select),2))
  self.fraction=rng.uniform(.2,.84,len(self.select))**2
  self.aspect=rng.uniform(.88,1.29,len(self.select))
  # V = pi*a*b*h/2 for an elliptic paraboloid. 1 g = 1e-6 m^3.
  self.shape=rng.uniform(.29,.56,len(self.select))
  n=16;k=5;self.count=1+n*k
  a=2*np.pi*np.arange(n)/n
  r=np.arange(1,k+1)[:,None]/k
  self.uv=np.vstack(([0.,0.,1.],np.stack((r*np.cos(a),r*np.sin(a),
                              (1.-r*r)*np.ones_like(a)),axis=-1).reshape(-1,3)))
  faces=[[0,1+j,1+(j+1)%n] for j in range(n)]
  for row in range(k-1):
   for j in range(n):
    u=1+row*n+j;v=1+row*n+(j+1)%n
    faces.extend([[u,u+n,v+n],[u,v+n,v]])
  self.faces=np.array(faces)
  self.last_count=0;self.condensed=0.;self.visible=False;self.written=None
  g.CreateVisibilityAttr('invisible')
 def update(self,L):
  mass=L.water_sites[0][self.select]*self.fraction
  if not np.any(mass):return
  delta=(self.base@L.frames[0].T+L.pose[0,:3]-L.pose[1,:3])@L.frames[1]
  # Water under pressure occupies pores and the film. Resolve free caps
  # only where the nap has cleared the substrate.
  clear=np.where((abs(delta[:,0])<.051)&(abs(delta[:,1])<.053),
                 np.clip((-.008-delta[:,2])/.001,0,1),1.)
  a=np.minimum(.00166,np.cbrt(2.e-6*mass/(np.pi*self.aspect*self.shape)))
  scale=np.column_stack((a,a*self.aspect,a*self.shape*clear))
  self.condensed=float(np.prod(scale,axis=1).sum()*(np.pi*.5e6))
  free=scale[:,2]>.000008
  count=int(free.sum())
  g=self.mesh
  if not count:
   if self.visible:g.GetVisibilityAttr().Set('invisible')
   self.visible=False
   return
  points=self.base[free,None,:]+scale[free,None,:]*self.uv
  points=points.reshape(-1,3).astype('f')
  # Resolve capillary volume, contact clearance and geometry every
  # exposure. Do not dirty Hydra if the authored float points are identical.
  if self.visible and np.array_equal(points,self.written):return
  self.written=points
  if count!=self.last_count:
   faces=np.arange(count,dtype='i4')[:,None,None]*self.count+self.faces
   g.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(faces.size//3,3,'i4')))
   g.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel().astype('i4')));self.last_count=count
  g.CreatePointsAttr()
  g.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
  g.CreateExtentAttr().Set([Gf.Vec3f(*points.min(0).tolist()),Gf.Vec3f(*points.max(0).tolist())])
  if not self.visible:g.GetVisibilityAttr().Set('inherited')
  self.visible=True
