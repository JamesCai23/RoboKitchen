"""Rigid material-space kernel meshes, with isotropic water uptake per carrier."""
import numpy as np
from pxr import UsdGeom as G, Gf, Vt, Sdf, UsdShade

def make(k,idx,center,points,facets,amber):
    # Local mm keep small triangles well conditioned through Hydra/RTX.
    # Only one uniform positive scale and a rigid basis change at exposure.
    n,m,_=points.shape
    points=points*1000.
    offset=points-center[:,None,:]*1000.
    f=np.broadcast_to(facets,(n,*facets.shape)).copy()
    q=offset[:,facets]
    outward=np.einsum('ijk,ijk->ij',np.cross(q[:,:,1]-q[:,:,0],q[:,:,2]-q[:,:,0]),q.mean(2))
    if np.any(np.abs(outward)<1.e-9):raise ValueError('Collapsed endosperm face')
    f[outward<0]=f[outward<0,::-1]
    f=(f+m*np.arange(n)[:,None,None]).reshape(-1,3)
    p=points.reshape(-1,3)
    # Area-weighted normals stay on the same kernel. Never smooth across
    # neighbours even when several grains on a wet parcel nearly touch.
    a,b,c=p[f].transpose(1,0,2)
    normal=np.cross(b-a,c-a)
    v=np.zeros_like(p)
    for j in range(3):np.add.at(v,f[:,j],normal)
    v/=np.linalg.norm(v,axis=1)[:,None]
    if not np.all(np.sum(v*offset.reshape(-1,3),axis=1)>0):raise ValueError('Inward grain normal')
    path=k.food[idx]['path']+'/Endosperm'
    mesh=k.mesh(path,p,f,'semolina')
    mesh.CreateOrientationAttr(G.Tokens.rightHanded)
    mesh.CreateDoubleSidedAttr(False)
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(v.astype('f')))
    mesh.SetNormalsInterpolation(G.Tokens.vertex)
    mesh.CreateExtentAttr([Gf.Vec3f(*p.min(0).tolist()),Gf.Vec3f(*p.max(0).tolist())])
    k.kernels.append([idx,mesh.AddTransformOp().GetAttr(),mesh,float(amber[0,0]),None])

def palette(k):
    # Compile the original wet/coat BRDFs before actuation to avoid prim
    # creation in the timed loop. Bind by measured water and adhered mass.
    k.tones=np.rint(np.array([a[3] for a in k.kernels])*6).astype(int)
    k.rels=[a[2].GetPrim().GetRelationship('material:binding') for a in k.kernels]
    k.palette={};k.codes=np.full(len(k.kernels),-1)
    for tone in np.unique(k.tones):
      for widx in range(6):
       for coat in range(14):
        key=(int(tone),widx,coat)
        name='semolina_%d_%d_%d'%key
        if name not in k.mats:
            t,w,g=key[0]/6,key[1]/5,key[2]/16
            flour=np.array([.99,.782,.304])+w*np.array([.0,.11,.182])-t*np.array([.14,.255,.28])
            color=flour*(1-g)+np.array([.39,.502,.071])*g
            path='/World/SaladMaterials/'+name
            mat=UsdShade.Material.Define(k.s,path)
            brdf=UsdShade.Shader.Define(k.s,path+'/Surface')
            brdf.CreateIdAttr('UsdPreviewSurface')
            brdf.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color.tolist()))
            brdf.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.62-.18*w-.14*g)
            brdf.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(0.)
            brdf.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(1.48-.10*w)
            mat.CreateSurfaceOutput().ConnectToSource(brdf.ConnectableAPI(),'surface')
            k.mats[name]=mat
        k.palette[256*key[0]+16*key[1]+key[2]]=[k.mats[name].GetPath()]

def publish(k,dyn,glaze):
    n=len(k.kernels)
    wet=np.minimum(1.,dyn.stock.water[:n]/(2*dyn.stock.mass[:n]))
    coat=np.minimum(.82,3.65*glaze[:n])
    codes=256*k.tones+16*np.rint(5*wet).astype(int)+np.rint(16*coat).astype(int)
    changed=np.flatnonzero(k.codes!=codes)
    for i in changed:k.rels[i].SetTargets(k.palette[codes[i]])
    k.codes=codes
    return changed
