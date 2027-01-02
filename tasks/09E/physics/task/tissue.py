"""Continuous cut-coordinate tissue atlas for the supplied cooked vegetable meshes."""
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image
from pxr import UsdShade,UsdGeom,Sdf,Vt

def bind_cut(stage,mesh,vertex,name,folder,rng):
    folder=Path(folder)/'food_surfaces';folder.mkdir(exist_ok=True)
    size=256;v,u=np.mgrid[0:size,0:size].astype(float)
    u=(u+.5)/size;v=1-(v+.5)/size
    # An atlas carries transverse tissue on the right and longitudinal tissue on the left.
    x=(u-.75)/.238;y=(v-.5)/.476
    side=u<.5
    phase=rng.uniform(-np.pi,np.pi)
    macro=gaussian_filter(rng.normal(size=(size,size)),9)
    macro/=max(1e-5,macro.std())
    grain=gaussian_filter(rng.normal(size=(size,size)),.63)
    rad=np.hypot(x+.058*np.sin(y*2+phase),y)+.008*macro
    phi=np.arctan2(y,x)
    carrot=name.startswith('carrot')
    if carrot:
        core=1/(1+np.exp(np.clip((rad-.46-.034*np.sin(7*phi+phase))*65,-75,75)))
        strands=np.cos(61*phi+1.7*np.sin(7*phi+phase)+rad*6)*np.clip(rad*2,0,1)
        edges=np.cos(42*rad+1.4*np.sin(5*phi+phase))
        colour=np.array([.89,.22,.028])+core[:,:,None]*[.055,.080,.015]
        outside=np.array([.74,.135,.014])*np.ones_like(colour)
        longitudinal=np.sin(2*np.pi*(u*91+.16*np.sin(v*5+phase)))
        tone=np.where(side,.035*longitudinal,.032*strands+.017*edges)
        colour=np.where(side[:,:,None],outside,colour)
        relief=np.where(side,.18*longitudinal,.10*strands+.16*edges)
    else:
        cells=gaussian_filter(rng.normal(size=(size,size)),1.25)
        cells/=max(cells.std(),1e-5)
        veins=np.exp(-((rad-.72-.025*np.sin(4*phi+phase))/.045)**2)
        colour=np.ones((*u.shape,3))*[.87,.743,.524]
        tone=.024*cells+.03*veins+.015*np.sin(22*x+y*4+phase)
        relief=.40*cells
    colour*=np.clip(1+tone+.028*macro+.045*grain,.72,1.17)[:,:,None]
    linear=np.clip(colour,.001,1.)
    srgb=np.where(linear<=.0031308,12.92*linear,1.055*linear**(1/2.4)-.055)
    Image.fromarray(np.rint(255*srgb).astype('u1')).save(folder/(name+'_colour.png'))
    dy,dx=np.gradient(.38*grain+relief)
    normals=np.stack((-dx*.18,dy*.18,np.ones_like(dx)),axis=2)
    normals/=np.linalg.norm(normals,axis=2,keepdims=True)
    Image.fromarray(np.rint(127.5*(normals+1)).astype('u1')).save(folder/(name+'_normal.png'))
    # Assign each native quad an atlas region without slicing the physical hull.
    idx=np.array(mesh.GetFaceVertexIndicesAttr().Get(),dtype=int).reshape(-1,4)
    faces=vertex[idx]
    n=(np.cross(faces[:,1]-faces[:,0],faces[:,2]-faces[:,0])+
       np.cross(faces[:,2]-faces[:,0],faces[:,3]-faces[:,0]))
    unit=np.linalg.norm(n,axis=1)
    direction=n/np.maximum(unit[:,None],1e-12)
    # Smooth the rounded cooked exterior while preserving the plane of each cut.
    _,shared=np.unique(np.rint(vertex*1e7).astype(np.int32),axis=0,return_inverse=True)
    shared=shared[idx]
    corners=np.empty_like(faces)
    for k in np.unique(shared):
        f,c=np.where(shared==k)
        neighbours=direction[f]@direction[f].T>.79
        summed=neighbours.astype(float)@n[f]
        lengths=np.linalg.norm(summed,axis=1)
        fallback=vertex[idx[f,c]]
        fallback=fallback/np.maximum(np.linalg.norm(fallback,axis=1,keepdims=True),1e-12)
        corners[f,c]=np.where(lengths[:,None]>1e-12,summed/np.maximum(lengths[:,None],1e-12),fallback)
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(corners.reshape(-1,3),dtype='f')))
    mesh.SetNormalsInterpolation('faceVarying')
    trans=(abs(n[:,2])>.52*unit) | (unit<1e-12)
    bounds=np.maximum(abs(vertex).max(0),1e-8)
    uv=np.empty((len(faces),4,2))
    uv[:,:,0]=.75+.238*faces[:,:,0]/bounds[0]
    uv[:,:,1]=.5+.476*faces[:,:,1]/bounds[1]
    angled=np.unwrap(np.arctan2(faces[:,:,1],faces[:,:,0]),axis=1)
    angle=(angled+np.pi)/(2*np.pi)
    near=np.clip(angle,0,1)
    uv[~trans,:,0]=.012+.476*near[~trans];uv[~trans,:,1]=.5+.476*faces[~trans,:,2]/bounds[2]
    st=UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'faceVarying')
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv.reshape(-1,2),'f')))
    root='/Service/Materials/Tissue_'+name
    mat=UsdShade.Material.Define(stage,root);sh=UsdShade.Shader.Define(stage,root+'/Surface')
    sh.CreateIdAttr('UsdPreviewSurface')
    base=.245 if carrot else .32
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('cutRoughness',Sdf.ValueTypeNames.Float,'constant').Set(base)
    wet=UsdShade.Shader.Define(stage,root+'/WaterFilm');wet.CreateIdAttr('UsdPrimvarReader_float')
    wet.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('cutRoughness')
    wet.CreateInput('fallback',Sdf.ValueTypeNames.Float).Set(base)
    wet.CreateOutput('result',Sdf.ValueTypeNames.Float)
    sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).ConnectToSource(wet.ConnectableAPI(),'result')
    coord=UsdShade.Shader.Define(stage,root+'/UV')
    coord.CreateIdAttr('UsdPrimvarReader_float2');coord.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
    for key,source,outtype in [('colour','diffuseColor',Sdf.ValueTypeNames.Color3f),('normal','normal',Sdf.ValueTypeNames.Normal3f)]:
        tex=UsdShade.Shader.Define(stage,root+'/'+key);tex.CreateIdAttr('UsdUVTexture')
        tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath('./food_surfaces/'+name+'_'+key+'.png'))
        tex.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB' if key=='colour' else 'raw')
        tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(coord.ConnectableAPI(),'result')
        if key=='normal':
            tex.CreateInput('scale',Sdf.ValueTypeNames.Float4).Set((2.,2.,2.,1.))
            tex.CreateInput('bias',Sdf.ValueTypeNames.Float4).Set((-1.,-1.,-1.,0.))
        sh.CreateInput(source,outtype).ConnectToSource(tex.ConnectableAPI(),'rgb')
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

def bind_ladle(stage,body,native_mdl,folder):
    """Finish the supplied formed steel and its measured, chestnut-coloured grip."""
    wood=UsdGeom.Mesh(body.GetChild('Chestnut'))
    verts=np.asarray(wood.GetPointsAttr().Get(),dtype=float)
    origin=verts.mean(0)
    axes=np.linalg.svd(verts-origin,full_matrices=False)[2]
    along=axes[0] if axes[0,2]>0 else -axes[0]
    u_axis=axes[1];v_axis=np.cross(along,u_axis)
    relative=verts-origin
    theta=(np.arctan2(relative@v_axis,relative@u_axis)/(2*np.pi))%1.
    axial=relative@along;axial_extent=np.ptp(axial)
    axial=(axial-axial.min())/axial_extent
    indices=np.asarray(wood.GetFaceVertexIndicesAttr().Get(),int)
    counts=np.asarray(wood.GetFaceVertexCountsAttr().Get(),int)
    st=np.column_stack((theta[indices],axial[indices]))
    start=0
    for count in counts:
        face=st[start:start+count,0]
        if face.max()-face.min()>.5:face[face<.5]+=1.
        start+=count
    uv=UsdGeom.PrimvarsAPI(wood).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'faceVarying')
    uv.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(st,'f')))
    # The lacquer follows longitudinal pores and the finer axial fibre relief.
    # Relief gradients use the grip's actual circumferential and axial lengths.
    rng=np.random.default_rng(9026*37)
    n,m=512,256
    fibre=gaussian_filter(rng.normal(size=(n,m)),(18.,1.05),mode=('reflect','wrap'))
    pore=gaussian_filter(rng.normal(size=(n,m)),(3.7,.55),mode=('reflect','wrap'))
    relief=17e-6*fibre/max(fibre.std(),1e-9)+4e-6*pore/max(pore.std(),1e-9)
    circumference=2*np.pi*np.percentile(np.hypot(relative@u_axis,relative@v_axis),85)
    dy,dx=np.gradient(relief,axial_extent/n,circumference/m)
    normal=np.stack((-dx,dy,np.ones_like(dx)),axis=2);normal/=np.linalg.norm(normal,axis=2,keepdims=True)
    textures=Path(folder)/'food_surfaces';textures.mkdir(exist_ok=True)
    Image.fromarray(np.rint(127.5*(1.+normal)).astype('u1')).save(textures/'chestnut_normal.png')
    path='/Service/Materials/LadleChestnut';mat=UsdShade.Material.Define(stage,path)
    surface=UsdShade.Shader.Define(stage,path+'/Surface');surface.CreateIdAttr('UsdPreviewSurface')
    rgb=UsdShade.Shader.Define(stage,path+'/NativeGrain');rgb.CreateIdAttr('UsdPrimvarReader_float3')
    rgb.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('displayColor');rgb.CreateOutput('result',Sdf.ValueTypeNames.Float3)
    surface.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(rgb.ConnectableAPI(),'result')
    surface.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(0.)
    surface.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.34)
    surface.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(1.49)
    coord=UsdShade.Shader.Define(stage,path+'/UV');coord.CreateIdAttr('UsdPrimvarReader_float2')
    coord.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
    tex=UsdShade.Shader.Define(stage,path+'/Pores');tex.CreateIdAttr('UsdUVTexture')
    tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath('./food_surfaces/chestnut_normal.png'))
    tex.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('raw')
    tex.CreateInput('wrapS',Sdf.ValueTypeNames.Token).Set('repeat')
    tex.CreateInput('scale',Sdf.ValueTypeNames.Float4).Set((2.,2.,2.,1.));tex.CreateInput('bias',Sdf.ValueTypeNames.Float4).Set((-1.,-1.,-1.,0.))
    tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(coord.ConnectableAPI(),'result')
    surface.CreateInput('normal',Sdf.ValueTypeNames.Normal3f).ConnectToSource(tex.ConnectableAPI(),'rgb')
    mat.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(),'surface')
    UsdShade.MaterialBindingAPI.Apply(wood.GetPrim()).Bind(mat)
    steel,_=UsdShade.MaterialBindingAPI(body.GetChild('DrawnSteel')).ComputeBoundMaterial()
    brushed=UsdShade.Shader.Define(stage,str(steel.GetPath())+'/BrushedStainless')
    brushed.SetSourceAsset(Sdf.AssetPath(str(native_mdl)),'mdl');brushed.SetSourceAssetSubIdentifier('OmniSurface','mdl')
    for key,value in [('metalness',.94),('specular_reflection_roughness',.225),
                      ('specular_reflection_anisotropy',.43),('specular_reflection_anisotropy_rotation',.25)]:
        brushed.CreateInput(key,Sdf.ValueTypeNames.Float).Set(value)
    brushed.CreateInput('diffuse_reflection_color',Sdf.ValueTypeNames.Color3f).Set((.61,.632,.65))
    brushed.CreateOutput('out',Sdf.ValueTypeNames.Token)
    steel.CreateSurfaceOutput('mdl').ConnectToSource(brushed.ConnectableAPI(),'out')
