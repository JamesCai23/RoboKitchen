"""Seeded physical surface variation at reset. Maps are in linear material space."""
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image
from pxr import UsdShade as Sh,UsdGeom as G,Sdf,Vt

PULP={'rust','toast','crumb'}
TARGET={'steel','brushed','blue','foam','ivory','sage','rubber','edge'} | PULP
def maps(stage,name,shader,material,base,rough):
    if name not in TARGET:return
    rng=np.random.default_rng(404+sum(ord(c)*i for i,c in enumerate(name,1)))
    side=512
    def grain(scale):
        t=gaussian_filter(rng.standard_normal((side,side)),scale,mode='wrap')
        return np.clip(t/(1.e-8+t.std()),-3,3)
    fine=grain(.52)
    body=grain(19.)
    if name in ('steel','brushed'):
        lines=grain((.48,11.))
        factor=1.+.023*lines+.007*body
        finish=rough+.032*lines+.016*body+.009*fine
    elif name in ('rubber','edge'):
        factor=1.+.042*fine+.026*body
        finish=rough+.052*fine+.012*body
    elif name in PULP:
        pulp=grain(3.)
        # Patchy retained moisture in the existing porous, wet pulp.
        wet=np.clip(.64+.25*body+.10*pulp,0.,1.)
        factor=(1.+.16*pulp+.09*body+.05*fine)*(1.-.25*wet)
        finish=np.clip(rough-.205*wet+.025*fine,.085,.46)
    else:
        fleck=np.maximum(0,grain(.62)-2.25)
        factor=1.+.022*body+.007*fine-.32*fleck
        finish=rough+.013*body+.007*fine+.078*fleck
    rgba=np.dstack([factor[:,:,None]*base,finish])
    dst=Path(stage.GetRootLayer().realPath).parent/('finish_'+name+'.png')
    Image.fromarray(np.rint(np.clip(rgba,0.,1.)*255.).astype('u1')).save(dst)
    root=material.GetPath()
    read=Sh.Shader.Define(stage,root.AppendChild('coordinates'))
    read.CreateIdAttr('UsdPrimvarReader_float2')
    read.CreateInput('varname',Sdf.ValueTypeNames.String).Set('st')
    sample=Sh.Shader.Define(stage,root.AppendChild('albedoGloss'))
    sample.CreateIdAttr('UsdUVTexture')
    sample.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath('./'+dst.name))
    for k,x in [('sourceColorSpace','raw'),('wrapS','repeat'),('wrapT','repeat')]:
        sample.CreateInput(k,Sdf.ValueTypeNames.Token).Set(x)
    sample.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(read.CreateOutput('result',Sdf.ValueTypeNames.Float2))
    shader.GetInput('diffuseColor').ConnectToSource(sample.CreateOutput('rgb',Sdf.ValueTypeNames.Float3))
    shader.GetInput('roughness').ConnectToSource(sample.CreateOutput('a',Sdf.ValueTypeNames.Float))
def uv(mesh,points,faces,mat):
    if mat not in TARGET:return
    x,y,z=points[faces].transpose(2,0,1)
    if mat in ('steel','brushed'):
        u=np.arctan2(y,x)/(2*np.pi)+.5
        u+=((np.ptp(u,axis=1)>.5)[:,None] & (u<.5))
        v=(z+.18*np.hypot(x,y))/.145
        coords=np.stack((u*3,v),-1)
    else:
        span=.016 if mat in PULP else .147
        coords=np.stack((x+.33*z,y+.47*z),-1)/span
        if mat in PULP:
            # Each piece retains its own patch through release and sliding.
            name=str(mesh.GetPath()).split('/')[2]
            coords+=np.random.default_rng(404+int(name[4:])).random(2)
    # independent seam coordinates per face vertex
    st=G.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,G.Tokens.faceVarying)
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(coords.reshape(-1,2),'f')))
