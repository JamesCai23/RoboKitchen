"""Small enamel name tabs fixed to the outer rim, in the vessel's own frame."""
from pathlib import Path
import json
import numpy as np
from pxr import Vt,UsdGeom as G

# Text in reading order, cap height and usable breadth in millimetres.
NAMES = {
    'stock': (('STOCK',), 16., 65.),
    'soy': (('SOY',), 13., 36.),
    'miso': (('MISO',), 13.5, 44.),
    'tahini': (('TAHINI',), 13.5, 53.),
    'oil': (('SUNFLOWER','OIL'), 12.6, 78.),
    'sesame': (('SESAME','OIL'), 12.6, 55.),
    'flour': (('CORNFLOUR',), 13.5, 78.),
}
PRINT=json.loads(Path(__file__).with_name('lettering.json').read_text())
PAPER=np.array([.91,.845,.70])
EDGE=np.array([.37,.32,.24])
INK=np.array([.003,.011,.019])

def tab(name,r,h):
    words,cap,breadth=NAMES[name]
    height=5+cap*len(words)+2.3*(len(words)-1)
    w=breadth/2+3.
    # Local x tangent to the cup, y upslope away from its opening.
    # Recess the bottom edge into the outer lip. No view-dependent rotation.
    tangent=np.array([1.,0.,0.])
    up=np.array([0.,.72,np.sqrt(1-.72**2)])
    normal=np.cross(tangent,up)
    foot=np.array([0.,r-.00060,h+.0003])
    def world(xy,depth):
        return foot+.001*(np.asarray(xy)[...,0:1]*tangent+np.asarray(xy)[...,1:2]*up+depth*normal)
    loop=[]
    for j,(x,y) in enumerate(((w-2,height-2),(-w+2,height-2),(-w+2,2),(w-2,2))):
        a=(j+np.linspace(0.,1.,5))*np.pi/2.
        loop.extend(zip(x+2*np.cos(a),y+2*np.sin(a)))
    top,back=world(loop,0.),world(loop,-1.4)
    groups=[]
    for i in range(len(loop)):
        groups.extend([(PAPER,[world([0,height/2],0.),top[i-1],top[i]]),
                       (PAPER,[world([0,height/2],-1.4),back[i],back[i-1]]),
                       (EDGE,[back[i-1],back[i],top[i],top[i-1]])])
    for j,word in enumerate(words):
        outlines=np.asarray(PRINT[word],float)
        outlines-=outlines.min((0,1))
        span=outlines.max((0,1))
        tw=min(breadth,cap*span[0]/span[1])
        outlines=outlines/span*[tw,cap]+[-tw/2,height-2.5-cap-j*(cap+2.3)]
        # Thin inlay is separate triangle geometry on the lit face.
        groups.extend((INK,tri) for tri in world(outlines,.12))
    return groups

def install(k,name,r,h):
    if name not in NAMES:return
    groups=tab(name,r,h)
    sizes=np.array([len(face) for c,face in groups],np.int32)
    vertices=np.vstack([face for c,face in groups]).astype('f')
    colors=np.repeat(np.asarray([c for c,face in groups],dtype='f'),sizes,axis=0)
    mesh=G.Mesh.Define(k.s,k.sensor_paths[name]+'/enamel')
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(sizes))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(len(vertices),dtype=np.int32)))
    mesh.CreateSubdivisionSchemeAttr('none')
    mesh.CreateDoubleSidedAttr(False)
    mesh.CreateDisplayColorPrimvar('vertex').Set(Vt.Vec3fArray.FromNumpy(colors))
    k.bind(mesh.GetPrim(),'wood')  # existing matte, nonmetallic displayColor finish
