"""01P OpenUSD integration and Isaac worker. One physical authority per DOF."""
from pathlib import Path
import os,time,json
import numpy as np
from pxr import Usd,UsdGeom as G,UsdPhysics as Ph,Gf,Sdf,Vt
from .host import Host,parts,warm,DT
from .geometry import SHIFT,WATER,A,B,M,model
from .usd import xf,path
from .lens import Camera as SurfaceBuffer
from .instruments import Microphones,read
ROOT=Path.cwd()
BASE=ROOT/'references/runtime/scenes/kitchen_01/scene.usda'
MODEL=Path(__file__).with_name('island.usdc')
REMOVED=('actuators board knife drying_rack water towel tote lemon_00 lemon_01 squash_tip apple_1 banana hot_sauce cleaner red_cleaner juice pasta tissue can_0 can_1 can_2 can_3').split()
def vectors(a):
    return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a*.001,'f'))
class Mirror:
    def __init__(self,stage):
        self.stage=stage
        self.surface=c=SurfaceBuffer()
        self.roots={o:stage.GetPrimAtPath(path(o)) for o in c.names[1:] if o not in ('tap','sink','stone','drain')}
        self.patch={j:stage.GetPrimAtPath(path(p.owner+'/surface%d'%j)) for j,p in enumerate(c.patches) if p.owner in self.roots}
        self.attrs={o:tuple(p.GetAttribute(n) for n in ('xformOp:transform','solver:temperatureC','solver:waterG')) for o,p in self.roots.items()}
        self.index={tuple(row[:2]):j for j,row in enumerate(c.groups)}
        self.points={j:p.GetAttribute('points') for j,p in self.patch.items()}
        self.gates={j:p.GetAttribute('visibility') for j,p in self.patch.items() if c.patches[j].seam or c.patches[j].owner=='water'}
        self.last_film={}
        self.dirty=set()
        self.visible={}
        self.sink=stage.GetPrimAtPath('/World/basin').CreateAttribute('solver:temperatureC',Sdf.ValueTypeNames.Double3)
        self.extra=None
        if stage.GetPrimAtPath(path('Runoff')):
            from .finish import WetSurface
            self.extra=WetSurface(stage)
    def publish(self,h):
        c=self.surface
        c.prepare(h,None)
        dirty={self.index[tuple(x)] for x in c.distorted}
        jet=len(c.patches)-1
        if getattr(h,'jet',0):dirty.add(jet)
        elif jet in self.dirty or jet not in self.visible:
            a,b=c.groups[jet,:2]
            c.obj[a:b,:3]=h.outlet
            dirty.add(jet)
        with Sdf.ChangeBlock():
            for o,T in h.temp.items():
                if o=='sink':
                    self.sink.Set(Gf.Vec3d(*T));continue
                trans,temp,water=self.attrs[o]
                if o in h.ids:trans.Set(xf(*h.pose(o)))
                temp.Set(Gf.Vec3d(*T))
                if self.last_film.get(o)!=h.film[o]:
                    self.last_film[o]=h.film[o];water.Set(h.film[o])
            for j,attr in self.gates.items():
                # Mated cut surfaces belong inside the joined body at reset.
                # Both follow their common material frame until fracture.
                # Occlusion, wedge displacement and actual separation reveal them.
                flag=bool(c.patches[j].seam or j==jet)
                if self.visible.get(j)!=flag:
                    attr.Set('inherited' if flag else 'invisible')
                    self.visible[j]=flag
            for j in dirty|self.dirty:
                a,b=c.groups[j,:2]
                self.points[j].Set(vectors(c.obj[a:b,:3]))
            self.dirty=dirty
            if self.extra:self.extra.publish(h)
