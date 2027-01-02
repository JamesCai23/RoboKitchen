"""Rinse runoff ponds on the supplied closed insert and conducts heat to its walls."""
import math
import numpy as np
from pxr import UsdGeom,UsdShade
from .scene import PATHS,ROOM
from .counter import publish_film

class RinseBath:
    def __init__(self,stage,material):
        path=PATHS['basin']
        cache=UsdGeom.BBoxCache(0.,['default','guide','proxy','render'])
        def bounds(name):
            box=cache.ComputeWorldBound(stage.GetPrimAtPath(path+'/'+name)).ComputeAlignedRange()
            return np.array([box.GetMin(),box.GetMax()])
        base=bounds('base')
        side,end=bounds('side2'),bounds('end2')
        self.lo=np.array([bounds('side0')[1,0],bounds('end0')[1,1]])
        self.hi=np.array([side[0,0],end[0,1]])
        self.bed=base[1,2]
        self.rim=min(side[1,2],end[1,2])
        nx,ny=24,46
        self.spacing=(self.hi-self.lo)/[nx,ny]
        dx,dy=self.spacing
        self.cell_ml=1e6*dx*dy
        self.x,self.y=np.meshgrid(self.lo[0]+(np.arange(nx)+.5)*dx,self.lo[1]+(np.arange(ny)+.5)*dy)
        self.ml=np.zeros((ny,nx));self.heat=np.zeros_like(self.ml)  # J, relative to 0 C
        self.stock=np.zeros_like(self.ml)
        self.overflow_J=0.;self.overflow_stock_ml=0.
        self.volume=0.;self.wall_C=ROOM;self.changed=False
        # Heat capacity of the native solid wall volumes in stainless steel.
        wall_boxes=[bounds(n) for n in ('base','side0','side2','end0','end2')]
        self.wall_capacity=7900.*500.*sum(np.prod(b[1]-b[0]) for b in wall_boxes)
        self.mesh=UsdGeom.Mesh.Define(stage,'/Service/BasinWater')
        self.mesh.CreateSubdivisionSchemeAttr('none');self.mesh.CreateDoubleSidedAttr(True)
        self.mesh.SetNormalsInterpolation('vertex')
        UsdShade.MaterialBindingAPI.Apply(self.mesh.GetPrim()).Bind(material)
        self.mesh.MakeInvisible()

    def cell(self,xy):
        return np.clip(np.floor((xy-self.lo)/self.spacing).astype(int),0,np.array(self.ml.shape[::-1])-1)

    def catches(self,xyz):
        if not np.all((xyz[:2]>=self.lo)&(xyz[:2]<=self.hi)):return False
        i,j=self.cell(xyz[:2])
        return xyz[2]<=self.bed+self.ml[j,i]/self.cell_ml

    def add(self,xyz,volume,temp,stock=0.):
        i,j=self.cell(xyz[:2])
        self.ml[j,i]+=volume;self.stock[j,i]+=stock
        self.heat[j,i]+=(4.18*(volume-stock)+4.05*stock)*temp
        self.volume+=volume;self.changed=True

    def temperature(self,xy):
        i,j=self.cell(xy).T
        cap=4.18*self.ml[j,i]-.13*self.stock[j,i]
        return np.divide(self.heat[j,i],cap,out=np.full(len(i),self.wall_C),where=self.ml[j,i]>1e-12)

    def step(self,dt):
        if self.volume<1e-9:return 0.
        m=self.ml;energy=self.heat
        cap=4.18*m-.13*self.stock
        T=np.divide(energy,cap,out=np.full_like(m,self.wall_C),where=m>1e-12)
        h=m/self.cell_ml
        dm=np.zeros_like(m);de=np.zeros_like(m);ds=np.zeros_like(m)
        stock_fraction=np.divide(self.stock,m,out=np.zeros_like(m),where=m>0)
        for a,b,distance in [((slice(None),slice(None,-1)),(slice(None),slice(1,None)),self.spacing[0]),
                             ((slice(None,-1),slice(None)),(slice(1,None),slice(None)),self.spacing[1])]:
            d=h[a]-h[b]
            upstream=np.where(d>=0,h[a],h[b])
            head=np.maximum(0.,abs(d)-.000055)
            speed=np.sqrt(9.81*upstream)*np.minimum(1.,head/np.maximum(.00001,upstream))
            share=np.minimum(.23,speed*dt/distance)
            q=np.where(d>0,m[a],-m[b])*share
            qs=q*np.where(q>=0,stock_fraction[a],stock_fraction[b])
            ds[a]-=qs;ds[b]+=qs
            e=(4.18*q-.13*qs)*np.where(q>=0,T[a],T[b])
            dm[a]-=q;dm[b]+=q;de[a]-=e;de[b]+=e
        exchanged=(T-self.wall_C)*np.minimum(cap*.28,dt*460.*self.cell_ml*1e-6*np.minimum(1.,h/.0001))
        self.wall_C+=(exchanged.sum()-dt*.82*(self.wall_C-ROOM))/self.wall_capacity
        m+=dm;self.stock+=ds;energy+=de-exchanged
        # Only liquid above the actual rim on a perimeter face spills into the sink.
        edge=np.zeros_like(m,dtype=bool);edge[[0,-1],:]=True;edge[:,[0,-1]]=True
        overflow=np.maximum(0.,m-(self.rim-self.bed)*self.cell_ml)*edge
        lost=float(overflow.sum())
        if lost:
            fraction=np.divide(overflow,m,out=np.zeros_like(m),where=m>0)
            self.overflow_J+=float(np.sum(fraction*energy))
            self.overflow_stock_ml+=float(np.sum(fraction*self.stock))
            energy-=fraction*energy
            self.stock-=fraction*self.stock
            m-=overflow;self.volume-=lost
        self.changed=True
        return lost

    def publish(self):
        if not self.changed:return
        x=np.r_[self.lo[0],self.x[0],self.hi[0]]
        y=np.r_[self.lo[1],self.y[:,0],self.hi[1]]
        grid=np.meshgrid(x,y)
        h=np.pad(self.ml/self.cell_ml,1,mode='edge')
        publish_film(self.mesh,*grid,h,self.bed,(y,x))
        self.changed=False
