"""Cache material-space data only. Contact deformation uses the live PhysX pose."""
import numpy as np
from .finish import Pieces

class Surfaces:
    def __init__(self):
        self.versions={}
        self.arrays={}
        self.soaked={}
        self.patches=None
        self.display={}
        self.visibility={}

    def changed(self,key,value):
        if key in self.versions and self.versions[key]==value:
            return False
        self.versions[key]=value
        return True

    def show(self,obj,on):
        if self.visibility.get(id(obj))!=on:
            (obj.MakeVisible if on else obj.MakeInvisible)()
            self.visibility[id(obj)]=on

    def publish(self,key,attribute,values,colour,updates):
        current=np.ascontiguousarray(values,dtype=np.float32)
        last=self.display.get(key)
        if last is None or not np.array_equal(last,current):
            value=colour(current)
            updates.append((attribute,value))
            # The Vt array already owns its immutable float32 copy.
            self.display[key]=np.asarray(value)

    def fibres(self,scene,m,colour,updates):
        if not self.changed('pulp',(m.wicked.tobytes(),m.print_xy.tobytes())):return
        wet=np.zeros(len(scene.dry))
        for i in np.flatnonzero(m.wicked>0.):
            centre=tuple(m.print_xy[i])
            if self.changed(('patch',i),(centre,m.wicked[i])):
                if self.changed(('centre',i),centre):
                    d=scene.paper_xy-m.print_xy[i]
                    self.arrays[i]=d[:,0]**2+d[:,1]**2
                self.soaked[i]=np.exp(-self.arrays[i]/(.00006+.36*m.wicked[i]))*min(1.,m.wicked[i]/.0002)
            wet+=self.soaked[i]
        self.publish('pulp',scene.pulp,scene.dry*(1.-.23*np.minimum(wet,1.))[:,None],colour,updates)

    def evaluate(self,scene,m,w):
        thickness=m.film_m
        gel=1.-np.exp(-2.*m.cook)
        brown=1.-np.exp(-m.brown)
        dry=1.-m.shellwater/(.066*m.m)
        if self.patches is None:self.patches=Pieces(scene.pigment)
        return thickness,self.patches.evaluate(gel,brown,dry,thickness,m,w,scene.tissue_array.allocate)

    def root(self,scene,m,w,colour,updates,prepared):
        from pxr import Sdf
        thickness,active=prepared.result() if prepared else self.evaluate(scene,m,w)
        tissue=[]
        self.patches.publish(active,colour,tissue,scene.mesh_props)
        for i in range(len(scene.pigment)):
            inputs=(thickness[i],m.oil[i],m.free[i],m.m[i])
            if not self.changed(('finish',i),inputs):continue
            g=1.-np.exp(-thickness[i]/.000115)
            oil=min(1.,m.oil[i]/(.02*m.m[i]))
            film=min(1.,m.free[i]/(.009*m.m[i]))
            for k,(rough,clear) in enumerate(scene.shader_props[i]):
                v=np.float32((.50-.045*k-.14*oil-.16*film)*(1.-g)+.115*g)
                c=np.float32(.97*g+(1.-g)*(.16*oil+.12*film))
                if self.changed(('rough',i,k),v):tissue.append((rough,float(v)))
                if self.changed(('coat',i,k),c):tissue.append((clear,float(c)))
        if updates or tissue:
            with Sdf.ChangeBlock():
                for attr,value in updates:attr.Set(value)
                for spec,value in tissue:spec.default=value
