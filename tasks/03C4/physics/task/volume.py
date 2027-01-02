"""Batch the existing 03C4 heat equations, with explicit free and held boundaries."""
import ctypes
import numpy as np

class Volume:
    def __init__(self,f,lib):
        fn=self.compute=lib.volume_step
        fn.argtypes=[ctypes.c_int]*3+[ctypes.c_double]*5+[ctypes.c_void_p]*2
        fn.restype=None
        self.f=f
        self.fields=(f.temperature,f.set,f.dry,f.evaporated,f.drip,f.rendered,f.brown,
            *[x[2]for x in f.links],f.links[1][3],f.free,f.base_area,f.area,f.boundary_R,
            f.capacity,f.water0,f.fat0,*[f.coat[k] for k in ('olive_oil','juice','salt','black_pepper')])
        full=lambda:np.empty_like(f.temperature)
        end=lambda:np.empty_like(f.area)
        self.support,self.air,self.latent,self.energy,self.vapor=end(),full(),full(),full(),end()
        self.arrays=(*self.fields,full(),full(),self.support,self.air,self.latent,self.energy,self.vapor)
        if len(self.arrays)!=29 or any(x.dtype!=np.float64 or not x.flags.c_contiguous for x in self.arrays):
            raise ValueError('invalid thermal storage')
        self.table=np.array([x.ctypes.data for x in self.arrays],np.uintp)
    def __call__(self,dt,air,ceramic,h):
        f=self.f
        if not 0<dt<=.5 or not -5<=air<=300:raise ValueError("thermal boundary")
        # A peel can replace the slit array. Obtain the actual pointer on each solve.
        if not f.gap.flags.c_contiguous or f.gap.dtype!=np.float64:
            raise ValueError('invalid fracture storage')
        self.compute(*f.shape,dt,air,float('nan') if ceramic is None else ceramic,h,
                    (air+273.15)**4,self.table.ctypes.data,f.gap.ctypes.data)
        support=self.support.sum()
        f.heat_J+=float(dt*(self.air.sum()+support))
        f.loss_J+=float(self.latent.sum())
        f.sensible_J+=float(self.energy.sum())
        f.contact_vapor=self.vapor if ceramic is not None and ceramic>99.8 else None
        return float(support)
