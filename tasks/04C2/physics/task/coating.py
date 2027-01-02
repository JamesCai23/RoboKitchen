"""Dense surface kernels for the physically solved fork contact and sugar coating."""
import ctypes as ct
import numpy as np


class Coating:
    def __init__(self,lib):
        p=ct.c_void_p
        self.update=lib.coating_update
        self.update.argtypes=[ct.c_int,p,p,p,ct.c_double,p,p,ct.c_int,p,p,p,p,p,p]
        self.update.restype=None
        self.stamp=lib.crumb_indent
        self.stamp.argtypes=[ct.c_int,p,p,p,p]
        self.stamp.restype=None

    def indent(self,pickup,q):
        # Four real tine penetrations in current material coordinates.
        holes=np.ascontiguousarray(pickup.holes,'f8')
        dent=np.ascontiguousarray(pickup.dent,'f8')
        xy=np.ascontiguousarray(q,'f8')
        if xy.ndim!=2 or xy.shape[1]!=2 or holes.shape!=(4,2) or dent.shape!=(4,):
            raise ValueError('Unexpected fork material chart')
        out=np.empty(len(xy),'f8')
        self.stamp(len(xy),xy.ctypes.data,holes.ctypes.data,dent.ctypes.data,out.ctypes.data)
        return out

    def apply(self,pickup,vertices,split,b,landing,sites=None,parent_mask=None):
        n=len(split)
        if (vertices.dtype!='f4' or vertices.shape!=(14*n,10) or not vertices.flags.c_contiguous
                or not vertices.flags.writeable or split.dtype!='u1' or split.shape!=(n,)
                or not split.flags.c_contiguous):
            raise ValueError('Unexpected crystal ABI')
        # Keep the original foundation patch arithmetic, including the
        # installed NumPy version's scalar promotion for these f32 vertices.
        if pickup.compression:
            cells=vertices.reshape(-1,14,10)
            if sites is None:sites=pickup.sites
            cells[sites,:,2]-=pickup.compression*pickup.patch(cells[sites,:,1])
        chart=np.ascontiguousarray(pickup.cut_y,'f8')
        offsets=np.ascontiguousarray(pickup.cut_x,'f8')
        bed=np.ascontiguousarray(pickup.bed_mask if parent_mask is None else parent_mask,'u1')
        piece=np.ascontiguousarray(b.p,'f8')
        parent=np.ascontiguousarray(b.parent.p,'f8')
        if (bed.shape!=(n,) or len(chart)<2 or offsets.shape!=chart.shape or np.any(np.diff(chart)<0)
                or piece.shape!=(3,) or parent.shape!=(3,)):
            raise ValueError('Unexpected incision geometry')
        holes=dent=slope=center=None
        if pickup.holes is not None:
            holes=np.ascontiguousarray(pickup.holes,'f8')
            dent=np.ascontiguousarray(pickup.dent,'f8')
            if holes.shape!=(4,2) or dent.shape!=(4,):raise ValueError('Unexpected tine count')
        if landing and landing.slope.any():
            slope=np.ascontiguousarray(landing.slope,'f8')
            center=np.ascontiguousarray(landing.com,'f8')
            if slope.shape!=(2,) or center.shape!=(2,):raise ValueError('Unexpected landing geometry')
        def ptr(a):return None if a is None else a.ctypes.data
        self.update(n,ptr(vertices),ptr(split),ptr(bed),pickup.shear,ptr(piece),ptr(parent),
                    len(chart),ptr(chart),ptr(offsets),ptr(holes),ptr(dent),ptr(slope),ptr(center))
