"""CPU projection on the original 111 × 171 sample locations."""
import ctypes as ct,os
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
ptr=ct.c_void_p
native=ct.CDLL(os.environ['CHART_LIB']).sample_grid
native.argtypes=[ct.c_int]*3+[ptr]*3
native.restype=None
class Projector:
    def __init__(self,uv):
        self.uv=np.ascontiguousarray(uv,dtype=np.float64)
        self.rows=0;self.maximum=0.
        self.previous={}
    def cached(self,name,a):
        # Fixed-size double fields. Keep one projection per material field
        # on this half, including a snapshot for in-place solver changes.
        key=a.tobytes()
        old=self.previous.get(name)
        if old is not None and key==old[0]:return old[1]
        x=self(a)
        self.previous[name]=(key,x)
        return x
    def __call__(self,a):
        x=np.ascontiguousarray(a,dtype=np.float64)
        result=np.empty(self.uv.shape[1],dtype=np.float64)
        native(len(result),*x.shape,self.uv.ctypes.data,x.ctypes.data,result.ctypes.data)
        if self.rows<24 or self.rows%137==0:
            exact=map_coordinates(x,self.uv,order=1,mode='nearest')
            error=float(np.max(np.abs(exact-result)))
            assert np.allclose(exact,result,rtol=1.e-13,atol=1.e-14),error
            self.maximum=max(self.maximum,error)
        self.rows+=1
        return result

# These kernels run concurrently on the two disjoint meshes. No SDK calls.
lib=ct.CDLL(os.environ['CHART_LIB'])
lib.relief.argtypes=[ct.c_int]+[ptr]*15
lib.relief.restype=None
lib.pigment.argtypes=[ct.c_int]*2+[ptr]*13
lib.cut_face.argtypes=[ct.c_int]*4+[ptr]*14
lib.pigment.restype=lib.cut_face.restype=None

def pointers(*arrays):
    if not all(a.flags.c_contiguous for a in arrays):
        raise ValueError('Non-contiguous surface data')
    return [a.ctypes.data for a in arrays]

class Surface:
    def __init__(self,h):
        self.grain=np.column_stack((h.ridges,h.noise,h.pores,h.speck,h.fat,h.fascia,h.lobe,h.bubbles,h.folia))
        self.section=np.stack((h.fibre,h.juice,h.bundle,h.partition),axis=-1)
        self.rim=h.rim.astype(np.int32)
        self.seam=int(np.count_nonzero(h.x==0))
        self.wave=np.sin(np.pi*h.section_levels)**.55
        self.terms=np.empty((h.fibre.size,5))
        lib.section_terms(len(self.rim),len(h.section_levels),*pointers(
            self.section,h.section_levels,self.wave,self.terms))
        self.gaps=np.empty(len(h.x))
        self.layers=np.searchsorted(np.cumsum(h.t.fractions)[:-1],h.section_levels)
        self.border=Projector(h.uv[:,self.rim])
        n=len(h.x)
        self.raw,self.flesh,self.tint=np.empty((3,n,3))
        self.rough,self.coat=np.empty((2,n),'f')
        self.xyz,self.col=np.empty((2,h.fibre.size,3),'f')
        self.cutrough=np.empty(h.fibre.size,'f')
        self.thickness=.13*(h.top-h.bot-.022)
        self.top,self.bot=np.empty((2,n))
        self.mx,self.sk,self.world=np.empty((3,n,3))
        self.xy_scale=None
        self.dry_glaze=np.zeros(n)
        self.pigment_key=None

    def shape(self,h,br,sag,film):
        field=h.project.cached
        t=h.t
        lib.relief(len(br),*pointers(h.relief,field('recession',t.recession),field('damage',t.damage),
                   sag,h.bot,field('curl',t.curl),h.pores,br,h.bumps,h.lobe,h.fat,
                   field('puncture',t.puncture),self.thickness,self.top,self.bot))
        scale=t.width,t.length
        if self.xy_scale!=scale:
            self.mx[:,0]=h.lx*t.width
            self.mx[:,1]=h.y*t.length
            self.sk[:,:2]=self.mx[:,:2]
            self.xy_scale=scale
        glaze=self.dry_glaze
        if film.any():
            from scipy.ndimage import gaussian_filter
            wet=np.maximum(0.,film*(1+.18*h.noise-.12*h.lobe)-.00039*h.bubbles)
            glaze=1.-np.exp(-wet/.00122)
            flat=gaussian_filter((self.bot-wet).reshape(h.grid),2.2,mode='nearest').ravel()
            coat=np.maximum(0.,wet*(1-.84*glaze)+.84*glaze*(self.bot-flat))
            coat*=film.sum()/max(1e-14,coat.sum())
            self.bot-=coat
            glaze=1-np.exp(-coat/.0012)
        self.mx[:,2]=self.top
        self.sk[:,2]=self.bot
        return self.mx,self.sk,glaze

    def shade(self,h,mx,sk,cooked,br,flour,glaze):
        t=h.t
        pepper=h.project.cached('pepper',t.coat['pepper'])
        parsley=h.project.cached('parsley',t.herb)
        # Hold the actual projected arrays, so identity implies equal
        # immutable inputs. A wet layer always creates a fresh glaze.
        key=(cooked,br,flour,pepper,parsley,glaze)
        if self.pigment_key is None or any(a is not b for a,b in zip(key,self.pigment_key)):
            lib.pigment(len(h.x),int(t.herb.any()),*pointers(self.grain,cooked,br,flour,
                        pepper,parsley,glaze,self.raw,self.flesh,self.tint,sk,self.rough,self.coat))
            # No herb height displacement on dry skin.
            self.pigment_key=key
            self.flesh32=np.clip(self.flesh,.002,1).astype('f')
            self.tint32=np.clip(self.tint,.002,1).astype('f')
        # Only the perimeter contributes to the vertical exposed faces.
        if t.peak.min()>73:peak_key=1
        elif t.peak.max()<38:peak_key=0
        else:peak_key=t.peak.tobytes()
        if getattr(self,'peak_key',None)!=peak_key:
            self.peaks=np.stack([self.border(t.peak[:,:,i]) for i in range(5)])[self.layers]
            self.peak_key=peak_key
        water=self.border.cached('moisture',t.mobile.sum(axis=2)/(.48*t.mass))
        lib.cut_face(len(self.rim),len(h.section_levels),t.side*int(getattr(t,'separated',False)),
                     self.seam,*pointers(self.section,self.rim,h.section_levels,self.terms,self.peaks,water,
                     self.raw,self.flesh,self.tint,sk,mx,self.xyz,self.col,self.cutrough))
        return (mx,sk)

lib.bowl_floor.argtypes=[ct.c_int,ct.c_int,ct.c_double]+[ptr]*4
lib.bowl_floor.restype=None

lib.section_terms.argtypes=[ct.c_int,ct.c_int]+[ptr]*4
lib.section_terms.restype=None
lib.dish_gap.argtypes=[ct.c_int]+[ptr]*4
lib.dish_gap.restype=None
lib.group_pixels.argtypes=[ct.c_int]*2+[ptr]*4
lib.group_pixels.restype=ct.c_int
