"""Static tissue coefficients and live CUDA buffers. See surfaces and finish
for the numpy reference and the CPU mechanical contact surfaces."""
import ctypes as ct
from .surfaces import *

def basis(j):
    u,v=grid(55,108)
    seed=1.73*j+.92
    sc=(weights["chicken"][j]/25)**(1/3)
    bend=.0047*sin(2.25*u+seed)+.0028*u*u*sin(3*seed)
    lift=.0018*cos(3.4*u+3*j)+.0016*u*sin(seed)
    theta=v+.34*u*cos(seed)+.09*sin(3.2*u+seed)
    phase=theta+.18*sin(2.4*u+2*seed)+.12*sin(4*v+2*u+seed)
    split=np.exp(-15*(1-cos(phase-.92-seed)))*np.exp(-3*(u-.42*sin(j))**2)
    grain=sin(11*phase+.73*sin(9*v+u+seed))+.46*sin(23*phase+seed+1.4*u)
    marbling=sin(3*theta+seed+2.8*u)+.68*cos(5*theta-3*u+.7*j)+.34*sin(8*theta+u-j)
    # Offset tapered lobes, one trimmed shoulder and one narrower tear.
    radius=(1+.12*sin(3.45*u+j)+.056*cos(6.2*u+seed)+.18*u*cos(seed)
             +.044*marbling-.13*split+.0065*sin(14*phase+3*u))
    radius*=1-(.33+.18*sin(seed)*u)*abs(u)**(4+j%4)
    fibril,fine,cleft,ridge=fibre_field(u,v,j)
    # Moisture loss opens uneven longitudinal clefts and lifts fibres.
    d=(.019*fibril+.012*fine+.060*ridge-.148*cleft
                     -.14*split+.045*marbling-.077*abs(u)**4*(1+sin(6*v+j)))
    power=.78+.15*cos(3*seed+u)
    y=.013*sc*(1+.12*sin(seed))*radius*np.sign(cos(theta))*abs(cos(theta))**power
    z=.011*sc*(1-.11*sin(seed))*radius*np.sign(sin(theta))*abs(sin(theta))**power
    tear=(.0014*sin(4*phase+j)+.00082*cos(9*v-3*u+seed)+.00048*grain)
    tissue=np.clip(.52+.53*sin(theta),0,1)
    seam=theta-(1.25+.86*sin(j))-.52*u*sin(seed)-.23*sin(3*u+j)
    width=.036+.19*np.exp(-10*(u+.34*cos(j))**2)
    veil=np.exp(-2*(1-cos(seam))/width**2-3.7*(u-.15*sin(j))**2)
    fork=np.exp(-380*(1-cos(seam+.75*(u+.15)))-15*(u-.06)**2)
    fascia=np.clip((veil+.66*fork)*(.54+.19*marbling)*(.72+.27*sin(seed)),0,.83)
    lo=-.010*sc*(1+.085*sin(3*u+j))
    slant=.13*sin(u*2+seed)
    shear=.23*sin(j+1.4*u)
    tilt=.21*cos(seed)
    cleave=(abs(u)**6)*(.0017*fibril+.0009*fine-.0036*cleft*np.sign(u))
    nz=noise(u,v,j)
    tint0=1+.031*grain+.047*marbling-.14*split+.027*nz
    stain=np.clip(-sin(theta)+.36*nz,0,1)
    shade0=.088*fibril+.062*fine+.108*ridge-.40*cleft-.09*split+.043*noise(3*u,v,j)
    film=np.clip(.16+.24*nz+.24*split+.17*cleft+.41*(1-tissue),0,.93)
    phi=v+.24*u*sin(j+1.2)
    split=np.exp(-12*(1.-cos(phi-1.46-.52*sin(j)-.42*u)))*np.exp(-2.6*(u+.43*cos(5.2*j))**2)
    ragged=cos(6.*phi+1.45*u+j)*cos(2.*phi+u*2.4)
    taper=.178*u*sin(2.1*j+.73)+.085*sin(3.87*u+j*.83)
    dome=taper-.15*split+.031*ragged-.103*np.exp(-((u+.57*sin(4.7*j))/.165)**2)
    return np.stack(np.broadcast_arrays(y,z,d,lo,slant,bend,lift,u,shear,tilt,abs(u)**7*tear,cleave,
        tissue,nz,fascia,tint0,stain,shade0,film,cos(theta),np.maximum(0,sin(theta)),grain,fibril,dome,ragged),-1).astype('f')

M=20*101*108
@lru_cache(None)
def indices(count):
    idx=patch(101,108,True)
    return (idx+(np.arange(count,dtype='i')*10908)[:,None,None]).reshape(-1,3)

class Muscle:
    def __init__(self,lib=BASE/'muscle.so'):
        self.lib=ct.CDLL(str(lib))
        self.ptr=ct.c_void_p()
        a=np.stack([basis(j) for j in range(20)])
        assert a.shape==(20,55,108,25)
        self.lib.init_shape.argtypes=[ct.c_void_p]*2
        self.lib.evaluate.argtypes=[ct.c_void_p]*3+[ct.c_int]
        err=self.lib.init_shape(ct.byref(self.ptr),a.ctypes.data)
        if err:raise RuntimeError(('init muscle',err))
        self.drv=np.zeros((20,29),'f')
        self.keys={}
        self.last=None
        self.cached=[]
        self.slots=ct.c_void_p()
        self.lib.output_slots.argtypes=[ct.c_void_p]
        self.lib.release_shape.argtypes=[ct.c_void_p]*2
        err=self.lib.output_slots(ct.byref(self.slots))
        if err:raise RuntimeError(('output slots',err))
        self.outputs=np.ctypeslib.as_array(ct.cast(self.slots,ct.POINTER(ct.c_float)),
                                           shape=(2,20*M+60))
        self.inflight=None
        self.slot=0
    def close(self):
        if self.ptr.value:
            err=self.lib.release_shape(self.ptr,self.slots)
            if err:raise RuntimeError(('release muscle',err))
            self.ptr.value=None
    def pose(self,s,j,p,a):
        if j in self.keys:raise RuntimeError(('duplicated chicken',j))
        b=s.b;k=s.key;self.keys[j]=k
        R=s.R@rz(a)
        pos=s.R@p
        load=1.-math.exp(-6.*max(0.,b.glaze[j]-.01))
        g=b.origin[j]
        length=.032*(g/25)**(1/3)*(1+.131*math.cos(7*(1.73*j+.92)))*(1-.57*b.juice[j]/g)
        self.drv[j]=[g-b.juice[j],length,b.set[j],b.bottom[j],b.skin[j],b.core[j],b.coat[j],b.brown[j],
            b.glaze[j],load,b.T.get(k,b.skin[j]),s.bath.get(k,(0.,-1.))[1],s.allowance.get(j,.66*b.glaze[j]),
            *R[2],pos[2],*(-R[1]),*R[0],*R[2],*world(s.P+pos)]
        # Start once the last post-contact transform has been collected.
        # Subsequent soup, grain, garnish and plant work can overlap CUDA.
        if len(self.keys)!=20:return
        keys=self.keys
        d=self.drv; wet=d[:,8]>.01
        stamp=(tuple(keys[j] for j in range(20)),d.tobytes())
        if self.last!=stamp:
            self.slot^=1
            buf=self.outputs[self.slot]
            err=self.lib.evaluate(self.ptr,d.ctypes.data,buf.ctypes.data,int(wet.any()))
            if err:raise RuntimeError(('muscle',err))
            self.inflight=stamp
    def meshes(self,s):
        keys=self.keys;self.keys={}
        if len(keys)!=20:raise RuntimeError(('missing chicken',keys))
        if self.inflight is not None:
            stamp=self.inflight
            err=self.lib.finish_shape()
            if err:raise RuntimeError(('muscle completion',err))
            self.inflight=None
            d=self.drv;wet=d[:,8]>.01
            buf=self.outputs[self.slot]
            p,c,t,report,n=np.split(buf,[6*M,12*M,14*M,14*M+60])
            p=p.reshape(2,20,-1,3);c=c.reshape(p.shape);t=t.reshape(2,20,-1)
            report=report.reshape(20,3)
            n=n.reshape(p.shape)
            self.normals={}
            self.cached=[];self.coatings={}
            film=[]
            for j in np.flatnonzero(wet):
                j=int(j)
                if d[j,12]<1e-5 or report[j,0]<=0:continue
                self.coatings[j]=dict(owner=keys[j],wet=d[j,8],assigned_ml=d[j,12],layer_ml=report[j,0],
                                       peak_mm=report[j,1],top_covered=report[j,2])
                film.append(j)
            for mat,plane,idx in [('muscle',0,np.flatnonzero(~wet)),('wet_breast',0,np.flatnonzero(wet)),('coconut_coat',1,film)]:
                if not len(idx):continue
                names=[keys[j]+('/adhered_%02d' if plane else '/breast_%02d')%j for j in idx]
                ids=np.repeat(np.array([s.idmap.setdefault(k,len(s.idmap)+1) for k in names],'i'),10908)
                if len(idx)==20:idx=slice(None)
                self.normals['tissue_'+mat]=n[plane,idx].reshape(-1,3)
                self.cached.append((mat,(p[plane,idx].reshape(-1,3),indices(len(names)),c[plane,idx].reshape(-1,3),t[plane,idx].ravel(),ids)))
            self.last=stamp
        s.coatings=self.coatings
        return self.cached
