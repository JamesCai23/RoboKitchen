import ctypes as ct
import os,sys,wave
from .surfaces import *
from scipy.signal import lfilter
from time import monotonic as now

class Sound:
 def __init__(self):
    self.rng=np.random.default_rng(516)
    self.theta=0.;self.tail=np.zeros(2);self.previous=0.
 def audio(self,b,eye):
    gap=max(0,b.tick-getattr(self,'last_tick',b.tick)-1)
    self.tail*=.988**(gap*1200)
    self.last_tick=b.tick
    t=np.arange(2400)/48000
    # Radiation of a damped pan mode after impulses and stick/slip,
    # a blade pass tone plus broadband liquid and vapour events.
    rng=self.rng
    speed=abs(b.spindle)
    self.theta+=np.cumsum(np.linspace(self.previous,speed,2400))/48000
    phase=self.theta;self.theta=phase[-1];self.previous=speed
    motor=min(1,speed/154)*(.055*sin(phase*6)+.035*sin(phase*12)+.025*sin(phase*2)+.043*rng.normal(size=2400))
    scrape=b.stir*min(.12,normal(b.v)*.087)*rng.normal(size=2400)
    if b.slide_work>0:
        rub=lfilter([.48],[1.,-.81],rng.normal(size=2400))
        scrape+=min(.048,.31*math.sqrt(b.slide_work))*rub
    ringing=np.zeros(2400)
    if b.jolt>0:
        amp=min(.26,math.sqrt(12*b.jolt))
        for _ in range(4):
            pos=rng.integers(0,2300)
            ringing[pos]+=amp*rng.uniform(.35,1)
    impact,self.tail=lfilter([.23],[1,-1.907,.988],ringing+.03*scrape,zi=self.tail)
    fizz=min(.068,.039*sqrt(max(0,b.boil))+.013*unit(max(b.bottom[:20])-95)*bool(b.ids['pan']))
    escape=fizz*(.85*rng.normal(size=2400)+rng.normal(size=2400)*(rng.random(2400)<.03))
    flow=.045*unit(b.flow/100)*lfilter([.56],[1,-.76],rng.normal(size=2400))
    out=np.zeros((2400,2))
    for p,s in [(b.p,impact+scrape+flow),(site('pan'),escape),(site('mill'),motor)]:
        dx=p-eye;pan=np.clip(dx[0]/max(.25,normal(dx)),-.93,.93)
        out+=s[:,None]*sqrt(A([1-pan,1+pan]))[None,:]/(.67+normal(dx))
    return (np.tanh(out)*30000).astype('<i2')

class Mapper:
 def __init__(self):
    self.lib=ct.CDLL(str(BASE/'project.so'))
    self.lib.identical.argtypes=[ct.c_size_t,ct.c_void_p,ct.c_void_p]
    self.lib.identical.restype=ct.c_bool
    self.lib.raster.argtypes=([ct.c_int]*2+[ct.c_void_p]*3+[ct.c_int]+
                              [ct.c_void_p]*2+[ct.c_double]+[ct.c_void_p]*3)
    self.lib.bounds.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p]
    self.lib.normals.argtypes=[ct.c_int]*2+[ct.c_void_p]*3
 def same(self,x,y):
    # All render buffers are contiguous f32 or i32. No tolerance is used.
    return x is y or (y is not None and x.shape==y.shape and x.dtype==y.dtype
                       and self.lib.identical(x.nbytes,x.ctypes.data,y.ctypes.data))
 def normals(self,p,i):
    ret=np.zeros_like(p)
    self.lib.normals(len(i),len(p),p.ctypes.data,i.ctypes.data,ret.ctypes.data)
    return ret
 def project(self,meshes,V,f):
    V=np.ascontiguousarray(V,dtype='d')
    z=np.full((162,288),np.inf,'f');temp=np.zeros_like(z);ids=np.zeros(z.shape,'i')
    output=(z.ctypes.data,temp.ctypes.data,ids.ctypes.data)
    total=drawn=0
    for p,index,col,T,part in meshes:
        assert p.dtype==T.dtype==np.float32 and p.flags.c_contiguous
        if T.strides[0] not in (0,4):T=np.ascontiguousarray(T)
        total+=len(index)
        drawn+=self.lib.raster(len(p),len(index),p.ctypes.data,index.ctypes.data,
            T.ctypes.data,T.strides[0]//4,part.ctypes.data,V.ctypes.data,f,*output)
    return z,temp,ids,total,drawn
 def match(self,projected,native):
    z,temp,ids,total,drawn=projected
    with np.errstate(invalid='ignore'):dz=abs(native-z)
    use=(ids>0)&np.isfinite(native)&(dz<.0025)
    residual=dz[use]
    count=np.count_nonzero(ids)
    ids[~use]=0
    if not np.isfinite(temp[use]).all():raise ValueError('nonfinite visible temperature')
    over=use&(temp>382.2)
    ck=np.where(use,np.clip(np.rint((temp.astype('d')+273.15)*100),1,65535),0).astype('<u2')
    median,p95=np.percentile(residual,[50,95]) if len(residual) else (None,None)
    return ck,ids,z,np.where(use,temp,np.nan),dict(triangles=total,in_frustum_batches=drawn,saturated=int(over.sum()),matched=int(use.sum()),projected=count,median_m=median,
                         p95_m=p95,range_cK=[int(ck[use].min()),int(ck.max())] if use.any() else None)
def camera(v,b):
    # Each shot specifies its target, field width in metres and elevation above horizontal.
    where={
     'wide':((.155,-.427,.02),2.24,58),'raw':((-.137,-.38,.05),.51,53),
     'seeds':((.384,0,.055),.41,52),'rattle':((.384,0,.018),.344,57),
     'cool':((.39,-.23,.087),.47,30),'soaked':((.40,-.38,.196),.35,48),
     'aromatics':((.40,-.38,.135),.36,53),'pulse0':((.4,-.382,.075),.322,43),
     'scrape':((.40,-.382,.098),.288,68),'pulse2':((.40,-.382,.115),.34,63),
     'jar':((.56,-.368,.078),.32,49),'cream':((0,0,.068),.436,43),
     'reduce':((.011,-.034,.026),.318,54),'paste':((0,0,.051),.367,51),
     'fry':((0,0,.013),.44,57),'load':((0,.021,.157),.562,26),
     'coat':((0,0,.024),.443,58),'water':((0,0,.080),.49,43),
     'leaf':((0,0,.068),.428,53),'veg':((0,0,.075),.469,50),
     'basil':((0,0,.075),.417,55),'mix':((0,0,.03),.458,56),
     'simmer':((0,-.018,.035),.342,53),'thin':((0,0,.056),.424,45),
     'rice':((-.175,-.936,.068),.351,48),'serve':((-.175,-.936,.099),.435,48),
     'garnish':((-.175,-.936,.067),.328,56),'detail':((.287,-.936,.047),.303,44),
     'release':((.172,-.93,.041),1.059,56),'service':((.521,-.935,.067),.313,51)}
    where['premix']=((.620,-.268,.045),.365,52)
    where['fourth']=(site('b3')+A([0.,-.006,.079]),.341,49)
    where['carry']=((-.086,-.44,.168),1.39,51)
    where['dip']=((0.,0.,.076),.434,41)
    where['stock']=where['water']
    where['pulse1']=where['pulse2']
    if v=='pour':
        where[v]=(site(b.destination)+A([0,.018,.098]),.372,29)
    if v=='close':
        where[v]=(site('b0')+A([0.,-.014,.039]),.204,45)
    if v=='rim':
        q=b.p.copy()
        q[2]=.041
        where[v]=(q,.288,63)
    q,w,elev=where[v]
    elev=np.deg2rad(elev);ang=.13 if v not in ['wide','release'] else .014
    if v=='carry':ang=-1.39
    if v=='pour':ang=-.39
    if v=='cool':ang=-1.30  # line of sight past the open processor lid
    f=36 if w<.95 else 27
    eye=A(q)+(w*f/36)*A([cos(elev)*sin(ang),-cos(elev)*cos(ang),sin(elev)])
    return eye,A(q),f
