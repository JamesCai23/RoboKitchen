from .model import *
from .surfaces import build_meshes
from scipy.signal import lfilter
def look(sim,name):
    cams={'raw':([-.034,-1.963,.798],[.06,-.275,.48],.817),
        'table':([.113,-2.145,.806],[.04,-.625,.96],1.36),
        'pot':([1.784,-1.457,1.034],[-.126,-.068,.44],.506),
        'drain':([1.784,-1.457,1.112],[-.42,-.13,.24],.55),
        'pan':([1.784,-1.155,1.045],[-.12,-.142,.423],.565),
        'pan_detail':([1.784,-1.155,1.002],[-.16,-.109,.38],.355),
        'water':([1.765,-1.155,1.061],[.132,-.261,.289],.442),
        'transfer':([.437,-2.099,.792],[.021,-.157,.394],.433),
        'service':([-.319,-2.413,.819],[.305,-.118,.135],.296),
        'rim0':([-.322,-2.459,.801],[.285,-.088,.093],.334),
        'rim1':([-.005,-2.459,.801],[-.285,-.088,.093],.334),
        'detail':([-.316,-2.406,.807],[.184,-.093,.213],.283),
        'tray':([.437,-2.099,.788],[.053,-.157,.43],.497),
        'fish0':([.403,-2.1,.804],[.162,-.202,.221],.352),
        'fish1':([.461,-2.1,.804],[-.153,-.142,.291],.365),
        'pour':([.415,-2.102,.865],[.21,-.32,.361],.565),
        'sauce':([.409,-2.1,.872],[.241,-.327,.282],.52),
        'portion':([.43,-2.095,.859],[.31,-.46,.29],.618),
        'oven_front':([1.408,-1.155,.853],[-.81,-.425,.191],1.292),
        'oven':([1.568,-1.155,.636],[-.69,-.39,.152],.967),
        'roast':([1.945,-1.155,.65],[-.22,-.011,.071],.418),
        'grill':([1.951,-1.155,.681],[-.249,-.035,.032],.482),
        'plate0':([-.29,-2.402,.805],[.025,-.275,.361],.506),
        'plate1':([.033,-2.402,.805],[-.083,-.31,.28],.493),
        'plates':([-.129,-2.403,.791],[0,-.307,.612],.692)}
    center,delta,width=cams[name];eye=vec(center)+delta
    f=-vec(delta)/np.linalg.norm(delta)
    right=np.cross(f,[0,0,1]);right/=np.linalg.norm(right)
    down=np.cross(f,right)
    axes=np.column_stack((right,down,f))
    focal=1152*np.linalg.norm(delta)/width
    return eye,axes,focal
class Skin:
    def __init__(self,sim):
        self.mesh=build_meshes(sim)
        self.fn=sim.lib.surface
        T=lambda dtype:np.ctypeslib.ndpointer(dtype,flags='C_CONTIGUOUS')
        f=T(np.float32);i=T(np.int32);s=T(np.uint16)
        self.fn.argtypes=[f,i,ct.c_int,f,i,f,f,s,s,f];self.fn.restype=None
    def update(self,sim):
        from .film import deposit
        sim.wetting=deposit(sim,self.mesh)
        self.current={k:obj.update(sim,k) for k,obj in self.mesh.items()}
    def register(self,camera,depth):
        eye,A,f=camera
        d=np.ascontiguousarray(depth[2::4,2::4],'f')
        z=np.full((162,288),np.inf,'f');heat=np.zeros(z.shape,'uint16');ids=np.zeros_like(heat)
        self.surface_C=np.full_like(z,np.nan)
        for k,(v,c,T) in self.current.items():
            mesh=self.mesh[k]
            if not len(mesh.F):continue
            V=(v-eye)@A
            V[:,:2]=((V[:,:2]*f/np.maximum(V[:,2:],1e-8))+[573.5,321.5])/4
            self.fn(np.ascontiguousarray(V,'f'),mesh.F,len(mesh.F),np.ascontiguousarray(T,'f'),np.ascontiguousarray(mesh.ids,'i'),d,z,heat,ids,self.surface_C)
        ok=ids>0
        if not ok.any():raise RuntimeError('No visible mesh agreed with native depth')
        return heat,ids,z,dict(valid=(heat>0).sum(),valid_float=ok.sum(),out_of_range=(ok&(heat==0)).sum(),max_residual_m=abs(d[ok]-z[ok]).max(),median_residual_m=np.median(abs(d[ok]-z[ok])),counts={int(i):int(n) for i,n in zip(*np.unique(ids[ok],return_counts=True))})
class Mic:
    def __init__(self):
        self.rng=np.random.default_rng(4052);self.ring=np.zeros((3,2,2));self.last=np.zeros(2)
    def capture(self,sim,doorSpeed=0.):
        b=sim.b;r=self.rng;n=2400;t=np.arange(n)/48000
        ear=np.array([.94,-1.7,1.29])
        delta=b[:,:3]-ear;dist=np.linalg.norm(delta,axis=1)
        pan=np.clip(delta[:,0]/np.maximum(.1,dist),-.91,.91)
        gain=np.sqrt(np.column_stack([1-pan,1+pan]))/(1+dist[:,None])
        def channel(i):return gain[i][None,:]
        # Excite damped vessel modes with impact and sliding impulse and carry
        # their filter state across all control boundaries, including clip gaps.
        drive=np.zeros((n,2))
        for j in np.flatnonzero(b[:,27]+b[:,28]>1e-8):
            J,S=b[j,27:29]
            drive[:12]+=np.minimum(.43,J*.61)*r.normal(size=(12,1))*channel(j)
            drive+=r.standard_normal((n,1))*min(.038,S*.43)*channel(j)
        sound=drive*.22
        for a,(freq,tau) in enumerate([(381,.028),(1389,.067),(3752,.017)]):
            pole=math.exp(-1/(48000*tau));w=freq*2*math.pi/48000
            v,self.ring[a]=lfilter([.045*math.sin(w)],[1,-2*pole*math.cos(w),pole*pole],drive,axis=0,zi=self.ring[a])
            sound+=v
        # Jet turbulence from actual outward flux and bubble power from latent heat
        for j in np.flatnonzero(b[:,29]>1e-10):
            noise=r.standard_normal(n);a=min(.055,math.sqrt(b[j,29])*.32)
            sound+=(a*lfilter([.35],[1,-.82],noise))[:,None]*channel(j)
        for j,rate in ((1,sim.u[12]),(3 if sim.u[15]>.01 else 4,sim.u[13])):
            if rate<=0:continue
            a=min(.06,math.sqrt(rate)*1.5)
            z=r.normal(size=n);z*=.08+(r.random(n)<min(.13,rate*110))
            sound+=a*lfilter([1],[1,-1.72,.81],z)[:,None]*channel(j)
        for j in np.flatnonzero(b[:,12]):
            v=np.linalg.norm(b[j,4:7]);fr=min(.005,v*b[j,13]*.014)
            sound+=fr*lfilter([.11],[1,-.91],r.normal(size=(n,1)),axis=0)*channel(j)
        if abs(doorSpeed)>.001:sound+=min(.02,abs(doorSpeed)*.004)*lfilter([.13],[1,-.94],r.normal(size=(n,1)),axis=0)*channel(1)
        return np.rint(32767*np.tanh(sound)).astype('<i2')
