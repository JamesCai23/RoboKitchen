from .kitchen import *
import wave,os,sys
from time import monotonic as now
from scipy.signal import lfilter

# optical axis, right +Y, cameras defined by focus and offset
cameras={
 'wide':([-.333,-1.196,.984],[.762,-.03,1.00],21.),
 'rest':(home[0]+[0,0,.017],[.205,-.038,.233],49.),
 'lip':(P+[0,0,.118],[.131,-.253,.358],40.),
 'pour':(B[0]+[0,0,.101],[.123,-.29,.358],37.),
 'spice':(P+[0,0,.045],[.137,-.072,.498],47.),
 'save':(P+[0,.116,.069],[.198,.05,.49],41.),
 'dose':(P+[0,0,.117],[.364,-.146,.453],40.),
 'boil':(P+[0,0,.074],[.152,-.072,.371],42.),
 'blend':(P+[0,.067,.088],[.183,-.023,.479],41.),
 'bread':([-.586,-.767,1.],[.417,-.044,.342],29.),
 'bowl':(B[0]+[0,.055,.051],[.211,-.048,.364],34.),
 'service':([-.356,-1.956,.947],[.348,-.003,.914],26.),
}
def basis(name):
    target,offset,lens=cameras[name]
    eye=A(target)+offset
    f=-A(offset)/np.linalg.norm(offset)
    r=np.cross(f,[0.,0.,1.])
    r/=np.linalg.norm(r)
    return eye,np.stack([r,np.cross(r,f),f]),lens
class Mic:
    def __init__(self):
        self.rng=np.random.default_rng(876)
        self.t=np.arange(2400)/48000
        # Separate stream leaves all other contacts and motor noise unchanged.
        self.stock_rng=np.random.default_rng(503710)
        self.stock_delay=np.zeros(24)
        self.stock_filter=np.zeros(1)
        self.ph=0.
        self.delay=np.zeros(64)
        self.prev=np.zeros(2)
        self.axes={name:basis(name) for name in cameras}
    def stock_gas(self,s,eye,basis):
        # /World/flame0 is the gas ring beneath the vegetable-stock pot.
        # The receiving node limits its actual delivered W as it approaches 90 C.
        # Warmer stock damps the high bands of the coupled pot vibration.
        # No bubble events: this burner stops well below a rolling boil.
        power=s.stock_power_W if s.stockheat else 0.
        if power<=0.:
            if not self.stock_delay.any():return None
            signal=np.zeros(2400)
            self.stock_filter.fill(0.)
        else:
            hot=clamp((s.raw[5]-21.)/69.)
            decay=.54+.18*hot
            signal,self.stock_filter=lfilter([1.-decay],[1.,-decay],
                self.stock_rng.normal(size=2400),zi=self.stock_filter)
            signal*=.0035*sqrt(power/1710.)
        # Spatialize separately even during simultaneous dry roasting.
        offset=home[5]-eye
        dist=norm1(offset)
        pan=np.clip(np.dot(offset,basis[0])/dist,-1.,1.)
        p=round(24*pan)
        extended=np.r_[self.stock_delay,signal]
        self.stock_delay=extended[-24:].copy()
        left=24-max(0,p)
        right=24+min(0,p)
        return (np.column_stack((extended[left:left+2400],extended[right:right+2400]))*
            np.sqrt([1.-.7*pan,1.+.7*pan])/(.60+dist))
    def get(self,s,cam):
        t=self.t
        e,b,_=self.axes[cam]
        x=s.rig.pos(s.drive) if s.drive else P
        if s.boil>0 or s.motor:x=P
        board_hit=s.rig.board_impulse
        if board_hit.any():x=s.rig.x[14+int(board_hit.argmax())]
        dist=np.linalg.norm(x-e)
        pan=np.clip(np.dot(x-e,b[0])/dist,-1.,1.)
        chunks=self.rng.normal(size=(4,2400))
        # A gas jet, a water column and a sliding spoon have distinct spectral slopes.
        amp=(.0035*sqrt(s.watt/1700)+.006*sqrt(s.drag)+.0013*sqrt(s.outflow)+.004*sqrt(s.boil))
        hiss=lfilter([.31],[1.,-.69],chunks[0])*amp
        speed=abs(s.omega)
        tone=self.ph+t*speed
        self.ph=(self.ph+speed*.05)%(2*pi)
        out=hiss+min(.078,.00019*speed)*(.57*np.sin(2*tone)+.3*np.sin(5*tone)+.24*np.sin(tone)+.17*chunks[1])
        if s.outflow:out+=.022*min(1.,s.outflow/5)*lfilter([.09],[1.,-.91],chunks[2])
        if s.drive=='scoop' and s.drag:
            out+=.013*chunks[2]*min(1.,s.drag*160)
        # Damped modes excited by the measured impulse, fracture-free contact and vented bubbles.
        imp=s.impulse
        if s.drive:
            i=keys.index(s.drive)
            imp+=max(0.,s.rig.contact[i,2]-tare[i,0]*9.81)*s.h
        for j in range(min(13,s.hits+s.skin.pops+int(imp>.0001))):
            pop=j<s.skin.pops
            f=self.rng.uniform(320,1420) if pop else self.rng.uniform(2070,6060)
            u=t-self.rng.uniform(0,.042)
            a=.048 if pop else min(.073,sqrt(imp)*.92)
            out+=a*np.exp(-np.abs(u)*310)*np.sin(2*pi*f*u*(1+7*u*pop))*(u>=0)
        if board_hit.any():
            # Soft contact excites a short, damped wooden support response.
            u=t-s.rig.board_onset
            modes=np.sin(2*pi*310*u)+.45*np.sin(2*pi*737*u)+.22*chunks[3]
            out+=min(.08,2.6*board_hit.sum())*modes*np.exp(-np.maximum(u,0)*135)*(u>=0)
        p=round(24*pan)
        d=np.concatenate((self.delay,out))
        self.delay=d[-64:].copy()
        z=np.stack([d[64-max(p,0):2464-max(p,0)],d[64+min(p,0):2464+min(p,0)]],axis=-1)
        z*=np.sqrt([1-pan*.7,1+pan*.7])/(.60+dist)
        stock=self.stock_gas(s,e,b)
        if stock is not None:z+=stock
        return np.rint(np.clip(z,-.99,.99)*32767).astype('<i2')
