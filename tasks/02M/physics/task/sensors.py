"""Co-clocked instruments. All writes are incremental, checksummed and lossless."""
import time,json,zlib,wave,math
import numpy as np
import zstandard as zstd
from PIL import Image
from .spec import *
from .live import poses
now=time.monotonic_ns
W,HX=1152,648
def convert(a):
    if hasattr(a,'tolist'):return a.tolist()
    raise TypeError(type(a))
def dump(d):
    return json.dumps(d,default=convert,allow_nan=False,separators=(',',':'))
def put(f,d):f.write_text(dump(d))
def line(f,d):f.write(dump(d)+'\n');f.flush()
def crc(a):return zlib.crc32(memoryview(np.ascontiguousarray(a)))
class Audio:
    def __init__(self,out):
        self.stream=(out/'audio.wav').open('xb',buffering=0)
        self.wav=wave.open(self.stream,'wb')
        self.wav.setparams((2,2,48000,0,'NONE','not compressed'))
        self.rng=np.random.default_rng(SEED)
        self.tail=np.zeros((4800,2))
        self.prev={k:np.zeros(3) for k in PATHS}
        self.contact_twists={}
        self.mics=np.array([[-.76,-1.821,1.13],[-.76,-1.649,1.13]])
        self.impacts=[]
        for f,decay in [(590,132),(1220,88),(2810,55)]:
            t=np.arange(2400)/48000
            y=sum(np.exp(-t*decay*h**.55)*a*np.sin(2*np.pi*f*h*t) for h,a in [(1.,.58),(1.47,.39),(2.32,.26),(3.76,.19)])
            self.impacts.append(y)
        self.noise=[]
        t=np.arange(75)
        for low,high in [(540,3800),(85,1450),(1600,8150)]:
            g=np.exp(-t*high/48000)-np.exp(-t*low/48000)
            g=np.diff(g*np.hanning(150)[75:],prepend=0)
            self.noise.append(g/np.linalg.norm(g))
        self.impact_noise_decay=.22*np.exp(-np.arange(2400)*.017)
        self.bubble_t=np.arange(720)/48000
        put(out/'microphones.json',dict(xyz_m=self.mics,sound_speed_m_s=343.,reference_distance_m=.52,
            rate=48000,channels=['left','right'],nominal='PCM full scale, relative pressure, no SPL reference'))
    def emit(self,offset,p,x):
        for ch,m in enumerate(self.mics):
            r=math.dist(p,m)
            start=offset+int(round(r*48000/343))
            n=min(len(x),len(self.tail)-start)
            if n>0:self.tail[start:start+n,ch]+=x[:n]*(.52/max(.15,r))
    def tick(self,rows):
        pressure=self.tail
        for j,row in enumerate(rows):
            offset=j*(2400//SUB)
            relative={}
            for a,b,p,I,n,g in row['contacts']:
                pair=(a,b)
                if pair not in relative:
                    lhs=self.contact_twists.get(a,(0.,)*6)
                    rhs=self.contact_twists.get(b,(0.,)*6)
                    relative[pair]=tuple(l-r for l,r in zip(lhs,rhs))
                vx,vy,vz,wx,wy,wz=relative[pair]
                x,y,z=p
                work=abs(I[0]*(vx+wy*z-wz*y)+I[1]*(vy+wz*x-wx*z)+I[2]*(vz+wx*y-wy*x))
                if work<.000002:continue
                m=0 if PATHS['Brush'] in (a,b) else 1 if PATHS['Jug'] in (a,b) else 2
                contact=self.impacts[m]+self.rng.normal(size=2400)*self.impact_noise_decay
                self.emit(offset,p,contact*min(.12,math.sqrt(work)))
            self.prev={k:np.asarray(v) for k,v in row['vel'].items()}
            # At each contact point the incoming velocity is
            # v_COM - omega x COM + omega x point, in world coordinates.
            for k,pose in zip(V,row['pose']):
                x,y,z=pose[:3];wx,wy,wz=row['omega'][k];vx,vy,vz=self.prev[k]
                self.contact_twists[PATHS[k]]=(float(vx-wy*z+wz*y),float(vy-wz*x+wx*z),
                    float(vz-wx*y+wy*x),float(wx),float(wy),float(wz))
            f=row['fields'];q=row['q'];brush=row['brush']
            slip=np.linalg.norm(self.prev['Brush'][:2]-self.prev['Disk'][:2])
            source=[(q/95.,TIP,0,.008),(brush*slip,row['pose'][2][:3],2,.059)]
            for power,p,k,scale in source:
                if power<=1e-8:continue
                x=self.rng.normal(size=2400//SUB)
                self.emit(offset,p,np.convolve(x,self.noise[k])*scale*math.sqrt(power))
            # Water collision energy drives a low turbulent component and
            # discrete bubble modes. Frequency varies inversely with radius.
            landings=[(ml/H,offset+round(dt*48000),p,.5*speed*speed,H)
                      for dt,p,ml,speed in f['tap_hits']]
            for name,dt,hit,ml,speed,duration in f['basin_impacts']:
                landings.append((ml/duration,offset+int(round(dt*48000)),hit,.5*speed*speed,duration))
            for rate,at,p,energy_per_kg,duration in landings:
                samples=round(duration*48000)
                if rate<=.01 or samples<1:continue
                gain=math.sqrt(rate*.001*energy_per_kg)
                x=self.rng.normal(size=samples)
                self.emit(at,p,.018*gain*np.convolve(x,self.noise[1]))
                count=self.rng.poisson(min(15.,rate*duration*3.4))
                if count:
                    t=self.bubble_t
                    bubbles=np.zeros(samples+len(t))
                    for _ in range(count):
                        r=self.rng.uniform(.00085,.0046)
                        fr=3.26/r
                        wave=np.sin((2*math.pi*fr)*t*(1.+t*3.8))*np.exp(-t*(226+.078*fr))
                        k=int(self.rng.integers(samples))
                        bubbles[k:k+len(t)]+=r*wave
                    self.emit(at,p,bubbles*min(4.,6.*gain))
        pcm=np.rint(np.tanh(pressure[:2400])*32767).astype('<i2')
        pressure[:2400]=pressure[2400:];pressure[2400:]=0
        self.wav.writeframes(pcm.tobytes())
        return pcm
    def close(self):
        self.wav.close()
        self.stream.close()

MAIN=((-1.07,-1.62,1.68),(-1.09,-1.731,.785),14.)
VIEWS={'scrub':((-1.085,-1.78,1.091),(-1.109,-1.503,.844),26.),
       'wash':((-.846,-1.556,1.222),(-1.114,-1.775,.919),17.),
       'below':((-.845,-1.686,.939),(-1.114,-1.775,.857),13.2),
       'drain':((-.85,-1.976,1.034),(-1.114,-1.775,.85),16.),
       'room':((.68,-1.545,1.92),(-1.04,-1.67,.86),13.),
       'side':((-.57,-1.34,1.14),(-1.08,-1.61,.78),16.),
       'close':((-.926,-1.446,1.055),(-.926,-1.504,.826),30.),
       'gauge':((-1.212,-1.775,.753),(-1.294,-1.512,.741),27.5),
       'jug':((-1.19,-1.62,.998),(-1.291,-1.502,.742),26.),
       'rack':((-.946,-1.693,1.228),(-1.09,-1.966,.796),15.0)}
