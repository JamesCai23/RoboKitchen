import time,json,wave,resource
import numpy as np
import zstandard as zstd
from PIL import Image
from .spec import *
from .live import poses
from . import jet
now=time.monotonic_ns
W,HX=1152,648
def convert(a):
    if hasattr(a,'tolist'):return a.tolist()
    raise TypeError(type(a))
def dump(d):return json.dumps(d,default=convert,allow_nan=False,separators=(',',':'))
def put(f,d):f.write_text(dump(d))
def line(f,d):f.write(dump(d)+'\n');f.flush()
class Audio:
    def __init__(self,out):
        self.wav=wave.open(str(out/'audio.wav'),'wb');self.wav.setparams((2,2,48000,0,'NONE','uncompressed'))
        self.rng=np.random.default_rng(404)
        self.tail=np.zeros((14400,2));self.prev=np.zeros(10)
        self.body_id = {path:i for i,path in enumerate(PATHS.values())}
        self.fixed_body = len(NAMES)
        self.previous_position = np.vstack((P0,np.zeros(3)))
        self.previous_linear = np.zeros_like(self.previous_position)
        self.previous_angular = np.zeros_like(self.previous_position)
        self.impact_closing = np.zeros((SUB,len(NAMES)))
        self.modes=[]
        t=np.arange(12000)/48000
        frequencies = np.array([347,1080,977,838,189,653,1440,142,301,716])
        # Effective contact rise distances in micrometres, in rigid-body order.
        compliance = np.array([10,5,5,5,80,12,7,24,16,5])*1.e-6
        self.modal_speed = 2*pi*frequencies*compliance
        for freq in frequencies:
            self.modes.append(sum(gain*np.sin(2*pi*freq*ratio*t)*np.exp(-t*decay) for gain,ratio,decay in [(.47,1,23),(.23,2.17,31),(.18,3.43,53),(.11,5.91,91)]))
    def closing_speeds(self, contacts, candidates):
        # Positive impulse is directed onto body 0. Evaluate the two incoming
        # velocities at the actual contact point, including angular motion.
        active = set(candidates)
        pairs, points, normals, loads = [], [], [], []
        for a,b,point,n,impulse,_ in contacts:
            i = self.body_id.get(a,self.fixed_body)
            j = self.body_id.get(b,self.fixed_body)
            if i not in active and j not in active:
                continue
            normal_load = n[0]*impulse[0]+n[1]*impulse[1]+n[2]*impulse[2]
            if normal_load>1.e-9:
                pairs.append((i,j));points.append(point);normals.append(n);loads.append(normal_load)
        if not pairs:
            return np.zeros(len(NAMES))
        i,j = np.asarray(pairs).T
        points = np.asarray(points)
        def incoming(ids):
            return self.previous_linear[ids] + np.cross(self.previous_angular[ids],
                                                         points-self.previous_position[ids])
        closing = np.maximum(0., np.einsum('ij,ij->i',incoming(j)-incoming(i),normals))
        touching = np.concatenate((i,j))
        load = np.tile(loads,2)
        count = len(NAMES)+1
        sum_load = np.bincount(touching,weights=load,minlength=count)
        weighted = np.bincount(touching,weights=load*np.tile(closing,2),minlength=count)
        return weighted[:-1]/np.maximum(sum_load[:-1],1.e-12)
    def pan(self,x):
        u=np.clip((x+1.5)/2,.04,.96)
        return np.sqrt([1-u,u])
    def tick(self,rows):
        noise=self.rng.standard_normal((SUB,2400//SUB,4))
        self.impact_closing.fill(0.)
        for j,r in enumerate(rows):
            a=j*(2400//SUB)
            inc=r['impulse']-self.prev;self.prev=r['impulse']
            candidates = np.flatnonzero(inc>.003)
            if len(candidates):
                self.impact_closing[j] = self.closing_speeds(r['contacts'], candidates)
            for i in candidates:
                speed = self.impact_closing[j,i]
                gain = speed/np.hypot(speed,self.modal_speed[i])
                pulse=.38*np.tanh(7*(inc[i]-.003))*gain*self.modes[i]
                self.tail[a:a+12000]+=pulse[:,None]*self.pan(r['pose'][i,0])
            self.previous_position[:-1] = r['pose'][:,:3]
            self.previous_linear[:-1] = r['v']
            self.previous_angular[:-1] = r['w']
            y=self.tail[a:a+2400//SUB]
            k=noise[j]
            pour=.026*np.sqrt(r['impact'])+.012*np.sqrt(r['flux'])
            y+=pour*(.7*k[:,0]+.3*k[:,1])[:,None]*self.pan(BOWL[0])
            y+=(.35*np.sqrt(r['friction'])*k[:,1]+.018*np.sqrt(r['waste_hit'])*k[:,2])[:,None]*self.pan(r['pose'][4,0])
            y+=(.027*abs(r['v'][5,1])*k[:,2]+.002*(abs(r['w'][7,0])+abs(r['w'][6,0]))*k[:,3])[:,None]*self.pan(-.115)
        pcm=np.rint(32767*np.tanh(self.tail[:2400])).astype('<i2')
        self.tail[:-2400]=self.tail[2400:];self.tail[-2400:]=0
        self.wav.writeframesraw(pcm.tobytes());return pcm
    def close(self):self.wav.close()
MAIN=((-1.04,-1.78,1.84),(-.51,.045,.704),16.8)
VIEWS={'room':((-.95,-2.84,1.93),(-.22,.15,.918),11.8),
    'pot':((-.921,.147,1.542),(-.885,.241,.992),24.7),
    'side':((-1.25,-.82,1.44),(-.69,.135,1.02),18.),
    'close':((-.109,-.26,1.32),(-.091,.113,.927),24.),
    'pour':((-1.67,.293,1.334),(-1.206,.068,1.099),19.0),
    'pour_side':((-1.575,-.27,1.225),(-1.210,.077,1.085),20.5),
    'scrape':((-.76,-.415,1.55),(-.49,.18,1.09),19.8),
    'rack':((-.441,-.82,.764),(-.115,-.214,.32),17.8),
    'under':((-.115,.097,.21),(-.115,.38,.23),9.6),
    'inside':((.15,.081,.503),(-.075,.215,.247),8.45),
    'door':((-.45,-1.29,.67),(-.115,.081,.351),16.8),
    'drain':((.383,-.32,1.451),(.59,.26,1.),18.),
    'waste':((-.509,.029,1.426),(-.52,.14,.94),24.),
    'carry':((-.728,-1.32,1.101),(-.226,-.179,.74),14.9)}
