"""Native RGB, calibrated thermal and continuous contact/flow audio."""
import numpy as np
from pxr import UsdGeom,Gf,Sdf
from .scene import *
VIEWS={'service':((.87,-1.00,2.04),(.84,-1.85,1.014),20.6),'pot':((.72,-1.48,1.65),(.71,-1.82,1.009),27.5),'rinse':((.27,-1.35,1.54),(.18,-1.81,.958),26.),'oblique':((1.30,-1.03,1.58),(.84,-1.86,1.00),22.)}
for j,name in enumerate('abc'):
    x,y,z=BOWLS[j]
    VIEWS['bowl_'+name]=((x+.062,y+.188,z+.305),(x,y,z+.034),24.5)
VIEWS['portions']=((1.12,-1.37,1.70),(1.089,-1.768,.969),21.3)
VIEWS['rest']=((.78,-1.91,1.325),(.70,-2.14,1.003),24.)
LISTENER=np.array([.87,-1.00,1.54])
RIGHT=np.array([-.99938,.03527,0.])
EARS=LISTENER+np.array([-.088,.088])[:,None]*RIGHT
SOUND_SPEED=343.

class Sound:
    def __init__(self):
        self.rng=np.random.default_rng(SEED+1)
        self.tail=np.zeros((7200,2))
        self.previous={}
        self.previous_jet_Ns=0.
        t=np.arange(3600)/48000
        modes={'pot':[(702,1.,54),(1987,.39,87),(2810,.24,122)],
               'bowl':[(1060,1.,41),(2510,.43,70),(4350,.16,110)],
               'rest':[(472,1.,92),(1144,.33,116),(1710,.19,144)],
               'wet steel':[(910,1.,105),(2130,.41,170),(3890,.19,240)],
               'soft':[(330,.23,180),(840,.13,230)]}
        self.rings={name:sum(gain*np.sin(2*np.pi*frequency*t)*np.exp(-damping*t)
                             for frequency,gain,damping in parts) for name,parts in modes.items()}
        self.bowls={PATHS[n] for n in 'abc'}
    def emit(self,mono,start,position):
        distance=np.linalg.norm(EARS-position,axis=1)
        delay=np.rint(48000*distance/SOUND_SPEED).astype(int)
        gains=np.minimum(.94,.69/(distance+.12))
        for channel in (0,1):
            first=start+delay[channel]
            n=min(len(mono),len(self.tail)-first)
            if n>0:self.tail[first:first+n,channel]+=gains[channel]*mono[:n]
    def block(self,rows):
        samples=2400//len(rows)
        for j,row in enumerate(rows):
            start=j*samples
            contacts={}
            for a,b,sa,sb,pos,normal,impulse,sep in row['contacts']:
                if a!=PATHS['ladle'] and b!=PATHS['ladle']:continue
                other=b if a==PATHS['ladle'] else a
                magnitude=math.sqrt(sum(v*v for v in impulse))
                total,weighted=contacts.get(other,(0.,np.zeros(3)))
                contacts[other]=(total+magnitude,weighted+magnitude*np.asarray(pos))
            for other,(total,weighted) in contacts.items():
                onset=max(0.,total-self.previous.get(other,0.)-.0015)
                if not onset:continue
                material='pot' if other==PATHS['pot'] else 'bowl' if other in self.bowls else 'rest' if other==PATHS['rest'] else 'soft'
                self.emit(min(.48,onset*4)*self.rings[material],start,weighted/total)
            self.previous={name:pair[0] for name,pair in contacts.items()}
            jet_impulse=0.
            for position,normal_Ns,fraction in row.get('rinse_impacts',()):
                jet_impulse+=normal_Ns
                offset=start+min(samples-1,round(fraction*samples))
                hiss=self.rng.normal(size=samples+3)
                hiss=(hiss[3:]+hiss[2:-1]-hiss[1:-2]-hiss[:-3])*.5
                onset=max(0.,normal_Ns-self.previous_jet_Ns)
                self.emit(min(.12,normal_Ns*8.)*hiss,offset,position)
                if onset:self.emit(min(.15,onset*10.)*self.rings['wet steel'],offset,position)
            self.previous_jet_Ns=jet_impulse
            sources=[(row['flow_ml_s']*.00065,TIP),(row['outflow_ml_s']*.00009,row['lip_position'])]
            sources.extend((impulse*.12,pos) for pos,impulse in row['landings'])
            rubbing=min(.05,row['cloth_speed_m_s']*.085)*min(1.,row['pad_support_N']/2.)
            sources.append((rubbing,row['pose'][2][:3]))
            for gain,position in sources:
                if gain>0:
                    self.emit(min(.12,gain)*self.rng.normal(size=samples),start,position)
        pcm=np.rint(np.tanh(self.tail[:2400])*32766).astype('<i2')
        self.tail[:-2400]=self.tail[2400:];self.tail[-2400:]=0.
        return pcm.tobytes()
