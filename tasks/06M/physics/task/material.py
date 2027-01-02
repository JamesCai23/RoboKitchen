"""Conservative lumped thermal regions and linear first slosh mode (SI, Celsius)."""
from .spec import V,DT,SEED,BLOCK
import math,numpy as np
ROOM=22.
CP=4180.
LV=2.32e6
def sat(t):
    return 610.78*math.exp(17.2694*t/(237.29+t))

class Charge:
    def __init__(self,v):
        self.v=v
        self.ml=v.ml
        self.base=self.wall=self.core=self.skin=self.tip=v.temp
        self.Cb=v.tare*v.cp*(.48 if v.jet else .59)
        self.Cw=v.tare*v.cp-self.Cb
        self.J=self.input=self.loss=self.evap=self.power=0.
        self.probe_wet=True
        self.slope=np.zeros(2)
        self.flow=np.zeros(2)
        self.ripple=0.
        self.boil=0.
        self.start=self.enthalpy
    @property
    def bulk(self):
        return .86*self.core+.14*self.skin
    @property
    def enthalpy(self):
        return (self.base-ROOM)*self.Cb+(self.wall-ROOM)*self.Cw+(self.bulk-ROOM)*self.ml*4.18
    @property
    def capacity(self):
        return self.Cb+self.Cw+4.18*self.ml
    @property
    def forecast(self):
        return ROOM+self.enthalpy/self.capacity
    def step(self,heat,grate,pad,acc,g_local,h=DT):
        v=self.v
        B,W,C,S=self.base,self.wall,self.core,self.skin
        self.J+=self.power*h
        self.input+=heat*h
        # Fluid surface response to measured specific force in the pot frame.
        depth=self.ml*.000001/v.area
        k=1.841/v.r
        om2=9.81*k*math.tanh(k*depth)
        drive=np.clip((g_local[:2]-acc[:2])/max(5.,acc[2]-g_local[2]),-.11,.11)
        self.flow+=(om2*(drive-self.slope)-2.9*self.flow)*h
        self.slope+=self.flow*h
        self.ripple=min(.00035,.002*float(np.linalg.norm(self.flow))+.000014*max(B-C,0))
        self.probe_wet=depth+self.slope[1]*(v.radius-.027)>.00185
        self.tip+=((C if self.probe_wet else .55*W+.45*ROOM)-self.tip)*h/(.34 if self.probe_wet else 4.)
        # Net energy into the base from absorbed heat and current contacts.
        bw=(B-W)*(19. if v.jet else 9.)
        wet=min(1.,self.ml/12.)
        bc=(B-C)*(42.+2.4*abs(B-C)+9.*max(0,B-100))*wet
        wc=(W-C)*7.5*wet
        cs=(C-S)*(28.+6.*abs(C-S))*wet
        qb=(B-ROOM)*.37
        qw=(W-ROOM)*(.89 if v.jet else .5)
        qs=(S-ROOM)*v.area*12.*wet
        self.base+=(heat-bw-bc-qb-grate-pad)*h/self.Cb
        self.wall+=(bw-wc-qw)*h/self.Cw
        self.loss+=(qb+qw+qs+grate+pad)*h
        if self.ml<=0:self.boil=0.;return
        before=self.ml
        dm=min(.001*before,h*v.area*wet*3.8e-8*max(0.,sat(S)-.51*sat(ROOM)))
        cc=(bc+wc-cs)*h
        ss=(cs-qs)*h-dm*LV
        cap=4.18*before
        c=C+cc/(.86*cap)
        s=S+ss/(.14*cap)
        excess=(max(0.,c-100.)*.86+max(0.,s-100.)*.14)*cap
        self.core,self.skin=min(100.,c),min(100.,s)
        self.boil=excess/h
        d=min(before*.001,dm+excess/LV)
        if before<.001 and self.base>100.:
            # Last trace film takes its latent heat from the superheated metal.
            self.base-=(before*.001-d)*LV/self.Cb
            d=before*.001
        self.ml=0. if d>=before*.001 else max(0.,before-d*1000.)
        self.evap+=d
        self.loss+=d*(LV+CP*(self.bulk-ROOM))
    def fields(self):
        return dict(base=self.base,wall=self.wall,core=self.core,skin=self.skin,probe=self.tip,
                    wet=bool(self.probe_wet),bulk=self.bulk,ml=self.ml,evaporated_kg=self.evap,
                    W=self.power,J=self.J,absorbed_J=self.input,loss_J=self.loss,
                    balance_J=self.enthalpy-self.start-self.input+self.loss,
                    carryover_C=self.forecast,slosh=self.slope.tolist(),mode_rate=self.flow.tolist(),
                    boil_W=self.boil,ripple=self.ripple)

class Sound:
    """Jet turbulence and contact-excited vessel resonances, two virtual ears facing -Y."""
    def __init__(self):
        from scipy.signal import butter,sosfilt
        self.filter=sosfilt
        self.rng=np.random.default_rng(SEED)
        self.bands=[butter(2,[a,b],fs=48000,btype='bandpass',output='sos') for a,b in ((145,3800),(235,5100))]
        self.state=[np.zeros((len(b),2)) for b in self.bands]
        self.tails=np.zeros((12000,2))
        self.modes={}
        t=np.arange(12000)/48000.
        for j in range(2):
            for soft in (0,1):
                mode=sum(w*np.sin(2*np.pi*fr*t)*np.exp(-t/tau) for fr,w,tau in
                         [(118+27*j,.33,.026),(491+124*j,.32,.047),(1189+318*j,.19,.036),(2839+708*j,.12,.017)])
                if soft:mode=mode*np.exp(-t/.018)+.36*np.sin(2*np.pi*83*t)*np.exp(-t/.022)
                self.modes[j,soft]=mode
    def pan(self,x):
        p=np.clip((.252-x)*.92,-.91,.91)
        return np.sqrt([(1.-p)*.5,(1.+p)*.5])
    def pcm(self,power,hits):
        signal=self.tails[:2400].copy()
        self.tails[:-2400]=self.tails[2400:]
        self.tails[-2400:]=0.
        for j,v in enumerate(V):
            pulse=self.rng.standard_normal(2400)
            noise,self.state[j]=self.filter(self.bands[j],pulse,zi=self.state[j])
            env=np.sqrt(np.maximum(0,np.repeat(np.asarray(power)[:,j],BLOCK))/v.watts)
            signal+=(noise*env*.061)[:,None]*self.pan(v.xy[0])
            boiling=np.sqrt(np.maximum(0,np.repeat(np.asarray(power)[:,2+j],BLOCK))/1250.)
            if boiling.max()>0:signal+=(np.convolve(pulse,np.ones(21)/21,mode="same")*boiling*.18)[:,None]*self.pan(v.xy[0])
        for sub,j,x,impulse,soft in hits:
            start=BLOCK*sub
            hit=self.modes[j,int(soft)][:,None]*self.pan(x)*min(.64,impulse*4.8)
            n=2400-start
            signal[start:]+=hit[:n]
            self.tails[:len(hit)-n]+=hit[n:]
        return np.rint(np.tanh(signal)*32767).astype('<i2')
