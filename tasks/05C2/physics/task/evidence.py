import os, json, time, wave
from .mechanics import *
from PIL import Image
now=time.monotonic

class Microphones:
    def __init__(self):
        self.rng=np.random.default_rng(505)
        self.phi=np.zeros(6)
        self.prev=np.zeros(6)
        self.tail=np.zeros((6,32))
        self.t=np.arange(2400)/48000.
    def sample(self,s):
        # Blade rupture, collision energy, slip work, evaporation, mass flux,
        # and carrier drive power. Propagation delay across a 18 cm stereo pair.
        impact,hit,rub,steam,flow,motor=s.sfx
        if not np.isfinite(s.sfx).all() or s.sfx.min()<0:
            raise RuntimeError(('invalid acoustic drive',s.tick,s.sfx))
        amp=np.array([.46*np.sqrt(impact),.162*np.sqrt(hit),.32*np.sqrt(rub),1.92*np.sqrt(steam),.015*np.sqrt(flow),.0015*np.sqrt(motor)])
        amp=np.minimum(.27,amp)
        sources=np.array([s.p[KNIFE],s.p[:N].mean(0),s.p[SPOON],POT,s.p[CUP+s.gate[0]] if s.gate else s.p[BASKET],s.p[N:][np.argmax(norm(s.v[N:]))]])
        pan=np.clip((sources[:,1]+1.59)*1.2,-.94,.94)
        freq=np.array([1875.,345.,694.,151.,586.,112.])+np.minimum(242,s.sfx*117)
        t=self.t[None,:]
        angle=self.phi[:,None]+2*np.pi*freq[:,None]*t
        self.phi=(self.phi+2*np.pi*freq*.05)%(2*np.pi)
        env=self.prev[:,None]*np.exp(-t*135)+amp[:,None]*(1-np.exp(-t*286))
        env[:2]*=np.exp(-t*52)
        self.prev=env[:,-1]
        noise=self.rng.standard_normal((6,2400))
        rough=(noise+np.roll(noise,1,1)+np.roll(noise,2,1))*.374
        sound=(rough+.48*np.sin(angle)+.14*np.sin(angle*2))*env
        history=np.hstack((self.tail,sound))
        self.tail=sound[:,-32:]
        channels=[]
        for side in [-1,1]:
            delay=np.round(13*(1-side*pan)).astype(int)
            stream=history[np.arange(6)[:,None],np.arange(32,2432)[None,:]-delay[:,None]]
            channels.append((stream*np.sqrt(.5+side*pan[:,None]*.45)).sum(0))
        return (np.tanh(np.array(channels).T)*32760.).astype('<i2')

def telemetry(s):
    i,j=np.where(np.triu(s.contacts)>0)
    return dict(tick=s.tick,t=now(),phase=s.phase,time_mat=s.clock,rate=s.rate,boil=s.boil,
        input_J=s.heat,power_W=s.power,water_C=s.pan,bath_g=s.bath,evaporated_g=s.evaporated,runoff_g=s.drain,
        water_line=s.level,immersion=s.immersion,wet_g=s.wet,uptake_g=s.uptake,skin=s.skin,core=s.core,soft=s.soft,
        tool=s.mode,gate=s.gate,flux=s.flux,cut=s.cut,knife_N=getattr(s,'lastKnife',None),depth=s.pen,work=s.fracture,
        p=s.p,v=s.v,orientation=s.angle,net_N=s.force,fixture_N=s.load,gripped=s.hold,reaction_N=-s.load,external_J=s.totalwork,
        support=s.lastsupport,pairs=np.column_stack([i,j,s.contacts[i,j]]),shear_W=getattr(s,'shear',None),
        carried=s.carry,tilt=s.tilt,damage=s.crush,fold_J=s.fold,left_g=s.left,jug_g=s.jug,
        airborne=[(x,v,w) for x,v,w,k in s.air],landed_g=s.landed,pool_g=s.pool,emulsion=s.emulsion,sound=s.sfx)
