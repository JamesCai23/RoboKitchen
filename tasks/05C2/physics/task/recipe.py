from .mechanics import *
import time

class Salad(Mechanics):
    def __init__(self,negative=False,scale=120):
        super().__init__()
        self.negative=negative
        self.scale=scale
        self.core=np.full(N,19.)
        self.skin=self.core.copy()
        self.soft=np.zeros(N)
        self.immersion=np.zeros(N)
        self.fold=np.zeros(N)
        self.sfx=np.zeros(6)
        self.wet=np.zeros(N)
        self.uptake=np.zeros(N)
        self.drain=0.
        self.evaporated=0.
        self.boil=0.
        self.power=0.
        self.pan=19.
        self.bath=1200.
        self.clock=0.
        self.heat=0.
        self.emulsion=0.
        self.left=np.array([GRAM[x] for x in CUPS[:-1]])
        self.jug=np.zeros(2)
        self.landed=np.zeros((N,7))
        self.pool=np.zeros(7)
        self.air=[]
        self.rate=1
        self.gate=None
        self.tick=0
        self.start=time.monotonic()
        self.log=[]
        self.edgeWater=None
        self.flux=0.
        self.level=POT[2]+.020
        self.trace={}
        self.release0=None
        self.plate_before=None
        self.hotcut=None
        self.contacts=np.zeros((N,N))
        self.mixing=False
    def thermal(self):
        # Two finite volumes per node. Include uptake, bath boil-off and cooling
        # by convection/evaporation. Bath + 510 g steel heat capacity in J/K.
        mass=self.mass[:N]*1000
        area=2*np.pi*(self.rad/.794)**2
        dt=self.rate*.05
        steps=math.ceil(dt/.5)
        t=dt/steps
        for _ in range(steps):
            self.clock+=t
            self.heat+=self.power*t
            self.level=POT[2]+(self.bath+self.immersion.dot(mass)/1.08)*1e-6/(np.pi*.134**2)
            self.immersion[:]=np.clip((self.level-self.p[:N,2]+self.axes[:,2])/(2*self.axes[:,2]),0,1)
            self.immersion*=norm(self.p[:N,:2]-POT[:2])<.14
            air=1-self.immersion
            water=area*398*self.immersion*(self.pan-self.skin)
            convection=area*air*28*(self.skin-19)
            conduction=area*.55/(.009*self.rad/.018)*(self.skin-self.core)
            absorb=self.immersion*np.clip((self.skin-54)/43,0,1)*np.maximum(0,mass*.021-self.uptake)/526
            self.uptake+=absorb*t
            self.bath-=absorb.sum()*t
            # Film from immersion, runoff into pan and latent heat on drying.
            load=np.maximum(0,.43*self.immersion-self.wet)*min(1,4*t)
            drop=np.maximum(0,self.wet-.082)*air*min(1,3.4*t)
            self.drain+=drop.sum()
            vapor=np.minimum(self.wet,np.maximum(0,self.skin-19)*air*.000044*t)
            self.evaporated+=vapor.sum()
            self.wet+=load-drop-vapor
            self.bath+=drop.sum()-load.sum()
            self.skin+=((water-convection-conduction)*t-vapor*2260)/((mass+self.uptake)*3.6*.34)
            self.core+=conduction*t/((mass+self.uptake)*3.6*.66)
            self.soft+=np.maximum(0,1-self.soft)*np.clip((self.core-66)/29,0,1)**2*t/370
            C=self.bath*4.18+255
            energy=(self.power*.73-2.6*(self.pan-19)-water.sum())*t
            self.pan+=energy/C
            evap=max(0,(self.pan-100)*C/2260)
            self.pan=min(self.pan,100.)
            self.bath-=evap
            self.evaporated+=evap
            if self.power and self.pan>=99.96:
                self.boil+=t
            self.sfx[3]+=evap/self.rate
            self.sfx[4]+=drop.sum()
    def flow(self):
        # Pressure from a bottom gate and gravity flight from measured cup position.
        self.flux=0.
        if self.gate is not None:
            k,rate,keep=self.gate
            origin=self.p[CUP+k]
            weights=np.zeros(7)
            if k==7:
                weights[4:6]=self.jug*min(1,max(0,min(rate*.05,self.jug.sum()-keep))/max(1e-9,self.jug.sum()))
                self.jug-=weights[4:6]
            else:
                weights[k]=min(rate*.05,max(0,self.left[k]-keep))
                self.left[k]-=weights[k]
            self.flux=weights.sum()/.05
            if self.flux:
                for _ in range(5):
                    vel=self.v[CUP+k].copy()+self.rng.normal(0,[.064,.064,0])-[0,0,.32]
                    self.air.append([origin.copy()+self.rng.normal(0,[.005,.005,0]),vel,weights/5,k])
        if self.mixing:
            stir=self.p[STIR]-self.p[JUG]
            H=self.jug.sum()*.000001/(math.pi*.031**2)
            if norm(stir[:2])<.03 and .002<stir[2]<H+.008 and min(self.jug)>.1:
                stress=.69*norm(self.v[STIR]-self.v[JUG])
                self.emulsion+=(1-self.emulsion)*stress*.72
                self.sfx[2]+=stress*.005
        self.emulsion*=.99974
        flying=[]
        for x,vel,w,k in self.air:
            arrived=False
            for _ in range(6):
                vel[2]-=G/120
                x+=vel/120
                if k in (4,5) and norm(x-self.p[JUG])<.051 and x[2]<self.p[JUG,2]+.034:
                    self.jug+=w[4:6]
                    arrived=True
                if not arrived:
                    gap=norm(self.p[:N]-x)-self.rad-.002
                    i=np.argmin(gap)
                    if gap[i]<0:
                        self.landed[i]+=w
                        arrived=True
                    elif x[2]<.92:
                        self.pool+=w
                        arrived=True
                if arrived:
                    self.sfx[4]+=w.sum()*abs(vel[2])
                    break
            if not arrived:flying.append([x,vel,w,k])
        self.air=flying
        if self.mode=='fold':
            # Local transfer by slip and neighbour exchange. A high-temperature
            # broken starch network sheds dressing. Free liquid can be picked back up.
            active=self.inside(MIX,.137)
            opportunity=norm(self.p[:N,None]-self.p[None,:N])<.053
            mixing=np.minimum(1.,self.contacts*1.25+.16*opportunity)*active[:,None]*active[None,:]
            mixing*=np.minimum(.092,.006+.055*(self.shear[:,None]+self.shear[None,:])+.1*norm(self.v[:N])[:,None])
            mixing=(mixing+mixing.T)*.5
            mixing/=max(1.,mixing.sum(0).max()*1.3)
            self.landed+=mixing@self.landed-mixing.sum(0)[:,None]*self.landed
            bind=np.clip(1-(self.skin-32)/50,.055,1)*(1-self.crush)
            capacity=(self.rad/.018)**2*(2.65+1.68*self.emulsion)*bind
            dressing=self.landed[:,3:6].sum(1)
            loss=self.landed[:,3:6]*np.maximum(0,1-capacity/np.maximum(dressing,.00001))[:,None]*.18*active[:,None]
            self.landed[:,3:6]-=loss
            self.pool[3:6]+=loss.sum(0)
            take=(np.maximum(0,capacity-dressing)*active*(.025+self.shear)).clip(0,.25)
            pick=take[:,None]*self.pool[None,3:6]/max(take.sum(),self.pool[3:6].sum(),.001)
            self.landed[:,3:6]+=pick
            self.pool[3:6]-=pick.sum(0)
            # Sticky chopped solids also picked up from the bottom.
            a=active*np.minimum(.15,self.shear*.3)
            a/=max(1.,a.sum())
            for k in [0,1,2,6]:
                gain=a*self.pool[k]
                self.landed[:,k]+=gain
                self.pool[k]-=gain.sum()
    def advance(self):
        self.sfx.fill(0)
        self.contacts.fill(0)
        for _ in range(12):
            self.step()
            self.contacts=np.maximum(self.contact,self.contacts)
        self.thermal()
        self.flow()
        self.sfx[5]=np.sum(norm(self.v[N:])*norm(self.load[N:]))
        self.tick+=1
        if not np.isfinite(self.p).all() or np.max(abs(self.p))>4:
            raise RuntimeError(('escaped body',self.phase,self.tick,self.p.tolist()))
