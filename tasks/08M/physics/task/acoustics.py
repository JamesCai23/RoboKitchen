"""08M acoustic propagation. One fixed island stereo pair and a causal tail.
Distances, frequencies and gains are estimates, without reference recordings.
"""
from math import pi,sqrt
import numpy as np
from scipy.signal import butter,sosfilt
FS=48000
N=1200
# Pressure calibration of the event sources. For a compact radiator
# at 1 m, integral(p^2 dt) = work * efficiency * rho_air*c / (4 pi).
# The same coupling estimate is used for impacts and sliding. There is
# no per-block loudness correction or transfer-stage gain.
WORK_TO_ENERGY=FS*1.2*343.*1.e-6/(4.*pi*.30**2)
SIGMA=.072
# Observer faces toward -y. World positive x lies to the observer's left.
EARS=((.522,-.750,1.483),(.348,-.750,1.483))
VALVE=(.756,-1.78,1.061)
NOZZLE=(.859,-1.506,1.136)
# Same nozzle and handle offsets, with the scullery rotated -90 degrees.
WINDOW_NOZZLE=(-1.440,-.772,1.136)
WINDOW_VALVE=(-1.714,-.669,1.061)

class Sound:
    def __init__(self):
        self.gen=np.random.default_rng(8064)
        self.next=1
        self.delay=np.zeros((N+4800,2))
        self.sources={}
        for name,(lo,hi) in {'tap':(860,8300),'seat':(285,2760)}.items():
            self.sources[name]=(butter(2,(lo,hi),btype='bandpass',fs=FS,output='sos'),np.zeros((2,2)),0.)
        self.window_gen=np.random.default_rng(8065)
        for key in ('tap','seat'):
            filt,zi,last=self.sources[key]
            self.sources[key+'_b']=(filt,np.zeros_like(zi),last)
        self.window_omega=0.
        self.relax=np.exp(-np.arange(N)/82.)
        self.omega=0.
        self.position={}
        self.t=np.arange(2400)/FS
        self.valve_ring=self.resonance(2410,.009)+.54*self.resonance(1335,.016)
        # Minnaert radii in m. Each bubble's frequency follows the
        # incident speed, predicted entrained volume and headspace.
        self.bubble_radius=np.geomspace(.00044,.0057,96)
        f=3.285/self.bubble_radius[:,None]
        t=np.arange(1360)[None,:]/FS
        self.pop=self.unit(np.sin(2*pi*f*t*(1.+2.6*t))*np.exp(-t*(168.+f*.061)))
        # A band-limited compression and relaxation pulse for a single
        # collision. The width comes from length divided by crossing speed.
        self.widths=np.geomspace(1.8,136.,96)
        u=np.arange(1224)[None,:]/self.widths[:,None]-4.5
        self.pulse=self.unit((1.-u*u)*np.exp(-.5*u*u))
        # Static asperities in the direction of the worktop grain. The
        # two pressure patches follow the leading and trailing halves of
        # the real cloth. Revisiting a position revisits the same heights.
        grains=np.random.default_rng(8039)
        self.track=[]
        self.density=4950.
        # Two more pressure tracks span the scullery's x range. Draw them
        # after the island tracks so island roughness remains unchanged.
        for x_origin in (0.,0.,-1.824,-1.824):
            pos=-.22+grains.exponential(1./self.density,7400).cumsum()
            width=np.exp(grains.normal(np.log(.000046),.72,len(pos))).clip(.000010,.00024)
            knots=np.arange(-.24,1.8,.006)
            bundle=np.interp(pos,knots,grains.lognormal(-.09,.33,len(knots)))
            height=grains.normal(size=len(pos))*bundle
            self.track.append((pos+x_origin,width,height))
        self.touch={'jug':self.resonance(1128,.011)+.41*self.resonance(2151,.015),
                    'cup':self.resonance(1367,.012)+.49*self.resonance(2521,.014)}
    def resonance(self,f,decay):
        return np.sin(2*pi*f*self.t)*np.exp(-self.t/decay)
    @staticmethod
    def unit(a):
        return a/np.maximum(1.e-16,np.linalg.norm(a,axis=-1,keepdims=True))
    def push(self,a,at,scale,samples):
        j=np.searchsorted(self.widths,samples).clip(0,len(self.widths)-1)
        a[at:at+1224]+=scale*self.pulse[j]
    def radiate(self,a,xyz,onset=0):
        # Two ears, three physical paths to each. With each new source
        # block add only future samples. Previous propagation tails stay put.
        x,y,z=xyz
        for side,(u,v,w) in enumerate(EARS):
            d2=(x-u)**2+(y-v)**2
            direct=sqrt(d2+(z-w)**2)
            counter=sqrt(d2+(2*.914-z-w)**2)
            back=sqrt((x-u)**2+(2*(-2.08)-y-v)**2+(z-w)**2)
            for dist,gain in ((direct,1.),(counter,-.218),(back,.155)):
                offset=int(dist*(FS/343.)+.5)+onset
                self.delay[offset:offset+len(a),side]+=a*(gain/max(.3,dist))
    def continuous(self,key,amp,xyz,modulation=None):
        sos,zi,last=self.sources[key]
        if not (last or amp):return
        if amp:self.position[key]=xyz
        else:xyz=self.position[key]
        white=(self.window_gen if key.endswith('_b') else self.gen).standard_normal(N)
        y,z=sosfilt(sos,white,zi=zi)
        self.sources[key]=(sos,z,amp)
        y*=amp+(last-amp)*self.relax
        if modulation is not None:y*=modulation
        self.radiate(y,xyz)
    def impact(self,parcel,arrival):
        body,_,vol,speed,ml=parcel
        substep,pos,_,_=arrival
        energy=.5*.001*ml*speed**2
        if energy<=0.:return
        r=.042 if body=='jug' else .037 if body=='cup' else .054 if body=='a' else .060
        height=.092 if body=='jug' else .097 if body=='cup' else .081 if body=='a' else .090
        water=vol*1.e-6/(pi*r*r)
        jet=sqrt(ml*1.e-6/(pi*.025*max(.01,speed)))
        weber=2000.*jet*speed**2/SIGMA
        immersion=1.-np.exp(-water/(2.*jet))
        void_fraction=.069*immersion*weber/(56.+weber)
        gas=ml*1.e-6*void_fraction
        typical=min(.0028,.53*jet)
        n=min(20,max(1,int(self.gen.poisson(gas/(4*pi/3.*max(typical,.00044)**3)))))
        fractions=self.gen.lognormal(0.,1.06,n)
        fractions/=fractions.sum()
        sizes=(gas*fractions*(3./(4*pi)))**(1./3.)
        bins=np.searchsorted(self.bubble_radius,sizes).clip(0,len(self.pop)-1)
        # A transport parcel represents 25 ms of inflow. Individual
        # cavities form over that period after its actual first arrival.
        starts=self.gen.integers(0,N,n)
        gas_share=.67*immersion*weber/(56.+weber)
        scale=sqrt(energy*WORK_TO_ENERGY)
        a=np.zeros(N+2400)
        for start,j,share in zip(starts,bins,fractions):
            a[start:start+1360]+=sqrt(gas_share*share)*self.pop[j]
        # Short pressure fluctuations scale with the incident jet and
        # with aerodynamic cavity depth. There is no steady hiss source.
        hz=343./(4.*max(.028,height-.006-water+.61*r))
        response=self.unit(self.resonance(hz,3.6/(pi*hz)))
        k=max(3,int(sqrt(weber)*.54))
        instants=self.gen.integers(0,N,k)
        width=self.gen.lognormal(-2.45,.73,k)*FS*jet/speed
        polarity=self.gen.choice((-1.,1.),k)
        for i,w,sign in zip(instants,width,polarity):
            self.push(a,i,sign*sqrt((.90-gas_share)/k),w)
        for start in starts[:2]:
            a[start:start+2400]+=sqrt(.10/min(2,n))*response
        self.radiate(scale*a,pos,round(N*substep))
    def lip_release(self,parcel):
        _,pos,ml,head,speed=parcel
        if ml<=0. or speed<=0.:return
        # Small capillary fluctuations at a real wetted glass edge.
        count=1+int(self.gen.poisson(sqrt(ml)))
        amplitude=sqrt(WORK_TO_ENERGY*.5*.001*ml*speed**2/count)
        widths=self.gen.lognormal(np.log(.000082),.61,count)
        a=np.zeros(N+1224)
        for i,w in zip(self.gen.integers(0,N,count),widths):
            self.push(a,i,amplitude,FS*min(w,.5*head)/speed)
        self.radiate(a,pos)
    def stone(self,packet,arrival):
        _,_,_,speed,ml=packet
        substep,pos,_,_,previous_ml=arrival
        r=(ml*1.e-6*3./(4*pi))**(1./3.)
        a=np.zeros(1360)
        # Spread and capillary recoil on stone. A dry arrival cannot
        # trap the same air pocket as a drop coalescing with a wet bead.
        contact=FS*r/max(speed,.01)
        wet=previous_ml/(ml+previous_ml)
        air=.32*wet
        self.push(a,0,sqrt(.68*(1.-air)),contact*.081)
        self.push(a,min(128,round(contact*.48)),-sqrt(.32*(1.-air)),contact*.234)
        if wet:
            j=min(len(self.pop)-1,np.searchsorted(self.bubble_radius,(.23+.48*wet)*r))
            a+=sqrt(air)*self.pop[j]
        self.radiate(sqrt(.5*.001*ml*speed**2*WORK_TO_ENERGY)*a,pos,round(N*substep))
    def fabric(self,where):
        s=where['rubbing']
        if not s or s['work_J']<=0.:return
        x0=s['previous_m'][0]
        x1,y1,_=where['cloth']
        dx=x1-x0
        if abs(dx)<1.e-7:return
        speed=abs(dx)/.025
        pressure=min(.98,max(-.98,s['pressure_m'][0]/.0415))
        for j,sign in enumerate((-1.,1.)):
            pos,w,h=self.track[j+2 if -1.824<=x1<=-1.230 else j]
            edge=.030*sign
            left,right=np.searchsorted(pos,[min(x0,x1)+edge,max(x0,x1)+edge])
            if left==right:continue
            # Actual spatial crossings set every impulse onset, including
            # speed changes between solver substeps. Water loading lowers
            # the yarn resonance and spreads each microcontact in time.
            ix=slice(left,right)
            at=np.floor((pos[ix]-x0-edge)*N/dx).astype(int).clip(0,N-1)
            sat=1.-np.exp(-s['half_ml'][j]/.64)
            widths=FS*w[ix]*(1.+1.9*sat)/speed
            bins=np.searchsorted(self.widths,widths).clip(0,len(self.widths)-1)
            fraction=.5*(1.+sign*pressure)
            work=s['work_J']*fraction/max(1.,self.density*abs(dx))
            a=np.zeros(N+1224)
            for i,b,r in zip(at,bins,h[ix]):
                a[i:i+1224]+=r*self.pulse[b]
            self.radiate(a*sqrt(WORK_TO_ENERGY*work),(.5*(x0+x1)+edge,y1+s['pressure_m'][1],.914))
    def step(self,event,where):
        q,hit,pour,splash,friction,turn,hard,pan=event
        pressure=abs(turn-self.omega)
        self.omega=turn
        self.continuous('tap',.021*q/101,NOZZLE)
        self.continuous('seat',.0022*min(10,abs(turn)),VALVE)
        if pressure>.12:self.radiate(self.valve_ring*min(.064,.0031*pressure),VALVE)
        qb,wb=where.get('window_valve',(0.,0.))
        delta=abs(wb-self.window_omega)
        self.window_omega=wb
        self.continuous('tap_b',.021*qb/101,WINDOW_NOZZLE)
        self.continuous('seat_b',.0022*min(10,abs(wb)),WINDOW_VALVE)
        if delta>.12:self.radiate(self.valve_ring*min(.064,.0031*delta),WINDOW_VALVE)
        assert len(where['caught'])==len(where['arrivals']) and len(where['drops'])==len(where['stone_arrivals'])
        for x,at in zip(where['caught'],where['arrivals']):self.impact(x,at)
        for x in where['weir']:self.lip_release(x)
        self.fabric(where)
        for x,at in zip(where['drops'],where['stone_arrivals']):self.stone(x,at)
        for body,pos,excess in where['touch']:
            self.radiate(self.touch[body]*min(.068,38.*excess),pos)
        result=self.delay[:N].copy()
        self.delay[:-N]=self.delay[N:]
        self.delay[-N:]=0.
        return result
    def emit(self,events,tick,sources):
        assert tick==self.next and len(events)==len(sources)==2
        self.next+=1
        a=[self.step(e,s) for e,s in zip(events,sources)]
        pcm=np.rint(np.tanh(np.concatenate(a))*32765).astype('<i2')
        return pcm.tobytes(),[2400*(tick-1),int(np.max(np.abs(pcm))),float(np.sqrt(np.mean(pcm.astype(float)**2)))]
