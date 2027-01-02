# All intervals are half-open. No physical steps are skipped between cuts.
# The targeted run records continuous rinse and wrong routing intervals.
# Physics, material transport and microphones run from the actual reset.

class Stereo:
    """200 frames per contact solve. Pressure noise, contact impulse, resonance and stereo propagation."""
    def __init__(self):
        self.rng=np.random.default_rng(70317)
        self.memory=np.zeros((2,2))
        self.water=0.;self.noise=0.
        self.clock=np.arange(200)/48000
    def emit(self,sub):
        samples=[]
        for flow,splash,drain,work,shock,move,x in sub:
            t=self.clock
            white=self.rng.standard_normal((3,200))
            fluid=(flow*.00028+splash*.045+drain*.014)
            self.water=.83*self.water+.17*fluid
            w,st=lfilter([.63,-.48],[1,-.62],white[0],zi=[self.noise])
            self.noise=st[0]
            wet=self.water*w
            air=white[1]*.0018*min(2,np.sqrt(move*7))
            scrape=white[2]*.077*np.sqrt(work)
            pan=float(np.clip((x-.69)*1.36,-.83,.83))
            excitation=np.zeros(200);excitation[0]=min(.13,shock*.95+work*.045)
            channels=[]
            for side in [-1,1]:
                amp=np.sqrt((1+side*pan)*.5)
                freq=950 if work else 493
                click,state=lfilter([1],[1,-1.986*np.cos(TAU*freq/48000),.98607],excitation,zi=self.memory[(side+1)//2])
                self.memory[(side+1)//2]=state
                channels.append(.79*wet+white[1]*self.water*side*.16+amp*(scrape+air+.23*click))
            samples.append(np.stack(channels,axis=1))
        return (np.tanh(np.concatenate(samples))*32766).astype('<i2')
