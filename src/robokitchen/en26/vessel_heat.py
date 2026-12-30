"""Keep burner state for shutdown and measure energy at each named vessel."""
import math
from .registry import check

def _number(v):
    check(type(v) in (int,float) and math.isfinite(v),'06M non-finite reading')
    return v

class VesselHeat:
    vessels=('heavy','light')

    def __init__(self,row,initial,rules,hz):
        self.hz=hz
        self.targets=[rules["final"][k+"_C"] for k in self.vessels]
        self.residual=[_number(initial[k+"_C"]) >= band[0] for k,band in zip(self.vessels,self.targets)]
        self.seen_residual=[False,False]
        self.previous=self._channels(row,initial)
        self.begin=self.previous
        self.received=[0.,0.]
        self.rate=[0.,0.]

    def _channels(self,row,values):
        readings=row["charges"]
        check(isinstance(readings,(list,tuple)) and len(readings)==2, '06M needs two thermal bodies')
        samples=[]
        for k,c in zip(self.vessels,readings):
            # These two fields retain the identity of the physical body, even
            # when the vessel is carried across burners.
            for field,unit in (('bulk','C'),('ml','ml')):
                check(abs(_number(c[field])-_number(values[k+"_"+unit]))<1.e-5,
                      '06M mismatched vessel channel '+k+'.'+field)
            inp=_number(c['absorbed_J'])
            loss=_number(c['loss_J'])
            check(inp>=0 and _number(c['ml'])>=0,'06M invalid charge state')
            samples.append((inp,loss))
        return samples

    def update(self,row,values):
        channels=self._channels(row,values)
        for i,((direct,loss),(last,sink),(initial,base)) in enumerate(zip(channels,self.previous,self.begin)):
            check(direct>=last,'06M cumulative heat decreased')
            # Loss is a signed integral of ambient + grate + pad transfer.
            # A negative net loss can attest to heat from an already-hot grate.
            # Cooling/reheating cycles cannot add up repeated positive increments.
            self.rate[i]=self.hz*(direct-last+max(0.,sink-loss))
            self.received[i]=max(self.received[i],direct-initial+max(0.,base-loss))
            lo,hi=self.targets[i]
            bulk=values[self.vessels[i]+"_C"]
            if self.residual[i] and lo<=bulk<=hi:
                self.seen_residual[i]=True
        self.previous=channels

    def heavy_heating(self,limits):
        return self.seen_residual[0] or self.rate[0]>=limits['heavy_W'][0]

    def energy(self,limits):
        return all(self.seen_residual[i] or self.received[i]>=limits[k+'_J'][0]
                   for i,k in enumerate(self.vessels))

    def heated(self):
        return all(residual or energy>0 for residual,energy in zip(self.seen_residual,self.received))
