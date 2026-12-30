"""Terminal spinner checks use the water present in this batch."""
from .registry import check
from .physical import missed
from math import isfinite
class Spinner:
    def __init__(self, initial, stage):
        self.drain=self._volume(initial,'drained_ml')
        self.begins=[None,None]
        self.band={k:v for k,v in stage["limits"].items() if k!="drained_ml"}
    @staticmethod
    def _volume(v,k):
        x=v[k]
        check(type(x) in (int,float) and isfinite(x) and x>=0,"invalid spinner "+k)
        return x
    def observe(self,v,spans):
        water=self._volume(v,"outer_pool_ml")
        out=self._volume(v,"drained_ml")
        check(out+1e-8>=self.drain,"drain reading decreased")
        if "first" not in spans and self.begins[0] is None and v["basket_count"]>0:
            self.begins[0]=self.drain
        if "drain" in spans and "second" not in spans and self.begins[1] is None and v["basket_count"]>0:
            self.begins[1]=self.drain
        self.drain=out
        self.empty=water==0
        self.off_and_clear=v["basket_count"]==0 and not missed(v,self.band)
    def drained(self,batch):
        start=self.begins[batch]
        return (start is not None and self.off_and_clear
                and (self.empty or self.drain>start))
