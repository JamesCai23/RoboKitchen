"""Serve-order evidence from measured ladle volume, actual bowl gains and vegetable IDs."""
from .registry import check
from math import isfinite
from collections import Counter

def _volume(v,name):
    x=v[name]
    check(type(x) in (int,float) and isfinite(x) and x>=0,"missing or negative "+name)
    return x

class Ladling:
    def __init__(self,threshold=5):
        self.threshold=threshold
        self.opened=None
        self.recipients=[]
        self.repeats=self.early=0
        self.wash_baseline=0.
        self.last_transfer=None
        self.last_tick=-1
        self.ready_now=False
        self.returned=[]
        self.awaiting=[]
        self.last_wash=0.
    def observe(self,tick,values,items):
        check(tick==self.last_tick+1,"gap in ladle observations")
        self.last_tick=tick
        bowls={b:_volume(values,b+"_ml") for b in "abc"}
        contents=_volume(values,"ladle_ml")
        if not tick:
            self.initial_ids=frozenset(items)
            check(len(self.initial_ids)==24,"missing reset vegetable IDs")
            # No cleaning can precede service, and reset does not require
            # a hose flow channel. Once motion starts it is mandatory.
            if "wash_ml" in values:self.last_wash=_volume(values,"wash_ml")
            return False
        washed=_volume(values,"wash_ml")
        check(washed>=self.last_wash,"non-monotone wash")
        self.last_wash=washed
        check(frozenset(items)==self.initial_ids,"missing vegetable IDs")
        zones={i:q["zone"] for i,q in items.items()}
        check(all(z in ('pot','ladle','-','bowl_a','bowl_b','bowl_c') for z in zones.values()),
              "unknown vegetable location")
        placed=Counter((items[i]["kind"],z)for i,z in zones.items())
        self.ready_now=all(placed[veg,"bowl_"+b]==4 for veg in ("carrot","potato") for b in "abc")
        if self.opened is None and contents>=self.threshold:
            self.landed={b:set() for b in "abc"}
            self.opened=tick
            self.origin=bowls
            self.touches={}
            self.cargo=set()
        arrivals=[]
        if self.opened is not None:
            self.cargo.update(i for i,z in zones.items() if z=="ladle")
            for i in self.cargo:
                if zones[i].startswith("bowl_"):
                    self.landed[zones[i][-1]].add(i)
            for b in "abc":
                gain=bowls[b]-self.origin[b]
                if b not in self.touches and gain>=self.threshold:
                    arrivals.append(b)
            # The actual order can't be reconstructed if two receiving bowls
            # first cross the volume threshold in the same 20 Hz interval.
            check(len(arrivals)<2,"simultaneous unresolved soup transfer")
            for b in arrivals:
                self.touches[b]=tick
                self.repeats+=int(bool(self.recipients and self.recipients[-1]["bowl"]==b))
                event=dict(begin=self.opened,first_receipt=tick,bowl=b,cargo=sorted(self.cargo),
                           balanced_at_receipt=self.ready_now,received_ml=bowls[b]-self.origin[b])
                self.recipients.append(event)
                self.last_transfer=tick
                self.wash_baseline=washed
            if contents<self.threshold:
                for q in self.recipients[-len(self.touches):] if self.touches else ():
                    q.update(end=tick,net_increase_ml=bowls[q['bowl']]-self.origin[q['bowl']])
                    if not q["balanced_at_receipt"]:
                        q["landed_ids"]=sorted(self.landed[q["bowl"]])
                        if not q["landed_ids"]:
                            self.awaiting.append((q,set(self.cargo)))
                if not self.touches:self.returned.append([self.opened,tick])
                self.opened=None
        # Vegetable pieces can leave the ladle after the liquid. An undelivered
        # piece that goes back to the pot is no evidence of serving solids.
        pending=[]
        for q,candidates in self.awaiting:
            target="bowl_"+q["bowl"]
            landed=sorted(i for i in candidates if zones[i]==target)
            if landed:
                q.update(landed_ids=landed,arrival_tick=tick)
                continue
            candidates={i for i in candidates if zones[i] in ("ladle","-")}
            if not candidates or self.opened is not None:
                self.early+=1
            else:
                pending.append((q,candidates))
        self.awaiting=pending
        if pending:self.ready_now=False
        return bool(arrivals)
