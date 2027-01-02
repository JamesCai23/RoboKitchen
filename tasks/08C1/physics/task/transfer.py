"""Local basket contacts, opening and unsupported flight until measured landing."""
import numpy as np
from . import support
from .anatomy import envelope
G=9.81
# Mouth half-width and depth. The draining spoon handles ONE egg.
heads={'skimmer':(.0245,.0245),'lifter':(.074,.026),'splitter':(.030,.030),
       'server':(.049,.049),'flake_spade':(.036,.026),'peeler':(.024,.024),
       'pincers':(.019,.019),'lidclamp':(.033,.009)}

class Transfer:
    def payload_g(self,n):
        return self.grams[n]+sum(self.bin.get(n,{}).values())
