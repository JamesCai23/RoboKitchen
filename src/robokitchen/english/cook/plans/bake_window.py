"""Published baking windows for the eighteen other ovens.

The evaluator has a minimum for a qualifying heated stage. The positive
controller should aim inside the recipe interval and recover the drop from
opening the door. Fixed durations are stated targets, not inferred ranges.
"""
from .oven_stage import LOADS

# Reference step, low and high minutes at the published setpoint.
WINDOW={
    '01C3':(6,35,45),'03C1':(9,25,30),'03C5':(8,35,40),
    '04C1':(6,20,25),'04C2':(4,50,50),
    '05C1':(5,25,25),'05C4':(19,30,30),'06C2':(10,15,20),
    '06C4':(11,30,35),'06C5':(2,30,35),'07C5':(4,50,60),
    '08C2':(4,35,40),'08C5':(5,80,80),'09C2':(7,8,10),
    '09C5':(3,60,60),'10C2':(6,10,10),'10C5':(8,20,20),
}
NOTES={
    '04C2':'Check from 30 to 40 min. A clean skewer determines the actual finish.',
    '04C5':'Separate 20 min potato roast and 7 to 8 min grill. An assembled tray cannot establish both stages.',
    '05C4':'Final medium branch only. Initial beef roast and cooling are separate.',
    '06C4':'Requires a water bath, chilling and torching in addition to the bake.',
    '07C5':'Halfway basting remains a distinct action.',
    '08C5':'80 min is the combined hour and twenty minutes. Rest is additional.',
    '09C5':'Cooling in the powered-off oven is additional.',
}


def goal(key):
    """Lower bound for the continuous loaded interval, without editing scoring."""
    if key not in WINDOW:
        return LOADS[key].dwell+1.
    _,low,high=WINDOW[key]
    return max(LOADS[key].dwell+1.,low*60.+(15. if low<high else 0.))
