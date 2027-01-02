"""Clearances in kitchen_09, in metres. No collision filtering of the room."""
import numpy as np
from .root import BOARD
from .material import BOWL, OIL, TOWEL

Z = np.array([0., 0., 1.])
RADIUS = dict(oil=.048, sugar=.035, soy=.025, water=.028, sesame=.030)
HOMES = dict(knife=BOARD+[0,0,.13], sticks=BOARD+[.13,-.07,.20],
             strainer=BOWL+[0,0,.012], skimmer=OIL+[0,0,.145],
             blot=TOWEL+[-.235,.084,.092])
for k,x in zip(RADIUS, [.564,.660,.734,.802,.875]):
    HOMES[k] = np.array([x,.496,.917])

# The two piers occupy |x|=.427..499, y>=.065, from worktop to hood.
# Carry out around their front ends. The lane allows for the whole cup
# (48 mm radius), tip spread, food, and tracking tolerance at each bend.
def lane(start, end):
    x0,x1 = start[0],end[0]
    if max(start[1],end[1]) < -.018:
        return
    for x in ((-.463,.463) if x1>x0 else (.463,-.463)):
        if min(x0,x1)<x<max(x0,x1):
            d = np.copysign(.118,x1-x0)
            yield np.array([x-d,-.042])
            yield np.array([x+d,-.042])

def ceiling(xy):
    # Upper cupboards start at z=1.438. Leave room for the 222 mm shafts.
    return 1.201 if abs(xy[0])>.499 else 1.275
