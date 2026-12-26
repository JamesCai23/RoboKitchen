"""Closed-loop preparation for chicken and sweet potato curries.

Only actuator targets change. Simulated clock time, uncovered area and
material response are read from the ordinary, unedited observation stream.
"""
import math
from dataclasses import dataclass

PREHEAT={'06C1':139.,'10C3':133.}

@dataclass
class State:
    key:str
    last_t:float|None=None
    start:float|None=None
    last_evap:float|None=None
    rate:float=0.
    observed:float=0.
    longest:float=0.
    tender:bool=False

    def sample(self,r):
        t=r['time_s']
        s=r['food_signals']
        dt=t-self.last_t if self.last_t is not None else 0.
        if self.last_t is not None and not 0.<dt<=.051:
            self.start=None
        water=s['water_added_ml']
        temp=s['sauce_C']
        chicken=self.key=='06C1'
        forecast='yogurt_pan_frac' if chicken else 'spinach_pan_frac'
        ready=s['chicken_cooked_frac'] if chicken else s['sweet_potato_soft_frac']
        self.tender=ready>=(.95 if chicken else .9)
        valid=(water>=(237 if chicken else 190) and temp>=(83. if chicken else 80.)
            and s['lid_cover_frac']<=.10 and s[forecast]<=.02)
        if not valid:self.start=None
        elif self.start is None:self.start=t
        self.observed=t-self.start if self.start is not None else 0.
        self.longest=max(self.longest,self.observed)
        mass=s['evaporated_g']
        if self.last_evap is not None and 0.<dt<=.051:
            self.rate+=(-math.expm1(-dt/2.))*(max(0.,mass-self.last_evap)/dt-self.rate)
        self.last_evap=mass
        self.last_t=t
        # Back off on either high temperature or rapid evaporation. The
        # command is a pan target, not an instruction to set food temperature.
        return min(143.,max(101.,112.+.91*(92.-temp)-24.*min(.42,self.rate)))

    def done(self):
        return self.observed>=1472. and self.tender

def finish_sim(t,course,planned_end):
    state=State(course.key)
    course.simmer=state
    deadline=planned_end+420.
    image_taken=False
    while True:
        t.target=state.sample(t.row)
        if state.observed>=5. and not image_taken:
            t.capture('early_simmer')
            image_taken=True
        if t.row['t']>=planned_end and state.done():break
        if t.row['t']>=deadline:
            t.target=None
            t.capture('simmer_limit')
            break
        t.tick('simmer')
    if course.key=='06C1':
        # Retain residual heat during yogurt incorporation.
        t.target=None
