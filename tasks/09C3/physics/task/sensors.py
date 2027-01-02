# local start time and length in 20 Hz ticks
# One verification run. Brief windows only, with an uninterrupted
# withdrawal and the entire 27-tick unpowered dwell on the same clock.
class Audio:
 def __init__(self):
    self.rng=np.random.default_rng(903)
    self.ring=np.zeros(4,complex)
    self.t=np.arange(2400)/48000
    self.modes=[]
    for freq,damp in ((231,26),(675,45),(1291,66),(2351,92)):
        mode=-damp+2j*pi*freq
        self.modes.append((np.exp(self.t*mode),np.exp(mode*.05)))
    self.last=0.;self.phase=0
 def emit(self,s):
    rng=self.rng
    x=rng.standard_normal(2400);t=self.t
    hf=x-np.r_[self.last,x[:-1]];self.last=x[-1]
    pans=np.clip((s.acousticSteam/1.7)**.5,0,1)
    heat=(.039*hf+.013*x)*pans
    wet=s.panmass.sum()
    for i in range(min(42,rng.poisson(pans*(24 if wet<10 else 13)))):
        q=rng.uniform(.001,.045);dt=t-q
        f=rng.uniform(105,342) if wet>10 else rng.uniform(1400,6300)
        heat+=.093*pans*np.sin(2*pi*f*dt*(1+3*dt))*np.exp(-np.maximum(0,dt)*(230 if wet>10 else 1090))*(dt>=0)
    heat+=np.sqrt(max(s.watts,0)/2000)*.004*np.convolve(x,np.ones(11)/4,'same')
    I=s.A[:,23].sum();speed=np.linalg.norm(s.A[:,3:5],axis=1)
    drag=min(1,7*s.scrape);impact=min(1.,I*12+s.fall*18+s.snap*.39)
    # Continuous response of the metal, ceramic and board modes.
    tone=np.zeros(len(t))
    for j,(response,decay) in enumerate(self.modes):
        z=self.ring[j]+impact*(.09/(1+j))
        tone+=(z*response).imag;self.ring[j]=z*decay
    contact=tone+x*(.014*drag+.024*min(1.,s.snap)+.015*impact+.036*s.whisk+.012*min(1,s.fall*25))
    if s.slip_J>0:contact+=.026*hf*np.sqrt(min(1.,s.slip_J*140))
    if s.phase.startswith('drain'):contact+=.021*hf*np.clip((I+s.scrape)*14,0,1)
    motion=speed*s.m0
    if s.tool:source=s.tool[1]
    elif s.cup:source=s.cup[1]
    else:source=np.average(s.A[:,:2],axis=0,weights=motion+.00001)
    eye,basis,_=camera(s.phase if s.phase!="lift" else "release",s.tick,s.tt)
    def stereo(y,p):
        pan=np.clip(((p[:2]-eye[:2])@basis[0,:2])*2,-.94,.94)
        d=np.linalg.norm(p[:2]-eye[:2])
        return y[:,None]*np.sqrt([1-pan,1+pan])/(1+.9*d)
    self.source=[float(x) for x in source[:2]]
    self.parameters=[float(x) for x in (s.acousticSteam,wet,s.watts,I,s.scrape,s.fall,s.snap,s.whisk,s.slip_J)]
    signal=stereo(heat,W)+stereo(contact,source)
    # Only the decaying modal response remains during quiet holds.
    return np.clip(np.rint(signal*30000),-32768,32767).astype('<i2')
# Include the original events plus half a second of approach and 0.4 s of
# consequence. Leave reset and the lift/release interval at their real length.

# 55 controls total. Keep the original touch and post-contact frames;
# move three controls earlier to fit all 26 without truncation.
# One continuous clock. The original 105 physical trace first exceeded
# 0.002 g/s at fry1 control 386. Observe the onset and the next 17 controls.
# Extra even exposures (one-based), including open jaws, descent, first
# turn, first unforced control and the onset of bubbles. Never skip odds.
# Complete raised fork travel (including lift and deposit) and loaded
# cup outbound/empty return. Last odd settle tick remains in the physical log.
# Same solver and scene as 107. Observe the actual oil decant, downstream
# consequence and full withdrawal in both branches after re-routing.
# Additional inspection plan for the two new tong placements. Keep
# the existing hot-meat, decant, plating and unpowered withdrawal ranges.
# Validate insertion order against the chronological phase order at close.
# 110 native segmentation: only these recorded actions saw steam.
# Keep their exact prior tick ranges, including unforced controls.
# Both doses run from pickup to return. Execute all intervening actions.
