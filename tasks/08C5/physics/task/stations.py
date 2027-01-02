"""Physical stations (m) and issued lots (kg) shared with the hot-step check."""
import numpy as np
PREP=np.array([-.618,.154,.930])
PAN=np.array([.235,.179,.959])
PLATE=np.array([.665,.12,.921])
SIDES=np.array([.988,.115,.917])
FOOD=['Left','Right']
DOSE={'salt':.00285,'pepper':.00030,'flour':.010,'oil':.00453,'butter':.030,'lemon':.01524,'parsley':.0076}

# Cup identity persists from the stock rail through tipping and return.
CARRIERS={k:('Sieve' if k=='flour' else 'Cup' if k=='oil' else 'Dose_'+k) for k in DOSE}
TARE={v:.09 if v=='Sieve' else .056 for v in CARRIERS.values()}
RHO=dict(oil=906.,lemon=1016.,butter=910.,parsley=253.33,salt=1140.,pepper=480.,flour=525.,sauce=955.)
