"""Shared volume budget. Bound sauce moves with the individual strands."""
import numpy as np
from .decant import MIX_M3

def budget(s):
    butter=50.*s.melt
    rendered=1.25*float(s.render@s.fat)
    oil=butter/.92+rendered/.91  # mL, apparent densities g/mL
    liquid=(MIX_M3*1.e6*s.poured+s.added+s.drop)
    return dict(melted_g=butter,rendered_g=rendered,
        free_oil_g=(butter+rendered)*(1.-s.coat),bound_oil_g=(butter+rendered)*s.coat,
        free_oil_ml=oil*(1.-s.coat),free_aqueous_ml=liquid*(1.-s.coat),
        strand_ml=(oil+liquid)*s.coat)

def radii(s):
    base=.00092+.00045*s.p.h
    # Equal mass share per rod just as in skillet(). Vary the film locally,
    # retaining the integrated cross section as the surface redistributes.
    wet=s.coating
    avg=(wet[:,1:]+wet[:,:-1]).mean(1,keepdims=True)*.5
    area=budget(s)['strand_ml']*1.e-6/(len(wet)*np.pi*(.246+.017*s.p.h))
    return np.sqrt(base**2+area*wet/np.maximum(1.e-12,avg))
