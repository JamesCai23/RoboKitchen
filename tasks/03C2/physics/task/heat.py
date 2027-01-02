"""Finite volumes for the two ends, two sides, two faces and centre of each half.
Coefficients are estimates in SI. No prescribed colour or final temperatures.
"""
from spec import *

AREA = np.repeat([H*L, H*W/2, W/2*L], 2)
OUT = np.ones((8,6),bool)
OUT[::2,1] = OUT[1::2,0] = False
OUT[2:,4] = OUT[:6,5] = False
# Triples identify the material faces that can exchange heat across each filling.
A = np.arange(6)

def heat_step(m,h,p,r,contacts,paper):
    T = m.temps[:,:6]
    core = m.temps[:,6]
    exposed = OUT.copy()
    exposed[::2,1] = exposed[1::2,0] = m.final.all(1)
    # Effective moist crumb conductivity includes steam redistribution. Side
    # shell nodes are thin, the lumped centre carries remaining heat capacity.
    cap = AREA*850. + 1.1*m.absorbed
    centre_cap = (MASS[:8]*2360 + 3.3*(m.absorbed+m.wet).sum(1)
                  + 2.5*m.spread.sum((1,2)) - cap.sum(1))
    from_core = (core[:,None]-T)*AREA*[31.,31.,31.,31.,52.,52.]
    core -= h*from_core.sum(1)/centre_cap
    flux = from_core.copy()
    # Conduct through actual pressed bonds. Flux leaves the warmer volume.
    gaps = np.linalg.norm(p[A+2]-p[A],axis=1)-H
    g = np.clip((.003-gaps)/.002,0,1) * (1.25-.34*m.adhesion[A//2])
    through = g*(T[A+2,4]-T[A,5])
    flux[A,5] += through
    flux[A+2,4] -= through
    sides = (T[1::2,0]-T[::2,1])*.20*(1-m.final.mean(1))
    flux[::2,1] += sides
    flux[1::2,0] -= sides
    # Oil/bread conductance, air cooling, paper contact and thermostat.
    hot = contacts & exposed
    oil = hot*(m.pan-T)*AREA*248.
    m.oil_J += h*oil
    m.pan_time += h*hot
    flux += oil+(21.-T)*AREA*(exposed & ~hot)*(10.+paper*26.)
    heater = np.clip((198.-m.pan)*44,0,2150.) if m.stove else 0.
    m.pan += h*(heater-(m.pan-21.)*2.1-oil.sum())/(.532*865+1.9*m.oil)
    # Mobile water diffuses to the hot film. Outflow is limited by
    # remaining mass and energy. Include flash at first contact with wet egg.
    mobile = m.water/.58
    flash = np.maximum(m.pan-105,0)*hot*mobile*np.minimum(1.,m.absorbed/.32)
    rate = AREA*mobile*np.maximum(T-83.,0)*(.00028+.0038*hot)
    evap = np.minimum(m.water,h*(rate+flash*AREA*.00065))
    evap = np.minimum(evap,np.maximum(0.,h*flux+cap*np.maximum(0.,T-80.))/2256)
    m.water -= evap
    m.evaporated += evap.sum()
    m.steam[:] = evap/h
    m.emit('sizzle',np.sum(m.steam*hot))
    m.emit('crackle',np.sum(m.steam*(~hot)))
    T += (h*flux-2256*evap)/cap
    m.peak[:] = np.maximum(m.peak,m.temps)
    m.set_fraction += h*np.maximum(T-63.,0.)*.00155*(1.-m.set_fraction)
    # Egg-rich, porous cut edges brown faster per unit area than flat faces.
    rate = np.maximum(0.,T-114.)**1.3 * m.set_fraction
    m.brown += h*rate*(1.-m.brown)*np.array([.00021]*4+[.000055]*2)
    uptake = np.minimum(np.maximum(0.,1.52-m.food_oil),h*.025*(hot*AREA).sum(1)/AREA[4])
    uptake *= min(1.,m.oil/max(1e-12,uptake.sum()))
    m.oil -= uptake.sum()
    m.food_oil += uptake
    towel = paper.any(1)
    blot = towel*m.food_oil*h*.18
    m.food_oil -= blot
    m.paper_oil += blot.sum()
    m.emit('paper',blot.sum()/h*.001)
