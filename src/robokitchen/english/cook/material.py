"""Lumped food response. Energy enters through measured supported contacts only."""
import math
import numpy as np


def heat(part,source,dt=.05,wet=False):
    butter = part.group=='butter'
    egg = part.group in ('egg','cream')
    capacity = part.grams*(2.1 if butter else 3.55)
    surface = .4*capacity
    internal = .6*capacity
    # Temperature-dependent contact changes with fat and moisture. Mass in g.
    area = math.pi*part.radius**2
    contact = 1800 if butter else 1100 if egg else (800 if wet else 500)
    q = 0. if source is None else (source-part.C)*contact*area*dt
    link = (part.C-part.core)*capacity*dt/(5. if butter else 9. if egg else 21.)
    loss = (part.C-22)*area*18*dt
    part.C += (q-link-loss)/surface
    part.core += link/internal
    part.received += q
    if butter:
        # Isothermal melting plateau for milk fat, limited by available enthalpy.
        melt = min(max(0.,part.C-33.)*surface,(1-part.set_frac)*part.grams*46.)
        part.C -= melt/surface
        part.set_frac += melt/(part.grams*46.)
    else:
        vapor = min(max(0.,part.C-99.)*surface/2257.,max(0.,.42*part.grams-part.vapor))
        part.vapor += vapor
        part.C -= vapor*2257./surface
        rate = max(.0,.6*part.core+.4*part.C-58.)*.006
        part.set_frac += (1-part.set_frac)*(-math.expm1(-rate*dt))
    part.brown += (1-part.brown)*(-math.expm1(-dt*.0017*max(0.,part.C-(116 if butter else 125))))
    return float(q)


def exchange(trial,row):
    """Debits the same joules from the native pan grid / station base."""
    k = trial.k
    pan = k.live.pans[trial.pan]
    mesh = not k.independent
    energy = 0.
    center,rot = k.read(trial.pan)
    if mesh:
        draw = np.zeros_like(pan.T)
    for p,item in zip(trial.plan.parts,row['pieces'],strict=True):
        source = None
        if item['support']=='pan':
            if mesh:
                xy = ((np.array(item['xyz'])-center)@rot)[:2]
                dsq = ((pan.xyz[:,:2]-xy)**2).sum(1)
                ids = np.flatnonzero(dsq <= max(p.radius,pan.h)**2)
                if not len(ids):
                    ids = np.array([dsq.argmin()])
                source = float(pan.T[ids].mean())
            else:
                source = row['pan_C']
        q = heat(p,source,wet=trial.plan.spec['mode'] in ('steam','simmer'))
        item['input_C'] = source
        item['heat_J'] = q
        if mesh and source is not None:
            draw[ids] += q/len(ids)
        energy += q
    if mesh:
        pan.T[:] -= draw/pan.cap
    else:
        debit(k,trial.pan,energy)
    return energy


def debit(k,pan,energy):
    pot = k.live.model.pots[pan]
    pot.base -= energy/(.88*pot.capacity+pot.water_g*4.18)
    k.live.pans[pan].T.fill(pot.base)
