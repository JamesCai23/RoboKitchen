"""Authoring helpers for the private English cooking fixtures.

Mass is the nominal input to the principal process. Garnishes, discarded
items, sides and unused inventory stay separate. No cooking loss is silently
deducted. Group colours are visual priors in sRGB, not captured pixels.
"""
from __future__ import annotations

def lines(ref):
    result = []
    for item in str(ref).split():
        a, _, b = item.partition("-")
        result.extend(range(int(a), int(b or a) + 1))
    return result


def g(name, grams, srgb, refs, add_s=0, cut=False):
    return dict(name=name, mass_g=grams,
                rgb=[round(c/255., 5) for c in bytes.fromhex(srgb)],
                source_lines=lines(refs), add_s=add_s, cut=cut)


def w(step, stage, seconds=None, upper=None, *, optional=False):
    """Exact or nominal durations are references, never automatic pass rules."""
    return dict(source_step=step, stage=stage, min_s=seconds,
                max_s=upper if upper is not None else seconds, optional=optional)


def p(mode, portions, setpoint, target, duration, mix, turns, groups,
      windows, checks, negative, *, sides='', batches=1, oven_step=None,
      target_step=None, note=''):
    mass = sum(group['mass_g'] for group in groups)
    return dict(mode=mode, portions=portions, mass_g=mass, setpoint_C=setpoint,
                target_C=target, duration_s=duration, mix_s=mix, turns=turns,
                groups=groups, windows=windows, gaps=list(checks),
                requirements=checks, negative=negative, other_lines=lines(sides),
                batches=batches, oven_step=oven_step, target_step=target_step,
                assumption=note)
