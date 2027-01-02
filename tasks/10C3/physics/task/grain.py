"""Submillimetre surface detail in food coordinates. Inputs and offsets in m."""
from functools import lru_cache

import numpy as np
from scipy.ndimage import map_coordinates


@lru_cache(None)
def _field(seed):
    return np.random.default_rng(seed).standard_normal((64, 64, 64)).astype('f')


def sample(xyz_mm, pitch_mm, seed):
    # Continuous across the radial and transverse faces of each quarter.
    q = np.moveaxis(xyz_mm / pitch_mm, -1, 0)
    return 1.8 * map_coordinates(_field(seed), q, order=1, mode='grid-wrap')


def flesh(raw, root, edge, softness, base):
    """Grain runs down the parent root. Cut ends show the same bundles in section."""
    m = raw * 1000
    x, y, z = np.moveaxis(m, -1, 0)
    # Slightly curved vascular strands. The short-scale field breaks up the
    # bundles where softened starch has torn away on a high cut margin.
    m[..., 1] += .51*np.sin(.21*x + .16*z + root)
    m[..., 2] += .38*np.sin(.15*x - .21*y - root)
    strand = sample(m, (4.8, .79, .81), 8321 + root)
    cell = sample(m, (.93, .54, .53), 8325 + root)
    patch = sample(m, (4.2, 2.85, 2.85), 8329 + root)
    torn = np.clip((.68*strand + .39*cell + .52*patch - .61)*1.1, 0, 1)
    deep = np.clip((-strand - .50*cell - 1.04)*.78, 0, 1)
    strength = softness * (.49 + .51*edge)
    mm = strength*(.112*strand + .071*cell - .33*torn - .17*deep)
    # Light starch on open ends, darker recessed fissures. No baked shading.
    starch = np.clip(.42*strand + .31*cell + .28*patch, 0, 1)
    color = base * np.clip(.99 + .081*patch + .092*cell - .32*deep, .42, 1.23)[..., None]
    color += (strength*(.66*starch + .34*torn))[..., None]*[.095, .207, .066]
    return .001*np.clip(mm, -.46, .26), np.clip(color, .003, 1.)


def sauce_fields(xyz, seed):
    # Use an oblique basis so the finer curds are independent of mesh axes.
    m = xyz @ np.array([[.80, -.48, .36], [.60, .64, -.48], [0., .60, .80]]) * 1000
    m += np.random.default_rng(8391 + seed).uniform(-24, 24, 3)
    floc = sample(m, 1.72, 8360)
    speck = sample(m, .72, 8361)
    pores = sample(m, .93, 8362)
    # Shallow pits with a small meniscus around the depressed centre.
    pit = np.clip((pores - 1.06)*1.05, 0, 1)
    lip = np.exp(-((pores - .94)/.32)**2)
    rise = .086*floc + .059*speck + .056*lip - .255*pit
    return .001*np.clip(rise, -.42, .34), floc, speck, pit


def emulsion_color(fields):
    _, floc, speck, pit = fields
    curd = np.clip((speck + .46*floc - 1.23)*1.1, 0, 1)
    spice = np.clip((-speck + .41*floc - 1.62)*1.63, 0, 1)
    c = np.array([.883, .318, .059]) * np.clip(
        1 + .094*floc + .078*speck - .18*pit - .49*spice, .28, 1.22)[..., None]
    c += curd[..., None]*[.085, .22, .14]
    return np.clip(c, .004, 1.)
