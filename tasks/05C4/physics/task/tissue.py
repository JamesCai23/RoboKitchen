"""Chuck muscle lobes, perimysium and intramuscular fat in rest coordinates."""
from functools import lru_cache
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent


def texture(p, lattice):
    cell = np.floor(p).astype(np.int32)
    f = p - cell
    f = f * f * (3 - 2*f)
    total = np.zeros(len(p))
    for offset in np.ndindex(2, 2, 2):
        ix = (cell + offset) % lattice.shape
        weight = np.where(offset, f, 1-f).prod(axis=1)
        total += lattice[tuple(ix.T)] * weight
    return total


def membrane(p, centres, metric):
    # Physical distance to the dividing plane of the nearest two lobes.
    diff = (p[:, None] - centres) * metric
    squared = np.einsum('ijk,ijk->ij', diff, diff)
    pair = np.argpartition(squared, 1, axis=1)[:, :2]
    i, j = pair.T
    ix = np.arange(len(p))
    normal = (centres[i] - centres[j]) * metric**2
    return abs(squared[ix, i]-squared[ix, j])/(2*np.linalg.norm(normal, axis=1))


@lru_cache(maxsize=2)
def specimen(second):
    rng = np.random.default_rng(50504 + int(second))
    lattice = rng.uniform(-1, 1, (31, 33, 35))
    # Shoulder lobes run obliquely through the cut and continue through
    # the adjacent slices. The two steaks have different gross anatomy.
    centres = ([[-53,-12,4],[-30,19,-7],[-7,-14,14],[22,11,1],[52,-11,-8],[60,30,8]]
               if not second else [[-52,19,-2],[-31,-18,4],[-5,9,10],[7,-29,-8],[42,5,2],[67,-14,13]])
    fascicles = rng.uniform([-94,-51,-22],[92,54,25],(164,3))
    return lattice, np.array(centres), fascicles


def pigment(vertices, second):
    p = vertices.astype(float)*1000
    lattice, centres, fascicles = specimen(second)
    coarse = texture(p/[21,14,11], lattice)
    fine = texture(p/[5.4,2.1,3.2]+3.1, lattice)
    warp = np.column_stack([texture(p/[29,18,14]+i, lattice) for i in (6.,13.,21.)])
    curl = np.column_stack([texture(p/[9.6,6.8,8.3]+i,lattice) for i in (4.,18.,24.)])
    q = p + warp*[11.8,10.5,6.1] + curl*[2.3,2.1,1.4]
    gross = membrane(q, centres, np.array([.76,1.,1.12]))
    width = np.clip(.66+1.45*coarse+.53*fine, .17, 2.4)
    fat = np.exp(-.75*(gross/width)**2) * np.clip(.56+.58*coarse+.25*fine,.10,1)
    # Fat wedges thicken along the outer lobe and narrow into a septum.
    pockets = ([(-46,-25,7,15,4,8),(26,27,5,16,5.3,11),(63,1,2,6,5,8)]
               if not second else [(-61,3,-1,9,6,8),(31,-28,7,21,5.2,10),(55,19,-5,7,3,6)])
    for x,y,z,a,b,c in pockets:
        radius = np.linalg.norm((q-[x,y,z])/[a,b,c],axis=1)
        fat = np.maximum(fat,np.clip(2.5*(1.28-radius),0,1)*.94)
    # Slender intramuscular seams follow the local fibre direction, with
    # greater lipid infiltration beside a major connective septum.
    grain = q.copy()
    grain[:,1] += (.24 if second else -.34)*q[:,0]+1.9*curl[:,1]
    small = membrane(grain, fascicles, np.array([.29,1.24,1]))
    fascia = np.exp(-1.25*(small/(.49+.19*fine))**2)*(.45+.24*coarse)
    fat = np.maximum(fat,fascia*(.23+.49*np.exp(-gross/9.)))
    shade = .98+.145*coarse+.084*fine+.047*texture(p/[1.4,.9,1.1],lattice)
    lean = shade[:,None]*np.array([.492,.262,.251])
    muscle = lean + fascia[:,None]*(np.array([.73,.49,.45])-lean)
    colour = muscle + fat[:,None]*(np.array([.87,.705,.637])-muscle)
    return np.ascontiguousarray(colour,'f'), np.asarray(fat,'f')


@lru_cache(maxsize=1)
def samples():
    model=json.loads((ROOT/'model.json').read_bytes())
    with np.load(ROOT/'surface.npz') as surface:
        return {i:pigment(surface[str(i)][:,:3],name.startswith('B'))
                for i,(name,kind,_) in enumerate(model['info']) if kind=='chuck'}
