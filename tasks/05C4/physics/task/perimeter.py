"""Material distance and exposed area of the original exterior of each steak."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
SKIN_M = .0024

def transfer(w, face, h, area, wrapped, dt):
    """Two communicating radial regions at each of the 21 physical depths."""
    profile = np.stack((w.T, w.edge_T))
    share = w.edge_fraction[:, None]
    face_area = np.stack((area*(1-share), area*share))
    flux_z = .445*np.diff(profile, axis=2)/w.dz
    net = np.zeros_like(profile)
    net[:, :, :-1] += flux_z
    net[:, :, 1:] -= flux_z
    skin = profile[:, :, ::20]
    hot = h*face*(w.pt-skin)
    dry = face*np.minimum(2400., np.maximum(0., skin-94.)*72.)
    dry += face*np.maximum(0., hot-19000.)*.082*np.clip((w.pt-100.)/38., 0., 1.)
    foil = 4.*(w.foilT-skin) if wrapped else 0.
    air = ((6. if wrapped else 14.)*(21.-skin)+foil)*(1.-face)
    net[:, :, ::20] += air+hot-dry

    # Lateral exchange connects the perimeter band to the adjacent muscle.
    # Geometry apportions the existing mass and area rather than adding new tissue.
    side = w.edge_area
    exchange = (.445/.0065)*side*(w.edge_T-w.T)
    net[0] += exchange/face_area[0]
    ambient = (6. if wrapped else 14.)*(21.-w.edge_T)
    foil_side = 4.*(w.foilT-w.edge_T) if wrapped else 0.
    load = np.max(face, axis=1)[:, None]
    z = np.where(face[:, 1:] > 0., 20.-np.arange(21), np.arange(21))*w.dz
    gas = 21.+.70*(w.pt-21.)
    radiation = .43*.95*5.6703744e-8*((w.pt+273.15)**4-(w.edge_T+273.15)**4)
    meniscus = (95./240.)*(h-160.)*np.exp(-z/.0016)*(w.pt-w.edge_T)
    pan_gain = load*(37.*(gas-w.edge_T)+radiation+meniscus-ambient)
    side_evap = load*np.maximum(0., w.edge_T-94.)*24.
    net[1] += (side*(ambient+foil_side+pan_gain-side_evap)-exchange)/face_area[1]

    profile += dt*net/(1040.*3270.*w.dz)
    w.T[:], w.edge_T[:] = profile
    np.maximum(w.peak, w.T, out=w.peak)
    np.maximum(w.edge_peak, w.edge_T, out=w.edge_peak)
    food_surface = (1-share)*w.T[:, ::20]+share*w.edge_T[:, ::20]
    vapour = dt*((dry*face_area).sum(axis=(0, 2))+(side*side_evap).sum(1))/2260.
    pan_w = float((hot*face_area).sum()+(side*pan_gain).sum())
    foil_w = -float((foil*face_area).sum()+(side*foil_side).sum()) if wrapped else 0.
    return food_surface, vapour, pan_w, foil_w

def bake():
    model = json.loads((ROOT / 'model.json').read_bytes())
    pieces = [name for name in model['bodies'] if name[0] in 'AB']
    area = np.zeros((len(pieces), 21))
    weights = {}
    with np.load(ROOT / 'surface.npz') as source:
        for family in 'AB':
            edges = [[] for _ in range(21)]
            meshes = [j for j, (name, kind, _) in enumerate(model['info'])
                      if name.startswith(family) and kind == 'chuck']
            for j in meshes:
                name, _, interface = model['info'][j]
                if interface:
                    continue
                idx = source['f'+str(j)]
                layer = np.rint(20*source['depth'+str(j)]).astype(int)
                # The two broad contact faces have constant material depth.
                idx = idx[np.ptp(layer[idx], axis=1) > 0]
                vertices = source[str(j)][:, :3].astype(float)
                a, b, c = vertices[idx].transpose(1, 0, 2)
                surface = .5*np.linalg.norm(np.cross(b-a, c-a), axis=1)
                for vertex in idx.T:
                    np.add.at(area[pieces.index(name)], layer[vertex], surface/3.)
                for a, b in zip(idx.T, np.roll(idx.T, -1, axis=0)):
                    same = layer[a] == layer[b]
                    for l in np.unique(layer[a[same]]):
                        keep = same & (layer[a] == l)
                        edges[l].append(np.stack([vertices[a[keep], :2], vertices[b[keep], :2]], axis=1))
            segments = [np.concatenate(rows) for rows in edges]
            for j in meshes:
                xyz = source[str(j)][:, :3]
                layer = np.rint(20*source['depth'+str(j)]).astype(int)
                weight = np.zeros(len(xyz), dtype='f')
                for l in np.unique(layer):
                    start, end = segments[l].transpose(1, 0, 2)
                    axis = end-start
                    length2 = np.maximum(1e-20, np.sum(axis*axis, axis=1))
                    indices = np.flatnonzero(layer == l)
                    for group in np.array_split(indices, max(1, (len(indices)+127)//128)):
                        delta = xyz[group, None, :2]-start
                        u = np.clip(np.sum(delta*axis, axis=2)/length2, 0, 1)
                        distance2 = np.sum((delta-u[:, :, None]*axis)**2, axis=2).min(axis=1)
                        weight[group] = np.exp(-np.sqrt(distance2)/SKIN_M)
                weights['w'+str(j)] = weight
    volume = np.array([model['bodies'][n]['volume'] for n in pieces])
    fraction = -np.expm1(-area.sum(axis=1)*SKIN_M/volume)
    if not np.all((fraction > 0) & (fraction < .5)):
        raise ValueError(f'Invalid exterior mass partition {fraction}')
    np.savez_compressed(ROOT/'perimeter.npz', area_m2=area, fraction=fraction, **weights)
