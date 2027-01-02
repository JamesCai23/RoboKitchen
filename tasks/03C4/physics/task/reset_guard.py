"""03C4 pre-control material and dish-occupancy gate.
The gate sees physical samples only, never the case name or the source tick.
"""
import numpy as np
NAMES=tuple('fillet_%02d'%i for i in range(1,5))
FIELDS=('temperature','set','brown','evaporated','drip','rendered','gap','work')
COATS=('olive_oil','salt','black_pepper','juice')
class InvalidReset(RuntimeError):
    def __init__(self,detail):
        self.detail=detail
        super().__init__('invalid 03C4 physical reset: '+', '.join(detail['violations']))

def inspect(poses,cells,parts,loads=None):
    loads=loads or {}
    d=dict(violations=[],present=[],in_dish=[],previously_heated=[],dosed=[],parts={})
    required=set(NAMES)|{'dish'}
    if not required.issubset(poses) or {x for x in poses if x.startswith('fillet_')}!=set(NAMES):
        d['violations'].append('wrong fillet or dish roster')
    if 'dish' not in poses:return d
    origin,D=poses['dish']
    for key in NAMES:
        if key not in poses:continue
        d['present'].append(key)
        f=parts[key]
        p,R=poses[key]
        arrays={name:cells.get(key+'/'+name) for name in FIELDS}
        coats={name:cells.get(key+'/coat_kg/'+name) for name in COATS}
        if any(a is None or not np.isfinite(a).all() for a in [*arrays.values(),*coats.values()]):
            d['violations'].append('missing or nonfinite field '+key)
            continue
        # Vessel profile from objects.vessel("dish"), floor 6 mm and outer rim
        # 37 mm. Transform actual volumetric centroids into its body frame.
        local=(f.center@R.T+p-origin)@D
        z=local[...,2]
        # Upper inside contour is a rounded rectangle. Conservative at floor.
        q=np.maximum(np.abs(local[...,:2])-[.125,.090],0.)
        enclosed=(np.linalg.norm(q,axis=-1)<=.017)&(z>=.005)&(z<.037)
        loaded=float(loads.get('dish|'+key,0.))
        if enclosed.any() or loaded>.001:d['in_dish'].append(key)
        if any(np.any(arrays[k]>1.e-12) for k in ('set','brown','evaporated','drip','rendered')):
            d['previously_heated'].append(key)
        if np.any(arrays['gap']>0) or np.any(arrays['work']>0):d['violations'].append('prior tine work '+key)
        dose=sum(float(a.sum())for a in coats.values())
        if dose>1.e-12:d['dosed'].append(key)
        d['parts'][key]=dict(local_origin_m=((p-origin)@D).tolist(),inside_cells=int(enclosed.sum()),dish_load_N=loaded,
             temperature_range_C=[float(arrays['temperature'].min()),float(arrays['temperature'].max())],
             setting_peak=float(arrays['set'].max()),setting_mean=float(arrays['set'].mean()),
             evaporated_g=1000*float(arrays['evaporated'].sum()),retained_dose_g=1000*dose)
    if d['in_dish']:d['violations'].append('preloaded dish')
    if d['previously_heated']:d['violations'].append('pre-cooked tissue')
    if d['dosed']:d['violations'].append('retained seasonings or oil')
    if 'dish/runoff_m' in cells and np.any(cells['dish/runoff_m']>1.e-12):d['violations'].append('non-bare ceramic')
    return d

def require_cold_bare(poses,cells,parts,loads=None):
    d=inspect(poses,cells,parts,loads)
    if d['violations']:raise InvalidReset(d)
    return d

def before_first_control(h):
    # Adapter called before queueing any movement. No setters or control calls.
    parts={f.key:f for f in h.kitchen.fish}
    poses={k:(h.get(k),h.R(k)) for k in h.positions}
    fields={'dish/runoff_m':h.film.thickness}
    for f in parts.values():
        for k in FIELDS:fields[f.key+'/'+k]=getattr(f,k)
        for k,a in f.coat.items():fields[f.key+'/coat_kg/'+k]=a
    if h.tick!=0 or h.substeps!=0:raise RuntimeError('late reset inspection')
    return require_cold_bare(poses,fields,parts)
