"""Private English operations with measurements and independent replay judges."""
from importlib import import_module
from .common import history,local_frames

TASKS={'01E':'unpack','07M':'hobs','06M':'hobs','09M':'oven','10M':'oven','07E':'cold','10E':'cold',
       '03M':'washer','04M':'washer','05M':'washer'}


def implementation(key):
    return import_module('.'+TASKS[key],__name__)


def make(key,b,spec):
    return implementation(key).Action(key,b,spec)


def score(key,rows):
    if len(rows)<32:
        return {'enough_history':False}
    try:
        checks=history(rows,rows[0]['rot'])
        checks['local_frames']=local_frames(rows)
        pieces=rows[0]['pieces']
        checks['lot_ids']=bool(pieces) and len({p['id'] for p in pieces})==len(pieces) and all(
            p['id'] in rows[0]['rot'] and p['mass_g']>0 and min(p['dimensions_m'])>0 for p in pieces)
        checks['physical_metadata']=all(r['pieces']==pieces and r['metrics'] and r['zones'] for r in rows)
        checks['full_release']=all(r['phase']=='free_hold' for r in rows[-20:])
        checks.update(implementation(key).score(key,rows))
        return {k:bool(v) for k,v in checks.items()}
    except (TypeError,ValueError,ArithmeticError,IndexError,KeyError,StopIteration):
        return {'complete_measurements':False}
