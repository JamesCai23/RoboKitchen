"""Pure trace validation and registry. This module does not import Kit."""
from ..catalog import get as get_task
import importlib
import math

GROUPS={
 'fresh': '01P 02E 03E 04P 04E 05P 05E 06P 07P 08P 09P 10P',
 'appliance': '01E 03M 04M 05M 06M 07M 07E 09M 10M 10E',
 'maize':'06E',
 'wet':'02P 02M 08E 08M 01M',
 'ladle':'09E',
 'fresh.spinner':'03P'}
OWNER={k:m for m,ks in GROUPS.items() for k in ks.split()}
TASKS={key:get_task(key) for key in OWNER}
if len(TASKS)!=30 or any(t.get('id')!=key or t.get('category')!='kitchen_operation' for key,t in TASKS.items()):
    raise ValueError('Expected 30 English operation records indexed by ID')

def module(key):
    return importlib.import_module('.'+OWNER[key], __package__)

def hit(row,a,b):
    return row.get('contacts_Ns',{}).get('/'.join(sorted((a,b))),0.)

def forces(row):
    f=row.get('load') or {}
    return f.get('items',[f] if f else [])

def check(key,rows):
    if len(rows)<2: return {'enough_samples':False}
    # Include both endpoints. Hold is an observable absence of external load.
    window=101 if key=='06M' else 21
    released=len(rows)>=window and all(not r.get('load') and not r.get('controls') and
            not r.get('held_all') and r['held'] is None and r['drive_N']==0. for r in rows[-window:])
    flags={'clock':all(abs(r['time_s']-.05*i)<1e-5 for i,r in enumerate(rows)),
           'settled_end':released,
           'contacts':any(any(i>0 for i in r['contacts_Ns'].values()) for r in rows),
           'force_limit':all(0<=f['peak_N']<=f['cap_N']+1e-6 and math.isfinite(f['work_J']) for r in rows for f in forces(r) if 'peak_N' in f)}
    checks=module(key).score(key,rows)
    if not checks or checks.keys()&flags.keys():raise ValueError('Empty score or key collision')
    return {k:bool(v) for k,v in {**flags,**checks}.items()}

def review(key,rows):
    flags=check(key,rows)
    failures={}
    for label,alternative in [('idle',rows[:11]),('lost_contact',[dict(r,contacts_Ns={},contact_m={}) for r in rows]),('before_delivery',rows[:max(2,len(rows)//2)])]:
        try:bad=check(key,alternative)
        except (IndexError,KeyError,StopIteration,ValueError) as exc:
            failures[label]={'error':str(exc),'rejected':False}
        else:failures[label]={'rejected':not all(bad.values()),'failed':[k for k,v in bad.items() if not v]}
    return dict(checks=flags,counterfactuals=failures,pass_trace=all(flags.values()) and all(f['rejected'] for f in failures.values()))
