"""04C1 delegates to the installed independent meter and thermal replay only."""
from .physical import samples


def yorkshire_rows(path,meta,info,errors,plan):
    audited=[]
    def rows():
        for _,row,oven,power in samples(path,meta,'oven'):
            # Only use measured rows if the offline solver verifies every value.
            audited.append(dict(time_s=row['time_s'], signals=dict(row['signals'])))
            yield row
    try:
        from robokitchen.english.cook.plans.pudding_eval import judge
        outcome,negatives=judge(plan,meta,rows())
    except (ImportError,OSError,RuntimeError,AttributeError) as exc:
        info['required_backend']='robokitchen.english.cook.plans.pudding_eval.judge'
        errors.append('04C1 independent solver unavailable: '+str(exc))
        return
    checks=outcome.get('checks',{})
    info['meter_checks']={k:bool(v) for k,v in checks.items()}
    info['meter_negatives']={k:bool(v) for k,v in negatives.items()}
    for key in ('max_balance_residual_J','max_force_N','exposure_s'):
        if key in outcome:
            info[key]=float(outcome[key])
    if not checks.get('measured') or not checks.get('thermal') or not checks.get('ingredients'):
        errors.append('meter did not verify thermal, ingredient and measured channels')
        return
    if not outcome.get('success') or not all(checks.values()) or meta.get('smoke_only',True):
        errors.append('meter replay incomplete or failed')
    if any(negatives.values()):
        errors.append('meter counterexample passed')
    if outcome.get('samples')!=meta['samples']+1:
        errors.append('meter sample mismatch')
    yield from audited
