"""Private evidence loader for separately simulated cooking interventions."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from .adapter import inspect_run, _digest
from .cooking_state import CRITERIA, evaluate_contrast
from .review import _rules


def _content_hash(data):
    encoded=json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _read(path):
    return json.loads(path.read_text())


def _reset(folder, meta):
    with gzip.open(folder/'trace.jsonl.gz', 'rt') as trace:
        first=json.loads(next(trace))
    if first['time_s']!=0:
        raise ValueError('reset row is not at zero')
    # Ignore descriptive labels, image names and wall times. Dynamic pancakes
    # are born later. Only the ingredients, tools and physical reset are shared.
    fields=('task_id','version','asset','dt_s','substep_s','variant','revision',
            'visual_revision','capture_revision','inputs','native_oven','pan','plate')
    state={k:meta.get(k) for k in fields}
    state['parts']=meta['parts'][:len(first['pieces'])]
    state['reset']={k:first[k] for k in ('q','xyz_m','pan_xyz','plate_xyz','prep_xyz','tools',
        'pieces','oven_xyz','oven','oven_b','pan_C','power_W','bowl_g','lot_g') if k in first}
    return _content_hash(state)


def _sources(folder):
    entries=_read(folder/'entry_sources.json')
    origin=_read(folder.parent/'origin.json')
    if origin['task']!=folder.name or not folder.parent.name.startswith(origin['tag']+'-'):
        raise ValueError('run identity mismatch')
    listed={k:d for k,d in origin['files'].items() if k.startswith('cook/') and k.endswith('.py')}
    if not entries or entries!=listed:
        raise ValueError('entry file hashes differ from run manifest')
    source=folder.parent/'source'
    for key,digest in entries.items():
        file=source/key
        if '..' in Path(key).parts or file.is_symlink() or not file.resolve().is_relative_to(source.resolve()):
            raise ValueError('unexpected source path in worker manifest')
        if not file.is_file() or _digest(file)!=digest:
            raise ValueError('missing or inconsistent frozen source '+key)
    return entries


def _mechanics(key, result, mode=None):
    raw=result['raw']
    state=result['cooking_state']
    final=state['terminal']
    extra={}
    if key=='03C4':
        details=raw['fillet_summary']
        extra['brush_and_probe']=len(details)==4 and all(
            f['brush_Ns']>0 and f['fork_Ns']>0 and f['brush_cells']>=8 for f in details)
        extra['contact_and_energy']=raw['continuous_closed_support'] and 'oven_material' in raw
        loaded=raw['closed_rack_s']>=1. and raw['oven_material']['first_rack_s'] is not None
        return all(extra.values()),loaded,extra
    if key=='01C1':
        checks=raw['wet_material']
        extra.update(mixed=checks['cup_shear_samples']>0,tilted=raw['mixing_cup_tilt'],
                     heat=checks['pan_to_food_J']>0,rested=checks['tools_returned_s']>=1.-1.e-6)
        return all(extra.values()),raw['peaks']['egg_pan_frac']>=.9,extra
    if key=='07C1':
        expected={'ENWedge%d'%i for i in range(4)}
        if not mode:
            expected.add('ENCaster')
        extra.update(pours=raw['metered_doses']==12,flipped=raw['flips_observed']==12,
                     intact=max(raw['peak_tear_load_ratio'],default=1.)<1,
                     seals=len(raw['seal_counts'])==12 and min(raw['seal_counts'])>=2,
                     expected_garnish=set(raw['garnish_carried'])==expected)
        return all(extra.values()),final.get('distinct_pancake_count')==12,extra
    if 'oven_material' in raw:
        extra.update(released_tray=raw['tray_delivery'],loaded_tray=raw['oven_material']['first_rack_s'] is not None)
        if key=='04C5':
            extra['split_load']=raw['oven_material'].get('open_rack_entries')==2
            if mode=='raw':
                extra['short_potato_with_full_grill']=raw.get('short_potato_observed') is True
        return all(extra.values()),raw.get('closed_loaded_s',0)>1.,extra
    if 'component_groups' in raw:
        g=raw['component_groups']
        extra.update(arrived=all(x['first_pan_s'] is not None for x in g),
                     served=all(x['served_g']>0 for x in g),energy=raw['net_food_heat_J']>0)
        return all(extra.values()),state['criterion']['observed_duration_s']>0,extra
    if 'hot_face_contact_s' in raw:
        n=len(raw['hot_face_contact_s'])
        extra.update(all_arrived=len(raw['first_pan_s'])==n,all_turned=raw['flip_count']==n)
        if key=='01C5':
            extra.update(moulded=raw.get('release_s') is not None,drained=raw.get('draining_samples',0)>0,
                         ground=raw.get('grinding_samples',0)>0,seals=raw.get('seal_counts')==[3]*4,
                         served=raw['last_signals'].get('filled_pitta_count')==4 and
                                raw['last_signals'].get('sides_served_frac',0.)>=.999)
        return all(extra.values()),n>0,extra
    if key=='07C4':
        extra.update(cut=raw['blade_fractures']==35,mixed=raw['pesto_fork_s']>0,
                     covered=raw['covered_with_stock_s']>=590.)
        return all(extra.values()),final.get('stock_in_grain_ml',0)>=180,extra
    if key in ('02C4','02C5'):
        durations=raw['observed_exposure_s']
        extra.update(bath_heat=raw['bath_input_J']>0,all_contacts=bool(durations) and min(durations)>0)
        if key=='02C4':
            extra['three_tiers']=len(durations)==18
        else:
            extra['loaded_paddle']=raw['last_signals']['whisk_loaded_s']>0
        return all(extra.values()),bool(durations) and max(durations)>0,extra
    if key=='05C5':
        extra.update(microwave=raw['source_J']>0,multiple_pulses=len(raw['pulses_s'])>=2,
                     stirred=bool(raw['measured_stirs']))
        return all(extra.values()),bool(raw['pulses_s']),extra
    # A pending mechanical reader must never be given an implied pass.
    return False,False,{'unsupported_mechanical_format':False}


def _trial(folder, mode=None, result=None):
    folder=Path(folder)
    key=folder.name
    meta=_read(folder/'measurements.json')
    end=_read(folder.parent/'end.json')
    plan=_read(folder/'plan.json')
    verdict=_read(folder/'verdict.json')
    if _read(folder/'evidence.json')!=meta:
        raise ValueError('final evidence and measurements disagree')
    if mode is not None:
        intervention=_read(folder/'intervention.json')
        if (intervention['id']!=key or intervention['mode']!=mode
                or intervention['kind']!='physical_rollout' or intervention['scoring']!='unmodified'
                or intervention['designated_positive'] is not False or intervention['tag']!=folder.parent.name):
            raise ValueError('invalid physical intervention record')
        if meta.get('negative_control') not in (None,mode):
            raise ValueError('conflicting negative identity')
    elif (folder/'intervention.json').exists() or meta.get('negative_control'):
        raise ValueError('negative used as a positive')
    if result is None:
        result=inspect_run(folder)
    if 'cooking_state' not in result:
        raise ValueError('unreadable observation stream: '+' / '.join(result['errors'][:2]))
    complete=(end['status']=='recorded' and end['returncode']==0 and meta['complete'] is True
              and meta.get('backend')=='Isaac Sim PhysX' and meta['task_id']==key==plan['id']
              and result.get('samples')==meta['samples']+1 and result['trace_sha256']==meta['trace_sha256']
              and not any(d.get(k) for d in (meta,plan) for k in ('diagnostic','smoke_only','transfer_probe'))
              and not any(d.get('eligible_for_batch_success') is False for d in (meta,plan)))
    state=result['cooking_state']
    ok,attempted,checks=_mechanics(key,result,mode)
    errors=result['errors']
    if key=='03C4':
        checks['ordinary_mechanics']=all(verdict.get('checks',{}).get(x) is True for x in
            ('native_joints','clock','energy','bound','open_load','open_unload','release',
             'loaded_tray','delivered','stable'))
        ok=ok and all(checks.values())
        attempted=attempted and (mode!='burnt' or result['raw']['above_band_s']>0.)
    allowed=set()
    if key=='07C1' and mode=='raw':
        # The sugar is itself a mandatory delivery lot. The other transfers,
        # two actual seals per pancake and damage are independently checked.
        allowed.update(('missing assisted transfer or damaged pancake',
                        'missing core ingredient at service 07C1.L06'))
    if key=='04C5' and mode=='raw' and result['raw'].get('short_potato_observed') is True:
        allowed.update(('short potato roast','fish added before potato roast finished'))
    if key=='07C4' and mode=='raw':
        allowed.add('no measured heat input or hot state')
    if mode=='raw' and 'oven_material' in result['raw'] and key!='03C4':
        allowed.add('short physical oven dwell')
    checks['no_other_fault']=all(x.startswith('missing or short stage ') or x in allowed for x in errors)
    ok=ok and checks['no_other_fault']
    if key=='03C4':
        expected='missing or short stage 2 ' if mode=='raw' else 'missing or short stage 4 '
        challenge_scored=bool(not mode or any(x.startswith(expected) for x in errors))
    elif key=='01C1':
        challenge_scored=bool(not mode or any(x.startswith('missing or short stage ') for x in errors))
    elif key=='07C1':
        challenge_scored=bool(not mode or any(x.startswith('missing or short stage 6 ') for x in errors))
    else:
        challenge_scored=bool(not mode or any(
            x.startswith('missing or short stage %d '%CRITERIA[key].stage) for x in errors))
    entries=_sources(folder)
    identity=dict(id=key,run=folder.parent.name,trace_sha256=meta['trace_sha256'],
        plan_sha256=meta['plan_sha256'],reset_sha256=_reset(folder,meta),data_revision=meta['version'],
        source_sha256=_content_hash(entries),source_files=len(entries),
        evaluator_sha256=_content_hash(_rules()[key]))
    out=dict(**identity,complete=complete,independent_passed=result['passed'],
        worker_passed=verdict.get('success'),errors=errors,mechanisms=checks,
        state=state,mode=mode or 'positive',mechanisms_ok=ok,attempted=attempted,
        challenged_stage_reached=challenge_scored)
    if key=='03C4':
        fields=['fillet_summary','closed_rack_s','above_band_s','source_comparison','oven_material']
        out['observations']={k:result['raw'].get(k) for k in fields}
    elif key=='01C1':
        out['observations']={k:result['raw'].get(k) for k in ['source_comparison','wet_material','measured_mass']}
    if mode:
        out.update(evaluate_contrast(key,state,mode,complete=complete,
            ordinary_rejected=verdict.get('success') is False,
            independent_rejected=result['passed'] is False and challenge_scored,
            mechanisms_ok=ok,target_reached=attempted))
        out['target_measured']=state['target_failure_observed'][mode] is True
        out['status']=('measured_rejection' if out['rejection_observed'] else
                       'partial_observation' if out['target_measured'] and complete else 'unconfirmed')
    return out


def compare(positive,negative):
    """Separate a measured rejection from a validated matched contrast."""
    checks={f'same_{key}':bool(positive.get(key) and positive[key]==negative.get(key))
            for key in ('id','plan_sha256','reset_sha256','data_revision','source_sha256','evaluator_sha256')}
    checks.update(independent_trajectories=bool(positive.get('trace_sha256') and negative.get('trace_sha256')
                  and positive.get('trace_sha256')!=negative.get('trace_sha256')),
                  opposite_roles=positive.get('mode')=='positive' and negative.get('mode') in ('raw','burnt'),
                  baseline_passed=positive.get('independent_passed') is True and
                                  positive.get('worker_passed') is True and positive.get('complete') is True
                                  and positive.get('attempted') is True,
                  baseline_mechanics=positive.get('mechanisms_ok') is True,
                  rejection_observed=negative.get('rejection_observed') is True)
    return dict(qualified=all(checks.values()),baseline=positive.get('run'),checks=checks,
                failed_checks=[k for k,v in checks.items() if not v])


def validate_case(case):
    key,mode=case['id'],case['mode']
    c=CRITERIA[key]
    if mode!='raw' and (key,mode)!=('03C4','burnt'):
        raise ValueError('unknown challenge')
    selected=case['expected_failure']
    name,op,value=selected['required']
    target=(4,'salmon_char_frac','<=',.03) if mode=='burnt' else (c.stage,c.signal,'>=',c.minimum)
    if (selected['stage'],name,op,value)!=target:
        raise ValueError('stale intervention target')
    stage=_rules()[key]['stages'][target[0]-1]
    if any(selected[f]!=stage[f] for f in ('effect','all_of','dwell_s','through_end')):
        raise ValueError('stale intervention stage')
    if selected['required'] not in stage['all_of'] or (mode=='raw' and c.dwell_s!=stage['dwell_s']):
        raise ValueError('intervention criterion mismatch')
    if mode=='raw' and c.maximum is not None and [name,'<=',c.maximum] not in stage['all_of']:
        raise ValueError('intervention ceiling mismatch')


def inspect_negative(directory,case=None,positive=None):
    """Return one closed run's rejection status. No media or release signoff."""
    folder=Path(directory)
    try:
        mode=case if isinstance(case,str) else _read(folder/'intervention.json')['mode']
        if isinstance(case,dict):
            if case['id']!=folder.name or case['mode']!=mode:
                raise ValueError('intervention mismatch')
            validate_case(case)
        result=_trial(folder,mode)
        result['qualified']=False
        if positive is not None:
            pair=compare(_trial(positive),result)
            result.update(pair=pair,qualified=pair['qualified'])
        return result
    except (KeyError,TypeError,ValueError,OSError,IndexError,ArithmeticError,StopIteration,EOFError) as exc:
        return dict(id=folder.name,run=folder.parent.name,qualified=False,rejection_observed=False,
                    error=str(exc))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('--positive',type=Path)
    p.add_argument('--manifest',type=Path)
    a=p.parse_args()
    case=None
    if a.manifest:
        mode=_read(a.directory/'intervention.json')['mode']
        case=next(x for x in _read(a.manifest)['tasks'][a.directory.name]['cases'] if x['mode']==mode)
    print(json.dumps(inspect_negative(a.directory,case,a.positive),indent=2,allow_nan=False))
