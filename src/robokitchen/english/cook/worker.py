"""External-force reference controller. Capture is separate from independent review."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import traceback


def dump(path, obj):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False, default=lambda x: x.tolist()))
    tmp.replace(path)


def configure(keys, negative=None, direct=False):
    """Freeze physical variants before importing any controller or evaluator."""
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Specify distinct tasks")
    if negative and (len(keys)!=1 or negative not in ('raw','burnt')
                     or negative=='burnt' and keys!=['03C4']):
        raise ValueError("A negative needs one task. Burnt is specific to 03C4.")
    os.environ.update(EN_NEGATIVE=negative or '', EN_EGG_B='1', EN_WET_VERSION='F',
        EN_EGG_CAPTURE='H', EN_OVEN01='1', EN_OVEN01_SMOKE='0', EN_OVEN_TRANSFER_PROBE='0',
        EN_YORKSHIRE='0', EN_OVEN_SOUND='1', EN_SALMON_REV='D', EN_CREPE_B='1',
        EN_CREPE_LIMIT='12', EN_MICRO_PULSES='2', EN_FOCACCIA='1', EN_DIRECT_READBACK=str(int(direct)), EN_TOAST_PREP='1',
        EN_TRAYBAKE='1', EN_TRAYBAKE_SMOKE='0', EN_TRAYBAKE_SHORT_POTATO='1', RK_DETAIL='1')
    os.environ.pop('EN_FRY_BATCHES',None)


def plans(keys):
    from .plans import get
    from ._bindings import BINDINGS
    from robokitchen.english.recipe_policy.review import _rules
    rules=_rules()
    result=[]
    for key in keys:
        spec=get(key)
        if spec['id']!=key or BINDINGS[key]['id']!=key or spec['source']['url']!=rules[key]['source']['recipe_url']:
            raise ValueError(f'{key} recipe or task binding mismatch')
        result.append(spec)
    return result


def check(keys):
    """Construct complete controller plans without Isaac, USD files or output."""
    from .runtime import build, native_spec
    result={}
    for spec in plans(keys):
        plan=build(spec)
        initial, pan=native_spec(spec)
        if not plan.parts or not pan['name'] or initial['goal']['key'] != spec['id']:
            raise ValueError(spec['id'])
        result[spec['id']]=dict(title=spec['title'], scene=initial['scene'], pan=pan['name'],
            initial_components=len(plan.parts), initial_component_g=sum(p.grams for p in plan.parts))
    return result


def run(app, keys, out, *, negative=None, asset_root=None, direct=False, batch_poses=False):
    """Use the caller's existing Kit instance. Never owns the app or selects a GPU."""
    configure(keys,negative,direct)
    from . import assets
    from .runtime import Trial, build
    from .rescore import evaluate
    specs=plans(keys)
    out=Path(out).resolve()
    if any((out/key).exists() for key in keys):
        raise FileExistsError("Each task requires a fresh output directory")
    assets.configure(asset_root)
    directory=Path(__file__).resolve().parent
    files={str(p.relative_to(directory)):hashlib.sha256(p.read_bytes()).hexdigest()
           for p in sorted(directory.rglob('*.py'))}
    k=None
    results={}
    try:
        for spec in specs:
            key=spec['id']
            dest=out/key
            dest.mkdir(parents=True)
            try:
                plan=build(spec)
                if key=='07C1':
                    spec.update(capture_revision='B3')
                dump(dest/'plan.json',spec)
                dump(dest/'entry_sources.json',files)
                if negative:
                    dump(dest/'intervention.json',dict(id=key,mode=negative,kind='physical_rollout',
                         scoring='unmodified',designated_positive=False))
                print('BEGIN_EN',key,flush=True)
                cls=Trial
                if batch_poses and key=='07C1':
                    from .pancake.fast_trial import FastTrial
                    cls=FastTrial
                trial=cls(app,k,plan,dest)
                k=trial.k
                with trial:
                    trial.plan.run(trial)
                dump(dest/'dependencies.json',dict(version=1, package=__package__, direct_readback=direct,
                     reference_assets=assets.used(key), pose_readback=getattr(trial,'read_stats',None),
                     source=spec['source']))
                result=evaluate(dest)
                dump(dest/'verdict.json',result)
                dump(dest/'evidence.json',json.loads((dest/'measurements.json').read_text()))
                results[key]=result
                print('END_EN',key,result.get('success'),flush=True)
            except BaseException:
                (dest/'error.txt').write_text(traceback.format_exc())
                raise
    finally:
        if k is not None:
            k.subscription=None
    return results


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--keys',nargs='+',required=True)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--check-only', action='store_true', help='Kit-free plan check. No trajectory.')
    parser.add_argument('--asset-root',type=Path,help='Optional local data root containing assets/')
    parser.add_argument('--negative',choices=('raw','burnt'))
    parser.add_argument('--direct-readback',action='store_true')
    parser.add_argument('--batch-poses',action='store_true',help='07C1 only. Validate a vectorized read against native poses on each topology change.')
    args=parser.parse_args(argv)
    configure(args.keys,args.negative,args.direct_readback)
    if args.check_only:
        print(json.dumps(check(args.keys),allow_nan=False))
        return
    if not args.out:
        parser.error('--out is required for a rollout')
    gpu=int(os.environ['GPU'])
    from isaacsim import SimulationApp
    app=SimulationApp(dict(headless=True,active_gpu=gpu,physics_gpu=0,multi_gpu=False,
        renderer='RayTracedLighting',extra_args=['--/plugins/carb.tasking.plugin/threadCount=4',
        '--/plugins/omni.tbb.globalcontrol/maxThreadCount=4','--/app/asyncRendering=false',
        '--/rtx/hydra/supportMultiTickRate=false','--/renderer/multiGpu/enabled=false']))
    code=1
    try:
        run(app,args.keys,args.out,negative=args.negative,asset_root=args.asset_root,
            direct=args.direct_readback,batch_poses=args.batch_poses)
        code=0
    finally:
        app.close(exit_code=code)


if __name__=='__main__':
    main()
