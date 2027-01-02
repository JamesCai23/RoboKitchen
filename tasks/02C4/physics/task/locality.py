"""Select at most eight physical cores inside the inherited allowed mask."""
from pathlib import Path
import time

def choose(cores,gpu):
    global _planned
    _planned=None
    root=Path('/sys/devices/system/cpu')
    groups={}
    for cpu in sorted(cores):
        topology=root/f'cpu{cpu}'/'topology'
        pair=(topology/'thread_siblings_list').read_text().strip()
        groups.setdefault(pair,set()).add(cpu)
    def counters():
        out={}
        for line in Path('/proc/stat').read_text().splitlines():
            name,*items=line.split()
            if name.startswith('cpu') and name[3:].isdigit() and int(name[3:]) in cores:
                fields=list(map(int,items[:8]))
                out[int(name[3:])]=(sum(fields),sum(fields[3:5]))
        return out
    a=counters();time.sleep(.35);b=counters()
    def idle(group):
        elapsed=sum(b[i][0]-a[i][0] for i in group)
        quiet=sum(b[i][1]-a[i][1] for i in group)
        return quiet/max(1,elapsed)
    # Repeated projection and PhysX barriers transfer cache lines. Prefer
    # whole L3 groups on the same socket when the load is comparable.
    lanes=sorted(groups.values(),key=lambda g:(-idle(g),(min(g)-int(gpu)*7)%len(cores)))
    sets={}
    for pair in lanes:
        shared=root/f'cpu{min(pair)}/cache/index3/shared_cpu_list'
        key=shared.read_text().strip() if shared.exists() else str(min(pair))
        sets.setdefault(key,[]).append(pair)
    blocks=sorted(sets.values(),key=lambda g:-idle(set().union(*g)))
    compact=[p for block in blocks for p in block][:8]
    # The greedy eight-pair fallback can leave two cores on each of
    # four L3s. dispatcher_layout would then return None and *both*
    # PhysX and Kit/control isolation would silently disappear.
    full=[group for group in blocks if len(group)==4]
    if len(full)>=2:
        compact=full[0]+full[1]
    elif full and len(lanes)>=8:
        compact=full[0]+[p for p in lanes if p not in full[0]][:4]
    else:
        return set().union(*compact)
    mask=set().union(*compact)
    # Resolve ties as before, preferring the lower SMT ID. Use the
    # quieter *actual* lane within each selected physical pair.
    def best(pair):
        return max(pair,key=lambda i:(idle({i}),-i))
    team=[best(p) for p in compact[:4]]
    rest=compact[4:]
    ctl=max(rest,key=lambda p:(idle(p),min(p)))
    kit={best(p) for p in rest if p is not ctl}
    _planned=(mask,team,set().union(*rest),kit,{best(ctl)})
    print('PASTA_L3',team,'Kit',sorted(kit),'control',best(ctl),
          'physical idle',[round(idle(p),3) for p in compact],flush=True)
    return mask

_planned=None

def dispatcher_layout(mask):
    """Keep a team of four on one L3, on four distinct physical cores."""
    if _planned is not None and _planned[0]==mask:
        return _planned[1],_planned[2]
    domains={}
    root=Path('/sys/devices/system/cpu')
    for cpu in sorted(mask):
        path=root/f'cpu{cpu}'
        shared=(path/'cache/index3/shared_cpu_list').read_text().strip()
        siblings=(path/'topology/thread_siblings_list').read_text().strip()
        domains.setdefault(shared,{}).setdefault(siblings,[]).append(cpu)
    for _,domain in sorted(domains.items(),key=lambda item:-min(min(a) for a in item[1].values())):
        if len(domain)!=4:continue
        workers=[group[0] for group in domain.values()]
        other=set(mask).difference(*domain.values())
        if len(other)>=4:return workers,other

_team={}
def _task_epoch(tid):
    # The job name can be 'python' for all PhysX workers. Match the worker
    # birth cohort, its inherited restricted mask, and task lifetime instead.
    p=Path('/proc/self/task')/str(tid)
    return (p/'stat').read_text().rsplit(')',1)[-1].split()[19]

def _tasks():
    return {int(p.name) for p in Path('/proc/self/task').iterdir()}

def _single_team(workers,newborn):
    cohort={}
    for tid in newborn:
        try:
            if os.sched_getaffinity(tid)==set(workers):cohort[tid]=_task_epoch(tid)
        except OSError:continue
    return cohort if len(cohort)==len(workers)==4 else {}

def place_dispatcher():
    # Keep the four CPU solver workers on separate cores of one L3.
    # No global policy, priorities, cpusets or thread counts are modified.
    try:
        mask=os.sched_getaffinity(0)
        layout=dispatcher_layout(mask)
        if not layout:return
        cores,other=layout
        kit,control=lanes()
        if len(_team)!=4 or not kit or not control:
            print('PHYSX_LOCALITY unchanged, ambiguous cohort',sorted(_team),flush=True)
            return
        mapping=list(zip(sorted(_team),cores))
        for tid,core in mapping:
            if _task_epoch(tid)!=_team[tid] or os.sched_getaffinity(tid)!=set(cores):
                print('PHYSX_LOCALITY changed worker',tid,flush=True)
                return
        pinned=[]
        try:
            for tid,core in mapping:
                os.sched_setaffinity(tid,{core})
                pinned.append(tid)
        except OSError:
            for tid in pinned:
                try:
                    if _task_epoch(tid)==_team[tid]:os.sched_setaffinity(tid,set(cores))
                except OSError:pass
            raise
        # Match TBB only in this same private Kit process. The Kit main
        # thread uses three physical cores; leave their second siblings
        # available for TBB, without competing with the control/PX cores.
        root=Path('/sys/devices/system/cpu')
        def socket(cpu):
            return (root/f'cpu{cpu}/topology/thread_siblings_list').read_text().strip()
        ctl_sibs={socket(i) for i in control}
        helpers={i for i in other if socket(i) not in ctl_sibs}
        isolated=[]
        if len(helpers)>=5:
            for tid in _tasks():
                try:
                    path=Path('/proc/self/task')/str(tid)
                    if (path/'comm').read_text().strip()!='tbb.worker':continue
                    if os.sched_getaffinity(tid)!=mask:continue
                    os.sched_setaffinity(tid,helpers)
                    isolated.append(tid)
                except OSError:continue
        print('PHYSX_LOCALITY team',mapping,'tbb',sorted(isolated),
              'helper_cpus',sorted(helpers),flush=True)
        return other
    except OSError as e:
        print('PHYSX_LOCALITY unavailable',e,flush=True)

from contextlib import contextmanager
import os

@contextmanager
def solver_domain():
    global _team
    _team={}
    before=os.sched_getaffinity(0)
    layout=dispatcher_layout(before)
    if not layout:
        yield
        return
    workers,_=layout
    try:
        existing=_tasks()
        os.sched_setaffinity(0,workers)
    except OSError:
        yield
        return
    try:yield
    finally:
        os.sched_setaffinity(0,before)
        try:_team=_single_team(workers,_tasks()-existing)
        except OSError:_team={}

def lanes():
    # Avoid migrating alternating short bursts of the controller and Kit
    # between CCDs. Leave the rest of Kit and the observer pools schedulable.
    mask=os.sched_getaffinity(0)
    if _planned is not None and _planned[0]==mask:
        return _planned[3],_planned[4]
    layout=dispatcher_layout(mask)
    if layout is None:return None,None
    workers,other=layout
    kit=sorted(other)
    def siblings(i):
        path=Path(f'/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list')
        return path.read_text().strip()
    cores=list({siblings(i):i for i in reversed(kit)}.values())
    if len(cores)!=4:return None,None
    print('COMPUTE_DOMAINS attach',workers,'Kit',sorted(cores[1:]),'control',cores[0],flush=True)
    return set(cores[1:]),{cores[0]}
