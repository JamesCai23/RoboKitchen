"""Rule-level timing regressions. Fabricated states never enter the evidence ledger."""
from types import SimpleNamespace
import pytest
from robokitchen.en26 import kitchen, sparse_recipe, task_judge
from robokitchen.en26.recipe_rules import TIME_BOUNDS, RULES, around, time_ok


@pytest.mark.parametrize("task,channel,bounds", [
    ("01C3","shortest_sear_s",(54,132)),("01C3","longest_sear_s",(54,132)),
    ("01C3","raw_marination_s",(600,None)),("07C1","face_contact_s",(51,69)),
    ("07C5","roast_s",(600,None)),("07C5","baste_at_s",(240,360)),
    ("04C5","potato_toss_at_s",(540,660)),("02C3","min_fry_face_s",(255,345)),
    ("06C4","max_immersion_s",(4.5,11)),("03C4","uncovered_roast_s",(540,990)),
    ("09C2","max_bake_s",(432,660)),("06C2","bake_s",(810,1320)),
    ("05C4","min_sear_face_s",(76.5,103.5)),("05C4","min_foil_rest_s",(255,345)),
])
def test_time_band_and_one_extra_tick(task,channel,bounds):
    assert TIME_BOUNDS[task,channel]==bounds
    lo,hi=bounds
    assert time_ok(task,channel,lo)
    assert not time_ok(task,channel,lo-.05)
    if hi is None:
        assert time_ok(task,channel,lo+3000)
    else:
        assert time_ok(task,channel,hi)
        assert not time_ok(task,channel,hi+.05)


def test_every_terminal_clock_rejects_excess_and_missing_values():
    for (task,name),(low,high) in TIME_BOUNDS.items():
        if name.endswith("_at_s") or task=="07C1":continue
        rules={name:(low,high)}
        with pytest.raises((KeyError,ValueError)):
            task_judge.terminal_clock_errors(task,rules,{})
        with pytest.raises(ValueError):
            task_judge.terminal_clock_errors(task,rules,{name:float('nan')})
        x=low if low is not None else 1.
        check=lambda v:task_judge.terminal_clock_errors(task,rules,{name:v})
        assert not check(x)
        if high is not None:
            assert check(high+.05)=={name:high+.05} and not check(high)
        if low is not None:assert check(low-.05)
    assert around("round_thickness_mm",10)==("round_thickness_mm",9.,11.)


def example(task,elapsed,baste=300.,omit=False):
    stages=task_judge.specification(task)
    def basic(x):
        low,high=x
        return low if low is not None else (1. if high is None else high)
    values={n:basic(bound) for stage in stages.values() for n,bound in stage['limits'].items()}
    times=[name for name in values if name.endswith('_s') and not name.endswith('_at_s')]
    target=times[-1]
    count=task_judge.PORTIONS.get(task,1)
    text=dict(goal="test",ingredients=[],steps=[s["phrase"] for s in stages.values()])
    spec=dict(id=task,timing=dict(control_hz=20,release_s=1.),
              checkpoints=[dict(limits={"delivered":(0,0)}),dict(id="served",limits={"delivered":(1,1)})])
    prep=SimpleNamespace(text=text,task=task,evaluation_contract=lambda:spec)
    def sample(t):
        # At least one complete sample is in range before crossing the ceiling.
        duration=min(t/20,elapsed)
        v=dict(values,delivered=int(t>round(elapsed*20)))
        for n in times:
            v[n]=min(duration,values[n]) if n.startswith("min_") else duration
        if task=="03C4":
            opened=duration>=540
            v.update(cooked_fillets=4 if opened else 0,separated_flake_g=float(opened),
                     fork_flake_N=float(opened and t==10800))
        if task=="07C5":
            v.update(baste_at_s=min(duration,baste),min_baste_g=float(duration>=baste))
        if omit and t==last:v.pop(target)
        return dict(tick=t,source="fixture",values=v,lots={},served_ids=list(map(str,range(count))) if v["delivered"] else [],
                    min_support_N=1.,assist_N=0.,max_speed_m_s=0.)
    last=round(elapsed*20)+21
    event_ticks={1,last-21}
    for n in times:
        event_ticks.add(min(round(values[n]*20),last-21))
    def dense():return task_judge.assess(spec,text,(sample(t) for t in range(last+1)))
    def sparse():
        events=[sample(t) for t in sorted(event_ticks)]
        evidence=dict(reset=sample(0),events=events,tail=[sample(t) for t in range(last-20,last+1)],
                      terminal_tick=last)
        return sparse_recipe.measure(prep,evidence)
    return dense,sparse


@pytest.mark.parametrize('task,seconds', [('03C4',990.),('06C4',11.),('09C2',660.)])
def test_overcooking_after_measured_success_is_terminal(task,seconds):
    for method in example(task,seconds):
        result=method()
        assert result['decision']['success'],result
    for method in example(task,seconds+.05):
        result=method()
        assert result['status'] in ('measured','measured_events')
        assert not result['decision']['success']
        assert not result['decision']['witnesses']['transformation']
        assert seconds+.05 in result['decision']['process_violations'].values()
    dense,sparse=example(task,seconds,omit=True)
    assert dense()['decision'] is None
    try:
        r=sparse()
    except (KeyError,ValueError):
        pass
    else:
        assert r['decision'] is None


@pytest.mark.parametrize("roast,baste,expected",[
    (600.,239.95,False),(600.,240.,True),(700.,360.,True),
    (600.,360.05,False),(599.95,300.,False)])
def test_real_roast_time_and_first_baste_are_independent(roast,baste,expected):
    for method in example("07C5",roast,baste):
        result=method()
        assert result['decision']['success']==expected,result
    sample=dict(connected=13,oil_gaps_min_g=1,salt_g=1,roast_s=roast,hot_baste_at_s=baste,
                scooped_g=3,min_basted_g=.1,served=13,plated_mass_g=[1]*13,
                common_free_ticks=20,plated_basis_N=1,gel_min=1,brown_min=1,dry_min=1)
    result=kitchen.potato(dict(slits=[3]*13,min_ligament=1,outcome=sample))
    assert result["witnesses"]["transformation"]==expected


@pytest.mark.parametrize("contact,ok",[(53.95,False),(54.,True),(132.,True),(132.05,False)])
def test_shrimp_face_contacts_in_both_readers(contact,ok):
    ids=[str(j) for j in range(14)]
    unit=dict(face_a_s=contact/2,face_b_s=contact/2,raw_marination_s=600,flour_g=1.,vein_g=0.,
              inversions=1,sear_mm2=1.,opacity_gain=1.,support_on_plate_N=1.)
    tracks={k:dict(unit) for k in ids}
    assert (task_judge.shrimp(15000,tracks,set(ids),{k:(contact/2,contact/2,600.) for k in ids}, {})==14)==ok
    end=12200+round(contact*20)-1
    spans=dict(marinade_start=1,marinade_end=12001,oil_ready=12002,floured=12003,seared=end)
    reset=dict(shrimp={k:dict(vein_g=.1,flour_g=0.,sear_mm2=0.,opacity_gain=0.) for k in ids})
    midpoint=12200+int(contact*10)-1
    for k in ids:
        tracks[k].update(first_hot_tick=12200,turn_tick=midpoint,contact_s=[[int(contact*10)/20,contact-int(contact*10)/20]]*6)
    events=[dict(tick=12003,shrimp=tracks),
            dict(tick=midpoint,shrimp={k:dict(contact_s=[[int(contact*10)/20,0.]]*6) for k in ids}),
            dict(tick=end,shrimp=tracks)]
    def proof():return sparse_recipe.shrimp_proof(reset,events,dict(served_ids=ids),spans)
    if ok:assert len(proof())==14
    else:
        with pytest.raises(ValueError,match='insufficient'):proof()
