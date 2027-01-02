"""Tests of contracts and controls. Synthetic fixtures never enter policy reports."""
import pytest
from robokitchen.en26.registry import TASKS, IDS,ROOT,config
from robokitchen.en26.session import Preparation
from robokitchen.en26.decisions import verdict
from robokitchen.en26.metrics import outcome
from robokitchen.en26 import task_judge as judge
from robokitchen.en26 import inventory_judge as inv
from robokitchen.en26.recipe_rules import RULES

workspace = pytest.mark.skipif(not (TASKS / "06M" / "criteria.json").is_file(), reason="requires installed task contracts")


def test_partition():
    assert judge.TASKS == set(IDS)
    assert len(judge.operation_judge.BINDINGS)+len(inv.CLAUSES)==30
    assert len(RULES)==49
    assert judge.assess({"id":"99X"},{},[])["status"]=="unmapped"
    for key in RULES:
        rules=judge.specification(key)
        assert all(s["limits"] for s in rules.values())
        assert all(len(s["limits"])==len(group[1]) for s,group in zip(rules.values(),RULES[key]))
        assert set(rules)==set(config(key)["progress_milestones"])


@workspace
@pytest.mark.parametrize("key",IDS)
def test_bound_and_missing(key):
    p=Preparation(key,"paused")
    callback=judge.bind(p)
    if key in RULES:
        clauses={k:v["phrase"] for k,v in judge.specification(key).items()}
    elif key in inv.CLAUSES:
        clauses=inv.CLAUSES[key]
        assert {s["stage"] for s in p.evaluation_contract()["measurements"]["ordered"]}==set(clauses)
    elif key=="07C1":
        clauses=judge.crepe_judge.CLAUSES
    else:
        clauses=judge.operation_judge.BINDINGS[key]
    goal=p.text["goal"]
    assert verdict(p.text,dict(goal=goal,**clauses),dict.fromkeys(["goal",*clauses],True),{})["success"]
    for records in ([],[dict(tick=0)],[dict(tick=0,physical={"tick":1,"success":True})]):
        assert callback(p.row,records) is None
        assert callback.report["status"]=="missing_or_invalid"
    with pytest.raises(ValueError):
        callback(dict(p.row,revision="mismatch"),[])


def scalar_values(limits):
    return {k:(lo if lo is not None else hi) for k,(lo,hi) in limits.items()}


def items(groups,placed):
    tracks={}
    for g in groups:
        for j in range(g["min"]):
            uid="piece"+str(len(tracks))
            tracks[uid]=dict(kind=g["kind"],origin=g["origins"][j%len(g["origins"])],
                             zone=g["zone"] if placed else g["start"],support_N=1.)
    return tracks


def operation_reset(spec):
    return dict(values=scalar_values(spec["initial"]),items=items(spec["groups"],False))


@workspace
@pytest.mark.parametrize("key",sorted(inv.CLAUSES))
def test_physical_stationary_zero(key):
    p=Preparation(key,"live")
    c=p.evaluation_contract()
    spec=c["measurements"]
    # Reset by itself earns neither progress nor success.
    d=judge.assess(c,p.text,[dict(operation_reset(spec),tick=0)])["decision"]
    assert not d["success"] and not any(d["witnesses"].values())
    assert outcome(key,success=False,witnesses=d["witnesses"])["progress"]==0


def blank_lots(p):
    return {x["name"]:dict(unit=x["unit"],issued=x["quantity"],used=0.,remaining=x["quantity"])
            for x in p.text["ingredients"]}


def shrimp_reset():
    return {str(i):dict(face_a_s=0.,face_b_s=0.,raw_marination_s=0.,vein_g=.03,sear_mm2=0.,
                        opacity_gain=0.,flour_g=0.,support_on_plate_N=0.,inversions=0)
            for i in range(14)}


def recipe_reset(p):
    c=p.evaluation_contract()
    v={name:0. for group in judge.specification(p.task).values() for name in group["limits"]}
    v.update(scalar_values(c["checkpoints"][0]["limits"]))
    row=dict(values=v,lots=blank_lots(p),served_ids=[],tick=0)
    if p.task=="01C3":
        row["shrimp"]=shrimp_reset()
    return row


@workspace
@pytest.mark.parametrize("key",sorted(RULES))
def test_recipe_reset_and_plated_spoof(key):
    p=Preparation(key,"paused")
    c=p.evaluation_contract()
    row=recipe_reset(p)
    d=judge.assess(c,p.text,[row])["decision"]
    assert not d["success"] and not any(d["witnesses"].values())
    # Give the author every terminal scalar and a claimed success label.
    # Omitted actions and unused ingredients must still defeat it.
    v=dict(row["values"],**scalar_values(c["checkpoints"][-1]["limits"]))
    ready=dict(row,values=v,served_ids=["food"],success=True,phase="done",
               assist_N=0.,min_support_N=1.,max_speed_m_s=0.)
    report=judge.assess(c,p.text,[row]+[dict(ready,tick=t) for t in range(1,25)])
    assert report["status"]=="measured"
    assert not report["decision"]["success"] and not report["decision"]["witnesses"]["served"]
    bad=recipe_reset(p)
    bad["lots"].pop(next(iter(bad["lots"])))
    assert judge.assess(c,p.text,[bad])["decision"] is None


@workspace
def test_missing_shrimp_and_invalid_clock():
    p=Preparation("01C3","paused")
    c=p.evaluation_contract()
    row=recipe_reset(p)
    row["shrimp"].pop("13")
    assert judge.assess(c,p.text,[row])["decision"] is None
    reset=recipe_reset(p)
    row=recipe_reset(p)
    row.update(tick=1)
    row["shrimp"]["10"]["raw_marination_s"]=600
    assert judge.assess(c,p.text,[reset,row])["decision"] is None
    row=recipe_reset(p)
    row["shrimp"]["1"]["opacity_gain"]=1
    assert judge.assess(c,p.text,[row])["decision"] is None


def test_inventory_provenance():
    g=[dict(kind="fruit",origin="tree",origins=["tree"],zone="dish",start="box",min=2,max=2)]
    ids={}
    inv.inventory(items(g,False),g,ids,reset=True)
    good=items(g,True)
    assert not inv.inventory(good,g,ids,reset=False)
    good["piece0"]["support_N"]=0
    assert inv.inventory(good,g,ids,reset=False)
    good["piece0"]["origin"]="other"
    with pytest.raises(ValueError):
        inv.inventory(good,g,ids,reset=False)


def test_balance_is_relative():
    assert inv.additional("03E",dict(net_a_g=210,net_b_g=225),{},None)
    assert not inv.additional("03E",dict(net_a_g=210,net_b_g=235),{},None)
    assert inv.additional("09E",dict(a_ml=90,b_ml=94,c_ml=100,consecutive_same_bowl=0),{},None)
    assert not inv.additional("09E",dict(a_ml=90,b_ml=94,c_ml=101,consecutive_same_bowl=0),{},None)


@workspace
def test_untared_scale_is_not_a_weighing():
    p=Preparation("03E","paused")
    c=p.evaluation_contract()
    spec=c["measurements"]
    v=scalar_values(spec["always"])
    for stage in spec["ordered"]:
        v.update(scalar_values(stage["limits"]))
    v.update(scalar_values(spec["final"]))
    reset=dict(operation_reset(spec),tick=0)
    def trial(ready):
        row=dict(items=items(spec["groups"],True),support_N=2.,assist_N=0.,scale_ready=ready,
                 values=v if ready else dict(v,scale_error_g=None,net_a_g=None,net_b_g=None))
        return judge.assess(c,p.text,[reset]+[dict(row,tick=t) for t in range(1,34)])
    assert trial(True)["decision"]["success"]
    waiting=trial(False)["decision"]
    assert not waiting["success"] and not waiting["witnesses"]["stage_weigh"]
    del v["scale_error_g"]
    assert trial(True)["decision"] is None
