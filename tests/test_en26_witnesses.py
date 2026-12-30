"""Boundary checks for process evidence. These never count as physical runs."""
import pytest
from types import SimpleNamespace
from robokitchen.en26.sparse_recipe import station_bounds,material_intervals,measure
from robokitchen.en26.task_judge import threshold,probe,salad_portions,fork_opening,specification,early_roast


def test_nonoverlapping_contacts():
    # Concurrent stations cannot multiply the heat duration.
    a=[[40.,0.]]*6
    b=[[40.,30.]]*6
    low,high,faces=station_bounds([(800,a),(1500,b)],1)
    assert (low,high,faces)==(70,75,[40,30])
    with pytest.raises(ValueError):
        station_bounds([(800,a),(805,b)],1)


def test_measured_time_is_bound_to_its_own_clock():
    rows=[dict(tick=0,values={"cook_s":0}),dict(tick=20,values={"cook_s":10})]
    integral=dict(field="cook_s",start_tick=0,end_tick=20,source="raw:1-21",
                  dt_s=.05,substeps=200,integrated_s=10.)
    assert material_intervals(rows,[integral],{"cook_s"})=={"cook_s":[(0,20)]}
    for invalid in [[integral,integral],[dict(integral,substeps=100)],[dict(integral,end_tick=19)]]:
        with pytest.raises(ValueError):material_intervals(rows,invalid,{"cook_s"})


def test_only_positive_observations_admit_an_alternate_unit():
    assert probe("03C2",{"min_face_brown_fraction":.4},"min_face_brown_g")==.4
    for x in (float("nan"),-.1,1.01):
        with pytest.raises(ValueError):probe("03C2",{"min_face_brown_fraction":x},"min_face_brown_g")
    with pytest.raises(ValueError):
        probe("03C2",{"min_face_brown_fraction":.5,"min_face_brown_g":0.},"min_face_brown_g")


def test_service_inventory_with_mixing_bowl_remainder():
    row=dict(served_ids=list(map(str,range(32))),bowl_nodes=[[0,1,2],list(range(3,31)),[31]])
    assert salad_portions(row)
    row["bowl_nodes"][-1]=[0]
    assert not salad_portions(row)


def test_fork_must_open_opaque_tissue():
    a=dict(values=dict(opened_seam_mm2=0.))
    b=dict(values=dict(opened_seam_mm2=3.,opaque_fillets=4,cooked_fillets=4,fork_flake_N=.3))
    assert list(fork_opening([a,b]))[-1]["values"]["_opening_under_load"]
    with pytest.raises(ValueError):list(fork_opening([b]))
    no_load=dict(values=dict(b["values"],fork_flake_N=0.))
    premature=dict(values=dict(b["values"],cooked_fillets=0))
    retry=dict(values=dict(b["values"],opened_seam_mm2=3.4))
    observations=list(fork_opening([a,premature,no_load,b,retry]))
    assert [r["values"]["_opening_under_load"] for r in observations]==[False,False,False,False,True]


@pytest.mark.parametrize("probe_name",["opened_seam_mm2","separated_flake_g"])
@pytest.mark.parametrize("action",["premature","new_load","missing_force","rest_only"])
def test_fork_timing_against_an_otherwise_finished_dish(probe_name,action):
    # A fully cooked plate at the end cannot repair an early fork test.
    task="03C4"
    spec=specification(task)
    text=dict(goal="Serve four",ingredients=[],steps=[s["phrase"] for s in spec.values()])
    contract=dict(id=task,timing=dict(control_hz=20,release_s=1.),
                  checkpoints=[dict(limits={"cooked_fillets":(0,0)}),
                               dict(limits={"cooked_fillets_served":(4,4)})])
    prep=SimpleNamespace(task=task,text=text,evaluation_contract=lambda:contract)
    def sample(t):
        v=dict(cooked_fillets=4 if t>=2 else 0,opaque_fillets=4,
               uncovered_roast_s=600 if t else 0.,fork_flake_N=.3 if t in (1,3) else 0.,
               raw_loaded_separately=4,min_brushed_oil_g=1.,min_salt_g=.1,min_dark_pepper_g=.1,
               cooked_fillets_served=4 if t>=4 else 0,herbs_on_plate_g=1.,
               steamed_broccoli_g=10.,lemon_on_plate_g=5.,squeezed_juice_g=1.)
        v[probe_name]=0. if not t else (2. if t>=3 and action!="premature" else 1.)
        if action=="missing_force" and t==3:v.pop("fork_flake_N")
        if action=="rest_only" and t==3:v["fork_flake_N"]=0.
        return dict(tick=t,source="fixture",values=v,lots={},served_ids=list("abcd") if t>=4 else [],
                    min_support_N=1.,assist_N=0.,max_speed_m_s=0.)
    interval=dict(field="uncovered_roast_s",start_tick=0,end_tick=1,source="fixture",
                  dt_s=.05,substeps=12000,integrated_s=600.)
    evidence=dict(reset=sample(0),events=[sample(i) for i in range(1,4)],
                  tail=[sample(i) for i in range(4,25)],material_time=[interval])
    report=measure(prep,evidence)
    if action=="missing_force":
        assert report["decision"] is None and report["status"]=="partial"
    else:
        assert report["decision"]["success"]==(action=="new_load")
        assert report["decision"]["witnesses"]["served"]
        assert report["decision"]["first_ticks"].get("transformation")==(
            3 if action=="new_load" else None)


def test_potato_only_roast_needs_a_separate_fish_heat_reading():
    assert early_roast(dict(fish_roast_J=14.734,grill_heat_J=0))==14.734
    assert early_roast(dict(fish_roast_J=0,grill_heat_J=105000)) is None
    with pytest.raises(KeyError):early_roast(dict(grill_heat_J=0))


def test_tray_at_loading_and_interrupted_simmer():
    name="min_tray_before_load_C"
    assert not threshold("10C2",{name:130},name,(130,None))
    assert threshold("10C2",{name:171.86},name,(130,None))
    v=dict(covered_pasta_s=533.1,open_stir_pasta_s=7.2,stir_contacts=3)
    assert threshold("02C4",v,"covered_pasta_s",(540,None))
    assert not threshold("02C4",dict(v,open_stir_pasta_s=0.),"covered_pasta_s",(540,None))
