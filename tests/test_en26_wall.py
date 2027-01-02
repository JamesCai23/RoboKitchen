"""Isolated deadline regressions. Counter fixtures do not measure robot performance."""
import json
import socket
import time
from types import SimpleNamespace
from unittest.mock import patch
import pytest
from robokitchen.en26 import registry, briefing, session
from robokitchen.en26.metrics import settings, time_report
from robokitchen.harness.control import InvalidCommand

class Plant:
    joints = [dict(home=0.,limits=[-1.,1.],unit="rad")]
    n = 0
    def drive(self,row):pass
    def step(self,n):
        self.n += 1
    def state(self):
        return dict(joint_positions=[0.], base_xy_yaw=[0.,0.,0.], lift_m=0.,
                    end_effectors={}, remaining_wall_s=20, hidden_score=1)


@pytest.fixture
def fake(monkeypatch):
    elapsed=[0.]
    def advance(seconds):
        assert seconds >= 0
        elapsed[0]+=seconds
    monkeypatch.setattr(time,"monotonic",lambda:elapsed[0])
    monkeypatch.setattr(time,"sleep",advance)
    return advance


def build(mode="paused",task="06M",hold=.1):
    prep=SimpleNamespace(task=task,mode=mode,profile="base",elapsed=300,reference=None,
                         row={"revision":"test","release_s":hold},budget=settings(task,mode))
    return session.Session(prep,Plant(),None,None,lambda env:{"payload":env.n})


def finish(s,score=None):
    a,b=socket.socketpair()
    with a,b:
        b.sendall(b'["end","done",{}]\n')
        return s.run(a,score if score else lambda r,rows: None)


def perfect(record,rows):
    return dict(success=True,witnesses=dict.fromkeys(registry.config("06M")["progress_milestones"],True))


def test_uniform_deadlines_across_the_suite():
    for k in registry.IDS:
        budget = dict(review_s=600, wall_budget_s=14400, simulation_budget_s=10800)
        assert registry.config(k)["budget"] == budget
        for mode in ("live","paused"):
            assert settings(k, mode) == dict(budget, advance_during_deliberation=mode=="live")
            report = time_report(k, mode, simulation_s=10800, wall_s=14400, inference_s=12800)
            assert not report["wall_over"] and not report["simulation_over"]
            assert "inference_over" not in report
            assert time_report(k, mode, simulation_s=10800.05,wall_s=13000,inference_s=100)["simulation_over"]


@pytest.mark.parametrize("task",["06M","01C3"])
def test_no_secondary_inference_timeout(fake,task):
    s=build(task=task)
    fake(s.limit-.5)
    reply=s.call("observe","get_robot_state",{})
    assert s.t==0 and s.inference_s == s.limit-.5
    assert reply["time_s"]==0 and not any(k.startswith("remaining_") for k in reply)
    reply=s.call("wait","step",dict(actions=[[0.]]*5))
    assert reply["time_s"]==.25 and s.active_s==pytest.approx(.25)
    result=finish(s)
    assert result["status"]=="done"
    assert result["wall_s"]==pytest.approx(s.limit-.15)
    assert result["simulation_s"]==pytest.approx(.35)


@pytest.mark.parametrize("mode",["live","paused"])
def test_old_six_hundred_second_cap_is_not_reused(fake,mode):
    s=build(mode)
    # 602 simulated seconds. The historical 06M simulation cap was 600.
    for i in range(301):
        response=s.call(str(i),"step",dict(actions=[[0.]]*40))
        assert "remaining_steps" not in response
    assert s.t==602 and s.clock()==pytest.approx(602)
    with pytest.raises(InvalidCommand):
        s.call("invalid","step",dict(actions=[[0.]]*41))
    assert s.steps==12040


@pytest.mark.parametrize("mode",["live","paused"])
def test_partial_batch_stops_at_deadline(fake,mode):
    s=build(mode)
    s.limit=s.options["timeout"]=.126
    with pytest.raises(TimeoutError,match="wall"):
        s.call("batch","step",dict(actions=[[0.]]*5))
    assert s.t==.10 and s.env.n==2 and s.clock()==pytest.approx(.126)
    with pytest.raises(TimeoutError,match="wall"):
        s.call("next","step",dict(actions=[[0.]]))
    assert s.env.n==2


def test_done_does_not_bypass_release_or_clear_prior_time(fake):
    s=build()
    fake(s.limit-.075)
    s.call("read","get_robot_state",{})
    result=finish(s,perfect)
    assert result['cause']=='wall' and result['status']=='timeout'
    assert result['scored_ticks']==1 and result["simulation_s"]==.05
    assert result['decision']==dict(task='06M',reward=0,progress=1.,timeout=True)
    assert s.env.n==1
    with pytest.raises(ValueError,match='restart'):finish(s)


@pytest.mark.parametrize("mode",["live","paused"])
def test_exact_completion_and_no_teardown_charge(fake,mode,monkeypatch):
    s=build(mode)
    s.limit=s.options["timeout"]=.1
    fake(73)
    close=session._Inbound.close
    def delayed_close(ch):
        fake(20)
        close(ch)
    monkeypatch.setattr(session._Inbound,"close",delayed_close)
    result=finish(s,perfect)
    assert result["status"]=="done" and result["decision"]["reward"]==1
    assert result["wall_s"]==pytest.approx(.1) and s.clock()>20


@pytest.mark.parametrize("mode",["live","paused"])
def test_late_sample_is_not_a_witness(fake,mode):
    s=build(mode)
    s.limit=s.options["timeout"]=1.001
    s.prep.row["release_s"]=1.
    def measure(env):
        if env.n==20:fake(.08)
        return dict(payload=env.n)
    s.measure=measure
    seen=[]
    def judge(rec,rows):
        seen.extend(x["tick"] for x in rows)
        return perfect(rec,rows)
    result=finish(s,judge)
    assert result["cause"]=="wall" and result["late_ticks"]==1
    assert result["scored_ticks"]==19 and len(s.rows)==21
    assert result["simulation_s"]==.95 and s.rows[-1]['wall_s']>s.limit
    if mode=="paused":
        assert seen==list(range(20)) and result["decision"]["reward"]==0
    else:
        assert result['rtf_in_band'] is False
        assert seen == list(range(20)) and result['decision']['reward'] == 0


def test_camera_time_is_charged_when_physics_paused(fake):
    s=build()
    fake(s.limit-.01)
    def capture(*a):
        fake(.04)
        return {}
    s.camera.capture=capture
    with pytest.raises(TimeoutError,match='wall'):
        s.call("sense","get_scene_state",{})
    assert s.t==0 and s.inference_s==pytest.approx(s.limit-.01)


def test_no_countdown_in_plan_or_nonmotion_reply(fake):
    s=build()
    class Planner:
        def __init__(self,joints,state,last,hz):self.state=state
        def query(self,name,args):
            fake(.125)
            return {"planner_status":"Success","start_state":self.state,"actions":[]}
    with patch("robokitchen.harness.motion.Planner",Planner):
        reply=s.call("plan","plan_motion",dict(goals=[]))
        assert "remaining_" not in json.dumps(reply) and "hidden_score" not in json.dumps(reply)
        assert s.t==0 and s.clock()==pytest.approx(.125) and s.inference_s==0
        fake(s.limit-.2)
        with pytest.raises(TimeoutError,match='wall'):
            s.call("late","plan_motion",dict(goals=[]))


def test_public_condition_and_review_are_separate(tmp_path):
    for mode in ["live","paused"]:
        p=SimpleNamespace(task="06M",mode=mode,profile="full",started=None,reference=None,
                          row={"release_s":5.},text={"goal":"fixture"},budget=settings("06M",mode))
        path=tmp_path/mode
        path.mkdir()
        data=briefing.stage(p,path)
        assert data==dict(mode=mode,sensors=["rgb","proprioception","thermal","audio"],
                          review_s=600,simulation_budget_s=10800,wall_budget_s=14400,release_s=5.,reference=None)
        text=(path/"TASK.md").read_text()
        assert "wall_budget_s" in text and "remaining_" not in text and "independent" not in text

        assert "10 minutes" in text and "3 hours" in text and "4 hours" in text
        assert "simulation_budget_s" in text


@pytest.mark.parametrize("mode", ["live", "paused"])
def test_simulation_stops_even_inside_a_batch(fake, mode):
    s = build(mode)
    assert s.simulation_ticks == 216000
    s.simulation_ticks = 3
    with pytest.raises(TimeoutError, match="simulation"):
        s.call("a", "step", dict(actions=[[0.]] * 4))
    assert s.env.n == 3 and s.clock() == pytest.approx(.15)
    with pytest.raises(TimeoutError, match="simulation"):
        s.call("b", "get_robot_state", {})
    assert s.env.n == 3


@pytest.mark.parametrize("mode", ["live", "paused"])
@pytest.mark.parametrize("ticks, status", [(1, "timeout"), (2, "done")])
def test_simulation_cutoff_during_release(fake, mode, ticks, status):
    s = build(mode, hold=.1)
    s.simulation_ticks = ticks
    result = finish(s, perfect)
    assert result["status"] == status and result["scored_ticks"] == ticks == s.env.n
    assert result["decision"]["reward"] == int(status == "done")
    assert result["cause"] == ("simulation" if status == "timeout" else None)


def test_thinking_only_advances_live_simulation(fake):
    live, paused = build("live"), build("paused")
    live.simulation_ticks = paused.simulation_ticks = 2
    fake(.2)
    paused.catch_up()
    assert paused.t == 0 and paused.clock() == pytest.approx(.2)
    with pytest.raises(TimeoutError, match="simulation"):
        live.catch_up()
    assert live.t == .1


def test_first_deadline_is_wall_when_step_is_late(fake):
    s = build("paused")
    s.simulation_ticks = 3
    s.limit = s.options["timeout"] = .12
    with pytest.raises(TimeoutError, match="wall"):
        s.call("b", "step", dict(actions=[[0.]] * 5))
    assert s.t == .1 and s.env.n == 2
