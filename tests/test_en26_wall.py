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

TWO_HOURS = set("""01C2 01C3 02C1 02C2 02C3 02C4 03C3 03C5 04C4 04C5 05C1 05C2 05C4
06C1 06C2 06C3 07C2 07C3 07C5 08C1 08C2 08C3 08C5 09C1 09C2 09C3 09C4 09C5 10C1 10C2 10C4""".split())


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


def test_only_fixed_mapping_can_set_deadline(monkeypatch):
    assert len(TWO_HOURS)==31
    read=registry.read
    def without_legacy(path):
        data=read(path)
        if path.name=="config.json": data.pop("budget")
        return data
    monkeypatch.setattr(registry,"read",without_legacy)
    for k in registry.IDS:
        label,seconds=("long",7200) if k in TWO_HOURS else ("short",3600)
        assert registry.config(k)["budget"]==dict(budget_class=label,wall_budget_s=seconds)
        for mode in ("live","paused"):
            assert settings(k,mode)==dict(review_s=300,budget_class=label,wall_budget_s=seconds,
                                          advance_during_deliberation=mode=="live")
            result=time_report(k,mode,simulation_s=seconds-1,wall_s=seconds,inference_s=seconds-1)
            assert not result['wall_over']
            assert not any(k in result for k in ("inference_over","simulation_over"))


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
def test_simulated_duration_is_diagnostic_only(fake,mode):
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
        assert result['rtf_in_band'] is False and not seen and result['decision'] is None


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
                          review_s=300,budget_class="short",wall_budget_s=3600,release_s=5.,reference=None)
        text=(path/"TASK.md").read_text()
        assert "wall_budget_s" in text and "remaining_" not in text and "independent" not in text
