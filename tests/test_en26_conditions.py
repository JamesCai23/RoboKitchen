"""Protocol checks without a model, robot, hosted services or Isaac."""
import json
from pathlib import Path
import socket
import time
from types import SimpleNamespace
import wave

import numpy as np
from PIL import Image
import pytest

from robokitchen.en26 import briefing, demo
from robokitchen.en26.session import Preparation, Session
from robokitchen.en26.registry import TASKS, IDS, ROOT, read
from robokitchen.en26.metrics import settings
from robokitchen.en26.decisions import verdict
from robokitchen.en26.observation import PROFILES


class Rig:
    joints = [{"home": 0., "unit": "rad", "limits": [-1,1]}]
    q = 0.
    ticks = 0

    def drive(self, row):
        self.q = row[0]

    def step(self, steps):
        assert steps == 3
        self.ticks += 1

    def state(self):
        return dict(joint_positions=[self.q], end_effectors={}, lift_m=0., base_xy_yaw=[0,0,0],
                    hidden_marker="never public")


class Sensor:
    def capture(self, root, index, t):
        Image.new("RGB", (16, 8)).save(root/"rgb.jpg")
        Image.fromarray(np.arange(8,dtype="<u2").reshape(2,4)).save(root/"temp.png")
        (root/"private-labels.json").write_text("forbidden")
        samples=round(t * 48000)
        with wave.open(str(root/"m.wav"),"wb") as f:
            f.setparams((2, 2, 48000, samples, "NONE", ""))
            f.writeframes(np.zeros((samples,2),"<i2").tobytes())
        return dict(rgb="rgb.jpg", time_s=t, width=16, height=8, fx=5, fy=5, cx=8, cy=4,
                    private_marker="forbidden", optical_to_base=np.eye(4).tolist(),
                    thermal=dict(path="temp.png",stride=4, valid_pixels=7, invalid=0, time_s=t, scale_K=.01),
                    audio=dict(start_s=0,end_s=t,gap_s=0,available=True,path="m.wav"))


def make(tmp_path, mode, profile="full"):
    prep = SimpleNamespace(task="06M", mode=mode, profile=profile, elapsed=0., reference=None,
                           row={"release_s": .1, "revision":"test"}, budget=settings("06M",mode))
    return Session(prep, Rig(), Sensor(), tmp_path, lambda env: {"secret": env.ticks})


@pytest.fixture
def now(monkeypatch):
    counter = [100.]
    monkeypatch.setattr(time,"monotonic",lambda:counter[0])
    monkeypatch.setattr(time,"sleep",lambda dt:counter.__setitem__(0,counter[0]+dt))
    return counter


@pytest.mark.parametrize("mode",["live","paused"])
@pytest.mark.parametrize("profile",PROFILES)
def test_time_and_inputs(tmp_path, mode, profile, now):
    s=make(tmp_path, mode, profile)
    now[0]+=.211
    state=s.call("s","get_robot_state",{})
    assert "hidden_marker" not in state and not list(tmp_path.iterdir())
    s.call("b","step",{"actions":[[.04]]*4})
    assert s.t==pytest.approx(.4 if s.live else .2)
    assert now[0]-100==pytest.approx(.4 if s.live else .411)
    obs=s.call("c","get_scene_state",{})
    assert "forbidden" not in json.dumps(obs) and "secret" not in json.dumps(obs)
    assert "hidden_marker" not in json.dumps(obs)
    assert json.loads((tmp_path/obs["proprioception"]).read_text())["time_s"]==obs["time_s"]
    camera=obs["camera"]
    names=[n.name for n in (tmp_path/"frames").iterdir()]
    for field,suffix in (("audio",".wav"),("audio","spectrum.png"),
                         ("thermal","thermal.png"),("thermal","preview.png")):
        assert (field in camera)==(field in PROFILES[profile])==any(n.endswith(suffix) for n in names)
    assert not list(tmp_path.rglob("*private*"))
    previous=s.t
    now[0]+=.251
    s.call("d","get_robot_state",{})
    assert s.t-previous==pytest.approx(.25 if s.live else 0.)
    assert s.inference_s==pytest.approx(.462)


@pytest.mark.parametrize("mode",["live","paused"])
def test_cutoffs(tmp_path,mode,now):
    s=make(tmp_path,mode)
    now[0]+=s.limit+1.
    with pytest.raises(TimeoutError,match="wall"):
        s.call("1","step",{"actions":[[0.]]})
    assert s.t == 0 and s.steps == 0
    assert s.inference_s==pytest.approx(s.limit)
    s=make(tmp_path,mode)
    s.call("2","step",{"actions":[[0.]]*2})
    assert s.call("3","get_robot_state",{})["time_s"]==pytest.approx(.1)


def test_no_free_release(tmp_path,now):
    s=make(tmp_path,"paused")
    now[0]+=1.   # before go, outside the control clock
    a,b=socket.socketpair()
    with a,b:
        b.sendall(b'["finish","done",{}]\n')
        result=s.run(a,lambda r,rows:None)
    assert result["motion_rtf"]==pytest.approx(1.)
    assert result["wall_s"]==pytest.approx(.1)
    assert result["inference_s"]==pytest.approx(0.)
    assert result["robot_calls"]==1 and result["decision"] is None


def test_late_render_does_not_consume_inference_after_receipt(tmp_path,now):
    s=make(tmp_path,"live")
    step=s.env.step
    def slow(steps):
        step(steps)
        now[0]+=.085
    s.env.step=slow
    now[0]+=.211
    s.call("1","step",{"actions":[[.04]]})
    assert s.inference_s==pytest.approx(.211)
    assert s.t==pytest.approx(.25) and s.steps==1
    assert s.rows[-1]["wall_s"]>.6


def test_socket_freezes_one_arrival_before_catchup(tmp_path,now):
    s=make(tmp_path,"live")
    step=s.env.step
    def slow(steps):
        step(steps)
        now[0]+=.085
    s.env.step=slow
    # Place the timing event after control handoff.
    from robokitchen.en26 import session
    original=session._Inbound.sendall
    def delayed(self, data):
        if data == b"go\n":
            now[0]+=.211
        return original(self,data)
    import unittest.mock
    a,b=socket.socketpair()
    with a,b,unittest.mock.patch.object(session._Inbound, "sendall", delayed):
        b.sendall(b'["finish","done",{}]\n')
        result=s.run(a,lambda r,rows:None)
    assert result["status"]=="done"
    assert result["simulation_s"]==pytest.approx(.30)
    assert result["inference_s"]==pytest.approx(.211)
    # The budget fix must not make an invalid slow episode look real time.
    assert result["rtf_in_band"] is False and result["decision"] is None


def test_prompt_match(tmp_path,monkeypatch):
    approved=dict(task="07P",kind="simulation",revision="r1",source="src.mp4",
                  tag="r1",coverage="partial",approved=True)
    monkeypatch.setattr(demo,"candidates",lambda root:{"07P":dict(approved,bound=True,available=True)})
    def clip(source,target):
        target.write_bytes(b"stub")
        return dict(seconds=1.,frames=10)
    monkeypatch.setattr(demo,"silent_copy",clip)
    for name in ("video","text","unapproved"):
        p=SimpleNamespace(task="07P", mode="paused", profile="full", root=tmp_path, started=None,
                          row={"revision":"r1","release_s":1}, text={"goal":"trial"}, reference=None,
                          budget=settings("07P","paused"))
        directory=tmp_path/name
        directory.mkdir()
        if name=="unapproved":
            with pytest.raises(ValueError):
                briefing.stage(p,directory,approval=dict(approved,approved=False))
            assert not list(directory.iterdir())
        else:
            data=briefing.stage(p,directory,approval=approved if name=="video" else None)
            assert (directory/"reference.mp4").exists()==(name=="video")
            if name=="video":assert data["reference"]["coverage"]=="partial"
    assert (tmp_path/"text/instructions.json").read_bytes()==(tmp_path/"video/instructions.json").read_bytes()


def test_equivalent_execution():
    text = dict(goal="Serve all fourteen shrimp.", steps=["Sear both sides."])
    rules = dict(goal=text["goal"], brown="Sear both sides.")
    facts = dict(goal=True, brown=True)
    evidence = dict(plated=True, turned_with_fork=False)
    assert verdict(text, rules, facts, evidence)["success"]
    assert not verdict(text, rules, dict(facts, brown=False), evidence)["success"]
    assert verdict(text, rules, dict(facts, brown=None), evidence) is None
    with pytest.raises(ValueError,match="absent"):
        verdict(text, dict(rules, fork="Turn with a fork."), dict(facts, fork=False), evidence)
    text["steps"].append("Turn every shrimp.")
    assert not verdict(text, dict(rules, turn="Turn every shrimp."),
                       dict(facts, turn=False), evidence)["success"]


@pytest.mark.skipif(not (TASKS / "06M" / "criteria.json").is_file(), reason="requires installed task contracts")
def test_evaluation_pacing_is_independent_of_authoring_records():
    for task in IDS:
        live, paused = (Preparation(task, mode) for mode in ("live","paused"))
        original = read(live.root/live.row["paths"]["contract"])
        for prep, band in ((live, [.9, 1.1]), (paused, None)):
            effective = prep.evaluation_contract()
            assert effective["timing"]["rtf"] == band
            assert effective["timing"]["execution_rate"] == 1.
            assert "mean_lag_ms_lt" not in effective["timing"]
            assert effective["checkpoints"] == original["checkpoints"]
        assert live.text == paused.text
        assert read(live.root/live.row["paths"]["contract"]) == original
