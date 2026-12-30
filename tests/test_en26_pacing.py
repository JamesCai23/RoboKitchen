"""20 Hz publication deadlines with deterministic physical and capture costs."""
import time
from types import SimpleNamespace
import pytest
from robokitchen.en26.session import Session
from robokitchen.en26.metrics import settings


def rig(monkeypatch,mode="paused"):
    wall=[0.]
    cost=[.012,.023]
    def advance(dt):
        wall[0]+=dt
    monkeypatch.setattr(time,"monotonic",lambda:wall[0])
    monkeypatch.setattr(time,"sleep",advance)
    class Rig:
        joints=[dict(home=0.,limits=[-1.,1.],unit="rad")]
        n=0
        def drive(self,q):pass
        def state(self):return dict(joint_positions=[0.])
        def step(self,n):
            self.n+=n
            advance(cost[0])
    def capture(env):
        if env.n:advance(cost[1])
        return dict(captured_at=wall[0])
    p=SimpleNamespace(task="07C1",mode=mode,profile="base",row={},budget=settings("07C1",mode))
    return Session(p,Rig(),None,None,capture),advance,cost


def test_many_short_calls_and_release(monkeypatch):
    s,advance,cost=rig(monkeypatch)
    for j,n in enumerate((1,1,1,4,10)):
        advance(.3)
        before=s.clock()
        s.call(str(j),"step",{"actions":[[0.]]*n})
        assert s.clock()-before==pytest.approx(n/20)
        for i,row in enumerate(s.rows[-n:],1):
            assert row["wall_s"]==pytest.approx(before+i/20)
            assert row["captured_at"]<=row["wall_s"]
    assert s.inference_s==pytest.approx(1.5)
    for _ in range(20):s.tick(settle=True)
    s.end_motion()
    assert s.active_s==pytest.approx(37/20) and s.env.n==111


def test_overrun_cannot_be_erased_by_pause(monkeypatch):
    s,advance,cost=rig(monkeypatch)
    cost[:]=[.028,.044]
    s.call("1","step",{"actions":[[0.]]})
    assert s.active_s==pytest.approx(.072)
    cost[:]=[.010,.012]
    advance(2.)
    s.call("2","step",{"actions":[[0.]]})
    assert s.active_s==pytest.approx(.122)
    assert s.inference_s==pytest.approx(2.)
    assert s.t==pytest.approx(.1) and s.rows[-1]["wall_s"]==pytest.approx(2.122)


def test_elapsed_across_calls(monkeypatch):
    s,advance,cost=rig(monkeypatch)
    for i in range(20):
        s.call(str(i),"step",{"actions":[[0.]]})
    assert s.t==pytest.approx(1.) and s.active_s==pytest.approx(1.)
    assert s.env.n==60 and s.inference_s==pytest.approx(0.)
