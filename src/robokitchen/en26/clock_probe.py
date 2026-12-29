"""Run a no-model, no-simulator wall-clock check against the actual EN26 socket dispatcher."""
import json
import socket
import threading
import time
from types import SimpleNamespace
from robokitchen.en26.session import Session
from robokitchen.en26.metrics import settings


class Counter:
    joints = [{"home": 0., "limits": [-1., 1.], "unit": "rad"}]
    q = 0.
    substeps = 0

    def drive(self, row):
        self.q = row[0]

    def step(self, steps):
        self.substeps += steps

    def state(self):
        return {"joint_positions": [self.q]}


def probe(mode):
    prep = SimpleNamespace(task="06M", mode=mode, profile="base", elapsed=0., reference=None,
                           row={"release_s": .25, "revision":"socket-check"}, budget=settings("06M",mode))
    rig = Counter()
    host, peer = socket.socketpair()
    result = {}
    def serve():
        with host:
            session = Session(prep,rig,None,None,lambda env:{})
            result.update(session.run(host,lambda task,rows:None))
    worker = threading.Thread(target=serve)
    worker.start()
    with peer,peer.makefile("rb") as stream:
        peer.settimeout(8)
        assert stream.readline() == b"go\n"
        reads = []
        def send(op, **fields):
            peer.sendall((json.dumps([str(len(reads)),op,fields])+"\n").encode())
            row = json.loads(stream.readline())["result"]
            reads.append(row.get("time_s"))
        send("get_robot_state")
        time.sleep(.6)
        send("get_robot_state")
        send("step",actions=[[.05]]*10)
        time.sleep(.4)
        send("get_robot_state")
        send("step",actions=[[.05]]*5)
        send("done")
    worker.join(timeout=4)
    assert not worker.is_alive() and result["status"]=="done"
    assert result["decision"] is None and result["robot_calls"]==6
    assert rig.substeps==round(60*result["simulation_s"])
    assert result["wall_s"]>=1.95
    if mode=="paused":
        assert reads[:-1]==[0.,0.,.5,.5,.75]
        assert .90<=result["motion_rtf"]<=1.10 and result["simulation_s"]==1.
    else:
        assert reads[1]>=.55 and reads[3]-reads[2]>=.35 and result["rtf_in_band"]
    return dict(mode=mode,sim_s=result["simulation_s"],wall_s=result["wall_s"],
                deliberation_s=result["inference_s"],sample_times_s=reads[:-1],
                rate=result.get("motion_rtf",result["rtf"]),requests=result["robot_calls"])


if __name__=="__main__":
    print(json.dumps(dict(scope="dispatcher_only",steps="0.5 s motion, 0.25 s wait, 0.25 s hold",
                          results=[probe(m) for m in ("live","paused")]),indent=2))
