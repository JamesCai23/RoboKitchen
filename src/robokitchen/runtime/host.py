"""Launch one Isaac Sim episode. Input clients receive only robot commands and public observations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import select
import shutil
import socket
import sys
import tempfile
import threading
import time
import uuid

import numpy as np

from robokitchen.en26 import briefing, task_judge
from robokitchen.en26.demo import silent_copy
from robokitchen.en26.observation import PROFILES
from robokitchen.en26.registry import IDS, PROTOCOL, config, read
from robokitchen.en26.session import Preparation
from robokitchen.data import root as asset_root
from .client import Robot
from .coverage import coverage
from .recording import Recording
from .station import inspect

TOOLS = {"get_robot_state","get_scene_state","plan_motion","solve_ik","step","done"}


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, default=lambda x: x.tolist(), allow_nan=False) + "\n")
    tmp.replace(path)


def relay(listener, channel):
    """Translate one public request per connection to the private session's line protocol."""
    with channel, channel.makefile("rb") as replies:
        if replies.readline(4) != b"go\n":
            raise RuntimeError("Control handshake failed")
        while True:
            available, _, _ = select.select([listener,channel], [], [])
            if channel in available:
                return
            with listener.accept()[0] as client:
                client.settimeout(10)
                try:
                    with client.makefile("rb") as src:
                        data = src.readline(32770)
                    frame = json.loads(data)
                    if (not data.endswith(b"\n") or len(data)>32769 or type(frame) is not list or len(frame)!=3
                            or type(frame[0]) is not str or not 1<=len(frame[0])<=128
                            or type(frame[1]) is not str or frame[1] not in TOOLS or type(frame[2]) is not dict):
                        raise ValueError()
                    packet = json.dumps(frame, allow_nan=False, separators=(",",":")).encode()+b"\n"
                    if len(packet)>32769:
                        raise ValueError()
                except (ValueError, UnicodeError, RecursionError, OSError):
                    try:
                        client.sendall(b'{"error":"Invalid robot request"}\n')
                    except OSError:
                        pass
                    continue
                channel.sendall(packet)
                reply = replies.readline(16*1024*1024)
                if not reply.endswith(b"\n"):
                    return
                try:
                    client.sendall(reply)
                except OSError:
                    pass  # The action was already dispatched. Never replay automatically.


def instrument(room,camera):
    frames=camera.frames
    if not frames:
        raise RuntimeError("Missing camera records")
    gaps=[b["tick"]-a["tick"] for a,b in zip(frames,frames[1:])]
    tail=room.tick-frames[-1]["tick"]
    sync=(frames[0]["tick"]==0 and camera.last==frames[-1]["tick"]
          and 0<=tail<2 and all(0<g<=2 for g in gaps)
          and all(len(f["native_counts"])==4
                  and f["request_ns"]<=f["rendered_ns"]<=f["delivered_ns"] for f in frames)
          and all(all(y>x for x,y in zip(a["native_counts"],b["native_counts"]))
                  for a,b in zip(frames,frames[1:]))
          and len(room.ticks)==len(room.motor_log)==room.tick
          and all(row[0]==i and row[1]<=row[2]<=row[3] for i,row in enumerate(room.ticks,1))
          and all(row[0]==i for i,row in enumerate(room.motor_log,1)))
    return dict(coverage=coverage(frames,room.task),ticks=room.tick,frames=len(frames),max_gap=max(gaps+[tail]),synchronous=bool(sync),
                pcm_frames=2400*room.tick,min_valid=min(f['valid'] for f in frames),
                max_valid=max(f['valid'] for f in frames),audio_peak=max((r[4] for r in room.ticks),default=0))

def persist(private,room,camera,episode):
    import gzip
    target=private/"evidence"
    target.mkdir(mode=0o700)
    with gzip.open(target/"physical.jsonl.gz","xt",compresslevel=1) as out:
        for row in episode.rows:
            out.write(json.dumps(row,separators=(",",":"),default=lambda x:x.tolist(),allow_nan=False)+"\n")
    for name,rows in (("calls",episode.calls),("sensors",camera.frames),
                      ("ticks",room.ticks),("motors",room.motor_log)):
        write(target/(name+".json"),rows)
    for name in ("calibration.json","mast.jpg","mast-cK.png"):
        if (room.out/name).is_file():
            shutil.copyfile(room.out/name,target/name)

def listen(path):
    listener=socket.socket(socket.AF_UNIX)
    listener.bind(str(path))
    # A deployment can share this socket with its agent group.
    path.chmod(0o660)
    listener.listen(8)
    return listener


def demonstration(robot, actions):
    """Submit ordinary target batches. The server never receives a pose, state or score override."""
    robot.get_robot_state()
    robot.get_scene_state()
    for start in range(0, len(actions), 40):
        robot.step(actions[start:start+40].tolist())
    robot.done()


def targets(path):
    rows = np.load(path, allow_pickle=False) if path.suffix==".npy" else read(path)
    commands = np.asarray(rows, dtype=np.float64)
    if (commands.ndim!=2 or commands.shape[1]!=20 or commands.shape[0]<1 or not np.isfinite(commands).all()):
        raise ValueError("Expected a nonempty N by 20 array of joint targets")
    return commands


def stage(prep, public, reference):
    briefing.stage(prep, public)
    if reference:
        media=read(reference)
        if (media["task"]!=prep.task or media["revision"]!=prep.row["revision"]
            or media["coverage"] not in PROTOCOL["reference"]["coverage"]):
            raise ValueError("Reviewed clip is for a different task, revision or coverage")
        report=silent_copy(reference.parent/media["file"],public/"reference.mp4")
        prep.reference=dict(path="reference.mp4",seconds=report["seconds"],frames=report["frames"],
                            audio=False,seekable=True,coverage=media["coverage"])
        condition=read(public/"condition.json")
        condition.update(reference=prep.reference)
        write(public/"condition.json",condition)
        with (public/"TASK.md").open("a") as f:
            f.write("\nUse the silent reference.mp4 during review and execution. Seek by timestamp. "
                    "Partial clips may omit steps. Follow the written task.\n")
    shutil.copyfile(Path(__file__).with_name("client.py"),public/"robot.py")
    (public/"frames").mkdir()
    (public/"robot").mkdir()


def control(prep, public, private, room, camera, identity, actions):
    judge=task_judge.bind(prep)
    with listen(public/"robot.sock") as listener:
        prep.open()
        write(public/"ready.json", {"mode":prep.mode, "task":prep.task})
        print("Robot ready",public,flush=True)
        if actions is None:
            select.select([listener],[],[],max(0.,prep.budget["review_s"]-.1-(time.monotonic()-prep.started)))
        prep.end()
        episode=prep.bind(room,camera,public,lambda env:env.measure(),
                          task=prep.task,kitchen=prep.task[:2],revision=prep.row["revision"])
        host,peer=socket.socketpair()
        bridge=threading.Thread(target=relay,args=(listener,peer),daemon=True)
        bridge.start()
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                job=None
                if actions is not None:
                    job=pool.submit(demonstration,Robot(public/"robot.sock"),actions)
                    def disconnect_on_error(future):
                        if future.exception() is not None:
                            try:
                                peer.shutdown(socket.SHUT_RDWR)
                            except OSError:
                                pass
                    job.add_done_callback(disconnect_on_error)
                with host:
                    result=episode.run(host,judge)
                bridge.join(timeout=3)
                if job is not None and result["status"]!="timeout":
                    job.result(timeout=5)
        finally:
            host.close()
            persist(private,room,camera,episode)
            if judge.report:
                write(private/"assessment.json",judge.report)
    sample=instrument(room,camera)
    if len(episode.rows)!=sample["ticks"]+1:
        raise RuntimeError("A physical observation is missing")
    for k,v in identity.items():
        if k in result and result[k]!=v:
            raise RuntimeError("Episode mismatch: "+k)
    result.update(identity)
    result.update(instrument=sample,commanded_ticks=sum(r["action"] is not None for r in episode.rows))
    return result


def run(app,work,prep,public,private,actions,encoder):
    from .room import Room
    from .sensors import Sensors
    from .optics import spatial_profile
    room=Room(app,work,prep.task)
    result=None
    camera=rec=None
    identity=dict(task=prep.task,revision=prep.row["revision"],mode=prep.mode,
                  protocol=PROTOCOL["version"],build=PROTOCOL["build"],run_id=uuid.uuid4().hex,
                  release_s=prep.row["release_s"],input="joint_targets" if actions is not None else "robot_client",
                  sensors=prep.profile,video=prep.reference is not None)
    try:
        write(private/"identity.json",identity)
        write(public/"robot/description.json",dict(control_hz=20,joints=room.joints))
        optics=spatial_profile(room)
        rec=Recording(private/"recording",ffmpeg=encoder,metadata=identity)
        room.recording=rec
        rec.tick(0,room.state(),None,None)
        camera=Sensors(room)
        result=control(prep,public,private,room,camera,identity,actions)
        result["optics"]=optics
    finally:
        failure=sys.exc_info()[0]
        try:
            if rec is not None:
                stopped=result is not None and result["status"] in ("done","timeout")
                report=rec.close(final_tick=room.tick, completed=stopped,
                    error=failure.__name__ if failure else None,
                    rtf=(result or {}).get("motion_rtf",(result or {}).get("rtf")),
                    expected_frames=len(camera.frames) if camera is not None else None,
                    timed_out=bool(result and result["status"]=="timeout"))
        finally:
            room.close()
    errors=[]
    sample=result["instrument"]
    if not sample["synchronous"] or sample["coverage"]["thermal_faults"]:
        errors.append("sensors")
    if not report["complete"]:
        errors.append("recording")
    if result["status"] not in ("done","timeout") or result["cause"]=="watchdog":
        errors.append("control")
    if result.get("decision") is None:
        errors.append("unmeasured")
    if errors:
        result["decision"]=None
    result.update(recording="recording/report.json",invalid_reasons=errors)
    write(private/"result.json",result)
    print(json.dumps({k:result.get(k) for k in ("task","status","decision","invalid_reasons","rtf","motion_rtf")}),flush=True)
    return not errors


def main(argv=None):
    cmd=argparse.ArgumentParser(prog="robokitchen run")
    cmd.add_argument("id",choices=IDS)
    cmd.add_argument("--mode",choices=("live","paused"),default="paused")
    cmd.add_argument("--profile",choices=PROFILES,default="full")
    cmd.add_argument("--out",type=Path,required=True,help="New output directory")
    cmd.add_argument("--actions",type=Path,help="Robot targets in JSON or a NumPy array. Omit for the socket client.")
    cmd.add_argument("--reference",type=Path,help="Metadata for a locally reviewed clip")
    cmd.add_argument("--ffmpeg",default=os.environ.get("FFMPEG","ffmpeg"))
    args=cmd.parse_args(argv)
    encoder=shutil.which(args.ffmpeg)
    if not encoder:
        cmd.error("FFmpeg with libx264 and AAC is required for the complete episode recording")
    prep=Preparation(args.id,args.mode,profile=args.profile)
    station,physics=inspect(args.id)
    actions=targets(args.actions) if args.actions else None
    out=args.out.expanduser().resolve()
    public=out/"agent"
    private=out/"host"
    if len(os.fsencode(public/"robot.sock"))>103:
        cmd.error("Choose a shorter output path for the Unix socket")
    out.mkdir(parents=True,exist_ok=False)
    public.mkdir()
    private.mkdir(mode=0o700)
    stage(prep,public,args.reference)
    os.environ["ROBOKITCHEN_ASSETS"]=str(asset_root())
    with tempfile.TemporaryDirectory(prefix="kitchen-") as tmp:
        root=Path(tmp)/args.id/"work"
        root.mkdir(parents=True)
        os.environ.update(RK_TASK=args.id, EN26_TRIAL_ROOT=str(root),
                          RK_POSES="fabric" if physics["use_fabric"] else "usd",
                          EN26_VIEW_BOUNCES=",".join(map(str,physics["render_bounces"])),
                          OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        current=Path.cwd()
        os.chdir(root)
        sys.setswitchinterval(.001)
        status=1
        try:
            from .application import app
            try:
                status=0 if run(app,root,prep,public,private,actions,encoder) else 2
            except BaseException as exc:
                import traceback
                traceback.print_exc()
                write(private/"failed.json",dict(task=args.id,error=type(exc).__name__))
                raise
            finally:
                app.close(exit_code=status)
        finally:
            os.chdir(current)
    if status:
        raise SystemExit(status)
