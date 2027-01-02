from ctypes import ArgumentError
import os,struct,subprocess,time,json,mmap,tempfile
from ctypes import CDLL,c_int,c_double,c_void_p,c_float,byref
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from types import SimpleNamespace
checks=ThreadPoolExecutor(1,thread_name_prefix='reference')
probes=ThreadPoolExecutor(1,thread_name_prefix='separation')
pending=deque()
def drain_checks():
    while pending:pending.popleft().result()
def inspect_async(r,sample=None):
    # This tick owns its snapshot. Both the separation probe and the
    # writer can borrow it, including when the next rigid input is running.
    frozen=SimpleNamespace(x=r.x.copy() if sample is None else sample['xyz_m'],k=r.k,
                           u=r.u.copy() if sample is None else sample['uptake'])
    return probes.submit(measure,frozen)

from recipe import PAN,PAN_FLOOR,BOARD,PLATES,BOWL_R,BOWL_H,GLASS
folder=Path(os.environ.get("PASTA_BUILD",Path(__file__).parent))
lib=CDLL(str(folder/'cpu118.so'))
lib.valid_tines.argtypes=[c_void_p,c_int]
lib.valid_tines.restype=c_int
backend=lib.host_solve
proc=None
transport=None
direct=None
primed=False
failed=False
sampled=set()
counts={}
def audit(packet_before,actual,code,pieces,passes,dt,call):
    # Independently integrate the actual inputs that reached the device.
    # The reference result is never committed to the live scene.
    expected=packet_before
    rc=lib.host_solve(expected.ctypes.data,dt,pieces,passes)
    if rc!=0:raise RuntimeError(('reference comparison',rc))
    v=np.abs(expected[:6*4680]-actual).reshape(2,-1)
    row=dict(pieces=pieces,call=call,dt=dt,status=code,x_max_m=float(v[0].max()),
          v_max_m_s=float(v[1].max()),x_rms_m=float(np.sqrt(np.mean(v[0]**2))))
    with (folder/'device_checks.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    print('LIVE_REFERENCE',row,flush=True)

def close():
    global proc,transport,direct
    drain_checks()
    if direct is not None:
        direct.rod_close()
        direct=None
    if proc is not None:
        try:proc.stdin.close()
        except BrokenPipeError:pass
        try:proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait()
        proc.stdout.close()
        proc=None
    if transport is not None:
        transport.close()
        transport=None

def backend_name():
    if backend is shared:return 'kit_primary_cuda'
    return 'isolated_cuda' if backend is isolated else 'cpu'

def try_primary(c):
    # No CUDA library load until the first live Kit gather has been verified.
    global direct
    try:
        stream=c.copy_stream
        if (not stream.device.is_primary or stream.device.ordinal!=0 or
            any(layout[2].context!=stream.device.context for layout in c.layout)):
            raise RuntimeError('native AOV devices do not share the primary')
        api=CDLL(str(folder/'primary.so'))
        api.rod_bind.argtypes=[c_void_p]*3
        api.rod_submit.argtypes=[c_void_p,c_double,c_int,c_int]
        api.rod_wait.argtypes=[c_void_p,c_void_p]
        api.rod_traction.argtypes=[c_void_p,c_int]
        api.rod_close.argtypes=[]
        api.rod_close.restype=None
        rc=api.rod_bind(stream.device.context,stream.cuda_stream,c.device_packet.ptr)
        if rc:
            api.rod_close()
            raise RuntimeError(('context ownership',rc))
        direct=api
    except (OSError,AttributeError,ArgumentError,TypeError,RuntimeError) as exc:
        print('ROD_PRIMARY_UNAVAILABLE',repr(exc),'using isolated process',flush=True)

def to_isolated(code):
    global direct
    print('ROD_PRIMARY_FALLBACK',time.monotonic_ns(),code,flush=True)
    direct.rod_close()
    direct=None
    activate_cuda()

def shared(dt,pieces,passes):
    status=direct.rod_submit(packet.ctypes.data,dt,pieces,passes)
    if status<0:
        to_isolated(status)
        np.frombuffer(transport,dtype=np.float64)[:]=packet
        return isolated(dt,pieces,passes)
    return True

def activate_cuda():
    global backend,proc,transport
    if failed:return
    if proc is None:
        if os.environ.get('CUDA_VISIBLE_DEVICES')!=os.environ['GPU'] or folder.parent!=Path(os.environ['EN26_TRIAL_ROOT']):
            raise RuntimeError('device solver requires the 02C4 guarded snapshot')
        if direct is not None:
            backend=shared
            return
        connect(folder/'rod_solver')
    backend=isolated

def connect(binary):
    global proc,transport
    with tempfile.TemporaryFile(dir=folder) as stream:
        stream.truncate(packet.nbytes)
        transport=mmap.mmap(stream.fileno(),packet.nbytes)
        fd=stream.fileno()
        proc=subprocess.Popen([str(binary),str(fd)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,pass_fds=(fd,))

last_stream_ms=-1.
def isolated(dt,pieces,passes):
    if dt!=.0125 or (pieces,passes) not in ((2,6),(4,9),(16,6)):
        raise ValueError('unexpected accelerator input')
    try:
        proc.stdin.write(struct.pack('i',pieces))
        proc.stdin.flush()
        return True
    except OSError:
        return False

def receive(sent,pieces):
    global backend,failed,last_stream_ms
    if backend is shared:
        ms=c_float()
        code=direct.rod_wait(packet.ctypes.data,byref(ms))
        if code>=0:
            last_stream_ms=ms.value
            return code
        # Failed wait leaves the Python input unchanged. Only the private
        # pinned staging area can be in flight. Replay once from that input.
        to_isolated(code)
        np.frombuffer(transport,dtype=np.float64)[:]=packet
        sent=isolated(.0125,pieces,9 if pieces==4 else 6)
    try:
        result=proc.stdout.read(8) if sent else b''
        code,last_stream_ms=struct.unpack('if',result) if len(result)==8 else (-6001,-1.)
    except OSError:
        code=-6002
    if code<0:
        failed=True
        backend=lib.host_solve
        print('DEVICE_ERROR_HOST_CONTINUATION',time.monotonic_ns(),code,flush=True)
        (folder/'device_failure.json').write_text(json.dumps(dict(ns=time.monotonic_ns(),code=code,pieces=pieces)))
    return code
lib.host_solve.argtypes=[c_void_p,c_double,c_int,c_int]
# Corresponds to Data in parallel.h. Reserve the trailing integer/impulse bytes.
packet=np.zeros(4680*8+33+14*10+1+6,dtype=np.float64)
def request(r,dt,mass,patch,sub,passes):
    n=r.u.size
    if n!=4680 or r.k!=13 or len(patch)>14:raise ValueError("invalid 02C4 strand layout")
    if len(patch) and (patch.shape!=(len(patch),10) or patch.dtype!=np.float64
                       or not patch.flags.c_contiguous or not lib.valid_tines(patch.ctypes.data,len(patch))):
        raise ValueError("invalid or overlapping fork patches")
    # Write directly into the child's registered mapping. Live arrays and
    # patches remain untouched until receipt, including on a failed DMA.
    buf=np.frombuffer(transport,dtype=np.float64) if backend is isolated else packet
    buf[:3*n]=r.x.ravel()
    buf[3*n:6*n]=r.v.ravel()
    buf[6*n:7*n]=r.u.ravel()
    buf[7*n:8*n]=mass.ravel()
    buf[8*n:8*n+33]=boundary
    off=8*n+33
    buf[off:off+patch.size]=patch.ravel()
    buf[-7:]=0.
    buf[-7:-6].view(np.int32)[0]=len(patch)
    before=None
    if backend in (isolated,shared):
        counts[sub]=counts.get(sub,0)+1
        if counts[sub] in (1,5,11,14,20,32,80,200,450,1200,2400):before=buf.copy()
    start=time.monotonic_ns()
    sent=backend(dt,sub,passes) if backend in (isolated,shared) else None
    return (sent,sub,passes,start,before,dt)

def collect(job,r,patch,commit=True):
    # The isolated process owns the mapped packet from flush to receipt.
    # No NumPy view of it survives a failed transfer or a close.
    sent,sub,passes,start_ns,before,dt=job
    join=time.monotonic_ns()
    n=r.u.size
    off=8*n+33
    if sent is not None:
        code=receive(sent,sub)
        if code<0:
            close()
            return False
        buf=packet if backend is shared else np.frombuffer(transport,dtype=np.float64)
    else:
        buf=packet
        code=backend(buf.ctypes.data,dt,sub,passes)
    finished=time.monotonic_ns()
    r.contact_wait_ns=finished-start_ns
    r.contact_join_ns=finished-join
    r.stream_ns=round(last_stream_ms*1e6) if backend in (isolated,shared) and last_stream_ms>=0 else None
    if before is not None and not code and backend in (isolated,shared):
        if len(pending)>=4:pending.popleft().result()
        pending.append(checks.submit(audit,before,buf[:6*n].copy(),code,sub,passes,dt,counts[sub]))
    if code:raise RuntimeError(("contact graph overflow or device error",code))
    if not np.isfinite(buf[:8*n]).all():raise RuntimeError("nonfinite strand integration")
    if not commit:return False
    r.x.ravel()[:]=buf[:3*n]
    r.v.ravel()[:]=buf[3*n:6*n]
    patch[:]=buf[off:off+patch.size].reshape(-1,10)
    r.ceramic_N=buf[-6:].view(np.int64).reshape(2,3)*(2.**-44/dt)
    return True

def parallel(r,dt,mass,patch,sub,passes,ahead=None):
    job=request(r,dt,mass,patch,sub,passes)
    if ahead is not None and job[0] is not None:
        # Service: wait until all parcel, stick and grip impulses have
        # entered the immutable packet before computing independent drives.
        try:ahead()
        except BaseException:
            receive(job[0],sub)
            raise
    if not collect(job,r,patch):
        assert backend is lib.host_solve
        return parallel(r,dt,mass,patch,sub,passes)

lib.solve.argtypes=[c_int,c_int,c_void_p,c_void_p,c_void_p,c_void_p,c_double,c_int,c_void_p,c_int,c_void_p,c_void_p,c_int]
lib.solve.restype=None
boundary=np.r_[PAN[:2],PAN_FLOOR,BOARD,PLATES.ravel(),BOWL_R,BOWL_H,GLASS]
def solve(r,dt,patch,sub,passes,ahead=None):
    out=np.zeros(10)
    mass=r.mass*(1+r.u)+sum(r.film.values())*.001
    assert all(a.flags.c_contiguous and a.dtype==np.float64 for a in (r.x,r.v,r.u,mass,patch))
    if sub:return parallel(r,dt,mass,patch,sub,passes,ahead)
    lib.solve(r.u.size,r.k,r.x.ctypes.data,r.v.ctypes.data,r.u.ctypes.data,mass.ctypes.data,
        dt,sub,boundary.ctypes.data,len(patch),patch.ctypes.data,out.ctypes.data,passes)
    if sub:r.ceramic_N=out[4:].reshape(2,3)/dt
    return out[:4]
lib.observe.argtypes=[c_int,c_int,c_void_p,c_void_p,c_void_p]
lib.observe.restype=None
def measure(r):
    assert all(a.flags.c_contiguous and a.dtype==np.float64 for a in (r.x,r.u))
    result=np.empty(4)
    lib.observe(r.u.size,r.k,r.x.ctypes.data,r.u.ctypes.data,result.ctypes.data)
    n,total,worst,deep=result
    return dict(touches=int(n),mean_compression_mm=1000*total/max(n,1),max_compression_mm=1000*worst,
                over_half_diameter=int(deep))

def prime(root,capture):
    # Scratch data never enters the scene. Verify graph ABI and every node
    # against the CPU implementation before the first task control.
    from material import Strands
    import copy,time,json
    global backend,primed,checked_context
    if primed:
        if direct is not None and capture.copy_stream.device.context!=checked_context:
            to_isolated('changed capture context')
        return
    if os.environ.get('PASTA_ISOLATED')!='1':try_primary(capture)
    checked_context=capture.copy_stream.device.context if direct is not None else None
    tests=[]
    for sub,passes in ((2,6),(4,9),(16,6)):
        a=Strands()
        a.x[...,2]+=.13
        a.v[...,2]=-.02
        b=copy.deepcopy(a)
        t0=time.monotonic_ns()
        backend=lib.host_solve
        solve(a,.0125,np.empty((0,10)),sub,passes)
        activate_cuda()
        solve(b,.0125,np.empty((0,10)),sub,passes)
        err=float(np.abs(a.x-b.x).max())
        if backend is shared and (not np.isfinite(err) or err>1e-7):
            drain_checks()
            to_isolated(('prime delta',err))
            b=Strands()
            b.x[...,2]+=.13
            b.v[...,2]=-.02
            solve(b,.0125,np.empty((0,10)),sub,passes)
            err=float(np.abs(a.x-b.x).max())
        tests.append(dict(device=backend in (isolated,shared),backend=backend_name(),pieces=sub,passes=passes,max_delta_m=err,elapsed_ns=time.monotonic_ns()-t0))
        (root/'graph_prime.json').write_text(json.dumps(tests))
        drain_checks()
        counts.clear()
        if not np.isfinite(err) or err>1e-7:raise RuntimeError(('CPU/device mismatch',err))

    if backend is shared:
        # Exercise both event fences with a nonempty patch at reset.
        # Traction returned for the rigid kick must equal the response
        # after final pressure even though the gap itself may change.
        a=Strands()
        a.x[...,2]+=.13
        patch=np.array([[0.,.5,.035,*((a.x[0,0,0]+a.x[0,0,1])*.5),0.,0.,0.,0.]])
        job=request(a,.0125,a.mass*(1+a.u),patch,4,9)
        if backend is shared:
            rc=direct.rod_traction(patch.ctypes.data,1)
            early=patch[:,6:9].copy()
            if not collect(job,a,patch) or rc or not np.array_equal(early,patch[:,6:9]):
                raise RuntimeError('two-fence prime failed')
            tests[1].update(traction_match=True,test_force_N=early.tolist(),traction_stream_ns=a.stream_ns)
            (root/'graph_prime.json').write_text(json.dumps(tests))
        elif not collect(job,a,patch):raise RuntimeError('isolated prime failed')
        drain_checks()
        counts.clear()
    primed=True
    print("ROD_GRAPH_PRIMED",backend_name(),tests,flush=True)

dry_project=lib.dry_project
dry_project.argtypes=[c_void_p]*3+[c_double]
dry_project.restype=None
