"""Build once per private run, before Kit startup. No USD or physical state in C++."""
import ctypes as ct
from pathlib import Path
import os, subprocess, tempfile
import numpy as np

def build():
    src=Path(__file__).with_suffix('.cpp')
    directory=os.environ.get('TMPDIR') or str(src.parent)
    with tempfile.TemporaryDirectory(prefix='mesh-',dir=directory) as tmp:
        target=Path(tmp)/'mesh.so'
        subprocess.run(['g++','-std=c++17','-O3','-march=native','-ffp-contract=off',
                        '-shared','-fPIC',str(src),'-o',str(target)],check=True,
                       env=dict(os.environ,TMPDIR=tmp))
        return ct.CDLL(str(target))

lib=build()
ptr=ct.c_void_p
lib.surface.argtypes=[ct.c_int,ct.c_int]+[ptr]*4
lib.surface.restype=ct.c_int
lib.toast.argtypes=[ct.c_int,ct.c_double]+[ptr]*7
lib.toast.restype=None

def shape(v,f,smooth):
    assert v.dtype==np.float32 and v.ndim==2 and v.shape[1]==3 and v.flags.c_contiguous
    assert f.dtype==np.int32 and f.ndim==2 and f.shape[1]==3 and f.flags.c_contiguous
    bounds=np.empty((2,3),'f')
    normals=np.empty_like(v) if smooth else None
    if lib.surface(len(v),len(f),v.ctypes.data,f.ctypes.data,bounds.ctypes.data,
                   normals.ctypes.data if smooth else None):
        raise ValueError('invalid baking mesh')
    return bounds,normals

def pigment(c,factor,fields,tint,out=None):
    gain,bias,light,base=fields
    assert all(a.dtype==np.float32 and a.flags.c_contiguous for a in (c,gain,bias,light,tint))
    assert base.dtype==np.float64 and base.flags.c_contiguous
    assert c.shape==(len(c),3) and tint.shape==(3,)
    assert len(c)==gain.size==bias.size==light.size==base.size
    if out is None:out=np.empty_like(c)
    assert out.shape==c.shape and out.dtype==c.dtype and out.flags.c_contiguous
    lib.toast(len(c),factor,gain.ctypes.data,bias.ctypes.data,light.ctypes.data,base.ctypes.data,
              c.ctypes.data,tint.ctypes.data,out.ctypes.data)
    return out
