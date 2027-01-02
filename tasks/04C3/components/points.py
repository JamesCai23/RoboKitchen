"""Optional CPU extension for public SDK reports and exact contact sums."""
import os,sys,sysconfig,tempfile,subprocess,importlib.util
from pathlib import Path
import numpy as np

def bind(t):
    t.reports=None
    t.fast_vector=None
    t.point_count=0
    t.routes646=[];t.names646={};t.blocks646=[]
    src=Path(__file__).with_name('points.cpp')
    if not src.exists():return
    try:
        include=[Path(sysconfig.get_path("include")),Path(sys.base_prefix)/'include'/('python%d.%d'%sys.version_info[:2])]
        root=Path(t.host.root)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            lib=Path(tmp)/'_points646.so'
            link=['-undefined','dynamic_lookup'] if sys.platform=='darwin' else []
            subprocess.run(['c++','-std=c++17','-O3','-shared','-fPIC','-fno-fast-math',
                '-ffp-contract=off','-fno-builtin-pow',*['-I'+str(v) for v in include],str(src),
                '-o',str(lib),*link],env=dict(os.environ,TMPDIR=tmp,CLANG_MODULE_CACHE_PATH=tmp),check=True,timeout=35)
            spec=importlib.util.spec_from_file_location('_points646',lib)
            ext=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(ext)
        try:
            from carb import Float3
            # The only specialization is the SDK's public tuple conversion.
            # Compare representative nonzero and zero components beforehand.
            check=[Float3(*x) for x in ((0.,0.,0.),(-.01,1.,1.e-14),(10.,-.3,-7.))]
            if all(v.__getstate__()==(v.x,v.y,v.z) for v in check):
                t.fast_vector=Float3
        except (ImportError,TypeError,ValueError,AttributeError):pass
    except (OSError,subprocess.SubprocessError,ImportError) as error:
        print('646 ordered Python contact path',error,flush=True)
        return
    t.reports=ext
    print('646 native fold via public SDK tuple API',t.fast_vector is not None,flush=True)
