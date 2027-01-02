"""Build the numeric kernels with the interpreter used for launch."""
import os, subprocess, sys, sysconfig, importlib.util
from pathlib import Path

here = Path(__file__).resolve().parent
try:
    import pybind11
    headers = Path(pybind11.get_include())
except ImportError:
    headers = Path(importlib.util.find_spec('torch').origin).parent / 'include'
assert (headers/'pybind11/pybind11.h').is_file()
cmd = [os.environ.get('CXX','c++'), '-std=c++17','-shared','-fPIC','-O3','-march=native','-fno-math-errno',
       '-fvisibility=hidden','-ffp-contract=off','-Wall','-Wextra',
       '-I'+sysconfig.get_path('include'), '-I'+str(headers)]
if sys.platform=='darwin': cmd.extend(('-undefined','dynamic_lookup'))
out = here/'task'/('_wash'+sysconfig.get_config_var('EXT_SUFFIX'))
subprocess.run(cmd+[str(here/'task/kernels.cpp'),'-o',str(out)],check=True)
print(out)
