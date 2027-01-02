from pathlib import Path
import subprocess,ctypes as ct,sys
import mujoco
def load(key):
    src=Path(__file__).with_name(key+'.cpp')
    out=Path(__file__).resolve().parents[1]/('r107_'+key+'.so')
    if not out.exists():
        subprocess.run(['g++','-O3','-march=native','-ffast-math','-fPIC','-shared','-std=c++17','-fopenmp','-I'+str(Path(mujoco.__file__).parent/'include'),str(src),*([str(Path(mujoco.__file__).parent/('libmujoco.so.'+mujoco.__version__))] if key=='contact' else []),'-o',str(out)],check=True)
    return ct.CDLL(str(out.resolve()))
