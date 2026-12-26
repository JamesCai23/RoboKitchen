from pathlib import Path
import sys,hashlib
A=Path(__file__).resolve()
class BackendPolicy:
    @classmethod
    def find_spec(cls,fullname,path=None,target=None):
        if fullname.split('.')[0] in {'mujoco','mujoco_py','mjx','grip','cooking'} or fullname.startswith('prep.scene.'):
            raise ImportError('not an approved source for this Isaac trial: '+fullname)

def enforce():
    if BackendPolicy not in sys.meta_path:
        sys.meta_path.insert(0,BackendPolicy)
    for name in tuple(sys.modules):
        BackendPolicy.find_spec(name)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def source_modules():
    enforce_no_import=BackendPolicy.find_spec
    files={}
    for name,m in list(sys.modules.items()):
        enforce_no_import(name)
        path=getattr(m,'__file__',None)
        if not path or not path.endswith('.py'):continue
        p=Path(path).resolve()
        if p.is_relative_to(A.parents[2]) and p.exists():files[str(p.relative_to(A.parents[2]))]=sha(p)
    return files
