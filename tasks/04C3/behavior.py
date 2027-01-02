"""ALOHA task interface for the selected 04C3 ingredient model."""
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
import sys
def _load(name,d):
    d=Path(d).resolve()
    if name in sys.modules:
        if Path(sys.modules[name].__file__).parent!=d:raise RuntimeError('Payload changed inside an episode')
        return
    s=spec_from_file_location(name,d/'__init__.py',submodule_search_locations=[str(d)])
    mod=module_from_spec(s);sys.modules[name]=mod;s.loader.exec_module(mod)
_load('_pockets625',Path(__file__).parent)
class Adapter:
    substeps=4
    def __init__(self,host):
        _load('_rk04selected',host.payload/'task')
        from _pockets625.live import Kitchen
        self.env=Kitchen(host)
        self.subscription=None
    def install(self):
        from pxr import PhysxSchema
        k=self.env
        k.setup(PhysxSchema)
        h=k.host
        owner=next((base for base in type(h).__mro__ if '_contacts' in base.__dict__),None)
        k.combined=bool(owner and owner.__name__=='ArmKitchen' and getattr(h,'independent',False)
            and getattr(h,'microphone',None) is None and getattr(h,'food',None) is None
            and getattr(h,'subscription',None) is not None and all(hasattr(h,key) for key in ('hits','touch','actor_paths')))
        self.subscription=h.sim.subscribe_contact_report_events(k.observe)
        if self.subscription is None:raise RuntimeError('missing contact reports')
        if k.combined:h.subscription=None
    def start(self):self.env.start()
    def before(self,dt):self.env.before(dt)
    def after(self,dt):self.env.after(dt)
    def finish_tick(self):self.env.finish()
    def sync_display(self):self.env.publish()
    def measure(self):return self.env.measure()
    def surface(self):
        self.sync_display()
        return self.env.view.kelvin.copy()
    def audio(self):return self.env.pcm.copy()
    def close(self):
        self.subscription=None
        self.env.batch=self.env.tensor=None
        if self.env.view:self.env.view.close()
