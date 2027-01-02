"""Live 01C3. Imports the selected food model, never the scripted operator."""
import sys
from pathlib import Path
from importlib.util import module_from_spec, spec_from_file_location

def package(name,root):
    root=Path(root).resolve()
    if name in sys.modules:
        if Path(sys.modules[name].__file__).parent!=root:
            raise RuntimeError('Unexpected package '+name)
        return sys.modules[name]
    spec=spec_from_file_location(name,root/'__init__.py',submodule_search_locations=[str(root)])
    mod=module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod

package('_rk_shrimp646',Path(__file__).parent)
class Adapter:
    substeps=4
    def __init__(self,host):
        self.host=host
        self.food=package('_rk_selected_01C3',Path(host.payload)/'task')
        from _rk_shrimp646.live import Service
        self.live=Service(host,self.food)
        self.subscription=None
        self.spatial_paths=set()
    def install(self):
        from pxr import PhysxSchema
        self.live.build(PhysxSchema)
        # ArmKitchen.prepare has already installed the host callback. Replace
        # the subscription on this instance only when both consumers match.
        h=self.host
        self.live.combined=bool(getattr(h,'independent',False) and getattr(h,'food',None) is None
            and getattr(h,'microphone',None) is None and getattr(h,'subscription',None) is not None
            and all(hasattr(h,k) for k in ('hits','actor_paths','touch'))
            and any(cls.__name__=='ArmKitchen' and '_contacts' in cls.__dict__ for cls in type(h).__mro__))
        self.live.pull=self.live.reports is not None and callable(getattr(h.sim,'get_contact_report',None))
        if not self.live.pull:self.subscription=h.sim.subscribe_contact_report_events(self.live.events)
        if self.live.combined:h.subscription=None
        self.spatial_paths=self.live.thermal_variable
    def start(self):
        self.live.start()
    def before(self,dt):
        self.live.before(dt)
    def after(self,dt):
        self.live.after(dt)
    def finish_tick(self):
        self.live.finish()
    def measure(self):
        return self.live.instrument.measure(self.live)
    def audio(self):
        self.live.join_audio()
        return self.live.pcm.copy()
    def sync_display(self):
        self.live.sync()
    def surface(self):
        self.sync_display()
        return self.live.kelvin.copy()
    def surface_at(self,path,world_m):
        return self.live.temperature(path,world_m)
    def close(self):
        self.live.join_audio()
        self.subscription=None
        self.live.force_view=self.live.batch=self.live.view=None
