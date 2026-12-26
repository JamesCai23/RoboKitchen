"""Metric room locations and unactuated resets. No legacy task solver or catalog."""
from importlib.resources import files
from types import SimpleNamespace
import json

DATA=files(__package__).joinpath('stations.json')
class Station(SimpleNamespace):
    def body(self,name):
        return tuple(self.bodies[name]['xyz'])

def plan(key):
    data=json.loads(DATA.read_text())
    b=Station(**data['kitchens'][key[:2]],key=key,n=key[:2])
    b.prep,b.serve=tuple(b.points['prep']),tuple(b.points['serve'])
    b.tap=tuple(b.tap)
    return b,data['reset'][key]
