"""Native per-actor impulses from PhysX raw contact buffers, including fixed supports."""
from .scene import *
from . import surface

def actor(path):
    if not path:raise ValueError('Unresolved native actor')
    return path.split('/')[2] if path.startswith('/Glaze/') else path.split('/')[-1]

class Pairs:
    def __init__(self,h):
        self.view=h.sv.create_rigid_contact_view(list(h.paths.values()),max_contact_data_count=4096)
        self.names=[actor(s) for s in self.view.sensor_paths]
        if set(self.names)!=set(h.paths):
            raise ValueError(('unresolved body sensors',self.names))
        self.index=np.arange(len(self.names))
        self.known={}
        self.actors=np.zeros(0,'u8')
        self.rows=np.zeros((0,len(self.names)),'i4')
        self.edge=np.zeros(1)
        self.moving=set(h.paths)
        self.keys=['','board|knife'];self.lookup={'board|knife':1}
        self.data=np.zeros((4096,6))
        print('NATIVE_CONTACT_BODIES',len(self.names),flush=True)
    def _resolve(self,other):
        missing=np.array([i for i in other if i not in self.known],dtype='u8')
        if not len(missing):return
        paths=self.view.get_other_actor_paths_from_ids(missing)
        for value,path in zip(missing,paths):
            b=actor(path)
            row=[]
            for a in self.names:
                if b in self.moving and b<=a:row.append(0);continue
                key='|'.join(sorted((a,b)))
                if key not in self.lookup:
                    self.lookup[key]=len(self.keys);self.keys.append(key)
                row.append(self.lookup[key])
            self.known[value]=np.array(row)
    def sample(self):
        planes=self.view.get_raw_contact_data(1.)
        while True:
            idx=surface.kernel.contacts(len(self.names),len(self.actors),self.actors,self.rows,
                                        *planes,O,self.data,self.edge)
            if idx==-1:return self.edge[0]
            if idx<0:raise OverflowError('Full contact buffer')
            self._resolve(planes[-1][idx:idx+1])
            if len(self.keys)>len(self.data):raise OverflowError('Too many contact pairs')
            self.actors=np.array(list(self.known),dtype='u8')
            self.rows=np.array(list(self.known.values()),dtype='i4')
    def take(self):
        d={self.keys[i]:self.data[i].tolist() for i in np.flatnonzero(self.data[:,0])}
        self.data.fill(0.)
        return d
