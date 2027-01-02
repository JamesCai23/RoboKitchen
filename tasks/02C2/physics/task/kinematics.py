"""One immutable orientation batch per fetched CPU tensor."""
from scipy.spatial.transform import Rotation
import math

class Orientations(dict):
    # All dynamic entries come from the latest fetch. A body needs the
    # heavier individual scipy wrapper only for composing/inverting poses.
    def __init__(self,home):
        identity=Rotation.identity()
        self.fixed={k:identity for k in home}
        self.matrix={k:identity.as_matrix() for k in home}
        self.quat={k:identity.as_quat() for k in home}
    def read(self,names,index,q):
        self.clear()
        self.index=index
        self.batch=Rotation.from_quat(q)
        self.matrix.update(zip(names,self.batch.as_matrix()))
        self.quat.update(zip(names,self.batch.as_quat()))
    def __missing__(self,name):
        v=self.batch[self.index[name]] if name in self.index else self.fixed[name]
        self[name]=v
        return v

def collect(owner,headers,data,path):
    # pybind vector iteration skips overload resolution on every integer
    # subscript. Headers can have gaps, or refer to overlapping ranges.
    # Revert to indexing if the offsets stop being consecutive.
    hits=owner.hits;cache=owner.pair_cache;actors=owner.actors
    cursor=0;points=iter(data);sqrt=math.sqrt
    for h in headers:
        count=h.num_contact_data
        if not count:continue
        pair=(h.actor0,h.actor1)
        key=cache.get(pair)
        if key is None:
            for act in pair:
                if act not in actors:actors[act]=str(path(act)).rsplit('/',1)[-1]
            cache[pair]=key=tuple(sorted(map(actors.__getitem__,pair)))
        total=hits.get(key,0.)
        idx=h.contact_data_offset
        if idx!=cursor:points=None
        for i in range(idx,idx+count):
            u=(next(points) if points is not None else data[i]).impulse
            x,y,z=u.x,u.y,u.z
            total+=sqrt(x*x+y*y+z*z)
        cursor=idx+count
        hits[key]=total
        owner.recorded_contacts+=count


def collect_inputs(owner,headers,data,path):
    """Copy contact vectors by value while the PhysX event is valid.

    Resolve the inputs to the hot seat immediately. The other points first
    feed support chains and the microphone after both bowl jobs have started.
    Reserve every key now to preserve physical callback order for audio.
    """
    needed=owner.contact_inputs
    if owner.compare is not None:
        collect(owner.compare,headers,data,path)
    hits=owner.hits;cache=owner.pair_cache;actors=owner.actors
    later=[];sqrt=math.sqrt
    for h in headers:
        count=h.num_contact_data
        if not count:continue
        pair=h.actor0,h.actor1
        key=cache.get(pair)
        if key is None:
            for act in pair:
                if act not in actors:actors[act]=str(path(act)).rsplit('/',1)[-1]
            cache[pair]=key=tuple(sorted(map(actors.__getitem__,pair)))
        idx=h.contact_data_offset
        total=hits.setdefault(key,0.)
        if key[0] in needed or key[1] in needed:
            for i in range(idx,idx+count):
                u=data[i].impulse
                x,y,z=u.x,u.y,u.z
                total+=sqrt(x*x+y*y+z*z)
            hits[key]=total
        else:later.append((key,idx,count))
        owner.recorded_contacts+=count
    if later:
        # ContactDataVector publishes a copy constructor. Neither headers
        # nor borrowed points survive this callback.
        owned=type(data)(data)
        if len(owned)!=len(data):raise RuntimeError('incomplete contact copy')
        owner.saved.append((owned,later))

def finish_inputs(owner):
    sqrt=math.sqrt;hits=owner.hits
    n=0
    for data,groups in owner.saved:
        cursor=0
        points=iter(data)
        for key,idx,count in groups:
            total=hits[key]
            if cursor>idx:
                cursor=0;points=iter(data)
            for j in range(cursor,idx):next(points)
            for j in range(count):
                u=next(points).impulse
                x,y,z=u.x,u.y,u.z
                total+=sqrt(x*x+y*y+z*z)
            cursor=idx+count
            hits[key]=total
            n+=count
    owner.saved.clear()
    if owner.compare is not None:
        if list(owner.compare.hits.items())!=list(hits.items()) or owner.compare.recorded_contacts!=owner.recorded_contacts:
            raise RuntimeError('contact point readback differs')
        owner.checks+=1
        owner.compare=None
    return n
