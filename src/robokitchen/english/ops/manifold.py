"""Native per-substep peak contact witnesses. This observer applies no loads.

The normal is the raw solver normal in reported actor order. Pose is read
after the corresponding fetch_results and before the next integration. The
main 20 Hz signal remains the summed impulse and its original representative
point. A large rotation or translation in 50 ms must not be evaluated by
pairing the early contact point with the later pose.
"""
import math

VERSION='substep-peak-2'

def vector(v):
    return [float(v[0]),float(v[1]),float(v[2])]

class Peaks:
    def __init__(self,k,names,resolve=None):
        self.k=k
        self.names=frozenset(names)
        if resolve is None:
            from pxr import PhysicsSchemaTools
            resolve=PhysicsSchemaTools.intToSdfPath
        self.resolve=resolve
        self.names_by_id={}
        self.old=k.apply_loads
        self.instanced='apply_loads' in vars(k)
        self.subscription=k.sim.subscribe_contact_report_events(self.contact)
        self.active=False
        self.errors=set()
        k.apply_loads=self.prepare

    def close(self):
        self.active=False
        self.subscription=None
        if self.instanced:self.k.apply_loads=self.old
        else:del self.k.apply_loads
        self.old=None

    def begin(self):
        self.records={}
        self.pending={}
        self.active=True
        self.steps=0

    def name(self,i):
        if i not in self.names_by_id:
            self.names_by_id[i]=str(self.resolve(i)).rsplit('/',1)[-1]
        return self.names_by_id[i]

    def prepare(self):
        if self.active:
            self.flush()
            self.steps+=1
            # Read before simulate, outside the PhysX contact callback.
            # A swept piece may travel several mm in a single substep.
            self.prior={n:self.k.read(n) for n in self.names}
        self.old()

    def contact(self,headers,data):
        if not self.active:return
        for h in headers:
            if not h.num_contact_data:continue
            names=(self.name(h.actor0),self.name(h.actor1))
            if self.names.isdisjoint(names) or names[0]==names[1]:continue
            key='/'.join(sorted(names))
            peak=self.records.get(key,{}).get('impulse_Ns',0.)
            for j in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                c=data[j]
                u=c.impulse
                impulse=math.sqrt(u[0]**2+u[1]**2+u[2]**2)
                if impulse<=peak:continue
                peak=impulse
                normal=getattr(c,'normal',None)
                if normal is None:self.errors.add('native contact normal unavailable')
                w=dict(actors=names,point_m=vector(c.position),normal=vector(normal) if normal is not None else None,
                       impulse_Ns=impulse,impulse_vector_Ns=vector(u),substep=self.steps)
                if hasattr(c,'separation'):w['separation_m']=float(c.separation)
                self.pending[key]=self.records[key]=w

    def flush(self):
        if not self.pending:return
        poses={}
        for w in self.pending.values():
            for name in w['actors']:
                if name in self.names and name not in poses:
                    p,r=self.k.read(name)
                    poses[name]=[p.tolist(),r.tolist()]
            w['pose_before']={n:[a.tolist() for a in self.prior[n]] for n in w['actors'] if n in self.prior}
            w['pose_after']={n:poses[n] for n in w['actors'] if n in poses}
            w['sim_s']=float(self.k.t)
        self.pending.clear()

    def end(self):
        self.flush()
        self.active=False
        if self.steps!=3*self.k.substeps:self.errors.add('native step count differs')
        expected={'/'.join(pair) for pair,(total,_) in self.k.hits.items() if total>0 and not self.names.isdisjoint(pair)}
        if expected!=set(self.records):self.errors.add('missing native peak contact')
        return self.records
