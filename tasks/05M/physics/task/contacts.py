import math
import time
from .spec import ALL,BODIES

class Contacts:
    def __init__(self,sim,eng):
        from pxr import PhysicsSchemaTools as T
        from omni.physx.bindings._physx import SimulationEvent
        self.paths={};self.cvt=T.intToSdfPath
        self.break_type=int(SimulationEvent.JOINT_BREAK)
        self.decode_path=T.decodeSdfPath
        self.breaks=[]
        self.joint_subscription=eng.get_simulation_event_stream_v2().create_subscription_to_pop(self.receive_joint)
        self.events=[];self.groups=[]
        from carb import Float3
        self.coordinates=Float3.__getstate__
        self.cost=0;self.error=None
        self.subscription=sim.subscribe_contact_report_events(self.receive)
        if self.subscription is None:raise RuntimeError('contact subscription failed')
    def receive_joint(self,event):
        if event.type==self.break_type:
            try:
                a,b=event.payload['jointPath']
                self.breaks.append((str(self.decode_path(a,b)),time.monotonic_ns()))
            except Exception as error:self.error=error
    def read_breaks(self):
        events,self.breaks=self.breaks,[]
        return events
    def path(self,v):
        if v not in self.paths:self.paths[v]=str(self.cvt(v)) if v else 'static'
        return self.paths[v]
    def receive(self,headers,data):
        start=time.monotonic_ns()
        try:
            copy_xyz=self.coordinates
            for h in headers:
                count=h.num_contact_data
                if not count:continue
                pair=tuple(self.path(x) for x in (h.actor0,h.actor1,h.collider0,h.collider1))
                first=len(self.events)
                offset=h.contact_data_offset
                for i in range(offset,offset+count):
                    d=data[i]
                    self.events.append([*pair,copy_xyz(d.position),copy_xyz(d.normal),copy_xyz(d.impulse),d.separation])
                self.groups.append((pair,first,len(self.events)))
        except Exception as e:self.error=e
        self.cost+=time.monotonic_ns()-start
    def read(self):
        if self.error:raise self.error
        events,self.events=self.events,[]
        groups,self.groups=self.groups,[]
        return events,groups


def contact_fields(events,groups,indices):
    # PhysX groups every point of a manifold under one header. Resolve its
    # paths once, retaining the order, sign and coordinates of every point.
    totals=[0.]*len(ALL)
    support={name:set() for name in BODIES}
    glass=[];arm=[];seal_impulse=0.
    for pair,first,end in groups:
        a,b,ca,cb=pair
        rows=events[first:end]
        ia,ib=indices.get(a),indices.get(b)
        ja=0. if ia is None else totals[ia]
        jb=0. if ib is None else totals[ib]
        peak=0.
        for row in rows:
            force=math.hypot(*row[6])
            ja+=force;jb+=force
            if force>peak:peak=force
        for i,accumulated,opposing in ((ia,ja,cb),(ib,jb,ca)):
            if i is None:continue
            totals[i]=accumulated
            if peak>1.e-9 and (i<8 or i>=12):
                support[BODIES[i if i<8 else i-12]].add(opposing)
        if ia in (0,1,12,13) or ib in (0,1,12,13):glass.extend(rows)
        if (ia==11 and ib in (6,7)) or (ib==11 and ia in (6,7)):arm.extend(rows)
        if (ia==9 or ib==9) and '/World/Strike/Seal' in pair:
            for row in rows:
                normal,impulse=row[5:7]
                seal_impulse+=abs(normal[0]*impulse[0]+normal[1]*impulse[1]+normal[2]*impulse[2])
    return totals,support,glass,arm,seal_impulse
