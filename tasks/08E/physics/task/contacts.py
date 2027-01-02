import time
def triple(v):return [v[0],v[1],v[2]]

class Contacts:
    def __init__(self,sim):
        from pxr import PhysicsSchemaTools as T
        self.paths={};self.cvt=T.intToSdfPath
        self.events=[]
        self.cost=0;self.error=None
        self.subscription=sim.subscribe_contact_report_events(self.receive)
        if self.subscription is None:raise RuntimeError('contact subscription failed')
    def path(self,v):
        if v not in self.paths:self.paths[v]=str(self.cvt(v)) if v else 'static'
        return self.paths[v]
    def receive(self,headers,data):
        start=time.monotonic_ns()
        try:
            for h in headers:
                if not h.num_contact_data:continue
                pair=[self.path(x) for x in (h.actor0,h.actor1,h.collider0,h.collider1)]
                for i in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                    d=data[i]
                    self.events.append([*pair,triple(d.position),triple(d.normal),triple(d.impulse),float(d.separation)])
        except Exception as e:self.error=e
        self.cost+=time.monotonic_ns()-start
    def read(self):
        if self.error:raise self.error
        e,self.events=self.events,[]
        return e
