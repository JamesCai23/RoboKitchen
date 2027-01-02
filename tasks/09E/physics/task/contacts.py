import time

class Contacts:
    def __init__(self,sim):
        from pxr import PhysicsSchemaTools as T
        self.paths={};self.cvt=T.intToSdfPath
        self.events=[]
        self.pairs={}
        self.cost=0;self.error=None
        self.subscription=sim.subscribe_contact_report_events(self.receive)
        if self.subscription is None:raise RuntimeError('contact subscription failed')
    def path(self,v):
        if v not in self.paths:self.paths[v]=str(self.cvt(v)) if v else 'static'
        return self.paths[v]
    def receive(self,headers,data):
        start=time.monotonic_ns()
        try:
            add=self.events.append
            for h in headers:
                count=h.num_contact_data
                if not count:continue
                # Only path conversion is reusable. Always copy every point
                # while the native callback is live, in the original order.
                key=(h.actor0,h.actor1,h.collider0,h.collider1)
                pair=self.pairs.get(key)
                if pair is None:
                    pair=self.pairs[key]=tuple(self.path(x) for x in key)
                offset=h.contact_data_offset
                for i in range(offset,offset+count):
                    d=data[i]
                    p,n,f=d.position,d.normal,d.impulse
                    add([*pair,[p[0],p[1],p[2]],[n[0],n[1],n[2]],[f[0],f[1],f[2]],float(d.separation)])
        except Exception as e:self.error=e
        self.cost+=time.monotonic_ns()-start
    def read(self):
        if self.error:raise self.error
        e,self.events=self.events,[]
        return e
