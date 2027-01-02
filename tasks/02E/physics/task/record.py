from kitchen import *
import wave,os
from pxr import UsdGeom,Vt,Gf,Sdf

class Acoustics:
    """Forcing from measured sliding work, rupture impulses and tray impacts."""
    def __init__(self):
        self.rng=np.random.default_rng(2002)
        self.tail=np.zeros(2400*4)
        self.t=np.arange(5*2400)/48000
        self.res=[]
        for freq,sustain in [(310.,.019),(3200.,.032),(930.,.067),(1220.,.103)]:
            self.res.append(np.exp(-self.t/sustain)*(np.sin(2*pi*freq*self.t)+.37*np.sin(2*pi*freq*1.526*self.t)+.12*np.sin(2*pi*freq*3.072*self.t)))
    def render(self,k):
        pad=np.zeros(12000);pad[:9600]=self.tail
        where=k.x[k.hold[0]] if len(k.hold) else k.drive.x[1 if 'cut'in k.stage else 0]
        if k.crack or k.shear:
            i=0 if k.stage!='skin' else 1
            pad+=self.res[i]*min(.24,math.sqrt(k.crack)*2.1)
            hiss=self.rng.normal(size=2400)
            pad[:2400]+=(hiss-np.roll(hiss,1)*.72)*min(.12,math.sqrt(k.shear)*1.32)
        a=max(0.,k.impact-2.e-5)
        if a:
            i=2 if k.stage.startswith('load') else 3 if k.stage=='return' else 0
            pad+=self.res[i]*min(.32,math.sqrt(a)*2.2)
        self.tail[:]=pad[2400:]
        offset=float(np.clip((where[0]-.28)*1.42,-.85,.85));p=.5+.5*offset
        raw=pad[:2400]
        return np.clip(raw[:,None]*A([math.sqrt(1-p),math.sqrt(p)])*32767,-32767,32767).astype('<i2')

def sync(sensor,k):
    from peel_display import matrix,TOOLS
    stamps={};data=k.data
    if not hasattr(sensor,'cache'):
        sensor.cache={}
        sensor.prev=np.full((len(data.ids),12),np.nan)
        sensor.baked=set()
    # Resolve properties first. Group only writes in the Sdf change block.
    tissue=[];xforms=[]
    for r in k.skins:
        if not r.free or (id(r)in sensor.baked and not (k.case=='peel_on_food'and r is k.skins[-1] and k.stage in ('pick_wet_strip','trim'))):continue
        for ix,points in r.meshes():
            if ix not in sensor.cache:
                m=UsdGeom.Mesh.Get(sensor.s,data.ids[ix]+'/Tissue/Periderm')
                sensor.cache[ix]=(m.GetPointsAttr(),m.GetExtentAttr(),m.GetNormalsAttr())
                xforms.append((sensor.food[ix],Gf.Matrix4d(1.)))
            a=Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points,dtype='f'))
            tissue.append((*sensor.cache[ix],a,UsdGeom.PointBased.ComputeExtent(a)))
        if r.done:sensor.baked.add(id(r))
    now=np.column_stack((k.x,k.q.reshape(-1,9)))
    for j in np.flatnonzero((now!=sensor.prev).any(1)):
        if j not in sensor.cache:xforms.append((sensor.food[j],matrix(k.q[j],k.x[j])))
    with Sdf.ChangeBlock():
        for op,val in xforms:op.Set(val)
        for points,extent,normals,a,e in tissue:
            points.Set(a);extent.Set(e);normals.Block()
    sensor.prev[:]=now
    for j,name in enumerate(data.ids):
        stamps[name]=k.T[j]
        stamps[name+'/core']=k.core[j]
    stamps.update(dict(zip(TOOLS,k.metal)))
    return stamps
