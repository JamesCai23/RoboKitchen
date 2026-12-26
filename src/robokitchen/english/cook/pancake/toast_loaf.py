"""03C2. A compact 800 g scored white loaf, a loaded spreading knife and four seals.

The loaf is a single broad slab with a baked perimeter. Adhesion between
scored cells fails under a measured blade load. Opening, cutter travel and
food support must each be observed after the bond is removed. A pressure
test must precede any new seal. All quantities are in SI unless suffixed.
"""
from math import dist,hypot
import numpy as np
from scipy.spatial.transform import Rotation

from .fry_model import name,hit,PAD

BOARD='ENMix'
BLADE='ENBreadCutter'
REST='ENBreadRest'
SPATULA='ENPeanutSpreader'
ORIGIN=np.array([-1.450,-1.381,.920])
RACK=np.array([-1.819,-1.696,.917])
PARK=np.array([-1.648,-1.792,.915])
XY=.063
PITCH=.0638
H=.032
EDGE=.008
TARE=.141
LOAD=.064
WIDTH=.137
NAMES=[name(i) for i in range(4)]+['ENBreadTop%d'%i for i in range(4)]+['ENCrust%d'%i for i in range(4)]
W=[80.]*8+[50.,50.,30.,30.]
CUTS=[(i,i+1,0) for i in (0,1,2,4,5,6)]+[(i,i+4,1) for i in range(4)]
CUTS+=[(8,i,1) for i in range(4)]+[(i,9,1) for i in range(4,8)]
CUTS+=[(10,i,0) for i in (0,4)]+[(i,11,0) for i in (3,7)]
MID=np.array([[(i%4-1.5)*PITCH,(-.5+i//4)*PITCH] for i in range(8)]+
             [[0,s*(PITCH+EDGE/2)] for s in (-1,1)]+[[s*(2*PITCH+EDGE/2),0] for s in (-1,1)])
HALF=np.array([[XY/2,XY/2]]*8+[[2*PITCH+EDGE,EDGE/2]]*2+[[EDGE/2,PITCH-.00035]]*2)
LABELS=('south','north','west','east')


def contact(r,a,b):
    return r['contacts_Ns'].get('/'.join(sorted([a,b])),0.)


def frame(p):
    return Rotation.from_quat(p['quat']).as_matrix()


class Prep:
    def __init__(self):
        n=len(CUTS)
        self.cut=np.full(n,-1.)
        self.open=np.zeros(n,bool)
        self.pressure=np.zeros(n)
        self.depth=np.zeros(n)
        self.gap=np.zeros(n)
        self.counts=np.zeros(4)
        self.points=[[] for _ in range(4)]
        self.moved=np.zeros(4)
        self.sectors=[set() for _ in range(4)]
        self.pad_pick=np.full(4,-1.)
        self.carried=np.zeros(4,bool)
        self.down=np.zeros(4,bool)
        self.pressed=np.zeros((4,4))
        self.closed=np.full(4,-1.)
        self.loaded=np.zeros(4,bool)
        self.thickness=[]
        self.support_seen=np.zeros(12,bool)
        self.previous=None
        self.start=None
        self.end=None
        self.errors=set()
        self.tick=0

    @property
    def free(self):
        return bool(np.all(self.open))

    def filled(self,i):
        return self.counts[i]>15.995 and len(self.sectors[i])>=5 and self.moved[i]>.090

    def signals(self):
        denied=set()
        for ok,(i,j,_) in zip(self.open,CUTS):
            if not ok:
                denied.update([i,j])
        free=[i for i in range(8) if i not in denied]
        return dict(slice_count=len(free),slice_median_mm=float(np.median([self.thickness[i] for i in free]))
                    if free and len(self.thickness)==8 else 0.,
                    separated_crust_g=sum(W[i] for i in range(8,12) if i not in denied),
                    sealed_sandwich_count=int(sum(self.closed>=0.)),
                    peanut_centres_count=int(sum(self.filled(i) and self.closed[i]>=0. for i in range(4))),
                    spread_g=float(sum(self.counts)),knife_reserve_g=64.-float(sum(self.counts)))

    def snapshot(self):
        return dict(**self.signals(),sawed=int(sum(self.cut>=0.)),opened=int(self.open.sum()),
                    spread_path=self.moved.tolist(),spread_g_per_slice=self.counts.tolist(),
                    wet_cells=[len(q) for q in self.sectors],pressure_s=self.pressed.tolist(),
                    loaded=self.loaded.tolist(),sealed_s=self.closed.tolist(),cut_s=self.cut.tolist(),
                    opening_mm=(self.gap*1000).tolist())

    def blades(self,row,p,r,board,grip):
        pressed=grip.get('body')==BLADE and .02<grip['peak_N']<=9.00001
        tool=row['tools'][BLADE]
        c=np.asarray(tool['xyz_m'])
        rotation=frame(tool)
        if not pressed and all(self.cut<0.):
            return
        for k,(i,j,d) in enumerate(CUTS):
            if self.open[k]:
                continue
            # Use the two real mating surfaces even on an edge strip
            # whose mass centre lies far from an individual score line.
            lhs=p[i]+r[i,:,d]*HALF[i,d]
            rhs=p[j]-r[j,:,d]*HALF[j,d]
            middle=(lhs+rhs)/2
            if i>=8 or j>=8:
                mid=i if i<8 else j
                middle[1-d]=p[mid,1-d]
            edge=(middle-c)@rotation
            normal=(r[i,:,d]+r[j,:,d])*.5
            m=(middle-board)[:2]
            side=min(abs(rotation[:,0]@r[h,:,d]) for h in (i,j))
            aligned=(abs(edge[0])<.006 and abs(edge[1])<WIDTH-.001 and
                     -.018<=edge[2]<=.021 and rotation[2,2]>.96 and side>.94 and
                     abs(m[0])<.144 and abs(m[1])<.087)
            if not pressed or not aligned:
                continue
            a,b=NAMES[i],NAMES[j]
            load=20.*(contact(row,BLADE,a)+contact(row,BLADE,b))
            supported=hit(row,a,BOARD) or hit(row,b,BOARD)
            if self.cut[k]<0. and load>.06 and supported:
                self.pressure[k]=load
                self.cut[k]=row['t']
            if self.cut[k]>=0. and supported:
                self.gap[k]=max(self.gap[k],float((rhs-lhs)@normal))
                self.depth[k]=max(self.depth[k],float(edge[2]+H/2))
                self.open[k]=self.gap[k]>.00155 and self.depth[k]>.025
                if self.open[k] and row['t']-self.cut[k]>2.2:
                    self.errors.add('late_separation')

    def spread(self,row,p,r,grip):
        tool=row['tools'][SPATULA]
        xy=np.asarray(tool['xyz_m'])
        src=(xy-p[:4])
        local=np.einsum('ij,ijk->ik',src,r[:4])
        if self.previous is not None and grip.get('body')==SPATULA and grip['peak_N']>.01:
            for i,at in enumerate(local):
                force=contact(row,NAMES[i],SPATULA)*20.
                if force<.035 or not hit(row,BOARD,NAMES[i]):
                    continue
                if not self.free:
                    self.errors.add('filling_before_trim')
                    continue
                if (abs(r[i,2,2]-1.)>.05 or abs(at[2]-H/2)>.006 or
                        max(abs(at[0]),abs(at[1]))>.023 or frame(tool)[2,2]<.96):
                    continue
                ds=dist(at[:2],self.previous[i,:2])
                if ds>.012:
                    self.errors.add('spreader_jump')
                    continue
                # A saturated metering knife dispenses one spoonful per
                # supported surface under relative sliding and normal load.
                amount=min(16.-self.counts[i],ds*121.*min(1.,force/.18))
                if amount>1.e-7:
                    self.points[i].append((float(at[0]),float(at[1]),float(amount)))
                    self.counts[i]+=amount
                    self.moved[i]+=ds
                    self.sectors[i].add(tuple(np.floor((at[:2]+.023)*3/.046).astype(int)))
        self.previous=local

    def joins(self,row,p,r,grip):
        child=row.get('lid_pad')
        pad=np.array(row['pieces'][0]['xyz'])
        applied=grip.get('body')==PAD and grip['peak_N']>.02
        for i in range(4):
            j=i+4
            a,b=NAMES[i],NAMES[j]
            if self.closed[i]>=0.:
                self.check_join(i,p,r)
                continue
            if child==b:
                if not self.filled(i) or not applied:
                    self.errors.add('unprepared_pickup')
                if self.pad_pick[i]<0.:
                    if not self.loaded[i]:
                        self.errors.add('unwitnessed_lid_pickup')
                    self.pad_pick[i]=row['t']
                if np.linalg.norm(pad-p[j]-[0.,0.,.0185])>.004:
                    self.errors.add('detached_lid')
                self.carried[i]|=p[j,2]>p[i,2]+.068
            self.loaded[i]=hit(row,b,PAD)
            if not self.carried[i] or child is not None or not hit(row,a,b):
                continue
            if not hit(row,a,BOARD):
                continue
            offset=(p[j]-p[i])@r[i]
            if (abs(offset[2]-H)>.003 or hypot(*offset[:2])>.004 or r[j,2,2]<.98
                    or r[i,2,2]<.98 or abs(r[i,:,0]@r[j,:,0])<.96):
                continue
            self.down[i]=True
            force=contact(row,b,PAD)*20.
            if not applied or force<.05 or contact(row,a,b)*20.<.30:
                continue
            v=(pad-p[j])@r[j]
            if abs(v[2]-.0185)>.003:
                continue
            d=int(abs(v[1])>abs(v[0]))
            if .015<abs(v[d])<.030 and abs(v[1-d])<.011:
                side=2*(1-d)+int(v[d]>0.)
                self.pressed[i,side]+=.05
            if np.min(self.pressed[i])>=.1 and self.filled(i):
                self.closed[i]=row['t']

    def check_join(self,i,p,r):
        off=(p[i+4]-p[i])@r[i]
        if abs(off[2]-H)>.004 or hypot(*off[:2])>.005 or r[i,:,2]@r[i+4,:,2]<.99:
            self.errors.add('seam_opened')

    def advance(self,row):
        if abs(row['t']-.05*self.tick)>1.e-5:
            raise ValueError('loaf clock')
        self.tick+=1
        ps=row['pieces'][1:]
        if len(ps)!=12:
            raise ValueError('loaf inventory')
        if any(p['peak_N'] or any(p['force_N']) for p in ps):
            self.errors.add('direct_bread_load')
        p=np.array([a['xyz'] for a in ps])
        r=Rotation.from_quat([a['quat'] for a in ps]).as_matrix()
        if self.end is not None:
            for i in range(4):
                self.check_join(i,p,r)
            return [],[]
        if self.start is None:
            self.start=p.copy()
            if np.max(np.abs(p[:,:2]-ORIGIN[:2]-MID))>.002:
                self.errors.add('detached_initial_loaf')
        board=np.array(row['prep_xyz'])
        if self.tick<=11:
            self.support_seen|=np.array([hit(row,n,BOARD) for n in NAMES])
            # Infer local slice height from actual board contacts and mid-plane.
            self.thickness=[float(2000.*(v[2]-board[2])) for v in p[:8]]
        if row['power_W']>1.:
            self.errors.add('burner_before_assembly')
        grip=row.get('fixture') or {}
        cuts=self.cut.copy()
        seals=self.closed.copy()
        if not self.free:
            self.blades(row,p,r,board,grip)
        self.spread(row,p,r,grip)
        self.joins(row,p,r,grip)
        if min(self.closed)>=0. and not grip:
            self.end=row['t']
        return np.flatnonzero((self.cut>=0)&(cuts<0)).tolist(),np.flatnonzero((self.closed>=0)&(seals<0)).tolist()

    def valid(self):
        return bool(not self.errors and self.end is not None and self.free and self.support_seen.all()
                    and 30.<=self.signals()['slice_median_mm']<=40. and min(self.closed)>=0.
                    and min(self.counts)>=15.995 and all(self.down) and min(self.pad_pick)>=0.)
