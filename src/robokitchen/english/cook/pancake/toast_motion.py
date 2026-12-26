"""03C2. Bounded tool trajectories, recentered on the measured bread poses."""
import numpy as np
from scipy.spatial.transform import Rotation
from ..wet.utensil import Guide
from .kitchen import seal
from . import toast_loaf as s


def slice_loaf(t):
    plan=t.plan
    state=plan.slab
    g=Guide(t,s.BLADE,.253,[0.,0.,.044],[.011,.129,.042],8.9)
    g.stiff=True
    rest=t.pos(s.REST)+[0.,0.,.001]
    g.go(t,'unrack',np.r_[rest[:2],1.254],np.eye(3))
    # Side strips, two end strips, centre line, and three transverse cuts.
    # One edge spans all witnesses that lie on the same score line.
    groups=[[10,11,12,13],[14,15,16,17],[18,19],[20,21],
            [6,7,8,9],[1,4],[0,3],[2,5]]
    for it,group in enumerate(groups):
        idx=[s.CUTS[i] for i in group]
        d=idx[0][2]
        board,axes=t.k.read(s.BOARD)
        mids=[]
        for a,b,_ in idx:
            x,ra=t.k.read(s.NAMES[a])
            y,rb=t.k.read(s.NAMES[b])
            left=x+ra[:,d]*s.HALF[a,d]
            right=y-rb[:,d]*s.HALF[b,d]
            mids.append(((left+right)/2.-board)@axes)
        target=np.zeros(3)
        target[d]=np.median(mids,axis=0)[d]
        world=board+axes@target
        rot=axes@Rotation.from_euler('z',float(d)*90.,degrees=True).as_matrix()
        g.go(t,'knife_over_seam',np.r_[world[:2],1.254],rot)
        g.go(t,'align_score',world+axes[:,2]*.05,speed=.19)
        g.go(t,'separate_loaf',world-axes[:,2]*.008,duration=1.2)
        g.pause(t,'separate_loaf',.30)
        if not state.open[group].all():
            for sign in [1.,-1.]:
                g.go(t,'rock_edge',world-axes[:,2]*.008,
                     rot@Rotation.from_rotvec([sign*.032,0.,0.]).as_matrix(),duration=.25)
        if it in (0,4,6):
            t.capture('bread_cut%d'%it,'prep')
        g.go(t,'lift_knife',np.r_[world[:2],1.254],rot)
        if not state.open[group].all():
            raise RuntimeError('incomplete score opening '+str(state.snapshot()))
    g.go(t,'stow_knife',np.r_[rest[:2],1.254],np.eye(3))
    g.go(t,'return_knife',rest,speed=.18)
    t.wait(.7,'blade_free')
    if not state.free:
        raise RuntimeError('untrimmed loaf')
    t.capture('eight_slices','prep')


def spread(t):
    g=Guide(t,s.SPATULA,s.TARE+s.LOAD,[0.,0.,.046],[.017,.017,.035],6.4)
    g.stiff=True
    g.go(t,'lift_spreader',np.r_[s.PARK[:2],1.129],np.eye(3))
    for i,name in enumerate(s.NAMES[:4]):
        p,r=t.k.read(name)
        start=np.r_[p[:2],1.129]
        g.go(t,'butter_approach',start,r)
        first=p+r@[-.017,-.016,.026]
        g.go(t,'butter_lower',first,r,speed=.14)
        # Each strip uses measured material axes. Low normal preload
        # allows pressure release when the applicator is lifted.
        for j,y in enumerate([-.016,-.008,0.,.008,.016,-.008,.008]):
            if t.plan.slab.filled(i):
                break
            for x in ([-.017,.017] if j%2==0 else [.017,-.017]):
                p,r=t.k.read(name)
                g.go(t,'spread_peanut',p+r@[x,y,.0178],r,duration=.58)
        if not t.plan.slab.filled(i):
            raise RuntimeError('unsupported peanut spread '+str(i))
        g.go(t,'peanut_clear',start)
    g.go(t,'return_spreader',np.r_[s.PARK[:2],1.129],np.eye(3))
    g.go(t,'stow_spreader',s.PARK,speed=.16)
    t.wait(.5,'release_spreader')
    t.capture('peanut','prep')


def cap(t):
    from .fry import Pad
    slab=t.plan.slab
    for i in range(4):
        pad=Pad(t)
        lid=s.NAMES[4+i]
        goal=t.pos(lid)+[0.,0.,.0172]
        pad.above('lid_approach',goal,z=1.098)
        if not s.hit(t.row,lid,s.PAD):
            raise RuntimeError('missing suction pad contact '+lid)
        seal(t,5+i,True)
        pad.g.payload=.080
        pad.g.lever=.0185
        pad.pause('lid_seal',.2)
        pad.go('lid_raise',np.r_[goal[:2],1.098])
        base=t.pos(s.NAMES[i])
        pad.go('lid_move',np.r_[base[:2],1.098])
        pad.go('lid_place',base+[0.,0.,.051])
        pad.pause('lid_settle',.3)
        pad.release()
        pad.go('lid_release',base+[0.,0.,.070])
        for dx,dy in ((0,-1),(0,1),(-1,0),(1,0)):
            p,r=t.k.read(lid)
            top=p+r@[dx*.021,dy*.021,.033]
            pad.go('edge_approach',top)
            pad.go('edge_compress',p+r@[dx*.021,dy*.021,.016])
            pad.pause('edge_compress',.35)
            pad.go('edge_raise',top)
        if slab.closed[i]<0.:
            raise RuntimeError('missing perimeter pressure '+str(slab.pressed[i]))
        pad.rest()
        t.capture('closed%d'%i,'prep')
    if not slab.valid():
        raise RuntimeError('loaf integrity '+str(slab.errors))
