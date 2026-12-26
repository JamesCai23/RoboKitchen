"""03C2 wet-face shake witness from measured motion in the bowl frame."""
import numpy as np
from scipy.spatial.transform import Rotation
from .fry_dip import BOWL
from .fry_model import PAD


class Shake:
    def __init__(self):
        self.active=None
        self.low=0.
        self.turn=None
        self.crest=0.
        self.shaken=np.zeros((4,2),bool)
        self.drop=np.zeros((4,2))
        self.up=np.zeros((4,2))

    def advance(self,r):
        i=r.get('seal_id')
        fixture=r.get('fixture') or {}
        if (i not in range(4) or not r.get('seal_alignment') or
                fixture.get('body')!=PAD or not .02<fixture['peak_N']<=9.00001):
            self.active=None
            return
        p=r['pieces'][i+1]
        bowl=r['tools'][BOWL]
        axes=Rotation.from_quat(bowl['quat']).as_matrix()
        nz=float(axes[:,2]@Rotation.from_quat(p['quat']).as_matrix()[:,2])
        j=int(nz<0.)
        wash=r['egg_wash']
        uv=(np.subtract(p['xyz'],bowl['xyz_m'])@axes)
        z=float(uv[2]-.032)
        full=wash['wet_g'][i][j]>=19.37
        if (not full or self.shaken[i,j] or abs(nz)<.96 or np.hypot(*uv[:2])>.009
                or z>wash['surface_m']+.095):
            self.active=None
            return
        if z<=wash['surface_m']+.005:
            # A shake is only counted on a continuous exit from the bath.
            self.active=(i,j)
            self.turn=None
            self.crest=z
            self.low=z
            return
        if self.active!=(i,j):
            return
        if self.turn is None:
            self.crest=max(self.crest,z)
            if self.crest-z<.004:
                return
            self.turn=self.crest
            self.low=z
        self.low=min(z,self.low)
        self.drop[i,j]=max(self.drop[i,j],self.turn-self.low)
        self.up[i,j]=max(self.up[i,j],z-self.low)
        self.shaken[i,j]=self.up[i,j]>=.004 and self.drop[i,j]>=.004

    def snapshot(self):
        return dict(shaken_faces_count=int(self.shaken.sum()),
                    shake_drop_mm=(self.drop*1000.).tolist(),shake_rise_mm=(self.up*1000.).tolist())
