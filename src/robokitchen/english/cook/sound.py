"""Current-tick stirring speed relative to the contacted vessel, plus evaporation."""
import numpy as np
from scipy.spatial.transform import Rotation
from .pancake.acoustics import food_sources


def measured(t,row,*,tool=None,vessel=None,wet=()):
    motion=0.
    xyz=None
    if t.row is not None and tool and vessel and vessel in t.row['tools']:
        frame=row['tools'][tool]
        xyz=np.asarray(frame['xyz_m'])
        # Only moving contacts with supported wet parcels can excite stirring.
        name={t.plan.parts[i].name for i in wet}
        def immersed(q):
            return any(v>1e-7 and tool in pair.split('/') and
                       name.intersection(pair.split('/')) for pair,v in q['contacts_Ns'].items())
        if name and immersed(row) and immersed(t.row):
            def local(q):
                bowl=q['tools'][vessel]
                return (np.array(q['tools'][tool]['xyz_m'])-bowl['xyz_m'])@Rotation.from_quat(bowl['quat']).as_matrix()
            motion=float(np.linalg.norm(local(row)-local(t.row))/(row['t']-t.row['t']))
    return food_sources(t,row,range(len(row['pieces'])),stir_m_s=motion,stir_xyz=xyz)
