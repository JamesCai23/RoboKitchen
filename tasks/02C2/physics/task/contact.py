"""Measures in the actual casserole frame, in metres. No pose authority."""
import numpy as np
from stations import PANS, RIM_EXTRA, LID_BASE, LID_RADIUS

R,H=PANS['extract'][3:5]
SEAT=H+RIM_EXTRA+LID_BASE

def above_rim(pos,rot,clearance):
    return pos['extract']+rot['extract'].apply([0.,0.,SEAT+clearance])

def lid_reading(pos,rot,vel,hits,previous=None):
    frame=rot['extract'].inv()
    local=frame.apply(pos['lid']-pos['extract'])
    normal=(frame*rot['lid']).apply([0.,0.,1.])
    offset=float(np.linalg.norm(local[:2]))
    gap=float(local[2]-SEAT)
    tilt=float(np.arccos(np.clip(normal[2],-1.,1.)))
    span=R*np.sin(tilt)
    speed=float(np.linalg.norm(vel['lid'][:3]-vel['extract'][:3]))
    impulse=float(hits.get(('extract','lid'),0.))
    # The opening is 3 mm inside the outer radius. Allow at most 2.5 mm
    # total edge mismatch, including tilt, with the disk over the full mouth.
    fit=offset+R-.003 <= LID_RADIUS*normal[2] and abs(gap)+span<=.0025
    # PhysX suppresses repeated reports on sleeping pairs. Carry a witnessed
    # load only while both bearing planes stay together and motion is negligible.
    held=bool(previous and previous['supported'] and speed<.004 and
              abs(previous['gap_m']-gap)<.00035 and abs(previous['offset_m']-offset)<.00035)
    supported=bool(fit and (impulse>1e-5 or held))
    return dict(offset_m=offset,gap_m=gap,edge_error_m=abs(gap)+span,tilt_rad=tilt,
                relative_speed_m_s=speed,impulse_Ns=impulse,supported=supported,
                seated=bool(supported and speed<.018),rim_world_m=above_rim(pos,rot,-LID_BASE).tolist(),
                pot_world_m=pos['extract'].tolist(),lid_world_m=pos['lid'].tolist())
