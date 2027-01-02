"""Tong handling of pre-trimmed sprigs. SI units throughout."""
from spec import BOXES, FLORETS, JAWS, LOW, MASS
import numpy as np

SPRIG_SOLVES = 12
PAD_LIMIT_N = .18
CLOSING_SPEED = .016


def floret_center(plant, stem, protect_tip=False):
    # Account for the actual orientation of the head, including the attached
    # terminal cluster. Offset across the pad toward the stronger branch, but
    # do not bias X: an off-centre slide hits the bud before the opposing jaw.
    origin = plant.xyz(stem)
    center = origin.copy()
    branch = origin - plant.xyz('Crown' + stem[-2:])
    center[1:] += .0025 * branch[1:] / max(np.linalg.norm(branch), 1e-6)
    center[2] = max(LOW + .012, center[2])
    g = plant.geometry
    if protect_tip:
        # A distal bud can overhang the strong contact patch in X. Move
        # the pad edge to the stem centreline, then recompute its X span.
        head='Crown'+stem[-2:]
        def span(k):
            p=g.cooked_envelopes[k]@g.frames[plant.index[k]].T+plant.xyz(k)
            return p[:,0].min(),p[:,0].max()
        a,b=span(stem)
        c,d=span(head)
        if max(a-c,d-b)>.001 and abs(branch[1])>.004:
            center[1]=origin[1]+np.copysign(.010,branch[1])
    points = np.vstack([g.cooked_envelopes[k] @ g.frames[plant.index[k]].T
                        + plant.xyz(k) for k in plant.parts(stem)])
    # Allow for the rise due to unloaded payload compensation during closure.
    tips = points[(abs(points[:,1] - center[1]) < .011) &
                  (points[:,2] > center[2] - .008) & (points[:,2] < center[2] + .014)]
    if len(tips):
        center[0] = (tips[:,0].min() + tips[:,0].max()) * .5
    return center


def refine_sprigs(plant, commands):
    """Hold 240 Hz across delicate contact, including the entire ascent."""
    if plant.tick < 12:
        return True
    jaws = bool(commands) and commands[0][0] in JAWS
    payload = sum(v[2] - MASS[v[0]] for v in commands) if jaws else 0.
    if .001 < payload < .012:
        return True
    ids = plant.stems
    centers = plant.pose[ids,:3]
    if jaws and payload < .001:
        mid = (plant.xyz(JAWS[0]) + plant.xyz(JAWS[1])) * .5
        if np.any(np.linalg.norm(centers - mid, axis=1) < .056):
            return True
    # A moving parcel can be near the worktop in Z. Its contents run under
    # the parcel solver. Only a free stem within reach of the actual counter
    # should re-enable stock refinement.
    g = plant.geometry
    lo, hi = g.counter_bounds
    speed = np.linalg.norm(plant.rate[ids],axis=1) + .024*np.linalg.norm(plant.spin[ids],axis=1)
    near = ((centers[:,2] < hi[2]+.061) & (speed > .012) &
            np.all((centers[:,:2] > lo[:2]-.024) & (centers[:,:2] < hi[:2]+.024),axis=1))
    if np.any(near):
        for b in BOXES:
            box = (centers - plant.xyz(b)) @ g.frames[plant.index[b]]
            near &= ~((abs(box[:,:2]).max(axis=1) < .080) & (box[:,2] > .004) & (box[:,2] < .056))
    return bool(np.any(near))

def sprig_steps(plant,commands,action):
    """Select contact resolution from measured bearing and relative motion.

    All time steps divide the audio block. During free closure each jaw's
    .016 m/s approach advances at most .16 mm per step before touching.
    Resolve unilateral, slipping and newly seated contact more finely.
    """
    if plant.tick < 12:
        # Resolve the first counter impact at 240 Hz. The empty tray is
        # already in flight while the cut stems are bearing on the counter.
        # Refine on motion of either half of each sprig, including rotation.
        if not plant.tick:return SPRIG_SOLVES,'initial contact'
        ids=plant.sprigs
        speed=np.linalg.norm(plant.rate[ids],axis=1)+.024*np.linalg.norm(plant.spin[ids],axis=1)
        vmax=speed.max(initial=0.)
        counter=plant.geometry.counter_name
        bearing=all(k in plant.stock_areas or
                    ((counter,k) in plant.groups and plant.groups[counter,k][5][2]<-1.e-8)
                    for k in FLORETS)
        if not bearing or vmax>.05:return SPRIG_SOLVES,'unsettled sprig'
        if vmax>.018:return 8,'transient contact'
        if vmax>.012:return 5,'settling sprig'
        # At <=12 mm/s the current peripheral speed predicts <=0.20 mm
        # per solve. Keep CCD, all rice contacts and all 50 ms of dynamics.
        return 3,'supported sprigs'
    left,right=plant.pad_contacts()
    # The previous pad data may belong to the outward stroke. A free
    # floret near the low counter retains refinement regardless of command.
    if not commands or commands[0][0] not in JAWS:return 8,'moving stock'
    payload=sum(c[2]-MASS[c[0]] for c in commands)
    common=left&right
    if payload<.001:
        if left or right:return SPRIG_SOLVES,'sprig separation'
        return 6,'empty jaws near stock'
    if not (.001<payload<.012):return 8,'adjacent moving stock'
    if not left and not right:
        if action.endswith('_grip'):return 5,'pad approach'
        return SPRIG_SOLVES,'recover contact'
    if len(common)!=1:return SPRIG_SOLVES,'asymmetric pads'
    item=next(iter(common))
    if not item.startswith('Floret'):return SPRIG_SOLVES,'unsettled grip'
    jaw_ids=[plant.index[j] for j in JAWS]
    v=plant.rate[jaw_ids].mean(axis=0)
    slip=np.linalg.norm(v-plant.rate[plant.index[item]])
    if slip>.026 or plant.clamp_effort<.075:return SPRIG_SOLVES,'preload or slip'
    if action.endswith('_grip'):return 6,'settling grip'
    if action.endswith('_unseat'):return 6,'test lift'
    # The moving assembly includes the native detachable crown. Any
    # outside impulse on the assembly restores the fine seating step.
    assembly={*JAWS,*plant.parts(item)}
    outside=any((a in assembly)!=(b in assembly) and c[0]>.004*plant.contact_dt
        for (a,b),c in plant.groups.items())
    if outside:return 8,'external support'
    if action.endswith('_lower'):
        high=plant.xyz(item)[2]>LOW+.122
        return (5,'free descent') if high else (8,'placement')
    if slip>.010 or np.linalg.norm(plant.spin[plant.index[item]])>.9:
        return 6,'mixed bearing'
    if action.endswith(('_travel','_align')):return 4,'supported cruise'
    return 5,'supported ascent'
