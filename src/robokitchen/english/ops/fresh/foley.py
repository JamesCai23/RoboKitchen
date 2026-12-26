"""Additional 50 ms material excitations for the standard TickMicrophone.

These amplitudes are deliberately uncalibrated. Static clamping, holding and
commanded motion without relative movement must not make a cutting sound.
No phase, label, action or target value is read here.
"""
import math
import numpy as np

VERSION='fresh-excitation-01'
ACTIVE=frozenset(('01P','02E','03P','03E','04P','04E','05P','05E','06P','07P','08P','09P','10P'))
STEEL=('Knife','WedgeKnife','Scoop','Peeler','Trimmer','BranchKnife','Dicer','TomatoKnife','CherryKnife','PortionKnife')
PULP=('Baton','Round','End','Slice','Core','Ribbon','Root','Spear','Floret','Fillet','Breast','Tomato','Half','Sample','Remainder')
FABRIC=('MatCloth','Sheet')
LIDS=('Cover','Ticket','PackLid','spinner_lid','SourceCap')
RECEPTACLES=('Order','Parcel','Pack','outer_bowl','ChickenPack')


def _velocity(xyz,rot,previous,body,point,dt):
    """Transport one material point back by the measured body rotation and translation."""
    local=np.asarray(rot[body]).T@(point-xyz[body])
    v0=previous['xyz_m'][body]+np.asarray(previous['rot'][body])@local
    return (point-v0)/dt


def sources(prev,row):
    """Return {channel: (world position in m, gain)}. Only physical flows and contact work."""
    added={}
    p=row['xyz_m']
    rot=row['rot']
    dt=row['time_s']-prev['time_s']
    if abs(dt-.05)>1.e-6:raise ValueError('Expected consecutive mechanical samples')
    def emit(name,point,gain):
        if gain<=1.e-5:return
        key='en_fresh_'+name
        # One dominant local source per material. Multiple colliders cannot
        # create dozens of coincident sound events on the same piece.
        if key not in added or added[key][1]<gain:
            added[key]=(tuple(float(q) for q in point),min(.045,float(gain)))
    m,old=row['metrics'],prev['metrics']
    def change(k):
        return max(0.,m.get(k,0.)-old.get(k,0.))/dt
    # Conserved flows come from the measured contact/position ledgers.
    for k,body in [('dirty_rinse_ml','PreBasket'),('clean_rinse_ml','FinishBasket'),
                   ('rinse_ml','PreBasket')]:
        if body in p and change(k)>0.:
            emit('spray_'+body,p[body],.0021*math.sqrt(change(k)))
    if 'outer_bowl' in p and 'basket' in p:
        R=np.asarray(rot['basket'])@np.asarray(prev['rot']['basket']).T
        omega=abs(math.atan2(R[1,0],R[0,0]))/dt
        if omega>1.1 and any(set(s.split('/'))=={'basket','outer_bowl'} and val>1.e-5
                           for s,val in row['contacts_Ns'].items()):
            emit('bearing',p['basket'],.00112*omega)
        if change('drained_ml')>0.:
            down=np.array(rot['outer_bowl'][2][:2])
            local=np.r_[-.122*down/max(1.e-6,np.linalg.norm(down)),.116]
            lip=p['outer_bowl']+np.asarray(rot['outer_bowl'])@local
            emit('drain',lip,.0039*math.sqrt(change('drained_ml')))
    if 'DripBowl0' in p and 'pool_ml' in m and 'pool_ml' in old:
        for i,(vol,before) in enumerate(zip(m['pool_ml'],old['pool_ml'])):
            bowl='DripBowl'+str(i)
            if vol>before and bowl in p:
                emit('drip'+str(i),p[bowl],.0049*math.sqrt((vol-before)/dt))
    if 'Sprinkle0' in p and 'shaker_g' in m and 'shaker_g' in old:
        for i,(now,before) in enumerate(zip(np.atleast_1d(m['shaker_g']),np.atleast_1d(old['shaker_g']))):
            shaker='Sprinkle'+str(i)
            if before>now and shaker in p:
                outlet=p[shaker]+.041*np.asarray(rot[shaker])[:,2]
                emit('salt'+str(i),outlet,.008*math.sqrt((before-now)/dt))
    # Native impacts are left untouched. Additional rasping and brushing
    # require both pressure and slip between the actual contacting bodies.
    for pair,impulse in row['contacts_Ns'].items():
        if impulse<.00018:continue
        one,two=pair.split('/')
        if one not in rot or two not in rot:continue
        for a,b in ((one,two),(two,one)):
            if a.startswith(STEEL) and b.startswith(PULP):
                tag='rind'
                strength=.039
            elif a.startswith(FABRIC) and b.startswith(('Board','Round')):
                tag='wipe'
                strength=.036
            elif a.startswith(LIDS) and b.startswith(RECEPTACLES):
                tag='lid'
                strength=.029
            elif a.startswith(('Rice','Floret')) and b.startswith(('Parcel','Order')):
                tag='grain'
                strength=.017
            else:continue
            point=row.get('contact_m',{}).get(pair)
            if point is None:continue
            x=np.asarray(point,float)
            v=_velocity(p,rot,prev,a,x,dt)-_velocity(p,rot,prev,b,x,dt)
            speed=float(np.linalg.norm(v))
            if speed>.003:
                emit(tag,x,strength*math.sqrt((impulse/dt)*min(.26,speed)))
    return added
