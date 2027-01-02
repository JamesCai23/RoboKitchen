import numpy as np
from .cook import A

def lens(cam,frame,s=None,label=None):
    target={'fishCut':(.987,.105,.943,.234),'blunt':(.93,.102,.971,.169),
            'returnMilk':(-.62,.173,1.027,.428),'restmove':(-.43,.18,1.04,.845),
            'cutClose':(.93,.104,.957,.215),'skinClose':(.935,.113,.951,.268),
            'skinLift':(.885,.108,1.017,.348),'dip':(.235,.182,.990,.304),
            'pickup':(-.62,.173,1.002,.421),
            'pour':(-.265,.18,1.123,.547),'wash':(-1.475,.287,1.077,.575),
            'wide':(-.204,.214,.971,3.19),'rice':(-.235,.18,1.01,.506),
            'rest':(-.62,.173,.982,.529),'board':(.986,.159,.962,.398),
            'rawEgg':(-1.066,.13,.961,.359),'dry':(-1.445,.174,.98,.447),
            'poach':(.235,.18,1.008,.453),'drain':(.217,.258,1.032,.682),
            'boil':(-.235,.18,1.021,.372),'bath':(1.233,.11,1.004,.37),
            'side':(.66,.195,.951,.503),'dish':(.66,.195,.95,.62)}[cam]
    focus=A(target[:3])
    # Stay with the moving spoon during the added approach, then return
    # to the original receiver framing for opening, impact and residue.
    if s is not None and s.motion and label in ('plunge','flakes','wedges','skinOn','intact','pickup'):
        destination=A(s.center('dish') if label=='pickup' else
                      s.center('bath') if label=='plunge' else s.center('rice'))
        distance=np.linalg.norm(s.hand[:2]-destination[:2])
        follow=np.clip((distance-.095)/.16,0.,1.)
        if label=='pickup':
            follow=np.clip((np.linalg.norm(s.hand[:2]-s.center('rice')[:2])-.08)/.16,0.,1.) if cam=='pickup' else 0.
        focus+=follow*(s.hand+[0.,0.,.02]-focus)
    vec=A([.12,-.49,1.])
    if cam in ('rice','rest','poach','boil','bath'):vec=A([.08,-.295,1.])
    if cam=='fishCut':vec=A([-.57,-1.,.93])
    if cam=='blunt':vec=A([-.2,-1.,.75])
    if cam=='returnMilk':vec=A([.14,-1.,.74])
    if cam=='dip':vec=A([.13,-.68,1.])
    if cam=='pickup':vec=A([.27,-.46,1.])
    if cam in ('skinClose','skinLift'):vec=A([-.17,-1.,.74])
    if cam=='wide':vec=A([0.,-1.57,.84])
    if cam in ('pour','wash'):vec=A([.155,-1.,.33])
    if cam=='side':vec=A([-.24,-1.,.53])
    if cam=='rawEgg':vec=A([.18,-.84,.94])
    # A small lateral baseline across each window gives independent parallax.
    vec[0]+=.018*np.sin(frame*.24)
    f=-vec/np.linalg.norm(vec)
    r=np.cross(f,[0.,0.,1.])
    r/=np.linalg.norm(r)
    u=np.cross(r,f)
    focal=1088. if cam!='wide' else 527.
    eye=focus-f*(focal/1152*target[3])
    return dict(eye=eye,basis=A([r,u,f]),fx=focal,fy=focal,cx=576.,cy=324.,camera=cam,thermal_stride=4,sample_offset=2.5)
