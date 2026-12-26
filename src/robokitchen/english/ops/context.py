"""Out-of-band still from the final simulation state. Never advances time."""
import math
import numpy as np

def sample(k,items):
    obs={}
    for item in items:
        body=item['body']
        p,R=k.read(body)
        obs[body]=[p.tolist(),R.tolist()]
    return obs

def report(items,rows):
    def angle(R):
        return math.degrees(math.acos(float(np.clip((np.trace(R)-1.)/2.,-1.,1.))))
    for item in items:
        name=item['body']
        xyz,rotation=map(np.asarray,zip(*(r['room_pose'][name] for r in rows)))
        if not (np.isfinite(xyz).all() and np.isfinite(rotation).all()):
            raise ValueError('nonfinite room pose '+name)
        displacement=np.linalg.norm(xyz-item['at'],axis=1)
        excursion=np.linalg.norm(xyz[-21:]-xyz[-1],axis=1)
        da=max(angle(R@rotation[-1].T) for R in rotation[-21:])
        item.update(final_m=xyz[-1].tolist(),final_rotation=rotation[-1].tolist(),
                    displacement_mm=1000*displacement[-1],peak_displacement_mm=1000*displacement.max(),
                    excursion_last_s_mm=1000*excursion.max(),rotation_last_s_deg=da,
                    tip_deg=math.degrees(math.acos(float(np.clip(rotation[-1,2,2],-1.,1.)))),
                    contact_ticks=sum(any(name in k.split('/') for k in r['contacts_Ns']) for r in rows),
                    stable_final=bool(len(rows)>=21 and excursion.max()<.002 and da<2),
                    within_home=bool(displacement.max()<.01 and angle(rotation[-1])<5.))

def camera(t):
    # Station-specific views face into the kitchen instead of the wall behind it.
    if getattr(t.action,'base',None) is not None and 'fresh' in type(t.action).__module__:
        p=np.array(t.action.base)+[0.,.0,.092]
        return p,[.18,-.98,.981],79.
    specific={
      '06E':([-.458,-1.60,.987],[1.06,.02,.84],77.),
      '09E':([-1.129,.146,.986],[.05,-.935,.731],82.),
      '02M':([-.987,-1.91,.905],[1.06,.055,.82],81.),
      '01M':([1.062,.212,.92],[-.03,-1.05,.78],76.),
      '08E':([.924,-1.47,.893],[-1.05,.162,.78],84.)}
    if t.key in specific:return specific[t.key]
    p,d,fov=t.action.view(t)
    d=np.asarray(d,dtype=float)
    d*=max(1.,1.27/max(np.linalg.norm(d),1e-8))
    return p,d,max(fov,79.)


def stations(p,delta,fov,items):
    """Include the work station and back counter from opposite oblique views.

    Positions are chosen from the authored workspace and actual final room
    objects. This inspection lens never replaces the primary sensor.
    """
    p=np.asarray(p,dtype=float)
    yield p,p+delta,float(fov)
    if not items:return
    props=np.array([item.get("final_m",item["at"]) for item in items],dtype=float)
    props[:,2]+=.074
    origin=p.copy()
    origin[2]=max(p[2],.73)
    to=np.median(props,axis=0)-origin
    to[2]=0.
    if np.linalg.norm(to)<.5:to=-np.r_[np.asarray(delta)[:2],0.]
    if np.linalg.norm(to)<1e-5:to=np.array([0.,1.,0.])
    forward=to/np.linalg.norm(to)
    cross=np.array([forward[1],-forward[0],0.])
    far=np.clip(np.median((props-origin)@forward),.45,3.30)
    for a in (1.,-1.):
        eye=origin-.97*forward+a*.42*cross
        eye[2]=2.16
        target=origin+min(.79,.33*far)*forward-.085*a*cross
        target[2]=.936
        yield target,eye,95.
    for a in (1.,-1.):
        target=origin+forward*min(1.28,.49*far)
        target[2]=.915
        eye=target+cross*1.48*a-forward*.21
        eye[2]=2.23
        yield target,eye,100.

def capture(t,p,eye,fov):
    k=t.k
    k.eye=eye.copy()
    v=p-k.eye
    k.yaw=math.atan2(v[0],v[1]);k.pitch=math.atan2(v[2],np.linalg.norm(v[:2]))
    k.fov=float(fov)
    clock=k.t
    for _ in range(5):rgba=k.rgb_frame(wait=True)
    if k.t!=clock or rgba is None:raise RuntimeError('room view did not render at final time')
    seg=t.rec.sensors[0].get_data()
    mask=seg['data'].squeeze()
    if mask.shape!=rgba.shape[:2]:raise RuntimeError('room segmentation dimensions')
    ids,counts=np.unique(mask,return_counts=True)
    labels={int(i):v for i,v in seg['info']['idToLabels'].items()}
    px={}
    for i,c in zip(ids,counts):
        v=labels.get(int(i))
        if isinstance(v,str) and v.startswith('/World/'):
            n=v.split('/')[2]
            if n.startswith('ENRoom') or n in t.action.names:px[n]=px.get(n,0)+int(c)
    info=dict(file='room.jpg',time_s=t.last['time_s'],sim_s=k.t,eye_m=k.eye.tolist(),target_m=p.tolist(),
                fov_deg=k.fov,visible_pixel_counts=px,near_black=bool(np.mean(rgba[:,:,:3])<4),
                role='unscored final state context only')
    return info,rgba

def coverage(info,count):
    # Prefer several identifiable subjects over either a wall of cabinetry
    # or a closeup cropped within the work zone. Evidence remains unedited.
    props=[v for n,v in info['visible_pixel_counts'].items() if n.startswith('ENRoom')]
    subjects=[v for n,v in info['visible_pixel_counts'].items() if not n.startswith('ENRoom')]
    spatial=sum(min(1.,v/220) for v in props)
    detail=sum(min(1.,v/250.) for v in subjects)
    px=sum(subjects)
    enough=sum(v>=55 for v in subjects)>=min(3,count) and px>=4000
    composition=min(5.,detail)+min(3.,px/10000)+min(5.,spatial)
    score=(-100 if info['near_black'] else 0)+composition+10*enough+10*(spatial>=.5)
    return score,enough and spatial>=2.5 and not info['near_black']

def still(t):
    import cv2
    best=-float('inf')
    attempts=[]
    for p,eye,fov in stations(*camera(t),t.room['items']):
        info,rgba=capture(t,p,eye,fov)
        score,framed=coverage(info,len(t.action.names))
        attempts.append(dict(eye_m=info['eye_m'],target_m=info['target_m'],fov_deg=info['fov_deg'],
                             counts=info['visible_pixel_counts'],near_black=info['near_black']))
        if score>best:
            best=score
            chosen=info
            image=cv2.cvtColor(rgba,cv2.COLOR_RGBA2BGR)
        if framed:break
    if not cv2.imwrite(str(t.path/'room.jpg'),image,[cv2.IMWRITE_JPEG_QUALITY,96]):
        raise OSError('context write failed')
    chosen.update(context_revision='workbench-wide-v2',inspection_views=attempts)
    return chosen
