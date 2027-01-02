from .surfaces import *
def camera(phase,tick=0,local_s=0.):
    pos,span,dy=W,.49,.53
    if phase=='reset':pos=np.array([-.802,.147,.963]);span=1.54;dy=.91
    if phase=='bowl':pos=RAW+[.12,0,.081];span=.77
    # Keep the initial kitchen overview. Then inspect the two measured
    # cups from the aisle, before either cup moves. No camera-space marks.
    if phase=='reset' and tick>=4:
        pos=(CUPS[0]+CUPS[1])*.5+[0,-.012,.029];span=.288;dy=1.36
    if phase in LIQ[:2]:
        u=ease(local_s/.92)-ease((local_s-1.88)/.9)
        src=CUPS[LIQ.index(phase)]
        pos=(1-u)*(src+[0,-.012,.029])+u*(MIX+[.032,0,.115])+[0,0,.105*sin(u*pi)]
        span=.260+.220*u;dy=1.38-.35*u
    if phase=='dust':pos=MIX+[0,0,.046];span=.394;dy=.27
    if phase.startswith('drain'):pos=PAPER+[.028,0,.061];span=.54
    if phase=='remove':pos=W+[.081,0,.119];span=.693
    if phase=='cut':pos=BOARD+[-.014,0,.034];span=.44
    if phase=='whisk' or phase in LIQ[3:]:pos=JUG+[0,0,.061];span=.379
    if phase in ('oil','load','pour','return','early','vegetables'):pos=W+[0,0,.089];span=.581
    if phase in ('boiling','reduce','turn','glaze','fry') or phase.startswith(('stir','soften')):
        pos=W+[0,0,.048];span=.415;dy=.41
    if phase=='fry1':pos=W+[0,0,.024];span=.337;dy=.63
    if phase in ('load1','load'):
        # Follow the tong path from the coating bowl. Keep the landing
        # and the oil in view together as the jaws withdraw.
        travel=ease((local_s-.475)/1.4)
        lift=ease(local_s/.55)-ease((local_s-1.85)/.55)
        pos=(1-travel)*MIX+travel*W+[0,-first_carry_offset(local_s/2.5),.088+.142*lift]
        span=.68;dy=1.46
    if phase=='turn1':
        close=ease(local_s/3.)
        pos=W+[0,0,.088-.064*close]
        span=.68-.343*close;dy=1.46-.83*close
    if phase in ('drain1','drain','return','early'):
        # Follow the physical fork, including its excursion in front
        # of the pier. Approach from the aisle on the cargo's side.
        from .fork import paper_path
        source,end=(PAPER,W) if phase in ('return','early') else (W,PAPER)
        xy,_=paper_path(source,end,local_s)
        lift=ease((local_s-.75)/.45)-ease((local_s-3.25)/.4)
        base=source[2]+(end[2]-source[2])*ease((local_s-1.61)/1.26)
        pos=np.r_[xy,base+.063+(1.173-base-.063)*lift]
        span=.61;dy=1.20
    if phase=='vegetables':
        t=local_s/3.15
        u=ease((t-.30)/.45)
        h=ease(t/.22)-ease((t-.75)/.17)
        y=.322*(ease((t-.105)/.19)-ease((t-.53)/.21))
        pos=(1-u)*BOARD+u*W+[0,-y,.075+.168*h]
        span=.649;dy=1.37
    if phase in ('oil','pour'):
        origin=CUPS[2] if phase=='oil' else JUG
        u=min(local_s/.92,1.-(local_s-1.88)/.9)
        k=ease(u)
        y=cup_offset(2 if phase=='oil' else 8,u)
        pos=(1-k)*origin+k*(W+[.045,0,.075])+[0,-y,.072+.118*sin(k*pi)]
        span=.641;dy=1.31
    if phase.startswith('noodles'):pos=BOWL[1]+[.12,0,.061];span=1.02
    if phase=='crackers':pos=DISH+[.027,0,.045];span=.529
    if phase.startswith('service'):pos=BOWL[0]+[.128,0,.118];span=.591;dy=.67
    if phase=='garnish':pos=BOWL[0]+[.135,0,.091];span=.7
    if phase=='release':pos=DISH+[-.015,.137,.068];span=.879;dy=.60
    if phase=='lift':pos=BOWL[0]+[0,0,.108];span=.389;dy=1.41
    # The overhead cabinets begin above 1.438 m. Enter below or in front.
    look=unit(np.array([.057,-dy,1.]))
    arc=np.deg2rad(1.4)*np.sin(tick/140.)
    look=rotation(arc)@look
    eye=pos+span*1.02*look
    right=unit(np.cross(-look,[0,0,1]))
    basis=np.array([right,np.cross(look,right),look])
    return eye,basis,36*1.02
@lru_cache(None)
def kernels():
    lib=ct.CDLL(str(library()))
    lib.project_to_sensor.argtypes=[ct.c_int]*2+[ct.c_void_p]*6
    lib.unit_normal.argtypes=[ct.c_int]*2+[ct.c_void_p]*4
    lib.project_to_sensor.restype=lib.unit_normal.restype=None
    return lib
def normals(v,f):
    result=np.empty_like(v);bounds=np.empty((2,3),'f')
    kernels().unit_normal(len(v),len(f),*[a.ctypes.data for a in (v,f,result,bounds)])
    return result,bounds
def raster(groups,pose):
    eye,basis,f=pose
    cal=np.r_[eye,basis.ravel(),f].astype(np.float64)
    layers=np.zeros((162,288,4),'f')
    fn=kernels().project_to_sensor
    for name,(v,tri,c,T,ids) in groups.items():
        if name in ('steam','glass','bubble'):continue
        fn(len(v),len(tri),*[a.ctypes.data for a in (v,tri,T,ids,cal,layers)])
    return layers
def project(s,groups,pose,depth=None,layers=None):
    if layers is None:layers=raster(groups,pose)
    known=layers[:,:,0]>0
    if depth is not None:
        sample=depth if depth.shape==(162,288) else depth[2::4,2::4]
        residual=abs(layers[:,:,0]-sample)
        ok=known&np.isfinite(sample)&(residual<.0025+.002*layers[:,:,0])
    else:ok=known
    ids=np.where(ok,layers[:,:,2],0).astype('uint16')
    temp=np.where(ok,np.rint((layers[:,:,1]+273.15)*100),0).astype('uint16')
    return layers,ids,temp
