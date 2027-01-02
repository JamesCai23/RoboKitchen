"""Vessel-local fired glazes, raised rim badges and fill profiles in metres."""
import numpy as np
from .design import LOTS,HEIGHT

# No vessel numbers, targets, dosages or workflow annotations.
LABELS=dict(Flour='FLOUR',Milk='MILK',Salt='SALT',BatchOil='OIL',FryingOil='OIL')
GLAZE=dict(Flour='stone',Milk='delft',Salt='jade',BatchOil='amber',FryingOil='amber')
PIGMENTS=dict(stone=(.41,.226,.135),delft=(.045,.164,.31),jade=(.077,.29,.208),
              amber=(.54,.265,.045),enamel=(.95,.88,.70),ink=(.006,.012,.017),
              milk=(.91,.949,.927),powder=(.869,.748,.545),brine=(.989,.984,.942))
# Condensed block strokes. Coordinates in units of 1/10 of a cap height.
GLYPH={
 'F':(((0,0),(0,10),(6,10)),((0,5.5),(5,5.5))),
 'L':(((0,10),(0,0),(6,0)),),
 'O':(((0,2),(0,8),(1.6,10),(4.4,10),(6,8),(6,2),(4.4,0),(1.6,0),(0,2)),),
 'U':(((0,10),(0,2),(1.6,0),(4.4,0),(6,2),(6,10)),),
 'R':(((0,0),(0,10),(4.5,10),(6,8.5),(6,6.5),(4.5,5),(0,5)),((2,5),(6,0))),
 'M':(((0,0),(0,10),(3,4.7),(6,10),(6,0)),),
 'I':(((3,0),(3,10)),((.7,0),(5.3,0)),((.7,10),(5.3,10))),
 'K':(((0,0),(0,10)),((0,4),(6,10)),((1.8,5.8),(6,0))),
 'S':(((6,9),(4.5,10),(1.4,10),(0,8.6),(0,6.7),(1.2,5.6),(4.8,4.4),(6,3.3),(6,1.4),(4.6,0),(1.5,0),(0,1)),),
 'A':(((0,0),(2.5,10),(3.5,10),(6,0)),((1,3.4),(5,3.4))),
 'T':(((0,10),(6,10)),((3,10),(3,0))),
}
RIGHT=np.array([-1.,0,0])
UP=np.array([0.,-.76,np.sqrt(1-.76**2)])
FRONT=np.cross(RIGHT,UP)
UNIT=.00168
ADVANCE=9.8
DEPTH=.0018
BADGE_H=.026

def tag(name):
    word=LABELS[name]
    r=LOTS[name][2]
    w=(len(word)*ADVANCE-3.8)*UNIT+.011
    # The heel overlaps the outside of the rim by 0.6 mm. It never spans
    # the aperture. The ordinary positive-Y grip is on the opposite side.
    base=np.array([0.,-r-.0012,HEIGHT[name]+.0008])
    center=base+UP*(BADGE_H*.5)-FRONT*(DEPTH*.5)
    corners=np.array([center+RIGHT*v+UP*u+FRONT*d for d in (-DEPTH*.5,DEPTH*.5)
                      for v,u in ((-w*.5,-BADGE_H*.5),(w*.5,-BADGE_H*.5),(w*.5,BADGE_H*.5),(-w*.5,BADGE_H*.5))])
    vertices=[]
    faces=[]
    def face(v):
        n=len(vertices)
        vertices.extend(v)
        faces.append(tuple(range(n,n+len(v))))
    for number,char in enumerate(word):
        offset=np.array([(number-(len(word)-1)/2)*ADVANCE-3,-5.])
        for chain in GLYPH[char]:
            q=np.array(chain)+offset
            for a,b in zip(q,q[1:]):
                u=(b-a)/np.linalg.norm(b-a)
                v=np.array([-u[1],u[0]])*.888
                face([a-v,b-v,b+v,a+v])
            for a in q:
                t=np.arange(10)*np.pi/5
                face(a+.888*np.c_[np.cos(t),np.sin(t)])
    xy=np.asarray(vertices)*UNIT
    ink=center+FRONT*(DEPTH*.5+.00017)+xy[:,0,None]*RIGHT+xy[:,1,None]*UP
    return center,(w,BADGE_H,DEPTH),corners,ink,faces

def mount(k,b,name):
    c,size,corners,ink,faces=tag(name)
    k.mesh(b.path+'/PorcelainTab',corners,[(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),
           (2,3,7,6),(3,0,4,7)],'enamel')
    k.mesh(b.path+'/UnderGlaze',ink,faces,'ink')

RINGS=20
ANGLES=80
def profile(name,g):
    """Volume-matched dry mound or liquid meniscus inside the flared foot."""
    issued,rho,r=LOTS[name]
    V=g/rho*1e-6
    # At z=.004 the inner floor has radius .88r. The linear foot flares
    # to r by z=.008. Invert its cumulative volume for shallow fills.
    cap=lambda a:np.pi*r*r*(.88**2*a+.88*30*a*a+300*a*a*a)
    if V>=cap(.004):
        level=.008+(V-cap(.004))/(np.pi*r*r)
    else:
        lo,hi=0.,.004
        for _ in range(24):
            mid=(lo+hi)*.5
            if cap(mid)<V:lo=mid
            else:hi=mid
        level=.004+lo
    th=np.arange(ANGLES)*2*np.pi/ANGLES
    u=np.linspace(.00005,1,RINGS)[:,None]
    x=u*np.cos(th); y=u*np.sin(th)
    if name in ('Flour','Salt'):
        amplitude=min(.008 if name=='Flour' else .0016,(level-.004)*.66)
        shape=1.25*(1-u*u)**2+.095*(1-u**3)*np.sin(11*x+4*y)*np.cos(13*y-8*x)
        shape+=.029*np.sin(49*x-31*y)*np.sin(43*y+16*x)
    else:
        amplitude=min(.0011,(level-.004)*.35)
        shape=np.broadcast_to(np.exp(-18*(1-u)),x.shape)
    shape=shape-np.sum(shape*u)/(u.sum()*ANGLES)
    z=level+amplitude*shape
    rr=r*np.clip(.88+30*(z-.004),.88,1.)-.00009
    return np.stack([x*rr,y*rr,z],axis=-1)
