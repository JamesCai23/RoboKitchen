"""Perforated enamel colander with a rolled rim and actual drain openings."""
import math
import numpy as np
from .shape import mesh,material
from . import finishes as f

def shell(stage,node,finish):
    stage.RemovePrim(node.GetPath().AppendChild('shell'))
    f.lathe(stage,node,'Foot',0,0,[(.101,0),(.111,0),(.115,.0008),(.117,.003),(.117,.010),(.114,.010),(.114,.007),(.109,.006),(.001,.006),(.001,0),(.101,0)],finish,caps=False)
    f.lathe(stage,node,'Hem',0,0,[(.117,.060),(.118,.062),(.118,.064),(.117,.0659),(.115,.066),(.113,.065),(.114,.062),(.114,.060),(.117,.060)],finish,caps=False)
    f.lathe(stage,node,'Stripe',0,0,[(.11802,.0625),(.11802,.0632)],(.87,.75,.53),caps=False)
    # Fully open elliptical perforations join the inner and outer skins.
    # Adjacent cell boundaries agree to numerical precision.
    verts=[];faces=[]
    def arc(face,angle,z,r):
        for u,v in face:verts.append((r*math.cos(angle+u),r*math.sin(angle+u),z+v))
    N=44
    a=math.pi/N
    xy=np.arange(24)*(math.tau/24)+math.pi/4
    u,v=np.cos(xy),np.sin(xy)
    d=np.maximum(abs(u),abs(v))
    cuff=list(zip(a*u/d,.005*v/d))
    edge=list(zip(.037*u,.00241*v))
    for layer in range(5):
        for j in range(N):
            first=len(verts);n=len(xy)
            angle=2*a*j;z=.015+layer*.010
            for rim,r in ((cuff,.117),(edge,.117),(edge,.114),(cuff,.114)):arc(rim,angle,z,r)
            for k in range(3):
                for i in range(n):
                    l=first+n*k+i;h=first+n*k+(i+1)%n
                    faces.append((l,h,h+n,l+n))
    obj=mesh(stage,node,'DrainPorts',verts,faces,[finish]*len(verts))
    material(stage,obj,'SeafoamEnamel',finish,.281,.018)

def debris(s,node,i):
    # Match the compacted wet volume carried by this rigid proxy. Variable
    # surface roughness, with a flattened resting side on the actual screen.
    c=np.array([[.224,.126,.049],[.316,.154,.05],[.247,.172,.086]][i])
    q=f.circle(19)
    rng=np.random.default_rng(i+237)
    rings=[]
    for w,h in [(.72,-.0055),(.994,-.003),(.90,.0012),(.71,.0032),(.18,.0052)]:
        rad=rng.uniform(.78,1.08,(len(q),1))
        z=h+(.00024*rng.uniform(-1.,1.,len(q)) if h>-.0055 else np.zeros(len(q)))
        rings.append(np.column_stack([w*q*rad*[.0079,.0074],z]))
    f.skin(s,node,'Pulp',rings,appearance=None,colours=(c*rng.uniform(.72,1.28,(95,1))).tolist())
