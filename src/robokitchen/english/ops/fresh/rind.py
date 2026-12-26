"""Seeded squash, punch and slicer. Contact shapes and visible tool solids coincide."""
from __future__ import annotations
import math
import numpy as np
from . import visual as v


def pulp(stage,prim,r,h):
    """One removable rigid packet of pumpkin strands, seeds and stalk."""
    m=v.Surface()
    rng=np.random.default_rng(762)
    m.lump((0.,0.,-.173*h),(r*.995,r*.995,h*.325),(.817,.231,.016),26,12,
           exponent=.76,jitter=.025)
    for j in range(3):
        a=math.tau*j/3
        m.lump((.514*r*math.cos(a),.514*r*math.sin(a),-.081*h),
               (r*.434,r*.399,h*.398),(.946,.298,.026),18,10,jitter=.16,yaw=a)
    for i in range(62):
        a=math.tau*i/62
        d=r*rng.uniform(.32,.935)
        m.lump((d*math.cos(a),d*math.sin(a),h*rng.uniform(.115,.386)),
               (.0068,.00057,.00072),(.89,.294+.131*math.sin(a)**2,.026),9,5,
               yaw=a+rng.uniform(.55,1.26))
    # Flat ovoid seeds with a narrow cream outer seam, lying in the strands.
    for i in range(26):
        a=2.39996*i
        d=r*(.298+.585*math.sqrt((i+.5)/26))
        x,y=d*math.cos(a),d*math.sin(a)
        z=h*(.271+.072*math.sin(3*a)+.047*rng.random())
        heading=a+rng.uniform(.96,1.92)
        m.lump((x,y,z),(.00543,.00318,.00111),(.848,.579,.225),13,6,yaw=heading)
        m.lump((x,y,z+.00072),(.00489,.00268,.00074),(.979,.809,.484),13,6,yaw=heading)
    m.lump((0.,0.,.159*h),(.007,.007,.329*h),(.132,.108,.026),13,8,
           exponent=.58,jitter=.103)
    for i in range(7):
        a=math.tau*i/7
        m.lump((.0057*math.cos(a),.0057*math.sin(a),.281*h),
               (.0016,.0017,.213*h),(.191,.149,.047),10,6,exponent=.58)
    m.emit(stage,prim,'Strands')


def cutter(stage,node,tool):
    """The physical loop lands on the inner packet only. Reuse across both peppers."""
    from .peninsula import circle_wall,brick,upright
    from ..shape import material
    from pxr import UsdGeom
    ri,n,ro,theta=tool.shape
    squash=tool.lot=='squash0'
    alloy=(.484,.514,.533)
    handle=(.263,.095,.025) if squash else (.027,.152,.179)
    finish=None if squash else 'rubber'
    if tool.mode=='scoop':
        radius=.69*ri
        circle_wall(stage,node,radius,.0,.019,alloy,.0028,20)
        # A flared backing cap sits above the working edge. It never touches
        # the flesh at the initial 0 mm engagement.
        upright(stage,node,'Back',[(radius+.0005,.017),(radius+.0013,.019),
                    (radius*.88,.023),(radius*.61,.026),(.006,.029)],alloy,'alloy')
        upright(stage,node,'Neck',[(.006,.026),(.006,.035),(.009,.038)],alloy,'alloy')
        brick(stage,node,'Grip',(0.,0.,.045),(.078,.022,.017),.0105,handle,finish)
        for i,s in enumerate((-1,1)):
            v.rect(stage,node,'Stud'+str(i),(s*.024,0.,.0535),(.0023,.00072),alloy,False)
        return
    # Open annular slicer with independent radial knife edges and side handles.
    circle_wall(stage,node,ro+.003,.015,.024,alloy,.004,32)
    for i in range(n):
        a=theta+(i+.5)*math.tau/n
        r=(ri+ro)/2
        name='Edge'+str(i)
        v.rect(stage,node,name,(r*math.cos(a),r*math.sin(a),.010),
               (ro-ri+.008,.00274,.02),alloy,yaw=a)
        material(stage,UsdGeom.Cube(node.GetChild(name)),'HonedSteel',alloy,.267,.821)
    for i,s in enumerate((-1,1)):
        brick(stage,node,'Mount'+str(i),(s*(ro+.006),0.,.020),(.013,.012,.008),.003,alloy,'alloy')
        brick(stage,node,'Grip'+str(i),(s*(ro+.015),0.,.025),(.019,.081,.016),.009,handle,finish)
        for j in (-1,1):
            v.rect(stage,node,'Stud%d%d'%(i,j+1),(s*(ro+.015),j*.024,.033),(.002,.00076),alloy,False)
