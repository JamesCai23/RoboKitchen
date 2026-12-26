"""Force-driven motions and geometries shared by the service tasks."""
import math
import numpy as np
from scipy.spatial.transform import Rotation
from .shape import body,solid
from . import finishes as f
from .common import hit

IVORY=(.791,.741,.632)
TEAL=(.042,.154,.145)
BLUE=(.033,.112,.192)
RUST=(.52,.158,.049)
STEEL=(.403,.447,.469)
OAK=(.34,.117,.039)
def move(t,tag,p,d=None,R=None):
    if R is None:R=np.eye(3)
    if d is None:d=max(.36,1.55*math.dist(t.grip.p,p)/.51)
    t.move(tag,p,d,R)
def grip(t,n,m,dx,dy,dz=0.,kp=1050.,kd=56.,cap=None):
    return t.grasp(n,m,[[a*dx,b*dy,dz] for a in (-1,1) for b in (-1,1)],cap or max(.45,30*m),kp,kd)
def carry(t,n,m,p,high,dx,dy,dz=0.,tag='carry',R=None,via=()):
    g=grip(t,n,m,dx,dy,dz)
    move(t,'raise_'+tag,(*g.p[:2],high))
    for x,y in via:move(t,tag,(x,y,high))
    move(t,tag,(*p[:2],high),R=R)
    move(t,'place_'+tag,p,R=R)
    t.tick('release',4);t.grip=None;t.tick('settle',7)
def disk(s,n,p,m,r,h,c):
    root=body(s,n,p,m)
    solid(s,root,'core',(0,0,h/2),(r,h),None)
    f.lathe(s,root,'Face',0,0,[(r-.002,0),(r,.001),(r,h-.001),(r-.001,h)],c)
    return root
def bowl(s,n,p,m,r,h,c,wall=.003,glass=False):
    root=body(s,n,p,m)
    solid(s,root,'sole',(0,0,.003),(r+wall,.006),None)
    for i in range(24):
        a=math.pi*i/12
        solid(s,root,'wall%d'%i,((r+wall/2)*math.cos(a),(r+wall/2)*math.sin(a),.5*(h+.006)),(wall,(2*r+wall)*.132,h-.006),None,a)
    skin=f.lathe(s,root,'shell',0,0,[(r-.005,0),(r+wall*.7,.002),(r+wall,.006),(r+wall,h-.001),(r+wall/2,h),(r,h-.001),(r,.009),(r-.004,.006)],c,'glaze' if not glass else None)
    if glass:skin.CreateDisplayOpacityAttr([.27])
    return root
def contact(row,n):
    return sum(v for k,v in row['contacts_Ns'].items() if n in k.split('/'))
def tilt(r,n):
    return math.degrees(math.acos(np.clip(r['rot'][n][2][2],-1,1)))
def focus(t,default):
    n=t.last.get('held')
    return np.asarray(t.last['xyz_m'].get(n,default))
def tap(t,n,val,ticks=15):
    t.command(n,val);t.tick('valve',ticks)
    if val==0:t.release()
def gate(rows,phases):
    i=0
    for row in rows:
        if phases[i](row):
            i+=1
            if i==len(phases):return True
    return False
def box(s,n,p,m,x,y,h,color):
    root=body(s,n,p,m)
    solid(s,root,'base',(0,0,.002),(x,y,.004),None)
    f.bevel(s,root,'mat',(0,0,.002),(x,y,.004),.007,.001,color,'glaze')
    for i in [-1,1]:
        solid(s,root,'side%d'%(i+1),(i*(x/2-.002),0,h/2),(.004,y,h),color)
        solid(s,root,'end%d'%(i+1),(0,i*(y/2-.002),h/2),(x-.008,.004,h),color)
    return root
