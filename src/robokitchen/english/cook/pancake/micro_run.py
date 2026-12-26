"""Assisted 05C5 appliance-stage diagnosis. Never act on chocolate bodies."""
from math import ceil,cos,pi,sin
import numpy as np
from .micro_site import BOWL,OPEN,load_route
from .microwave import STIR,PARK
from . import raw


def _drive(t,index,target,seconds):
    from pxr import Usd
    attr=t.plan.drives[index]
    start=float(attr.Get())
    n=ceil(20.*seconds)
    for j in range(1,n+1):
        x=j/n
        value=start+(target-start)*x*x*(3.-2.*x)
        with Usd.EditContext(t.k.stage,t.k.stage.GetSessionLayer()):
            attr.Set(float(value))
        t.tick('door' if index==0 else 'power_dial')


def _door(t,opened):
    _drive(t,1,0.,.55)
    t.until('microwave_off',lambda:abs(t.row['micro']['dial_deg'])<1.,3.)
    _drive(t,0,OPEN if opened else 0.,1.48)
    t.until('door_settle',lambda:abs(t.row['micro']['door_deg']-(OPEN if opened else 0.))<.6,3.)
    t.wait(.30,'door_still')


def _carrier(t,name,mass,radius):
    from ..plans.oven import TrayGrip
    g=TrayGrip(t,name,mass,radius)
    if name==STIR:
        g.offset=np.array([[-.009,-.009,0.],[.009,.009,0.],[.004,-.004,.106],[-.004,.004,.106]])
    else:
        g.offset[:,2]=.031
    p,r=t.k.read(name)
    g.last=p+g.offset@r.T
    t.plan.carrier=g
    return g


def _transport(t,path,insert):
    c=_carrier(t,BOWL,.405,.076)
    c.move(t,path,'micro_load' if insert else 'micro_unload')
    t.plan.carrier=None
    t.wait(.75,'support_check')


def _stir(t):
    c=_carrier(t,STIR,.055,.011)
    start=t.pos(STIR)
    home=t.pos(BOWL)
    q=home+[.022,0.,.021]
    path=[np.r_[start[:2],1.102],np.r_[q[:2],1.102],q]
    c.move(t,path,'paddle_insert')
    for turn in range(6):
        for j in range(34):
            a=(j+1.)/34.*2*pi
            c.goal=home+[.022*cos(a),.022*sin(a),.018+.003*cos(2*a)]
            t.tick('paddle_contact',c)
        if t.plan.micro.seconds==0. and turn>=1:
            break
    t.capture('stir%02d'%t.plan.micro.stirs,'prep')
    c.move(t,[*reversed(path[:-1]),PARK],'paddle_remove')
    t.plan.carrier=None
    t.wait(.60,'release_paddle')


def run(t,pulses):
    t.target=None
    t.wait(1.,'start')
    home=t.pos(BOWL)
    route=load_route(home)
    _door(t,True)
    t.capture('aperture','micro')
    for j in range(pulses):
        _transport(t,route,True)
        t.capture('loaded%02d'%j,'micro')
        if t.row['micro']['loaded_count']!=15 or not t.row['micro']['bowl_seated']:
            return 'missing tray support or incomplete load'
        _door(t,False)
        if not t.row['micro']['interlocked']:
            return 'door/generator lockout'
        _drive(t,1,raw.MICRO_DIAL if raw.enabled() else 60.,.55)
        t.wait(29.3,'volume_heating')
        _drive(t,1,0.,.55)
        t.wait(.55,'off')
        if t.row['micro']['fault_latched'] or t.plan.micro.seconds<28.:
            return 'microwave pulse interrupted'
        _door(t,True)
        t.capture('heated%02d'%j,'micro')
        _transport(t,[*reversed(route[:-1]),home],False)
        _stir(t)
        if t.plan.micro.stirs!=j+1:
            return 'insufficient measured stirring motion in contact'
    _door(t,False)
    t.capture('chocolate_end','prep')
    return None
