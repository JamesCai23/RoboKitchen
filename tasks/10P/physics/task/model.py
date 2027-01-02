"""Coupled payload dynamics and workspace in SI. Gravity acts on every movable part."""
import numpy as np, mujoco as mj
from .produce import A,Rotation,make

DT=1/480
BASE=.915
BOARD=.935
TRAY=.056
PAN=.949
SHELF=[.8105,.5325]
MARK=[A([3.043,-3.046,z]) for z in SHELF]
PAD=[A([x,-2.809,PAN]) for x in (1.129,1.46)]
TARE=[.137,.153]
LID=[A([.197,y,BASE]) for y in [-2.787,-3.088]]
PARK=[A([.724,-3.166,BOARD]),A([.523,-3.162,BOARD])]
CUT=[A([.72,-2.991,BOARD]), A([.52,-2.988,BOARD])]
WAIT=[A([.718,-2.708,BOARD]),A([.718,-2.803,BOARD]),A([.47,-2.74,BOARD]),A([.573,-2.74,BOARD])]
TOOL=['comb','punch']
DRAIN=[A([.414,-3.17,BOARD]),A([.424,-3.054,BOARD])]
HOTIP=A([.351,-1.012,1.14])

def fmt(a):return ' '.join(str(float(x)) for x in a)
def box(p,whd,name=''):
    lab=' name="'+name+'"' if name else ''
    return f'<geom{lab} type="box" size="{fmt(A(whd)*.5)}" pos="{fmt(p)}"/>'
def body(name,p,m,g,axis=None):
    moving=''.join(f'<joint name="{name}{i}" type="slide" axis="{fmt(e)}"/>' for i,e in enumerate(np.eye(3)))
    if axis is not None and np.linalg.norm(axis)>1e-6:
        moving+=f'<joint name="{name}r" type="hinge" axis="{fmt(axis/np.linalg.norm(axis))}" damping=".00032" frictionloss=".000026" />'
    I=m*(.000122 if name[0]=='C' else .00058)
    return f'<body name="{name}" pos="{fmt(p)}">{moving}<inertial pos="0 0 0" mass="{m}" diaginertia="{I} {I} {I}"/>{g}</body>'

class Kitchen:
 def __init__(self,groups):
    self.groups=groups
    self.food=sum(groups,[])
    self.names=[a['name'] for a in self.food]
    self.obj={a['name']:a for a in self.food}
    self.upright=[]
    self.rest=[]
    # Geometry of kitchen_10 Quartz, basin, shelf inserts and their lips
    w=box([.86,-2.969,.898],[1.72,.662,.034],'quartz')+box([.3215,-2.0075,.898],[.643,1.261,.034],'return')
    w+=box([.62,-2.95,.925],[.49,.58,.020],'board')+box([.386,-1.012,.708],[.39,.73,.012],'basin')
    w+=box([.351,-1.012,1.181],[.032,.032,.082],'spout')
    w+=box([.917,-2.979,.925],[.06,.298,.018],'turner')
    for i,y in enumerate([-3.225,-2.878]):
        w+=box([3.077,y,.932],[.607,.047,1.77],'wall'+str(i))
    w+=box([3.356,-3.054,.932],[.048,.3,1.77])
    for i,z in enumerate([.5285,.8065,1.0865]):
        w+=box([3.089,-3.054,z-.0075],[.435,.293,.015],'shelf'+str(i))
        w+=box([2.867,-3.054,z-.0075],[.012,.293,.021])
        if i<2:w+=box([3.074,-3.046,z+.002],[.39,.281,.004],'liner'+str(1-i))
    for i,s in enumerate(PAD):
        w+=f'<body name="pan{i}" pos="{fmt(s)}"><joint name="sensor{i}" type="slide" axis="0 0 1" stiffness="3400" damping="34"/><inertial mass=".185" pos="0 0 -.004" diaginertia=".001 .001 .001"/>'+box([0,0,-.004],[.272,.216,.008]).replace('<geom','<geom contype="0" conaffinity="0"')+'</body>'
        g=box([0,0,.002],[.25,.202,.004])+box([-.031,0,.028],[.004,.194,.048])
        for sign in [-1,1]:
            g+=box([sign*.123,0,.03],[.004,.202,.052])
            g+=box([0,sign*.099,.03],[.242,.004,.052])
        w+=body('box'+str(i),[s[0],-3.137,BASE],TARE[i],g)
        w+=body('lid'+str(i),LID[i],.093,box([0,0,.004],[.256,.208,.008]))
    for i,p in enumerate(PARK):
        # custom sharp tool contact below the bridge. The end feet stop on the board.
        span=[.076,.046][i]
        g=''.join(box([d*span,0,.002],[.004,.022,.004]) for d in [-1,1])
        w+=body(TOOL[i],p,.361,g)
    assets=''
    eq=''
    self.locks=[]
    self.starts=[]
    self.bonds=[]
    for l,G in enumerate(groups):
        off=-min((a['cloud'][:,2].min()+a['offset'][2]) for a in G)
        b=A([2.994 if l<2 else 3.151,[-3.125,-3.022,-3.106,-2.999][l],SHELF[0]+off+.00005])
        self.starts.append(b)
        self.rest.append(off)
        bonds=[]
        for k,a in enumerate(G):
            n=a['name']
            p=b+a['offset']
            hull=a['cloud']
            assets+=f'<mesh name="{n}" vertex="{fmt(hull.ravel())}"/>'
            w+=body(n,p,a['mass'],f'<geom type="mesh" mesh="{n}" friction=".64 .003 .0001"/>',a['axis'])
            self.upright.append(p)
            if k:
                # Three translational cohesive constraints per material interface
                prev=G[k-1]['name']
                for i in range(3):
                    eq+=f'<joint name="b{n}{i}" joint1="{n}{i}" joint2="{prev}{i}" polycoef="0 1 0 0 0" solref=".009 1" solimp=".999 .999 .001"/>'
                bonds.append(n)
            if n[0]!='K':
                eq+=f'<joint name="lock{n}" joint1="{n}r" solref=".009 1" solimp=".999 .999 .001"/>'
                self.locks.append(n)
        self.bonds.append(bonds)
    xml=f"""<mujoco><compiler angle="radian" inertiafromgeom="false"/>
    <option timestep="{DT}" gravity="0 0 -9.81" integrator="implicitfast" cone="pyramidal" solver="Newton" jacobian="sparse" iterations="30" tolerance="1e-9" impratio="2"><flag autoreset="disable"/></option>
    <default><geom solref=".013 1" solimp=".966 .989 .0005" friction=".73 .002 .0001" condim="3"/></default>
    <asset>{assets}</asset><worldbody>{w}</worldbody><equality>{eq}</equality></mujoco>"""
    self.m=m=mj.MjModel.from_xml_string(xml)
    self.d=d=mj.MjData(m)
    self.ids={m.body(i).name:i for i in range(m.nbody)}
    self.order=self.names+['box0','box1','lid0','lid1','comb','punch']
    self.ii=A([self.ids[n] for n in self.order])
    self.q=m.body_dofadr[self.ii]
    self.ix=self.q[:,None]+np.arange(3)
    self.rot=A([self.order.index(n) for n in self.locks])
    self.ri=self.q[self.rot]+3
    self.angles=A([np.linalg.norm(a['axis']) for a in self.food])
    self.axis=A([a['axis']/max(1e-9,np.linalg.norm(a['axis'])) for a in self.food])
    self.jointIds=[[[m.equality('b'+n+str(i)).id for i in range(3)] for n in row] for row in self.bonds]
    self.panQ=[m.joint('sensor'+str(i)).qposadr[0] for i in range(2)]
    self.idx={n:i for i,n in enumerate(self.order)}
    self.init=m.body_pos[self.ii].copy()
    self.mass=m.body_mass[self.ii].copy()
    self.inertia=m.body_inertia[self.ii,0]
    self.home=self.init.copy()
    mj.mj_forward(m,d)
 def pos(self):
    return self.init+self.d.qpos[self.ix]
 def matrix(self,n):
    return self.d.xmat[self.ids[n]].reshape(3,3)
 def read(self):
    return -3400*self.d.qpos[self.panQ]/9.81*1000-185
 def open(self,l,k):
    self.d.eq_active[self.jointIds[l][k]]=0
 def react(self):
    # Net ground load in N on the two vertically guided pans
    return -3400*self.d.qpos[self.panQ]-34*self.d.qvel[self.panQ]
 def contacts(self):
    out=[]
    f=np.zeros(6)
    m,d=self.m,self.d
    for i,c in enumerate(d.contact):
        mj.mj_contactForce(m,d,i,f)
        if f[0]<.00001:continue
        b=[m.body(m.geom_bodyid[g]).name if m.geom_bodyid[g] else m.geom(g).name for g in c.geom]
        out.append([*b,round(float(f[0]),6),round(float(np.linalg.norm(f[1:3])),6),*np.round(c.pos,6),float(c.dist)])
    return out
