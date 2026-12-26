"""Measured floor clearances for a 1.25 x .80 m wheeled kitchen station."""
from . import visual as v, surfaces
import numpy as np
PLACES={'01':(-.844,-2.915), '02':(1.656,-1.500), '03':(-.519,-2.640),
        '04':(-.197,-1.305),'05':(1.656,-1.440),'06':(.706,-2.990),'07':(-2.694,-.540),
        '08':(.276,-3.640),'10':(1.606,-1.540)}
HEIGHT=.871
TRAY=(.293,.312)
RIM=.083
WASTE=(.52,.171)
WALL=.004
SCALE=.018
TARE=(.137,.179)
BOARD=.016
X=(.430,-.430)
Y=-.161
SAMPLES=((.179,.147),(.211,.183))
SAMPLE_RIM=.048


def lip(key):
    return SAMPLE_RIM if key=='04P' else RIM

def anchor(key):
    return np.array([*PLACES[key[:2]],HEIGHT])


def tray(i):
    return np.array([X[i],Y,SCALE])


def build(stage,anchor,divided,cover,perforated=False,outer=TRAY,rim=RIM,key=None):
    style=surfaces.STYLE.get(key)
    if style:
        rim=style['rim']
        surfaces.interior(stage,key,anchor)
    deck=v.body(stage,'PrepStation',anchor)
    v.rect(stage,deck,'top',(0,0,-.022), (1.25,.8,.044),(.285,.151,.055))
    for i in range(11):
        v.rect(stage,deck,f'strip{i}',(0,.073*(i-5),-.0003),(1.247,.0727,.0009),
               tuple(c*(.86+.16*np.sin(i*4)) for c in (.492,.303,.140)),False)
    for i in (-1,1):
        for j in (-1,1):
            v.rect(stage,deck,f'leg{i+1}{j+1}',(i*.536,j*.328,-.429),(.041,.041,.79),v.SILVER)
            v.rect(stage,deck,f'foot{i+1}{j+1}',(i*.536,j*.328,-.846),(.047,.047,.05),v.INK)
    v.rect(stage,deck,'shelf',(0,0,-.569),(1.13,.704,.021),v.SILVER)
    board=v.body(stage,'Board',anchor+[0,-.019,0])
    v.rect(stage,board,'mat',(0,0,BOARD*.5),(.518,.343,BOARD),(.557,.359,.181))
    for i in range(23):
        v.rect(stage,board,f'strip{i}',(-.246+i*.0224,0,BOARD-.0001),(.02228,.341,.00045),
               tuple(c*(.88+.15*np.cos(7.*i)) for c in (.63,.421,.228)),False)
    bucket=v.body(stage,'Trimmings',anchor+[0,-.291,0])
    if key=='04P':
        from .peninsula import caddy
        surfaces.board(stage,deck,(.333,.399,.409),key)
        surfaces.board(stage,board,(.836,.767,.625),key)
        caddy(stage,bucket,WASTE,.032,(.104,.156,.199))
    elif style:
        surfaces.board(stage,deck,style['wood'],key)
        surfaces.board(stage,board,style['board'],key)
        v.box(stage,bucket,WASTE,.033,style['waste'])
        surfaces.receiver(stage,bucket,WASTE,.033,style['waste'],'glaze')
    else:
        v.box(stage,bucket,WASTE,.068,(.22,.339,.321))
    scale=[]
    for i in range(2):
        pad=v.body(stage,'Platform'+str(i),anchor+tray(i)-[0,0,SCALE])
        scale.append(v.scale(stage,pad,(.308,.325)))
        p=v.body(stage,'Order'+str(i),anchor+tray(i)+[0,0,.0007],TARE[i])
        if key=='04P':
            outer=SAMPLES[i]
            caddy(stage,p,outer,SAMPLE_RIM,tuple(.67+.27*c for c in v.TICKETS[i]))
        elif key=='06P':
            from .carry import bowl
            bowl(stage,p,i)
        elif key in ('08P','10P'):
            from .peninsula import caddy
            caddy(stage,p,outer,rim,tuple(.61+.33*c for c in v.TICKETS[i]),divider=divided)
        else:
            v.box(stage,p,outer,rim,tuple(.627+.38*c for c in v.TICKETS[i]),split=divided,perforated=perforated)
        if style:surfaces.receiver(stage,p,outer,rim,style['crock'][i],style['theme'],perforated)
        v.number(stage,p,'id',(0,0,WALL+.0002),i+1,.019,v.TICKETS[i])
        if cover:
            lid=v.body(stage,'Cover'+str(i),anchor+[X[i],.224,.0088],.093)
            if key in ('04P','08P','10P'):
                from .peninsula import brick
                from .surfaces import sweep
                x,y=outer
                shade=v.TICKETS[i]
                brick(stage,lid,'Cap',(0.,0.,.003),(x+.013,y+.013,.006),.009,shade,'rubber')
                for k,q in enumerate((-1,1)):
                    brick(stage,lid,'CatchA'+str(k),(0,q*(.5*y+.005),-.004),
                          (x+.013,.003,.008),.00139,shade,'rubber')
                    brick(stage,lid,'CatchB'+str(k),(q*(.5*x+.005),0,-.004),
                          (.003,y,.008),.00139,shade,'rubber')
                sweep(stage,lid,'Gasket',x+.011,y+.011,
                      [(.003,.0059),(.004,.0067),(.008,.0067),(.009,.0059)],
                      tuple(.13+.86*t for t in shade),'rubber')
            else:v.lid(stage,lid,outer,v.TICKETS[i])
            if key=='04P':
                v.number(stage,lid,'index',(0.,-.027,.0064),i+1,.018)
            else:v.number(stage,lid,'index',(0,0,.0064),i+1,.039)
    return scale
