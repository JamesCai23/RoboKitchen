"""09C1 starts with an actual lid sitting on the Stockpot."""
import numpy as np
from .wet.utensil import Guide
from .couscous.shape import solid,disk

LID='CasseroleLid'
REST='ENTrivet'


def install(stage,station,usd):
    origin=np.asarray(station,dtype=float).copy()
    # The specified landing site is 1 mm above the stone worktop.
    # A shallow cork mat occupies this scene location before movable props
    # are laid out. Keep it as a freely moving tracked body.
    pieces=[disk(.106,0.,.010),disk(.102,.010,.002)]
    solid(stage,REST,origin,.155,pieces,[(.303,.169,.069),(.417,.239,.11)],
          (0.,0.,.006),(.00044,.00044,.00087),usd)


def support(row):
    def contact(a,b):
        return row['contacts_Ns'].get('/'.join(sorted((a,b))),0.)>1.e-9
    p=row['tools']
    def xyz(label):
        return np.array(p[label]['xyz_m'])
    return bool(contact(LID,REST) and not contact(LID,'Stockpot')
           and np.linalg.norm((xyz(LID)-xyz(REST))[:2])<.016
           and abs(xyz(LID)[2]-xyz(REST)[2]-.012)<.004
           and np.linalg.norm((xyz(LID)-xyz('Stockpot'))[:2])>.215
           and 1.-2.*np.dot(p[LID]['quat'][:2],p[LID]['quat'][:2])>.98
           and (row.get('fixture') or {}).get('body')!=LID)


def route(start,rest):
    # A full-height pier separates the hob and the landing station.
    # Pass on the aisle side with room for the full 186 mm lid.
    return [np.array(pt) for pt in ([*start[:2],1.176],[start[0],-.069,1.176],
            [rest[0],-.069,1.176],[*rest[:2],1.176],rest+[0.,0.,.0125])]


def lift(t):
    g=Guide(t,LID,.239,[0.,0.,.009],[.067,.067,.028],7.3)
    g.stiff=True
    rest=t.pos(REST)
    for point in route(g.pos,rest):
        g.go(t,'uncover_stockpot',point,np.eye(3),speed=.23)
    t.wait(.8,'lid_release')
    t.capture('uncovered')
    return support(t.row)
