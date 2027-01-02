"""Metric design for robot contacts. Positions denote tool origins."""
import math
import numpy as np

DT = 0.05
# Tool contact dimensions in local metres, also used to construct the USD meshes.
STEM = [(-.037,0.,.025),(-.050,0.,.046),(-.111,0.,.155),(-.161,0.,.214)]
STEM_R = .005
HEEL, TIP, GAUGE = -.127, .049, .00086
COUNTER = .927
HOB = np.array([-.589, .295, .937])
PLATE = np.array([-.967, .295, .927])
BOWL = np.array([-1.32, .248, .947])
AMBIENT = 21.5
# Mass in grams, bulk density in g/ml, cup internal radius in metres.
LOTS = {
    'Flour': (100., .59, .045), 'Eggs': (55.8 + 58.2, 1.035, .040),
    'Milk': (300 * 1.03, 1.03, .047), 'BatchOil': (15 * .92, .92, .026),
    'Salt': (.4, 1.20, .019), 'FryingOil': (6 * .92, .92, .020),
}
HOMES = dict(zip(LOTS, [(-1.62,.43),(-1.48,.47),(-1.31,.50),(-1.13,.48),(-1.04,.49),(-.874,.52)]))
PARK = {'Whisk':(-1.50,-.02,COUNTER), 'Ladle':(-1.27,-.02,COUNTER),
        'Paper':(-.84,-.03,COUNTER), 'Turner':(-.97,-.14,COUNTER)}
BATCH = sum(v[0] for k,v in LOTS.items() if k != 'FryingOil')
R_PAN, R_BASE = .128, .109
FLOOR, LIP = .004, .021
PAPER_X, PAPER_Y = .030, .021  # underside half lengths, m
SCALE_K, BOWL_TARE = 1080., .395
HEIGHT = {n: max(.024,g/rho*1e-6/(math.pi*r*r)*1.25+.008) for n,(g,rho,r) in LOTS.items()}

# The physical force samples and the eight rendered wires share these paths.
def wires():
    t=np.linspace(0,2*np.pi,72)
    rad=.025*np.sin(t)*(1-.3*np.cos(t))
    return np.array([np.c_[rad*np.cos(a),rad*np.sin(a),.00082+.045*(1+np.cos(t))]
                    for a in np.arange(8)*np.pi/8])
