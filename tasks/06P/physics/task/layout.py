"""Metre coordinates shared by the live controller and the reduced CPU contrasts."""
import numpy as np

Z = np.array([0., 0., 1.])
BOARD = np.array([-.465, -1.365, .954])
SURFACE = BOARD[2]+.016
DECK = .932
TRAY = np.array([1.112,-1.181,DECK+.0046])
REAR = np.array([1.036,-.202,.9517])
BAYS = np.array([[.925,.067,.947],[1.15,.067,.947]])
BOWLS = np.array([[.946,-1.621,DECK],[1.173,-1.621,DECK]])
SEATS = np.array([[-.023,0.,.0047],[.171,0.,.0047]])
PRIOR = -.198
HANDLE_A = np.array([0.,-.025,.061])
HANDLE_B = np.array([0.,-.101,.068])
PARK = BOARD+[.004,-.101,.0165]
BOUNDS = np.array([0.,.037,.049,.062,.075,.089,.102,.116,.129,.141,.156])
BOWL_NAMES = ('bowl_a','bowl_b')

def order_bowl(kind, index, trial):
    return int(index >= (9 if trial=='equal' else (12 if kind=='floret' else 6)))

def serving_bay(i,trial):
    return BAYS[1-i if trial=='wrong_bay' else i]

def drop_offset(index):
    theta=(index+2)*2.39996
    r=(.022,.037,.031,.041,.012)[index%5]
    return np.array([r*np.cos(theta),r*np.sin(theta),0.])

def ratios_ok(counts):
    (af,ac),(bf,bc)=counts
    return min(af,ac,bf,bc)>=6 and af==2*ac and bc==2*bf
