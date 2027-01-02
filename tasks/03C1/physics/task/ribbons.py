"""Registration of beef skins, collision bodies and feedback targets.

Positions in each authored pose below are millimetres on the board or
relative to the skillet centre. The third column is yaw in degrees.
"""
import numpy as np

def layout(rows):
    xytheta=np.array(rows,float)
    xytheta[:,:2]*=.001
    xytheta[:,2]=np.deg2rad(xytheta[:,2])
    return xytheta

BOARD=layout([
    (-109.49,-100.25,22.12),(-49.9,-107.06,2.1),(19,-106,-6),(81,-103,-15),
    (-142.28,-69.77,-67.87),(-84.32,-63.93,-26.28),(-31.35,-74.14,-16.06),(116.99,-67.74,-85.92),
    (-127.84,-26.81,-67.87),(-72.04,-28.43,-31.73),(-14.73,-44.44,-24.39),(46.54,-56.63,14.28)])
SEAR=layout([
    (-73.33,-50.79,34.09),(-18.01,-53.35,0),(40.11,-78.88,-46.23),(76.93,-58.65,43.77),
    (-84.32,-6.25,-67.93),(-36.34,-8.41,-24.98),(22.7,-17.01,-17.83),(78.73,-5.37,-76.83),
    (-73.36,37.22,-5.79),(-17.73,30.19,16.97),(33.83,24.96,-58.54),(78.49,39.71,.02)])
SEPARATED=(-.016,-.081)
# Six lower and six upper positions, preserving the two existing lift planes.
LANES=(8,9,7,0,6,2, 5,10,11,4,1,3)
PILE_YAW=.052*np.sin(np.arange(12)*2.43)
# Small clearance arcs. The large angle changes occur only in free space.
BOARD_ARCS=(BOARD+SEAR)*.5
BOARD_ARCS-=BOARD_ARCS.mean(axis=0)
BOARD_ARCS*=.12
BOARD_ARCS[:,2]=0.
BOARD_ARCS[11,1]+=.016
PAN_ARCS=np.array([[(slot%3-1)*.02,.02 if slot%6<3 else -.02,0.] for slot in range(12)])

def axes(yaw):
    c,s=np.cos(yaw),np.sin(yaw)
    return np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
