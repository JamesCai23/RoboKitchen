"""Low-voltage heat sources separate from energy delivered to cookware."""
import numpy as np
from .spec import AX, TEMP

# Per zone: sensed selector spindle, indicator/driver, adjacent fascia glass.
CAPACITY = np.array([26., 7.5, 38.])  # J/K
AIR = np.array([.12, .11, .29])  # W/K to room/frame
TO_GLASS = np.array([.23, .31])  # W/K
STANDBY = np.array([.075, .15, 0.])  # W dissipated at idle
ACTIVE = np.array([.10, .46, 0.])  # W additional when detection/backlight is on
NETWORK = np.diag(AIR)
for i, g in enumerate(TO_GLASS):
    NETWORK[i,i] += g
    NETWORK[2,2] += g
    NETWORK[i,2] = NETWORK[2,i] = -g

class ControlHeat:
    def __init__(self):
        # Plugged in and equilibrated with both induction dials at zero.
        self.C = np.tile(TEMP + np.linalg.solve(NETWORK, STANDBY), (2,1))
        self.source_W = np.tile(STANDBY, (2,1))
        self.input_J = np.zeros(2)
        self.loss_J = np.zeros(2)

    def step(self, modes, dt):
        active = np.array([m != 'Off' for m in modes])[:,None]
        self.source_W = STANDBY + active * ACTIVE
        delta = self.C - TEMP
        self.input_J += dt*self.source_W.sum(axis=1)
        self.loss_J += dt*(delta@AIR)
        self.C += dt*(self.source_W-delta@NETWORK)/CAPACITY

    def ledger(self):
        return dict(C=self.C.tolist(), source_W=self.source_W.tolist(),
                    input_J=self.input_J.tolist(), loss_J=self.loss_J.tolist())

def fascia_weight(j,x,y):
    # Local spreading around bonded selector and driver contacts. Translating
    # the native ray onto the glass fixes the field in appliance coordinates.
    driver_x=AX[j]+(.109 if j==0 else -.109)
    selector=((x-AX[j])/.055)**2+((y-.556)/.044)**2
    driver=((x-driver_x)/.078)**2+((y-.539)/.040)**2
    return np.maximum(0,1-np.minimum(selector,driver))**2
