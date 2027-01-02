"""Metric recipe allocation, fixture positions and packet time for this batch."""
import numpy as np

PAN = np.array([.24, -.337, .946])
BOARD = np.array([.595, -.447, .899])
# World/Suite/glass flat top vertices (inset from the rounded extent).
GLASS = np.array([-.43712002, .43712002, -.59012, -.10988, .89750004])
PLATES = np.array([[-.415, -.491, GLASS[4]], [-.658, -.491, .892]])
PASTA = BOARD + [0, -.074, .002]
PAN_FLOOR = PAN[2] + .0045
PAN_R = .132
STOCK = {"courgette": BOARD + [-.020, .019, .01965],
         "shimeji": BOARD + [.094, .053, .002],
         "garlic": BOARD + [-.105, .088, .0071],
         "beef_pork_mince": np.array([.59, -.241, .899]),
         "grated_cheese": np.array([-.53, -.277, .894]),
         "parsley": np.array([-.428, -.275, .894])}
# Each rim is circular. Columns are grams, vessel inner radius and density (g/ml).
DOSES = {"olive_oil": (13.65,.031,.91), "ketchup": (100.8,.044,1.12),
         "consomme": (3.,.025,.60), "salt": (2.,.021,1.20),
         "pepper": (.25,.018,.50), "water": (500.,.050,1.)}
CUPS = {name: np.array([x,y,.901 if x<.47 else .893]) for name,(x,y) in zip(DOSES, [
    (.394,-.535),(.424,-.198),(.50,-.165),(.565,-.15),(.625,-.15),(.735,-.241)])}
MASS = {"dry_spaghetti":160., "beef_pork_mince":150., "courgette":115.,
        "shimeji":50., "garlic":4., "grated_cheese":10., "parsley":2.,
        **{k:a for k,(a,_,_) in DOSES.items()}}
PACK = {"label":"Barilla Japan Spaghetti No. 5, 1.8 mm, 9 min",
        "source":"https://www.barilla.com/ja-jp/content/spaghetti-lp", "seconds":540}
N_RODS = 180

# Measured local fork geometry, axis y running from tips towards the heel.
FORK_MOUNT = np.array([-.00032,.076,-.008])
TINE_X = np.array([-.00755,-.00253,.00253,.00755])
TINE_Y = np.array([-.01345,-.009,-.004,0.,.006,.010,.016,.021])
TINE_Z = np.array([.0086,.0049,.0016,-.0003,-.0029,-.0039,-.0054,-.0062])
BOWL_R = np.array([0.,.059,.072,.081,.089,.095,.101,.106])
BOWL_H = np.array([.004,.004,.005,.008,.014,.023,.030,.032])
DISH_PROFILE=[(.0001,0),(.058,0),(.074,.001),(.089,.009),(.10,.024),(.106,.029),
                 (.106,.032),(.104,.0328),(.101,.030),(.099,.028),(.097,.025),
                 (.095,.023),(.089,.014),(.081,.008),(.072,.005),(.059,.004),(.0001,.004)]
