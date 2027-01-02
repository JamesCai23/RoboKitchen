"""Work-limited skin stripping, cracking and orthogonal cuts on the board."""
import numpy as np
from math import pi, sin, cos

class Separate:
    """Food separation is driven by live contacts."""
