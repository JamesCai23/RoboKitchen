"""Move the fixed mast with the base between the whisk and burner stations."""
import math

STATIONS=[(-.165,-.715,72.),(-.30,-1.305,136.)]


def reset():
    x,y,d=STATIONS[0]
    return dict(parking_m=[x,y,0.],heading_rad=math.radians(d))


def turn(t):
    from ..serving_view import drive_to_view
    from ..stove_route import sequence
    if t.row.get('fixture') or t.row['power_W']>.1:
        raise RuntimeError('release whisk and stop heating before driving')
    drive_to_view(t,STATIONS[0],(('view_burner',q) for q in sequence(STATIONS)),tag='view_skillet',site='pan')
