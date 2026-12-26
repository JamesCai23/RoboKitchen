"""Project helper extracted from services/thermometer.py."""


MASK={' ':'','0':'abcdef','1':'bc','2':'abdeg','3':'abcdg','4':'bcfg',
      '5':'acdfg','6':'acdefg','7':'abc','8':'abcdefg','9':'abcdfg','C':'adef'}

SEGMENTS={
    'a':(0.,.019,True),'b':(.010,.0095,False),'c':(.010,-.0095,False),
    'd':(0.,-.019,True),'e':(-.010,-.0095,False),'f':(-.010,.0095,False),'g':(0.,0.,True)}

def reading(temperature):
    return min(max(0,int(round(temperature))),999)

def visible(temperature):
    return {f'L{i}{seg}' for i,char in enumerate(f'{reading(temperature):3d}C') for seg in MASK[char]}

def positions():
    for i,c in enumerate((-.054,-.022,.010,.058)):
        for label,(x,z,horizontal) in SEGMENTS.items():
            w,h=(.017,.0037) if horizontal else (.0037,.0157)
            yield f'L{i}{label}',c+x,z,w,h
