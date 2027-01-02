ROOT='/World/Ramen'
B=ROOT+'/Bodies/'
BASE=.895
HOB=.945
# xy, bottom z, inner lip radius, wall height, tare kg, finish
PANS={
 'extract':(-.24,-.380,HOB,.103,.097,.76,'enamel'),
 'fry':(.24,-.337,HOB,.117,.035,.56,'iron'),
 'clean':(-.553,-.366,BASE,.114,.098,.62,'enamel'),
 'noodles':(.506,-.172,BASE+.024,.101,.09,.49,'steel'),
 'dredge':(.31,-.764,BASE,.091,.047,.26,'porcelain'),
 'left':(-.627,-.808,BASE,.104,.084,.34,'porcelain'),
 'right':(-.383,-.808,BASE,.104,.084,.34,'porcelain'),
 'discard':(-.626,-.574,BASE,.096,.071,.20,'waste'),
 'drain':(.644,-.415,BASE,.092,.079,.3,'steel'),
 'stock':(.018,-.918,BASE,.073,.110,.23,'cup'),
 'soy':(-.479,-.619,BASE,.031,.039,.045,'cup'),
 'miso':(-.16,-.544,BASE,.032,.041,.05,'cup'),
 'tahini':(-.479,-.535,BASE,.029,.04,.05,'cup'),
 'oil':(.165,-.54,BASE,.027,.035,.04,'cup'),
 'sesame':(.125,-.65,BASE,.023,.027,.03,'cup'),
 'flour':(.37,-.573,BASE,.029,.036,.043,'cup'),
 'ladle':(-.15,-.821,BASE,.052,.062,.095,'ladle')
}
DYNAMIC_VESSELS={'extract','noodles','stock','soy','miso','tahini','oil','sesame','flour','ladle'}
# mass g per measured ml. Bulk flour includes entrained air.
DENS={'vegan_stock':1.0,'soy_sauce':1.16,'white_miso':1.18,'sesame_paste':1.04,'sunflower_oil':.92,'sesame_oil':.92,'cornflour':.54,'noodle_water':1.0}
ISSUE={'stock':('vegan_stock',1000),'soy':('soy_sauce',30),'miso':('white_miso',22.5),'tahini':('sesame_paste',15),'oil':('sunflower_oil',15),'sesame':('sesame_oil',5),'flour':('cornflour',15),'noodles':('noodle_water',600)}
SOLIDS={'dried_shiitake':(5,15),'firm_tofu':(24,200),'ramen':(4,100),'pak_choi':(4,112),'onion_white':(4,14),'onion_green':(4,10),'beansprouts':(4,25),'carrot':(4,68),'ginger_stick':(2,5),'ginger':(4,10),'crushed_peanuts':(4,10),'chopped_coriander':(4,4),'garlic_clove':(2,8)}
PREP={'dried_shiitake':(-.30,-.566),'ramen':(.542,-.54),'pak_choi':(.662,-.539),'onion_white':(.694,-.69),'onion_green':(.704,-.772),'beansprouts':(.552,-.717),'carrot':(.558,-.829),'ginger_stick':(.546,-.919),'ginger':(-.28,-.646),'crushed_peanuts':(.71,-.884),'chopped_coriander':(.39,-.919),'garlic_clove':(-.045,-.705)}
# Cabinet shoulders start at |x|=.783. Leave the control knobs and the back
# rail free. The drainage station sits in front of the noodle hotplate.
PREP.update(ramen=(.517,-.610),pak_choi=(.683,-.591),beansprouts=(.544,-.730),
            carrot=(.553,-.846),ginger_stick=(.551,-.925),chopped_coriander=(.379,-.932),
            crushed_peanuts=(.700,-.894))
TOOL_HOME={'lid':(.007,-.395,.958),'knife':(-.044,-.747,BASE+.026),'spoon':(.172,-.88,BASE+.009),'sieve':(-.553,-.366,BASE+.102)}
def nest_xy(j):
    return (.038*(2*(j%2)-1),.031*(2*(j//2)-1))
LOT={'onion_white':'spring_onion','onion_green':'spring_onion','ginger_stick':'ginger'}
REGIONS={'dried_shiitake':['cap','gills','stem'],'firm_tofu':['x_neg','x_pos','y_neg','y_pos','z_neg','z_pos']}

# Actual upper wall reaches half a millimetre past h. Lid bearing plane
# is 2 mm below the rigid origin. Coordinates below are local to the base.
RIM_EXTRA=.0005
LID_BASE=.002
LID_RADIUS=.106
AROMATICS={
    'dried_shiitake': [(-.048,0.),(0.,0.),(.048,0.),(-.025,.046),(.025,.046)],
    'garlic_clove': [(-.052,-.036),(.052,-.036)],
    'ginger': [(-.017,-.035),(.017,-.035),(-.017,-.058),(.017,-.058)]
}

# The near-flat base, flared skirt and rolled edge form a shallow serving
# ladle. Profile radii track the wet side of the shell, in metres.
DIP_R=.070
DIP_H=.017
DIP_FOOT=.046
GAUGE=.0012
DIP_ANGLE=.625
PANS['ladle']=(-.151,-.826,BASE,DIP_R,DIP_H,.109,'ladle')
PANS['clean']=(-.553,-.366,BASE,.098,.098,.62,'enamel')
for side in ('left','right'):
    PANS[side]=(*PANS[side][:3],.099,.070,.34,'porcelain')

def profile(name):
    r,h=PANS[name][3:5]
    if name=='ladle':return DIP_FOOT,r,GAUGE,h
    if name=='clean':return .89*r-.003,r-.003,.003,h
    if name in ('left','right'):return .075,r-.003,.003,h
    return None

def slope_boxes(name):
    # Tangent panels with overlapping seams, sloping all the way to the
    # floor. The rings in the former serving bowls left floor gaps.
    import math
    a,b,z0,z1=profile(name)
    phi=math.atan2(b-a,z1-z0)
    thick=GAUGE if name=='ladle' else .0034
    rad=(a+b+thick*math.cos(phi))*.5
    z=(z0+z1-thick*math.sin(phi))*.5
    count=24
    dims=[thick,2*(b+thick)*math.tan(math.pi/count)+.001,math.hypot(z1-z0,b-a)+.0007]
    for i in range(count):
        theta=2*math.pi*i/count
        yield [rad*math.cos(theta),rad*math.sin(theta),z],dims,theta,phi
