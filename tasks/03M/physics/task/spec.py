import math
SUB=4
H=1/(20*SUB)
S=(-1.444,.303,.1771)
R=(-1.620,.511,.304)
A=(-1.610,.511,.222)
L=(-1.577,.644,.3122)
B=(-1.707,.420,.3072)
B2=(-1.516,.420,.3072)
TIP=(-1.713,1.510,1.141)
LOCK=.78
D=.469
WASTE=(-1.60,1.489,.743)
SCRAPS=['Scrap%02d'%i for i in range(12)]
MASS=dict(WashDoor=6.,Rack=1.35,Arm=.146,SumpScreen=.121,Chowder=.238,Ramen=.149,CrossLadle=.184,Lever1=.088,WashSwitch=.042,Latch=.034)
for i,k in enumerate(SCRAPS):MASS[k]=.00030+.000012*(i%5)
NAMES=list(MASS)
PATH={k:'/World/'+k for k in NAMES}
# Dry finishes on the three components wetted by their measured water flux.
WET_FINISHES={'SumpScreen':{'sieve':.29,'alloy':.245},'Chowder':{'cream':.19,'ink':.249},
              'Ramen':{'jade':.165,'cream':.19},'CrossLadle':{'alloy':.245,'ink':.249},
              'Rack':{'vinyl':.28,'graphite':.29,'alloy':.245}}
COM={k:(0.,0.,0.) for k in NAMES}
COM.update(WashDoor=(.024,0,.36),SumpScreen=(0,0,.024),Chowder=(0,0,.037),Ramen=(0,0,.042),CrossLadle=(-.041,0,-.024),Lever1=(0,-.012,.025),WashSwitch=(.012,0,0))
I=dict(Rack=(.035,.03,.055),Arm=(.000035,.0016,.0016),WashDoor=(.44,.26,.19),Chowder=(.0005,.0005,.00067),Ramen=(.00024,.00024,.00026),CrossLadle=(.00042,.00123,.00102),SumpScreen=(.000098,.000098,.000126))
YS=[.277,.309,.339,.366,.393,.421,.449,.476,.506,.536,.565,.596,.693,.723,.751]
BARX=[-1.700,-1.592]
JET=[-.18,-.14,-.102,-.068,-.035,.047,.083,.121,.158,.188]
