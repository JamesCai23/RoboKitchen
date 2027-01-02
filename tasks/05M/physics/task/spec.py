from math import pi
import numpy as np

BODIES=('glass1','glass2','b1','b2','b3','b4','p1','p2')
HINGES=('tap','washerDoor','washDial')
ALL=BODIES+HINGES+('sprayArm','glass1Lip','glass2Lip')
ARM_I=ALL.index('sprayArm')
PATHS={k:'/World/'+k for k in ALL}
JET=np.array([-.452,.444,1.012])
BASIN=(-.593,-.118,.174,.839,.709)
DRAIN=np.array([-.368,.50])
DRAIN_R=.041
FLANGE_R=.0565
BED_Z=.7130
BED_SLOPE=.020
MAT=(-.42,-.146,.924)
HEIGHT=np.array([.104,.104,.054,.054,.054,.054,.014,.014])
RADIUS=np.array([.036,.036,.056,.056,.056,.056,.088,.088])
MASS=np.array([.151,.151,.175,.175,.175,.175,.320,.320])
RESET=np.array([[-.345,.295,.70852],[-.326,.651,.70852],[.38,.42,.91402],[.56,.43,.91402],
                [.39,.61,.91402],[.58,.63,.91402],[.38,.83,.91402],[.585,.845,.91402]])
RESET[:2,2]=BED_Z+BED_SLOPE*(np.linalg.norm(RESET[:2,:2]-DRAIN,axis=1)+.031-FLANGE_R)+.00002
SUB=2
H=1/(20*SUB)
ROOM=21.5
SUPPLY=32.
ARM=np.array([-.454,-.148,.471])
ARM_RADIUS=.165
ARM_HALF_Z=.005
NOZZLE_BASES=np.array([[.126,.008,.003],[-.118,-.008,.003],[.076,.004,-.003],[-.083,-.004,-.003]])
NOZZLE_DIRS=np.array([[.06,-.30,.95],[-.08,.30,.95],[.10,-.35,-.93],[-.08,.34,-.94]])
NOZZLE_DIRS/=np.linalg.norm(NOZZLE_DIRS,axis=1,keepdims=True)
NOZZLE_WALL_SECTORS=16
NOZZLE_RADIUS=.00110
NOZZLE_MOUTH_RADIUS=.00117
NOZZLE_AREA=.5*NOZZLE_WALL_SECTORS*np.sin(2*pi/NOZZLE_WALL_SECTORS)*NOZZLE_RADIUS**2
NOZZLE_FEEDS=NOZZLE_BASES+.0032*NOZZLE_DIRS
NOZZLE_LIPS=NOZZLE_BASES+.0048*NOZZLE_DIRS
SWITCH=72.
