"""Weld adjacent hidden ceramic prisms. Preserve the well and visible glaze."""
from recipe import BOWL_H, BOWL_R
import numpy as np

def rim():
    # Blocks of two angular sectors x six radial intervals. Keeping these
    # boxes local avoids pairing the entire central pasta bed with the lip.
    theta=np.arange(32)*(np.pi/16)
    rings=np.array([[(BOWL_R[m]*np.cos(t),BOWL_R[m]*np.sin(t),BOWL_H[m]+z)
                  for t in theta] for z in (-.004,0.) for m in range(1,8)],dtype='f')
    outside=[]
    ends=[]
    for j in range(2):
        for ring in range(6):
            a=ring*3+j
            b,c,d=a+1,a+3,a+4
            e,f,g,h=a+21,b+21,c+21,d+21
            outside.extend(((a,b,c),(b,d,c),(e,g,f),(f,g,h)))
            if ring==0:outside.extend(((a,e,b),(b,e,f)))
            if ring==5:outside.extend(((c,d,g),(d,h,g)))
            # Former radial end faces close each block. No new partitions.
            if j==0:ends.extend(((a,c,e),(e,c,g)))
            if j==1:ends.extend(((b,f,d),(d,f,h)))
    faces=np.asarray(outside+ends,np.int32)
    points=np.stack([rings[:,[j,j+1,(j+2)%32]].reshape(-1,3) for j in range(0,32,2)])
    return points,faces
