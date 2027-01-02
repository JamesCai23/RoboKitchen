"""World-space ordering of the current rod faces, independent of material IDs."""
import numpy as np

def split(a):
    a=a.astype(np.uint32)&1023
    a=(a|(a<<16))&0x030000ff
    a=(a|(a<<8))&0x0300f00f
    a=(a|(a<<4))&0x030c30c3
    return (a|(a<<2))&0x09249249

def section_order(x):
    """One 10 mm mechanical span owns two 16-sided render intervals."""
    middle=(x[:,:-1]+x[:,1:])*.5
    c=middle.reshape(-1,3)
    # Coordinates are only ordering keys. No quantization of the mesh.
    q=np.floor((c-c.min(0))*1023/np.maximum(.01,np.ptp(c,axis=0))).clip(0,1023)
    code=split(q[:,0])|(split(q[:,1])<<1)|(split(q[:,2])<<2)
    return np.argsort(code,kind='stable')

def faces(grid,order):
    assert order.size*32*4==grid.size
    return np.take(grid.reshape((-1,32,4)),order,axis=0).reshape(-1,4)

def locality(x,order):
    """Surface area sum for 64-span groups using both endpoints, in m²."""
    ends=np.stack((x[:,:-1],x[:,1:]),axis=2).reshape(-1,2,3)
    groups=ends[order].reshape(-1,128,3)
    a,b,c=[np.ptp(groups[:,:,j],axis=1)+.004 for j in range(3)]
    return float(2*(a*b+b*c+c*a).sum())

def update_order(x,current):
    # Face order is purely an acceleration structure. Refit a coherent
    # permutation until actual deformation makes a new grouping useful.
    # No vertex or face is approximated, regardless of this decision.
    if current is None:return section_order(x)
    candidate=section_order(x)
    if np.array_equal(candidate,current):return current
    return candidate if locality(x,current)>1.12*locality(x,candidate) else current
