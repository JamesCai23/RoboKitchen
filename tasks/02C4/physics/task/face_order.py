"""Spatial ordering of intact strips, with stable material and vertex IDs."""
import numpy as np
from batch import kernel,P,ptr,c_int
_pack=kernel('pack_faces',c_int,P,P,c_int,P,P,c_int)


def topology(sides):
    base=np.arange(360*61*sides,dtype=np.int32).reshape(360,61,sides)
    a=base[:,:-1];b=np.roll(a,-1,axis=2)
    faces=np.stack((a,b,b+sides,a,b+sides,a+sides),axis=-1).reshape(-1,3)
    ends=[]
    for j in (0,-1):
        ring=base[:,j,:]
        cap=np.stack([np.broadcast_to(ring[:,0:1],ring[:,2:].shape),ring[:,1:-1],ring[:,2:]],-1)
        ends.append((cap if j else cap[...,::-1]).reshape(-1,3))
    return np.concatenate([faces,*ends])

class FaceOrder:
    def __init__(self,faces,nodes,sides=12):
        block=sides*10
        self.blocks=np.ascontiguousarray(faces[:360*12*block],np.int32).reshape(360*12,block,3)
        self.caps=np.ascontiguousarray(faces[len(self.blocks)*block:],np.int32)
        self.order=np.arange(len(self.blocks))
        self.reference=self.relative(nodes)

    @staticmethod
    def relative(nodes):
        p=nodes.reshape(-1,3)
        return p-p.mean(0)

    def changed(self,nodes,force=False):
        # A refit of the tightly packed parallel dry geometry may span both
        # dishes and the pan after separation. Re-index only after substantial
        # non-rigid motion. Rigid translation leaves the face order alone.
        rel=self.relative(nodes)
        d=rel-self.reference
        d2=np.einsum('ij,ij->i',d,d)
        if not force and d2.mean()<.022**2 and d2.max()<.065**2:return None
        r=rel.reshape(360,13,3)
        mid=((r[:,1:]+r[:,:-1])*.5).reshape(-1,3)
        # Interleave integer coordinates, keeping neighbouring strips on
        # the same side of a split near each other in the triangle stream.
        # Use the live bounding box origin so translation cannot split bins.
        cell=np.floor((mid-mid.min(0))/.004).astype(np.uint32)
        def spread(z):
            z=(z|(z<<16))&0x030000ff
            z=(z|(z<<8))&0x0300f00f
            z=(z|(z<<4))&0x030c30c3
            return (z|(z<<2))&0x09249249
        x,y,z=map(spread,cell.T)
        order=np.argsort((x<<2)|(y<<1)|z,kind='stable')
        self.reference=rel
        if not force and np.array_equal(order,self.order):return None
        self.order=order
        from pxr import Vt
        count=self.blocks.size+self.caps.size
        packed=Vt.IntArray(count)
        buf=np.asarray(packed)
        if (buf.shape==(count,) and buf.dtype==np.int32 and buf.flags.c_contiguous
                and not buf.flags.owndata and buf.base is not None and
                self.blocks.shape in ((4320,120,3),(4320,80,3)) and order.dtype==np.int64 and order.flags.c_contiguous):
            _pack(len(order),*ptr(self.blocks,self.caps),self.caps.size,*ptr(order,buf),self.blocks.shape[1]*3)
            return packed
        buf=np.empty(count,np.int32)
        np.take(self.blocks,order,axis=0,mode='clip',out=buf[:self.blocks.size].reshape(self.blocks.shape))
        buf[self.blocks.size:]=self.caps.ravel()
        return Vt.IntArray.FromNumpy(buf)
