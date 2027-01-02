"""Optical reconstruction from the same material tracers as the bulk cells."""
import numpy as np
from scipy.ndimage import gaussian_filter

def traces(s,shape):
    # Smooth concentration on a finer grid for the exposed phase boundary.
    # Preserve grams and first moments of depth on deposition. The bulk heat
    # equation continues to use the coarser cell averages.
    def scatter(q,spread):
        empty=np.zeros(shape)
        if not len(q):return empty,empty
        x=(q[:,0]+.148)*(shape[1]-1)/.296
        y=(q[:,1]+.098)*(shape[0]-1)/.196
        rows=np.clip(np.rint(y).astype(int),0,shape[0]-1)
        cols=np.clip(np.rint(x).astype(int),0,shape[1]-1)
        def field(m):
            g=empty.copy();np.add.at(g,(rows,cols),m)
            return gaussian_filter(g,spread)*g.size/s.X.size
        g=field(q[:,2])
        depth=field(q[:,2]*q[:,4])
        return g,np.divide(depth,g,out=empty,where=g>1.e-12)
    fruit,df=scatter(s.fruit,3.1)
    cust,dc=scatter(s.cust,2.8)
    return fruit,cust,df,dc

def skin(fruit,cust,df,dc):
    # Optical saturation. A shallow film hides the deeper pulp it crosses.
    fruit=1.-np.exp(-np.maximum(0.,fruit-.019)*9.0)
    cust=1.-np.exp(-np.maximum(0.,cust-.006)*26.)
    shared=fruit*cust
    upper=.5+.5*np.tanh((df-dc)*7.+cust-fruit)
    return fruit-shared*upper,cust-shared*(1.-upper)
