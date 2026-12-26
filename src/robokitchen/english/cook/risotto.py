"""09C1 stock tracer inside the existing, mass-bearing physical parcels.

Binding partitions the surviving stock into mobile and grain-bound fractions.
There is no extra heat source, gravity override or creation of rice mass.
Carrier particles remain rigid, so this is an uptake witness for the wet bed
rather than a fluid or single-grain mechanics solver.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation


class Rice:
    def __init__(self,course):
        obs=course.observations
        self.cells=np.array([g['group'] for g in course.lots])
        self.stock=np.flatnonzero(self.cells>=4)
        self.stock=self.stock[self.cells[self.stock]<=7]
        self.rice=np.flatnonzero(self.cells==2)
        self.initial=obs.w[self.stock,obs.keys.index('vegetable_stock')].copy()
        self.dry=obs.w[self.rice,obs.keys.index('risotto_rice')].copy()
        self.capacity=2.45*self.dry
        self.bound=np.zeros((len(self.stock),len(self.rice)))
        self.free=self.initial.copy()
        self.entered=np.zeros(len(self.stock),bool)
        self.arrivals=[]
        self.previous=None
        self.loaded=0.
        self.sequence_ok=True
        self.dose_groups=self.cells[self.stock]
        self.names={p.name:i for i,p in enumerate(course.parts)}
        self.clock=None
        self.max_error=0.

    def step(self,t,xyz,temperature,vapor,inside,paddle_impulse,dt):
        live=self.initial-vapor[self.stock]
        if (live<-.00001).any():raise ValueError('negative stock mass')
        live=np.maximum(live,0.)
        # Evaporation consumes unbound stock first, and then the bound water
        # in proportion to the stock contribution to each grain parcel.
        self.bound*=np.minimum(1.,live/np.maximum(self.bound.sum(1),1e-10))[:,None]
        self.free=live-self.bound.sum(1)
        self.entered|=inside[self.stock]
        for group in range(4,8):
            sel=self.dose_groups==group
            if self.entered[sel]@self.initial[sel]<.95*self.initial[sel].sum():continue
            if not any(n==group for n,_ in self.arrivals):
                self.sequence_ok &= (group==4+len(self.arrivals) and
                          (not self.arrivals or t-self.arrivals[-1][1]>=15.))
                self.arrivals.append((group,t))
        local_motion=0.
        if self.previous is not None and inside.any():
            local_motion=np.linalg.norm(xyz[inside]-self.previous[inside],axis=1).max()
        self.previous=xyz.copy()
        r,s=self.rice,self.stock
        loaded=bool(paddle_impulse>=.0025 and local_motion>.0003 and inside[r].any() and inside[s].any())
        # A continuous supported hot bed, using the thermal solver's 36 mm
        # neighborhood, can wick stock. Air gaps, cold stock or detached
        # pieces cannot transfer the tracer, even with a stirring command.
        if inside[s].any() and inside[r].any():
            ids=np.flatnonzero(inside)
            adj=cKDTree(xyz[ids]).query_pairs(.036,output_type='ndarray')
            mat=csr_matrix((np.ones(len(adj)),(adj[:,0],adj[:,1])),shape=(len(ids),len(ids)))
            comp=np.full(len(xyz),-1)
            comp[ids]=connected_components(mat,directed=False)[1]
            joined=(comp[s,None]==comp[r][None,:])&inside[s,None]&inside[r][None,:]
            loaded=loaded and bool(joined.any())
            if loaded:self.loaded+=dt
            temp=np.minimum(temperature[s,None],temperature[r][None,:])
            wet=joined*np.clip((temp-58.)/30.,0.,1.)*self.free[:,None]
            wet=np.maximum(wet,0.)
            cap=np.maximum(self.capacity-self.bound.sum(0),0.)
            scale=wet.sum(0)
            # Empirical temperature-limited uptake, with a finite boundary
            # layer enhancement when the loaded paddle renews the bed.
            demand=cap*(-np.expm1(-dt*(.004+.002*loaded)*np.minimum(1.,scale/35.)))
            transfer=wet*(demand/np.maximum(scale,1e-10))
            transfer*=np.minimum(1.,np.maximum(self.free,0.)/np.maximum(transfer.sum(1),1e-10))[:,None]
            self.bound+=transfer
            self.free=live-self.bound.sum(1)
        residual=self.initial-self.bound.sum(1)-self.free-vapor[s]
        self.max_error=max(self.max_error,float(abs(residual).max()))
        if self.max_error>1e-7 or self.free.min()<-1e-7 or np.any(self.bound.sum(0)>self.capacity+1.e-7):
            raise ValueError('stock ledger failed')
        # Never count a spill as absorbed. An entered but missing portion
        # remains outstanding for the next dosing decision.
        free=float(self.entered@np.maximum(0.,self.free))
        added=float(self.entered@self.initial)
        missing=float((self.entered&~inside[s])@np.maximum(0.,self.free))
        return dict(stock_added_ml=added,free_stock_ml=free,stock_missing_ml=missing,
                bound_stock_g=float(self.bound.sum()),stock_vapor_g=float(vapor[s].sum()),
                later_ladle_count=max(0,len(self.arrivals)-1) if self.sequence_ok else 0,
                loaded_stir_s=self.loaded,rice_hydrated_frac=float(np.mean(self.bound.sum(0)>=1.65*self.dry)),
                stock_error_g=self.max_error)

    def read(self,pan,row,parts,inside,dt):
        q=row['tools'][pan]
        x=(np.array([item['xyz'] for item in row['pieces']])-q['xyz_m'])@Rotation.from_quat(q['quat']).as_matrix()
        impulse=0.
        for pair,value in row['contacts_Ns'].items():
            ab=pair.split('/')
            if 'ENPaddle' not in ab:continue
            if any(name in self.names and inside[self.names[name]] for name in ab):impulse+=value
        return self.step(row['t'],x,np.array([p.C for p in parts]),np.array([p.vapor for p in parts]),
                         inside,impulse,dt)

    def record(self):
        return dict(arrivals=list(self.arrivals),in_sequence=self.sequence_ok,
            uptake_g=self.bound.tolist(),free_g=self.free.tolist(),error_g=self.max_error)

    def ready(self,index,signals):
        return bool(len(self.arrivals)>=index-3 and self.sequence_ok and
            signals['stock_missing_ml']<.01 and signals['rice_C']>=75. and
            (signals['free_stock_ml']<=25. if index==4 else
             signals['free_stock_ml']<105. if index<7 else signals['rice_hydrated_frac']>=.75))
