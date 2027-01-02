// Current interval only. Each patch indexes one material edge, already
// validated by valid_tines at submission. Keep the original axis-0 sums
// in insertion order, and contiguous NumPy reductions in sum_rows order.
extern "C" int fork_wrench(int n,const Patch* p,const V* arm,V* out){
    if(n<1 || n>14)return 1;
    V force{},moment{};
    for(int j=0;j<n;j++){
        V a=arm[j],f=p[j].force;
        if(!(f.length()<=p[j].limit+1.e-12))return 1;
        force+=f;
        moment+=V{a.y*f.z-a.z*f.y,a.z*f.x-a.x*f.z,a.x*f.y-a.y*f.x};
    }
    out[0]=force*(-1.);out[1]=moment*(-1.);
    return 0;
}

// Both the final pressure result and the real post-kick pose must exist.
// Report work on both sides of each bridge before deciding which slip.
extern "C" int fork_feedback(int n,Patch* p,const V* start,const V* end,
    const V* edge0,const V* x,const V* v,double dt,double* result){
    if(n<1 || n>14)return 1;
    double sweep[42],bound[42],tool[42],rod[42],power[42],load[14];
    double max_error=0,max_gap=0;
    for(int j=0;j<n;j++){
        Patch &a=p[j];
        if(!(a.i>=0 && a.i<N-1 && a.i==floor(a.i) && int(a.i)%K!=K-1))return 2;
        int i=int(a.i);
        V edge=x[i]+(x[i+1]-x[i])*a.t;
        V dv=v[i]*(1.-a.t)+v[i+1]*a.t;
        V err=a.goal-end[j],ds=end[j]-start[j],de=edge-edge0[j];
        a.goal=end[j];
        a.err=(edge-end[j]).length();
        max_error=max(max_error,err.length());
        max_gap=max(max_gap,a.err);
        load[j]=a.force.length();
        auto record=[&](int k,double f,double e,double t,double d,double u){
            sweep[k]=f*e;bound[k]=fabs(sweep[k]);tool[k]=f*t;
            rod[k]=f*d;power[k]=f*u;
        };
        record(3*j,  a.force.x,err.x,ds.x,de.x,dv.x);
        record(3*j+1,a.force.y,err.y,ds.y,de.y,dv.y);
        record(3*j+2,a.force.z,err.z,ds.z,de.z,dv.z);
    }
    result[0]=max_error;result[1]=sum_rows(sweep,n*3);
    result[2]=sum_rows(bound,n*3);result[3]=-sum_rows(tool,n*3);
    result[4]=sum_rows(rod,n*3);result[5]=max_gap;
    result[6]=sum_rows(load,n);result[7]=sum_rows(power,n*3)*dt;
    return 0;
}
