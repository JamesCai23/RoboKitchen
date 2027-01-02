// Plated coupling. All moment arms are the original scipy Rotation.apply
// values. Input order is wet-bridge insertion order, including shared edges.
struct Twist {float vx,vy,vz,wx,wy,wz;};
struct Point {float x,y,z;};
static inline V cross_product(V a,V b){
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
extern "C" void transfer(int n,const I*ids,const I*edges,const double*limit,const V*arms,
    int nh,const I*held,const V*center,const V*velocity,const V*spin,
    const Point*xyz,const Twist*tw,const double*fm,const double*loss,const double*water,
    const double*u,const double*a,const double*b,const double*c,const double*d,const double*e,
    double dry,double dt,double*T,double*skin,V*forces,V*load,V*moment,double*slip,double*error){
    bool engaged[N/K]={};
    for(int j=0;j<nh;j++)engaged[held[j]/K]=true;
    for(int j=0;j<n;j++){
        int h=ids[j],i=edges[j];
        auto p=xyz[h];auto v=tw[h];V arm=arms[j];
        V dx=*center+arm-V{p.x,p.y,p.z};
        double length=dx.length();
        if(length>.0058 || !engaged[i/K]){slip[j]=length;continue;}
        slip[j]=-1;
        V dv=*velocity+cross_product(*spin,arm)-V{v.vx,v.vy,v.vz};
        V push=(dx*4550.+dv*81.)*fm[h];
        push=push*min(1.,limit[j]/max(1.e-12,push.length()));
        double cp=.43*(fm[h]*1000-loss[h]+water[h])*3.38;
        double node=.42*(dry*1000*(1.65+4.18*u[i])+3.1*(a[i]+b[i]+c[i]+d[i]+e[i]));
        double heat=(skin[i]-T[h])*min(.012*dt,min(.2*cp,.2*node));
        T[h]+=heat/cp; skin[i]-=heat/node;
        forces[h]+=push;*load-=push;*moment-=cross_product(arm,push);
        *error=max(*error,length);
    }
}

// Preserve the original mass-weighted grip, saturation, and velocity
// updates. Gather all old velocities before applying the indexed updates.
extern "C" void pull_nodes(int n,const I*id,const V*goal,const V*x,V*v,const double*u,
    const double*a,const double*b,const double*c,const double*d,const double*e,
    double dry,double dt,V*at,double*norm,V*power,V*updated){
    for(int j=0;j<n;j++){
        int i=id[j];V p=x[i],old=v[i];
        double m=dry*(1+u[i])+(a[i]+b[i]+c[i]+d[i]+e[i])*.001;
        V f=((goal[j]-p)*2550.-old*78.+V{0.,0.,9.81})*m;
        f=f*min(1.,m*140./max(1.e-12,f.length()));
        at[j]=p;norm[j]=f.length();power[j]={f.x*old.x,f.y*old.y,f.z*old.z};
        updated[j]=old+V{dt*f.x/m,dt*f.y/m,dt*f.z/m};
    }
    for(int j=0;j<n;j++)v[id[j]]=updated[j];
}
extern "C" int valid_tines(const Patch*patch,int n){
    bool taken[N/K]={};
    for(int p=0;p<n;p++){
        const Patch& a=patch[p];
        if(!(a.i>=0 && a.i<N-1 && a.i==floor(a.i) && int(a.i)%K!=K-1 &&
             a.t>=0 && a.t<=1) || taken[int(a.i)/K])return 0;
        taken[int(a.i)/K]=true;
        if(!(std::isfinite(a.limit)&&std::isfinite(a.goal.x)&&std::isfinite(a.goal.y)&&
             std::isfinite(a.goal.z)&&std::isfinite(a.force.x)&&std::isfinite(a.force.y)&&
             std::isfinite(a.force.z)&&std::isfinite(a.err)))return 0;
    }
    return 1;
}
