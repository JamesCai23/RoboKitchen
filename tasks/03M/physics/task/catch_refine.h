// Refinement of an existing PhysX interval, in metres and seconds.
// This does not filter any PhysX contacts. The native CCD solver still
// advances the whole scene. Separate the broad phases of the moving pile
// and the fixed tray so only a reachable pair can request subdivision.
namespace {
struct Sweep {
    Vec center, velocity, omega;
    double radius, travel, spin, sag;
    bool over;
    // The same three rigid orientations serve every potentially close
    // neighbour. Half-angle rotations are applied about the true COM.
    std::array<Vec,3> axis[3]; // [sample][local basis vector]
    Vec rotate(Vec u, double dt) const {
        if(spin==0.) return u;
        Vec n=omega*(1./spin);
        double t=spin*dt;
        return u*std::cos(t)+n.cross(u)*std::sin(t)+n*(n.dot(u)*(1.-std::cos(t)));
    }
    void prepare(const Vec* M,double dt){
        axis[0]={Vec{M[0].x,M[1].x,M[2].x},Vec{M[0].y,M[1].y,M[2].y},Vec{M[0].z,M[1].z,M[2].z}};
        for(int t=1;t<=2;t++)
            for(int k=0;k<3;k++)axis[t][k]=rotate(axis[t-1][k],.5*dt);
    }
    double support(const Vec* hull,int nv,int t,Vec n) const {
        Vec d{axis[t][0].dot(n),axis[t][1].dot(n),axis[t][2].dot(n)};
        double high=-INFINITY;
        for(int k=0;k<nv;k++) high=std::max(high,d.dot(hull[k]));
        return high;
    }
};
}
extern "C" double refinement(int nv,const Vec* hull,const double* pose,const Vec* M,
                            const Vec* vel,const Vec* omega,const double* radius,
                            const double* travel,const double* tray,double dt,int32_t* counts){
    constexpr int N=12;
    Sweep s[N];
    bool moving=false, in_zone=false;
    for(int i=0;i<N;i++){
        const double* p=pose+7*i;
        double x=p[0]-tray[0],y=p[1]-tray[1];
        in_zone|=p[2]<.89 && std::abs(x)<.13 && std::abs(y)<.13;
        auto &a=s[i];
        a.over=x*x+y*y<.122*.122;
        if(!a.over)continue;
        a.center={p[0],p[1],p[2]};a.velocity=vel[i];a.omega=omega[i];
        a.radius=radius[i];a.travel=travel[i];a.spin=std::sqrt(omega[i].dot(omega[i]));
        a.sag=a.radius*std::pow(a.spin*dt*.25,2)*.5;
        moving|=2.*dt*(std::sqrt(vel[i].dot(vel[i]))+a.spin*a.radius)>.0014;
    }
    if(!in_zone || !moving)return 1.;
    double need=1.;
    auto demand=[&](const double* g,double bend,double margin,double travel_limit,double theta){
        if(std::min({g[0],g[1],g[2]})>margin+bend)return 1.;
        double approach=2.*(std::max({g[0]-g[1],g[1]-g[2],0.})+2.*bend);
        return std::max(approach/travel_limit,theta/.22);
    };
    for(int i=0;i<N;i++){
        auto &a=s[i];if(!a.over)continue;
        a.prepare(M+3*i,dt);
        // Floor is stationary. Its broad phase must include gravity.
        double dz=a.center.z-tray[2];
        if(dz+std::min(0.,dt*(a.velocity.z-4.905*dt))<=a.radius+.0025+a.sag+1.e-12){
            ++counts[0];
            double gap[3];
            for(int k=0;k<3;k++){
                double t=k*dt*.5;
                gap[k]=dz+(a.velocity.z-4.905*t)*t-a.support(hull+nv*i,nv,k,{0,0,-1});
            }
            need=std::max(need,demand(gap,a.sag,.0025,a.travel,a.spin*dt));
        }
        for(int j=0;j<i;j++){
            const auto &b=s[j];if(!b.over)continue;
            ++counts[1];
            Vec d=a.center-b.center, dv=a.velocity-b.velocity;
            double len=std::sqrt(d.dot(d));
            Vec n=d*(1./std::max(1.e-15,len));
            double rate=n.dot(dv),bend=a.sag+b.sag;
            if(len+std::min(0.,rate*dt)>a.radius+b.radius+.0014+bend+1.e-12)continue;
            double travel_limit=std::min(a.travel,b.travel),theta=dt*std::max(a.spin,b.spin);
            // Upper bound on movement of either supporting vertex over the
            // interval, including spin. If already resolved, avoid both scans.
            double closing=dt*(std::max(0.,-rate)+a.spin*a.radius+b.spin*b.radius)+4.*bend;
            if(closing<travel_limit*need-1.e-12 && theta<.22*need-1.e-12)continue;
            ++counts[2];
            double gap[3];
            for(int k=0;k<3;k++)
                gap[k]=len+rate*(k*dt*.5)-a.support(hull+nv*i,nv,k,n*(-1.))-b.support(hull+nv*j,nv,k,n);
            double refine=demand(gap,bend,.0014,travel_limit,theta);
            if(refine<=need)continue;
            // A centre projection can overlap for oblique flakes separated
            // along a short axis. A fixed separating plane at all three
            // samples plus the rotational chord bound certifies the gap
            // throughout both half intervals. Common gravity cancels.
            bool separated=false;
            for(int k=0;k<6 && !separated;k++){
                Vec axis=(k<3?a:b).axis[1][k%3];
                if(axis.dot(d)<0)axis=axis*(-1.);
                separated=true;
                for(int t=0;t<3;t++){
                    double g=axis.dot(d+dv*(t*.5*dt))-a.support(hull+nv*i,nv,t,axis*(-1.))-b.support(hull+nv*j,nv,t,axis);
                    if(g<=.0014+bend+1.e-12){separated=false;break;}
                }
            }
            if(separated)++counts[3];
            else need=refine;
        }
    }
    return need;
}
