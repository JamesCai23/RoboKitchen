// The 16-piece, pre-coating specialization of Material.step. One call advances
// ONE material step. Reuse the measured supports only during a quiescent hold.
#include <algorithm>
#include <cmath>
using std::min;
using std::max;
constexpr int N=16;
using Field=double[N];
struct Nodes {
    Field m,area,skin,core,shell,water,free,starch,oil,soak,wicked,blotted,wet,
          migrated,core_vapor,surface_vapor,peak,flash,cook,brown,fry1,fry2,
          crossings,prev,drip,buoyancy,low,high,over,bowl,base,fold;
};
struct Bath {
    double oilpot,Toil,oilset,Twater,bathwater,leached,towelwater,runoff,evaporated,
           oil_level,bath_level,power,steam,oil_steam;
};
static_assert(sizeof(Nodes)==32*N*sizeof(double) && sizeof(Bath)==14*sizeof(double));
static double heat(double &T,double cap,double energy,double water) {
    double vapor=min(water,max(0.,(T-100.)*cap+energy)/2256000.);
    T+=(energy-vapor*2256000.)/cap;
    return vapor;
}
extern "C" void hold_step(Nodes &s,Bath &b,double dt,double oil_z,double bowl_z) {
    const double pan_area=M_PI*(.085*.085), bowl_area=M_PI*(.113*.113);
    const double base=oil_z+b.oilpot/(915*pan_area);
    auto volume=[&](int i) {return s.m[i]/1090.-.60*((.066+.664)*s.m[i]-s.shell[i]-s.water[i])/1000.;};
    b.oil_level=base;
    b.bath_level=bowl_z+b.bathwater/(1000*bowl_area);
    Field bath,absorb;
    for (int it=0;it<5;++it) {
        double oil_displaced=0.,bath_displaced=0.;
        for (int i=0;i<N;++i) {
            double h=s.high[i]-s.low[i];
            s.wet[i]=s.over[i]*std::clamp((b.oil_level-s.low[i])/h,0.,1.);
            bath[i]=s.bowl[i]*std::clamp((b.bath_level-s.low[i])/h,0.,1.);
            oil_displaced+=s.wet[i]*volume(i);
            bath_displaced+=bath[i]*s.m[i];
        }
        b.oil_level=base+oil_displaced/pan_area;
        b.bath_level=bowl_z+(b.bathwater/1000+bath_displaced/1090)/bowl_area;
    }
    double lost=0.,film=0.,drain=0.,demand=0.;
    for (int i=0;i<N;++i) {
        if (b.oilpot<=.020) s.wet[i]=0.;
        bool immersed=s.wet[i]>.10;
        s.crossings[i]+=immersed && !s.prev[i];
        s.prev[i]=immersed;
        s.soak[i]+=dt*(bath[i]>.4);
        double starch=s.starch[i]*(1-std::exp(-dt*bath[i]/153));
        s.starch[i]-=starch; lost+=starch;
        double f=min(b.bathwater/N,max(0.,s.area[i]*.27-s.free[i])*bath[i]*min(1.,2*dt));
        s.free[i]+=f; film+=f;
        double d=max(0.,s.free[i]-s.area[i]*.034)*(1-std::exp(-dt*(1-bath[i])*.12));
        s.free[i]-=d; drain+=d; s.drip[i]=d/dt;
        absorb[i]=s.free[i]*(-std::expm1(-dt*(s.base[i]+s.fold[i])));
        demand+=absorb[i];
    }
    b.leached+=lost; b.bathwater-=film; b.runoff+=drain;
    double fraction=min(1.,max(0.,.032-b.towelwater)/max(1.e-16,demand));
    b.power=b.oilset ? std::clamp(55*(b.oilset-b.Toil)+4*(b.oilset-21.),0.,1950.) : 0.;
    double total_q=0.,uptake=0.,absorbed=0.;
    b.steam=b.oil_steam=0.;
    for (int i=0;i<N;++i) {
        double a=absorb[i]*fraction;
        s.blotted[i]+=a*s.fold[i]/max(s.base[i]+s.fold[i],1.e-12);
        s.free[i]-=a; s.wicked[i]+=a; absorbed+=a;
        double m=s.m[i],wet=s.wet[i];
        s.buoyancy[i]=volume(i)*9.81*wet*915;
        double qo=s.area[i]*305*wet*(b.Toil-s.skin[i]);
        double qa=s.area[i]*(12*(21.-s.skin[i])*(1-wet)*(1-bath[i])+100*bath[i]*(b.Twater-s.skin[i]));
        double qc=(s.skin[i]-s.core[i])*m*23.;
        double cap=(.074*m-(.0017*m-s.starch[i]))*1600+4180*(s.free[i]+s.shell[i])+s.oil[i]*2000;
        double wick=min(s.water[i],max(0.,.012*m-s.shell[i])*(-std::expm1(-dt*.012))*min(1.,s.water[i]/(.6*m)));
        s.water[i]-=wick; s.shell[i]+=wick; s.migrated[i]+=wick; cap+=4180*wick;
        s.skin[i]+=4180*wick*(s.core[i]-s.skin[i])/cap;
        double inside=heat(s.core[i],.196*m*1600+4180*s.water[i],qc*dt,s.water[i]);
        s.water[i]-=inside; s.core_vapor[i]+=inside; s.peak[i]=max(s.peak[i],s.core[i]);
        double evap=heat(s.skin[i],cap,(qo+qa-qc)*dt,s.free[i]+s.shell[i]);
        double mobile=min(s.free[i],evap);
        s.free[i]-=mobile; s.shell[i]=max(0.,s.shell[i]-(evap-mobile)); s.surface_vapor[i]+=evap;
        s.flash[i]=(inside+evap)/dt; b.steam+=s.flash[i]; b.oil_steam+=s.flash[i]*wet;
        s.cook[i]+=dt*max(0.,s.core[i]-64)/1600;
        s.brown[i]+=dt*max(0.,s.skin[i]-112)*wet/5100;
        double u=max(0.,.025*m-s.oil[i])*wet*dt/90;
        s.oil[i]+=u; uptake+=u; total_q+=qo;
        s.fry1[i]+=dt*(s.crossings[i]==1 && s.prev[i]);
        s.fry2[i]+=dt*(s.crossings[i]>=2 && s.prev[i]);
    }
    b.towelwater+=absorbed; b.evaporated+=dt*b.steam; b.oilpot-=uptake;
    b.Toil+=dt*(b.power-4*(b.Toil-21.)-total_q)/(650+b.oilpot*2000);
}
