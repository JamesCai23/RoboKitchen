// Same 5 x 5 finite-volume network and order of updates as Heat.evolve.
// One call per control, including each individual 50 ms thermostat interval.
// Nothing from a prior control is extrapolated. All temperatures are deg C.
#include <algorithm>
#include <cmath>
using namespace std;
namespace {
inline double sat(double x){return clamp(x,0.,1.);}
}
// The air balance depends only on the measured hinges and previous air.
// A bowl on the counter exchanges heat with the room, never this air.
extern "C" double oven_step(double air, double dial, double door){
    const double dt=.05, target=21+179*sat(dial/71);
    air+=dt*(target>air?min(5.6,(target-air)*.13):(target-air)*.008);
    return air-dt*.014*sat(door/69)*(air-21);
}
extern "C" void thermal(int count, int inside, int tray, int rack, int cover, int bake, int cool, int defer_air,
    double dial, double door, double score, double hydrated, const double *wt,
    const double *mass, double *T, double *m, double *set, double *brown, double *s){
    double &air=s[0], &pan=s[1], &wire=s[2], &linen=s[3], &gas=s[4], &crack=s[5];
    double &loss=s[6], &energy=s[7], &q=s[8], &steam=s[9], &hot=s[10], &rest=s[11];
    const double dt=.05, h=bake?dt*6.5:dt;
    const double path[]={.90,1.,1.38,1.+.89*score,1.14}, k[]={3.2,3.85,3.8,3.0};
    for(int j=0;j<count;++j){
        if(!defer_air)air=oven_step(air,dial,door);
        if(bake) hot+=dt*6.5;
        if(cool) rest+=dt;
        if(hydrated<=.01)continue;
        pan+=h*((inside?air:21.)-pan)*(inside?1./32:1./110);
        wire+=h*(21-wire)/260;
        double flow[25]={}, f[25];
        for(int i=0;i<25;++i)f[i]=m[i]/mass[i];
        for(int a=0;a<5;++a)for(int b=0;b<4;++b){
            int i=5*a+b;
            double g=wt[a]*k[b]*path[a]*(1+.15*gas);
            double flux=g*(.43+.57*min(1.,min(f[i],f[i+1])*3.5))*(T[i+1]-T[i]);
            flow[i]+=flux;flow[i+1]-=flux;
            double dm=(f[i+1]-f[i])*wt[a]*.038*h;
            m[i]+=dm;m[i+1]-=dm;
        }
        double lateral[20];
        for(int i=0;i<20;++i){ lateral[i]=(T[i+5]-T[i])*.069;flow[i]+=lateral[i]; }
        for(int i=0;i<20;++i)flow[i+5]-=lateral[i];
        const double lower=tray?pan:(rack?wire:21.),upper=inside?air:(cover?linen:21.);
        double base=0,skin=0;
        for(int a=0;a<5;++a){
            int i=5*a;
            double u=wt[a]*(tray?3.1:(rack?.76:.42))*(lower-T[i]);
            double v=wt[a]*(inside?1.95:(cover?1.2:.93))*(upper-T[i+4]);
            base+=u;skin+=v;flow[i]+=u;flow[i+4]+=v;
        }
        if(tray)pan-=h*base/453;
        if(rack)wire-=h*base/228;
        if(cover)linen+=h*((21-linen)*2.2-skin)/174;
        for(int i=11;i<=13;++i)flow[i]+=(upper-T[i])*(inside?.089:.075);
        double evap=0,core=0,skin_set=0;
        q=0;
        for(int i=0;i<25;++i){
            q+=flow[i];
            double cap=mass[i]*.548*1.62+m[i]*4.18;
            T[i]+=h*flow[i]/cap;
            double exposed=(i%5==0||i%5==4)?1.:(i/5==2?.55:0.);
            double e=min(m[i]*.96,max(T[i]-99.,0.)*cap/2260+
              h*exposed*mass[i]*.000105*max(T[i]-42.,0.)/58*(cover?.18:1.));
            m[i]-=e;T[i]-=e*2260/cap;evap+=e;
            set[i]+=(1-set[i])*(-expm1(-h*max(T[i]-61.,0.)*.00085))*hydrated;
            brown[i]+=(1-brown[i])*(-expm1(-h*max(T[i]-117.,0.)*.000044*max(1-f[i]*4,0.)));
            if(i%5==2)core+=T[i];
            if(i%5==4)skin_set+=set[i];
        }
        energy+=h*q;loss+=evap;steam=evap/h;
        core/=5;skin_set/=5;
        double reaction=hydrated*sat((core-24)/41);
        gas+=(.1+.9*sat((core-52)/35)-gas)*(-expm1(-h*.0064*reaction));
        double strain=max(0.,gas-.17-.08*skin_set);
        crack+=(1-crack)*(-expm1(-h*strain*.008*score));
    }
}
