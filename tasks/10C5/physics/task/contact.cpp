// Fuse short array passes at 240 Hz. Preserve NumPy's operation order,
// including the three separate filling reactions and the slip threshold.
#include <algorithm>
#include <cmath>
#include <cstdint>
#pragma GCC optimize ("fp-contract=off")
using namespace std;
using Vec = double[3];
static inline double norm(const Vec &a) {
    return sqrt(a[0]*a[0]+a[1]*a[1]+a[2]*a[2]);
}

extern "C" void contact(const Vec *p,const Vec *v,Vec *force,const double *mass,
    const int64_t *ids,const Vec *offset,const double *cs,const double *sn,
    const double *omega,const double *bond,uint8_t *attached,const uint8_t *onboard,
    const uint8_t *pick,const double *rest,const double *wound,const double *limit,
    const double *board,const double *pan,const double *plate,double *normal,
    double *pan_distance,int grip,int held,int cut,int slip) {
    bool embedded[36]={};
    for(int j=0;j<8;++j) {
        Vec err[3],rel[3],sum={};
        double load=0.;
        for(int r=0;r<3;++r) {
            int b=j*3+r, i=ids[b];
            const auto &a=offset[b];
            Vec d={a[0],cs[j]*a[1]-sn[j]*a[2],sn[j]*a[1]+cs[j]*a[2]};
            for(int u=0;u<3;++u) {
                err[r][u]=(p[j][u]+d[u])-p[i][u];
                rel[r][u]=v[j][u]-v[i][u];
            }
            rel[r][1]-=omega[j]*d[2];
            rel[r][2]+=omega[j]*d[1];
            attached[b]&=norm(err[r])<.014;
            load+=mass[i]*attached[b];
            embedded[i]=attached[b] || onboard[i-8] || (j==held && pick[b]);
        }
        Vec common;
        for(int u=0;u<3;++u) common[u]=force[j][u]/(mass[j]+load);
        common[2]+=max(0.,9.81-common[2]);
        double cap=j==grip?.77:bond[j]*.87;
        for(int r=0;r<3;++r) {
            int b=3*j+r,i=ids[b];
            Vec f;
            for(int u=0;u<3;++u) f[u]=mass[i]*(11200*err[r][u]+90*rel[r][u]+common[u]);
            double scale=min(1.,cap/(norm(f)+1e-12))*attached[b];
            for(int u=0;u<3;++u) {
                force[i][u]+=f[u]*scale;
                sum[u]+=f[u]*scale;
            }
        }
        for(int u=0;u<3;++u) force[j][u]-=sum[u];
    }
    if(slip && attached[21]) force[ids[21]][0]+=1.07;
    for(int i=0;i<36;++i) {
        double x=p[i][0],y=p[i][1];
        double level=(abs(x-board[0])<=.245 && abs(y-board[1])<=.196)?board[2]:.915;
        auto distance=[&](const double *q){
            double dx=x-q[0],dy=y-q[1];return sqrt(dx*dx+dy*dy);
        };
        double dist=distance(pan);
        if(i<8)pan_distance[i]=dist;
        if(dist<.122)level=pan[2];
        if(distance(plate)<.148)level=plate[2];
        double radius=i<8?.0128+.0029*min(1.,wound[i]/limit[i]):
                      (cut && i>=16 && i<32?.0044:rest[i]);
        double gap=level+radius-p[i][2];
        double a=gap>-.00016 && !embedded[i]?clamp(23800*gap-148*v[i][2],0.,260.):0.;
        normal[i]=a*mass[i];
        force[i][2]+=normal[i];
        for(int u=0;u<2;++u)force[i][u]-=mass[i]*clamp(v[i][u]*61,-a*.48,a*.48);
    }
    fill(normal+36,normal+44,0.);
}

// Same order as the final NumPy norm, cap and power reductions.
// This runs after blade backing, for every actor at each 1/240 s step.
extern "C" void apply_limits(const Vec *f, const Vec *v, const double *limits,
                             Vec *applied, double *work, double h) {
    for (int i=0; i<44; ++i) {
        const double scale=min(1.,limits[i]/(norm(f[i])+1.e-12));
        double power=0.;
        for(int d=0; d<3; ++d) {
            applied[i][d]=f[i][d]*scale;
            power+=applied[i][d]*v[i][d];
        }
        work[i]+=power*h;
    }
}

// Fold the eight tool servos into one pass without changing the individual
// caps, blade assistance, load sites, gravity or equal and opposite forces.
extern "C" double servos(const Vec *p,const Vec *v,Vec *f,const double *mass,
        const Vec *dest,const Vec *reaction,const double *bowl,int axis,double assist) {
    double actuator=0;
    for(int i=36;i<44;++i){
        double cap=mass[i]*162;
        for(int d=0;d<3;++d){
            bool blade=i==36 && d==axis;
            double control=mass[i]*((blade?16500.:2950.)*(dest[i][d]-p[i][d])
                                  -(blade?196.:91.)*v[i][d]+(d==2?9.81:0.));
            control=clamp(control-(blade?assist:0.),-cap,cap);
            if(blade)actuator=control;
            f[i][d]=control+reaction[i][d];
        }
    }
    for(int d=0;d<3;++d)f[39][d]+=bowl[d];
    return actuator;
}

// The 32 edges include both stalk joints and all carrot interfaces.
// Accumulate all left reactions first, then all right, exactly as add.at.
extern "C" void joints(const Vec *p,const Vec *v,Vec *force,const double *m,
        const int64_t (*edges)[3],const Vec *rest,const double *cut,int count) {
    Vec joint[32];
    for(int i=0;i<count;++i){
        int a=edges[i][0],b=edges[i][1];
        double reduced=(m[b]*m[a])/(m[b]+m[a]);
        double k=(1.-cut[edges[i][2]])*reduced;
        for(int d=0;d<3;++d) {
            joint[i][d]=k*(2200*((p[b][d]-p[a][d])-rest[i][d])+70*(v[b][d]-v[a][d]));
            force[a][d]+=joint[i][d];
        }
    }
    for(int i=0;i<count;++i)
        for(int d=0;d<3;++d)force[edges[i][1]][d]-=joint[i][d];
}

// Same vented basket spring/drag, supported weight and reactions. The
// separate loading comb trajectory retains the general NumPy calculation.
extern "C" void basket(const Vec *p,const Vec *v,Vec *force,const double *m,
        const Vec *offset,const uint8_t *onboard,Vec &reaction,double weight) {
    for(int r=0;r<24;r++){
        const int i=8+r;
        Vec f;
        for(int d=0;d<3;d++)
            f[d]=m[i]*(6500*((p[43][d]+offset[r][d])-p[i][d])+
                       112*(v[43][d]-v[i][d])+(d==2?9.81:0.));
        double scale=onboard[r]*min(1.,.85/(1e-12+norm(f)));
        for(int d=0;d<3;d++){
            f[d]*=scale;
            force[i][d]+=f[d];
            reaction[d]-=f[d];
        }
    }
    for(int d=0;d<3;d++) force[43][d]+=reaction[d]+(d==2?weight:0.);
}
