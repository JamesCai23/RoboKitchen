// One call per 1/240 s substep, before PhysX advances. All vectors SI, xyz.
// This is the same six flap and filling solve as repair101's Packing.solve.
#include <algorithm>
#include <cmath>
using std::min;
using std::max;
namespace {
struct V3 {
    double x,y,z;
    V3 operator+(V3 b) const {return {x+b.x,y+b.y,z+b.z};}
    V3 operator-(V3 b) const {return {x-b.x,y-b.y,z-b.z};}
    V3 operator*(double s) const {return {x*s,y*s,z*s};}
    double dot(V3 b) const {return std::fma(z,b.z,std::fma(y,b.y,x*b.x));}
    double norm() const {return std::sqrt(dot(*this));}
};
using Flag=unsigned char;
struct Fields {
    const V3 *p,*v;
    const double *angle,*spin,*length,*notch,*gel,*dust;
    double *gap,*packed,*slip,*load,*peakLoad,*strain;
    Flag *hinge,*bond,*shed,*captured;
    double *walls;
    V3 *shear;
    double *opening,*press,*work,*rate,*peakSlip,*adhesion,*reg;
};
}
extern "C" double compress_pockets(const Fields *s,V3 *force,double *torque,
    double dt,double tack,double scrub,int packing,int lifted,double *events){
    std::fill_n(events,12,0.);
    for(int j=0;j<6;++j){
        const int k=j+6;
        const double gap=s->gap[j];
        auto event=[&](int type){
            events[2*j]+=type;
            events[2*j+1]=gap;
        };
        double &lo=s->walls[2*j], &hi=s->walls[2*j+1];
        lo=hi=s->load[j]=0;
        s->shear[j]={};
        if(j==packing || s->captured[j]){
            const V3 n={0,-std::sin(s->angle[j]),std::cos(s->angle[j])};
            V3 off=n*(.008+gap*.5);
            off.x=.24*s->length[j];
            const V3 d=s->p[k]-s->p[j]-off;
            const V3 dv=s->v[k]-s->v[j]-V3{0,-off.z,off.y}*s->spin[j];
            const double dz=d.dot(n),vn=dv.dot(n),slip=d.norm();
            s->reg[j]=slip;
            if(j==packing && !s->captured[j] && lifted && !s->shed[j] && s->hinge[j]
               && s->notch[j]>.84 && gap>.018 && slip<.0045 && dv.norm()<.085){
                s->captured[j]=1;
                event(1);
            }
            if(s->captured[j]){
                if(slip>.007 || !s->hinge[j]){
                    event(2);
                    s->captured[j]=s->bond[j]=0;
                    s->shed[j]=1;
                } else {
                    // Two unilateral pads. The moving upper pad includes flap damping.
                    const double half=.012-.00165*s->gel[j];
                    const double lower=half-gap*.5-dz,upper=half-gap*.5+dz;
                    const double free=s->opening[j]-19*gap;
                    lo=lower>0 ? std::clamp(245*lower-.83*vn,0.,2.4) : 0.;
                    hi=upper>0 ? std::clamp((245*upper+.83*(vn-free/3.59))/(1+.83/3.59),0.,2.4) : 0.;
                    s->press[j]+=min(lo,hi)*dt;
                    if(j==packing){
                        s->packed[j]=min(1.,s->press[j]/.125);
                        if(!s->bond[j] && s->packed[j]>.24 && min(lo,hi)>.06){
                            s->bond[j]=1;
                            event(4);
                        }
                    }
                    double limit=.48*(lo+hi);
                    if(s->bond[j])limit+=.04+1.1*tack*s->packed[j]+.38*s->dust[j]+.43*s->gel[j];
                    s->adhesion[j]=limit;
                    const V3 vt=dv-n*vn;
                    const V3 tangential=(d-n*dz)*(-235)-vt*1.60;
                    s->shear[j]=tangential*min(1.,limit/(tangential.norm()+1.e-12));
                    const V3 f=s->shear[j]+n*(lo-hi);
                    force[k]=force[k]+f;
                    force[j]=force[j]-f;
                    torque[j]+=off.z*f.y-off.y*f.z;
                    s->slip[j]=slip;
                    s->peakSlip[j]=max(s->peakSlip[j],slip);
                    s->load[j]=f.norm();
                    s->peakLoad[j]=max(s->peakLoad[j],s->load[j]);
                    const double rel=vn-s->rate[j];
                    scrub+=dt*(.83*(vn*vn*(lower>0)+rel*rel*(upper>0))+
                               min(1.60*vt.dot(vt),limit*vt.norm()));
                }
            }
        }
        const double drag=.79+(s->captured[j]?2.8:0.);
        s->rate[j]=(s->opening[j]+hi-19*gap)/drag;
        s->gap[j]+=dt*s->rate[j];
        s->work[j]+=s->opening[j]*s->rate[j]*dt;
        s->strain[j]=s->gap[j]/(.5*s->length[j])*.21+s->load[j]*.004;
        if(s->strain[j]>.17)s->hinge[j]=0;
    }
    return scrub;
}

// One evaluation of the 27 unilateral supports per physical substep.
// Input and output arrays are contiguous and borrowed only for this call.
namespace {
struct Supports {
    const V3 *p,*v;
    const double *mass,*angle,*soft,*gap;
    const Flag *active,*bond;
    Flag *pan,*plate;
    double *normal,*torque;
    V3 *force;
    const double *radius,*length;
    const V3 *landmarks;
};
}
extern "C" int support_forces(const Supports *s,int released,double *gap_and_load){
    enum {Knife=12,Spoon,Lid,Onion,Herb,Bowl,Sieve,FirstCup};
    const auto p=s->p, v=s->v;
    const V3 *l=s->landmarks;
    const auto board=l[0],hob=l[1],dish=l[2],mix=l[3],foot=l[4];
    auto over=[](V3 a,V3 b,double radius){
        double x=a.x-b.x,y=a.y-b.y;
        return std::sqrt(x*x+y*y)<radius;
    };
    double z[27];
    std::fill_n(z,27,.927);
    std::fill(z+FirstCup,z+27,.934);
    z[Knife]=board.z;
    z[Lid]=over(p[Lid],hob,.1)?l[5].z:l[6].z;
    z[Onion]=over(p[Onion],mix,.077)?mix.z+.023:l[7].z;
    z[Herb]=l[8].z;
    z[Bowl]=l[9].z;
    if(released){z[Knife]=l[10].z;z[Spoon]=l[11].z;z[Sieve]=l[12].z;}
    bool serving=over(p[Herb],dish,.135);
    if(serving)z[Herb]=dish.z;
    int on=-1;
    for(int i=0;i<6;i++){
        double c=std::cos(s->angle[i]),sn=std::sin(s->angle[i]),r=s->radius[i];
        bool pan=over(p[i],hob,.137),plate=over(p[i],dish,.142);
        double floor=pan?hob.z:(plate?dish.z:board.z);
        z[i]=floor+(c>=0?r*std::abs(sn):r*(1-.07*s->soft[i])+(-c)*s->gap[i]*.98);
        // The herb curl reacts against the previous substep's plated supports.
        if(serving && plate && c<-.95 && s->plate[i]){
            V3 d=p[Herb]+foot-p[i];
            if(std::abs(d.x)<s->length[i]*.42 && std::abs(d.y)<r*.8){
                double h=p[i].z+d.y*sn/c-foot.z;
                if(h>z[Herb]){on=i;z[Herb]=h;}
            }
        }
        bool resting=z[i]-p[i].z>-.0018;
        s->pan[i]=pan && resting;
        s->plate[i]=plate && resting;
        int k=i+6;
        z[k]=s->bond[i]?.80:(over(p[k],mix,.076)?mix.z+.011:
                             (over(p[k],hob,.145)?.992:.945)+.007);
    }
    gap_and_load[0]=p[Herb].z-z[Herb];
    if(over(p[Herb],hob,.14))z[Herb]=hob.z+.002;
    gap_and_load[1]=0;
    for(int i=0;i<27;i++){
        double depth=z[i]-p[i].z,m=s->mass[i];
        bool hit=depth>=-1.e-5;
        double n=hit?std::clamp(25600*depth-210*v[i].z,0.,100.)*m:0.;
        s->normal[i]=n;
        auto &f=s->force[i];
        f.z+=n;
        double speed=std::sqrt(v[i].x*v[i].x+v[i].y*v[i].y);
        double friction=min(52*m,.42*n/(speed+1.e-9));
        f.x-=v[i].x*friction;
        f.y-=v[i].y*friction;
        if(i<6 && !s->active[i] && std::abs(std::cos(s->angle[i]))>.65)
            s->torque[i]-=n*std::clamp(.012*std::sin(2*s->angle[i]),-.009,.009);
        if(i==Lid && hit && v[i].z<-.025)gap_and_load[1]=n;
    }
    if(on>=0)s->force[on].z-=s->normal[Herb];
    return on;
}
