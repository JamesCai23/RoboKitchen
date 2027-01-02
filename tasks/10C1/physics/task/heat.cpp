// 50 ms heat steps. Inputs fixed only for the duration of one existing
// control batch. Keep the original double operation order, including the
// pan composition update and all 12 independent tissue histories.
#include <cmath>
#include <algorithm>
extern "C" void heat_steps(int steps,int lid,int tissue,double g,double power,
    double limit,double mix,double *state,double *pan,double *evap,
    const double *present,const double *chunk,double *core,double *soft,double *brown){
    double &plate=state[0],&bulk=state[1],&cover=state[2],&surface=state[3],
           &heat=state[4],&latent=state[5],&boil=state[6],&steam=state[7],
           &juice=state[8],&coat=state[9];
    constexpr double dt=.05;
    double conduction[12];
    if(tissue)for(int j=0;j<12;++j)conduction[j]=dt*(1+.55*mix)/(2.8+chunk[j]*1.48);
    for(int k=0;k<steps;++k){
        double a=plate,b=bulk;
        bool wet=g>40;
        double q=g>.001?(a-b)*((wet?76:18)+65*mix):0.;
        double W=power?std::max(0.,std::min(power,(limit-a)*125)):0.;
        heat+=W*dt;
        plate+=dt*(W-q-1.13*(a-21))/630.;
        if(g<.001)continue;
        cover+=dt*((lid?5.2*(b-cover):0)-.91*(cover-21))/230;
        surface+=dt*((b-surface)*(1.1+mix*4)-(lid?.012:.034)*(surface-21));
        double f=wet?std::clamp((b-66.)/32,0.,1.):0.;
        boil=std::clamp((b-97.6)*.58,0.,1.)*std::clamp((a-b)*.25,0.,1.);
        double loss=wet?(.012*f+.115*boil)*(lid?.16:1.):0.;
        double energy=q-(b-21)*(lid?.82:1.73)-loss*2257;
        if(lid)energy-=5.2*(b-cover);
        double cap=g*(wet?3.9:2.1);
        double extra=wet?std::max(0.,(b-99.8)*cap+dt*energy):0.;
        bulk+=(energy*dt-extra)/cap;
        double dm=std::min(g*.001,dt*loss+extra/2257);
        if(dm>0){
            double v=pan[0]+pan[1]+pan[2]+pan[3]+pan[4];
            if(v>0){
                for(int j=0;j<5;++j){
                    double e=pan[j]*(dm/v);
                    pan[j]-=e;
                    evap[j]+=e;
                }
                g-=dm;
                latent+=dm*2257;
            }
        }
        steam+=dt*((loss+.11*boil)*(lid?.22:1.)-steam*.83);
        if(tissue){
            for(int j=0;j<12;++j){
                core[j]+=(bulk-core[j])*present[j]*conduction[j];
                double rate=std::clamp((core[j]-66)/30,0.,1.35);
                soft[j]+=(1-soft[j])*dt*std::pow(rate,1.8)/(j<9?213.:135.);
                brown[j]+=(1-brown[j])*dt*present[j]*std::max(0.,a-105)*.00016;
            }
            // Same pairwise reduction as the nine contiguous tomato rows.
            double sum=((soft[0]+soft[1])+(soft[2]+soft[3]))+
                       ((soft[4]+soft[5])+(soft[6]+soft[7]))+soft[8];
            juice=std::pow(sum/9,1.38);
        }
        coat+=dt*(1-coat)*mix*std::min(1.,pan[8]/9)*1.9;
    }
}
