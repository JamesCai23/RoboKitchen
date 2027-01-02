// Material-space equivalent of Sheet.update. Every original vertex on both
// surfaces is sampled. No animation table, phase switch or solver writes.
#include <algorithm>
#include <cmath>
#include <new>
#include <cstring>
using namespace std;
static inline double sat(double v){return clamp(v,0.,1.);}
constexpr double pi=3.14159265358979323846, R=.01335;
struct Tissue {
    double l,x,fat,fold,wide,fine,bundle,edge,thin,texture,fiber,lip,seam,holes,raw[3];
};
struct State {
    double wound,angle,loss,thick,width,x,y,z,floor,normal,oil,soy,tack;
};
struct Site {
    double fit,si,co,men,map,f;
    int b,k;
    bool wound;
};
// Private scratch per sheet. Only the winding geometry and the
// angular meniscus weights are independent of current heat and load.
static_assert(sizeof(Site)==64 && alignof(Site)<=alignof(double));
extern "C" int evaluate(int n,const Tissue* tissue,const double* hull,const State* arg,
    const double* fields,double* pts,float* color,double* temp,double* cooked,double* stats,Site* sites,double* sums,int rebuild,
    float* display, const double* prev, const float* prevDisplay, const float* prevColor) {
    // Temperature-only updates still sample each of the two physical layers.
    if(rebuild==2){
        for(int i=0;i<n;i++){
            const auto &s=sites[i];
            auto ring=[&](const double *v){
                return v[s.k]+s.f*(v[(s.k+1)%12]-v[s.k]);};
            temp[n+i]=ring(fields);
            temp[i]=s.wound?ring(fields+12):temp[n+i];
        }
        return 0;
    }
    const State q=*arg;
    double ca=cos(q.angle), sa=sin(q.angle), count[12]={}, total[12]={};
    bool all=true;
    if(!rebuild){
        copy_n(sums,12,count);copy_n(sums+12,12,total);all=sums[24]!=0;
    }else{
        for(int i=0;i<n;i++){
            const auto &a=tissue[i];
            Site &s=*new(sites+i) Site;
            double u=a.l/R;
            double phi=min(0.,u-q.wound);
            s.si=sin(phi);s.co=cos(phi);
            s.wound=u<=q.wound+1e-6 && q.wound>1e-6;
            all=all&&s.wound;
            double t=phi*6/pi;t-=12*floor(t/12);
            s.k=min(11,int(t));s.f=t-s.k;s.b=int(t+.5)%12;
            int idx=min(179,int((s.k+s.f)*15));
            s.fit=hull[idx]+((s.k+s.f)*15-idx)*(hull[(idx+1)%180]-hull[idx]);
            bool ext=u>q.wound-2*pi || a.edge>.47;
            // Match the original contraction order, including the rounded seam term.
            s.men=fma(a.lip,fma(.54,fma(-s.si,sa,s.co*ca),1.18),1.18*a.seam);
            s.map=ext&&s.wound?clamp(.80-.098*a.fold-.044*a.bundle+.071*a.wide+.52*a.holes+s.men,.18,3.48):0;
            count[s.b]+=ext;
            total[s.b]+=s.map;
        }
        copy_n(count,12,sums);copy_n(total,12,sums+12);sums[24]=all;
    }
    // Constant for a whole sector between changes of winding or angle.
    double norm[12];
    for(int b=0;b<12;b++)norm[b]=count[b]/max(.001,total[b]);
    // A transverse row shares angular samples except at the irregular
    // lips. Compare the exact material coordinate before reusing a sample.
    int last=-1;
    double fraction=-1.,C=0,in=0,done=0,crust=0,w=0,pressure=0,film=0;
    double moist=0,oil=0,shine=0,hmax=0,hm=0,nh=0,low=1e10;
    for(int i=0;i<n;i++){
        const auto &a=tissue[i]; const auto &s=sites[i];
        auto ring=[&](int j){const double *v=fields+12*j;
            return v[s.k]+s.f*(v[(s.k+1)%12]-v[s.k]);};
        if(last!=s.k || fraction!=s.f){
            last=s.k;fraction=s.f;
            C=ring(0);in=ring(1);done=ring(2);crust=ring(3);w=sat(ring(4)/.019);
            pressure=1-exp(-ring(5)/6);film=ring(6);
        }
        double top=q.thick*(1-.40*q.loss)*(1+.041*a.fold+.087*a.fat+.027*a.bundle)*a.thin;
        double base=fma(.000092,a.fold,s.fit+sat((a.l/R-2*pi+.032)/.37)*q.thick*(1-.4*q.loss)+.00013*a.wide);
        double h=film*.001*s.map*norm[s.b]/(1140.*(q.width*.91)*R*pi/6);
        double wet=h==0?0:1-exp(-h/.00015);
        moist+=w;oil+=q.oil*pressure;shine+=wet;hmax=max(hmax,h);
        if(s.men>.96){hm+=h; nh++;}
        double rough=a.texture*(.67+.28*done+.17*(1-w))*(1-.68*wet);
        double x=a.x*(1-.038*done-q.loss*.19)+.00045*done*a.fold*a.edge;
        auto surface=[&](int j,double rad,double flat){
            double y=s.wound?rad*s.si:a.l-R*q.wound,z=s.wound?-rad*s.co:flat;
            pts[3*j]=q.x+x; pts[3*j+1]=q.y+y*ca-z*sa;
            double height=q.z+y*sa+z*ca;
            pts[3*j+2]=q.normal>.005?max(q.floor,height):height;
        };
        surface(i,base,.947-q.z+max(.00027,top+rough+.00013*a.wide));
        surface(n+i,base+max(.00020,top+rough)+h,.947-q.z);
        low=min(low,pts[3*(n+i)+2]);
        double marks=crust*(.79+.235*a.wide+.24*a.fold+.20*a.fine+.078*a.bundle+.26*pressure-.40*a.fat);
        double density=h*1000*(.18+6*q.soy+.85*q.tack);
        constexpr double meat[]={.719,.495,.329},fat[]={.20,.233,.23},brown[]={.213,.058,.012},
            absorb[]={.52,1.56,3.03},sheen[]={.021,.005,.001};
        for(int c=0;c<3;c++){
            double full=(meat[c]+a.fat*fat[c])*a.fiber;
            double flesh=a.raw[c]+(full-a.raw[c])*done;
            double mark=brown[c]*a.fiber*(1-.61*sat((marks-.86)*2.3));
            flesh+=(mark-flesh)*sat(marks);
            if(h!=0)flesh=flesh*exp(-density*absorb[c])+wet*sheen[c];
            double inner=s.wound?a.raw[c]+(full-a.raw[c])*sat((in-46)/21):flesh;
            color[3*i+c]=clamp(inner,.002,.99);color[3*(n+i)+c]=clamp(flesh,.002,.99);
        }
        temp[i]=s.wound?in:C; temp[n+i]=C; cooked[i]=done;
    }
    if(q.normal>.005 && all){
        double reach=min({q.thick+.00016,low-q.floor,q.normal*.006});
        for(int i=n;i<2*n;i++){
            double &z=pts[3*i+2];double a=sat(1-(z-low)/.0038);
            z-=reach*a*a;
        }
        low-=reach;
    }
    stats[0]=max(.136,.383-(.087*moist+.125*oil+.204*shine)/n);
    stats[1]=min(.96,(.13*moist+.34*oil+1.32*shine)/n);
    stats[2]=max(.101,.224-(.051*oil+.188*shine)/n);
    stats[3]=shine/n; stats[4]=hmax*1000;stats[5]=hm*1000/max(nh,1.);stats[6]=(low-q.floor)*1000;
    // Test equality without allocating or scanning boolean masks. Only
    // convert changed world samples. None of the published arrays is mutable.
    int changed=0;
    if(!prev || memcmp(pts,prev,n*6*sizeof(double))){
        changed|=1;
        for(int i=0;i<n*6;++i)display[i]=float(pts[i]);
        if(!prevDisplay || memcmp(display,prevDisplay,n*6*sizeof(float)))changed|=2;
    }
    if(!prevColor || memcmp(color,prevColor,n*6*sizeof(float)))changed|=4;
    return changed;
}
