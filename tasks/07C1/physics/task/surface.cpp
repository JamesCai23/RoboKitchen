// Fused evaluation of Sheet.skin and contact_skin at the same 181 x 161
// quadrature sites. No history or state mutation. All inputs and results
// are double precision, in world metres and degrees Celsius.
#include <cmath>
#include <algorithm>
using std::clamp;
using std::min;
using std::max;
extern "C" void surface(int count,int n,int m,const double* tex,const double* cells,
             const double* xyz,const double* normal,const double* tool,
             double* positions,double* colors,double* rough,double* temps) {
    const int stride=n*m;
    const auto cp=cos(tool[3]),sp=sin(tool[3]),cb=cos(tool[7]),sb=sin(tool[7]);
    for(int i=0;i<count;i++) {
        auto local=[&](int channel){return tex[channel*count+i];};
        double u=local(0),v=local(1);
        int a=min(n-2,int(u)),b=min(m-2,int(v));
        u-=a;v-=b;
        auto sample=[&](int ch){
            auto p=cells+stride*ch+a*m+b;
            return (1-u)*((1-v)*p[0]+v*p[1])+u*((1-v)*p[m]+v*p[m+1]);
        };
        const double gel=sample(0),skin=sample(1),backed=sample(2);
        const double cells=local(2),fine=local(3),fleck=local(4),
             bubbles=local(5)*gel,mid=gel*max(0.,local(6)),sr=local(7),rim=local(8);
        double nz=normal[i*3+2];
        for(int f=0;f<2;f++){
            const int k=i+f*count;
            const double sign=f?1.:-1.,brown=sample(3+f);
            temps[k]=sample(7+f);
            double moisture=clamp(sample(5+f)*(1-.48*brown),0.,1.);
            double texture=.115*cells+.145*fine+.089*fleck-.32*bubbles;
            double dose=clamp(brown*(.87+texture)*clamp(1.17-.80*(sr*sr)-.24*rim,.14,1.),0.,1.);
            double grain=(.020*fleck+.024*fine+.015*cells)*(.27+.73*gel);
            colors[3*k]=clamp(.82+gel*.044-dose*.548+grain,.015,1.);
            colors[3*k+1]=clamp(.686+gel*.066-dose*.616+grain,.015,1.);
            colors[3*k+2]=clamp(.417+gel*.073-dose*.455+grain,.015,1.);
            rough[k]=clamp(.58-.39*moisture+.042*cells+.032*fine,.145,.61);
            double relief=(.00010*fine+.000062*fleck)*(.18+.82*gel);
            relief+=bubbles*(f?.00031:.00019)*(1-.6*brown);
            relief*=1-.84*backed*clamp(-nz*sign,0.,1.);
            double d=mid*(1-backed*clamp(-nz,0.,1.))+sign*(.5*skin+clamp(relief,-.12*skin,f?.00055:.00021));
            for(int j=0;j<3;j++)positions[3*k+j]=xyz[3*i+j]+normal[3*i+j]*d;
        }
        if(!tool[15])continue;
        // Both faces receive the maximum correction of the two. Keep the
        // same order of backing surfaces as in the vectorized reference.
        double *pair[2]={positions+3*i,positions+3*(i+count)};
        double push=0.;
        for(auto p:pair) {
            double x=p[0]-tool[0],y=p[1]-tool[1],z=p[2]-tool[2];
            double u=cp*x-sp*z,h=sp*x+cp*z,r=sqrt(u*u+y*y);
            if(r<.12955 && h>-.011)push=max(push,.004+max(0.,min(.1282,r)-.10891)*.944+.000023-h);
        }
        double lift=0.;
        for(auto p:pair){
            p[0]+=push*sp;p[2]+=push*cp;
            double x=p[0]-tool[8],y=p[1]-tool[9],r=sqrt(x*x+y*y);
            if(r<.1445)lift=max(lift,tool[10]+.005+.438*clamp(r-.10691,0.,.0357)+.00002-p[2]);
        }
        push=0.;
        for(auto p:pair) {
            p[2]+=lift;
            if(!tool[11])continue;
            double x=p[0]-tool[4],y=p[1]-tool[5],z=p[2]-tool[6];
            double u=cb*x-sb*z,h=sb*x+cb*z;
            if(fabs(y)<.0304 && u>tool[12]-.00035 && u<tool[13]+.00035 && h>-.032)
                push=max(push,tool[14]+.000038-h);
        }
        for(auto p:pair){p[0]+=push*sb;p[2]+=push*cb;}
    }
}
