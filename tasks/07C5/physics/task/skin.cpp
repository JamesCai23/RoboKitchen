// Display only. Interpolate every fine vertex from the currently deformed
// coarse ring and partition the original quads by the local liquid film.
#include <cmath>
#include <algorithm>
using std::clamp;
constexpr int W=448;
extern "C" void ring(int n,int nf,double wet,const double *p,const double *col,
    const double *cr,const double *micro,const double *rot,const int *quad,
    float *xyz,float *rgb,double *film,bool *mask){
    const double dose=std::min(.65,.36*wet),fraction=std::min(1.,wet/.44);
    for(int j=0;j<n;j++){
        int a=j/4,b=a+1-112*((a%112)==111);
        double u=.25*(j%4);
        auto lerp=[u](double x,double y){return x+(y-x)*u;};
        double c=lerp(cr[a],cr[b]);
        const double *m=micro+j*7;
        double w=clamp((m[0]+.15*m[1]-.35*c-.82+dose)*3,0.,1.)*fraction;
        film[j]=w;
        double h=c*(.000154*m[2]+.000046*m[3])*(1-.36*w)+.000061*w*c;
        double scale=1+c*(.31*m[3]+.12*m[2])-.055*w;
        for(int k=0;k<3;k++){
            double d=m[4]*rot[k]+m[5]*rot[k+3]+m[6]*rot[k+6];
            xyz[3*j+k]=lerp(p[3*a+k],p[3*b+k])+d*h;
            rgb[3*j+k]=clamp(lerp(col[3*a+k],col[3*b+k])*scale,.003,.98);
        }
    }
    for(int j=0;j<nf;j++){
        const int *f=quad+4*j;
        mask[j]=(film[f[0]]+film[f[1]]+film[f[2]]+film[f[3]])*.25>.22;
    }
}
extern "C" void normal(int n,const float *p,const int *delta,float *out){
    for(int j=0;j<n;j++){
        int a=j-1+W*(j%W==0),b=j+1-W*(j%W==W-1);
        int lo=j+delta[2*(j/W)],hi=j+delta[2*(j/W)+1];
        double x[3],y[3],z[3],s=0;
        for(int k=0;k<3;k++){
            x[k]=p[b*3+k]-p[a*3+k];
            y[k]=p[hi*3+k]-p[lo*3+k];
        }
        for(int k=0;k<3;k++){
            int l=(k+1)%3,m=(k+2)%3;
            z[k]=x[l]*y[m]-x[m]*y[l]; s+=z[k]*z[k];
        }
        s=1/std::max(1.e-12,std::sqrt(s));
        for(int k=0;k<3;k++)out[j*3+k]=z[k]*s;
    }
}
