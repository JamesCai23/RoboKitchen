// Per-substep feedback only. No pose or integration writes. Velocity from
// PhysX is float32. Keep the same damping precision as the NumPy controller.
#include <algorithm>
#include <cmath>
using namespace std;
static double limit(const double *v,double cap){
    double norm=sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
    return min(1.,cap/max(1.e-9,norm));
}
extern "C" void fixture(int n,int bar,int grater,const double *param,
        const float *pose,const float *velocity,const double *error,double *out){
    for(int j=0;j<n;j++){
        auto a=param+12*j;
        auto x=pose+7*j;
        auto v=velocity+6*j;
        auto f=out+3*j;
        auto t=f+3*n;
        bool tooth=(j==bar || j==grater);
        for(int k=0;k<3;k++){
            bool axial=tooth && k==2;
            f[k]=(a[k]-x[k])*(axial?2900.:245.) - v[k]*(axial?99.f:31.f);
            t[k]=a[3+k]*(error[3*j+k]*(tooth?1800.:390.) - v[3+k]*(tooth?80.f:36.f));
        }
        double scale=limit(f,a[7]);
        for(int k=0;k<3;k++)f[k]=(f[k]*scale)*a[6];
        f[2]+=a[6]*9.81;
        double force_scale=limit(f,a[8])*a[10], torque_scale=limit(t,a[9])*a[10];
        for(int k=0;k<3;k++){
            f[k]*=force_scale;
            t[k]*=torque_scale;
        }
    }
}

// Centroid and relative speed at the actual tooth. Row-major local-to-world
// rotation from the current tensor quaternion, lever arms in world metres.
static void spin(const float *v,const double *r,double *out){
    for(int k=0;k<3;k++){
        int l=(k+1)%3,m=(k+2)%3;
        out[k]=v[k]+(v[l+3]*r[m]-v[m+3]*r[l]);
    }
}
static double dot(const double *x,const double *y,int step=1){
    return x[0]*y[0]+x[step]*y[1]+x[2*step]*y[2];
}
extern "C" void tooth(int a,int g,int t,const float *pose,const float *vel,
        const double *rot,const double *offset,double *data){
    auto A=pose+7*a,G=pose+7*g,T=pose+7*t;
    auto R=rot+9*g;
    auto rel=data,speed=data+3,plane=data+6,ra=data+9,rg=data+12;
    double d[3],va[3],vg[3];
    for(int k=0;k<3;k++){
        d[k]=A[k]-G[k];
        plane[k]=(G[k]-T[k])-dot(rot+9*t+3*k,offset);
    }
    for(int k=0;k<3;k++)rel[k]=dot(R+k,d,3);
    double lip[]={rel[0],rel[1],.0065};
    for(int k=0;k<3;k++){
        double p=G[k]+dot(R+3*k,lip);
        ra[k]=p-A[k];
        rg[k]=p-G[k];
    }
    spin(vel+6*a,ra,va);
    spin(vel+6*g,rg,vg);
    for(int k=0;k<3;k++)d[k]=va[k]-vg[k];
    for(int k=0;k<3;k++)speed[k]=dot(R+k,d,3);
}
