// Same symmetric Gaussian contractions as scipy.ndimage (constant zero
// padding). Centre term first, then symmetric pairs from outside in.
// Keep exactly this order even where an adjacent cell is out of range.
#include <algorithm>
#include <array>
#include <cmath>
constexpr int N=65;
using Grid=std::array<double,N*N>;
static void axis(const double* src,double* dst,int r,const double* w) {
    for(int i=0;i<N;i++){
        double* row=dst+i*N;
        const double* x=src+i*N;
        for(int j=0;j<N;j++)row[j]=x[j]*w[0];
        for(int d=r;d>0;--d){
            const double* a=i>=d?x-d*N:nullptr;
            const double* b=i+d<N?x+d*N:nullptr;
            if(a && b){
                for(int j=0;j<N;j++)row[j]+=(a[j]+b[j])*w[d];
            }else{
                const double* side=a?a:b;
                for(int j=0;j<N;j++)row[j]+=side[j]*w[d];
            }
        }
    }
}
extern "C" void depth(const double* xy,int stride,const double* mass,int count,
                      int radius,const double* w,double dx,double* out){
    Grid data{},tmp;
    auto index=[dx](double x) {return std::clamp(int(std::nearbyint(x/dx))+N/2,0,N-1);};
    for(int j=0;j<count;j++,xy+=stride)data[index(xy[0])*N+index(xy[1])]+=mass[j];
    axis(data.data(),tmp.data(),radius,w);
    for(int i=0;i<N;i++)for(int j=0;j<N;j++)data[j*N+i]=tmp[i*N+j];
    axis(data.data(),tmp.data(),radius,w);
    for(int i=0;i<N;i++)for(int j=0;j<N;j++)out[i*N+j]=tmp[j*N+i]/(1000*(dx*dx));
}
