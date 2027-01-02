// Exact selected affine stages. Keep the authored float32 boundary between
// stages, the same double reduction order, and tight world-space extents.
#include <cmath>
#include <algorithm>
#include <limits>

template<bool Fused> inline double inner(double x, double y, double z, const double* t) {
    if constexpr (Fused) return std::fma(z,t[2],std::fma(y,t[1],x*t[0]));
    return ((x*t[0]+y*t[1])+z*t[2]);
}
template<bool Fused>
static void local(int n, const double* v, const double* t, const double* a, float* out) {
    for(int i=0;i<n;i++,v+=3,out+=3){
        for(int j=0;j!=3;j++) out[j]=float(inner<Fused>(v[0],v[1],v[2],t+3*j)+a[j]);
    }
}
template<bool Fused>
static void world(int n,const float* v,const double* t,const double* a,float* out,float* bb) {
    const float big=std::numeric_limits<float>::infinity();
    float lx=big,ly=big,lz=big,hx=-big,hy=-big,hz=-big;
    for(int i=0;i<n;i++,v+=3,out+=3) {
        double x=v[0]-a[0], y=v[1]-a[1], z=v[2]-a[2];
        float X=out[0]=float(inner<Fused>(x,y,z,t)+a[0]);
        float Y=out[1]=float(inner<Fused>(x,y,z,t+3)+a[1]);
        float Z=out[2]=float(inner<Fused>(x,y,z,t+6)+a[2]);
        lx=std::min(lx,X);ly=std::min(ly,Y);lz=std::min(lz,Z);
        hx=std::max(hx,X);hy=std::max(hy,Y);hz=std::max(hz,Z);
    }
    bb[0]=lx;bb[1]=ly;bb[2]=lz;bb[3]=hx;bb[4]=hy;bb[5]=hz;
}
extern "C" void material(int fused,int n,const double* v,const double* t,const double* a,float* out) {
    if(fused)local<true>(n,v,t,a,out);else local<false>(n,v,t,a,out);
}
extern "C" void rigid(int fused,int n,const float* v,const double* t,const double* a,float* out,float* bb) {
    if(fused)world<true>(n,v,t,a,out,bb);else world<false>(n,v,t,a,out,bb);
}
extern "C" void order(int fused,int n,const double* v,const double* t,double* out) {
    for(int i=0;i<n;i++,v+=3,out+=3)for(int j=0;j<3;j++){
        out[j]=fused?inner<true>(v[0],v[1],v[2],t+j*3):inner<false>(v[0],v[1],v[2],t+j*3);
    }
}
