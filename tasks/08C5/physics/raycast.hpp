// A front pixel is eligible only at a native depth hit and in its measured
// physical instance. No raster output, inverse pose or layer is reused.
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <algorithm>
namespace radiometry {
using std::clamp;
static inline std::uint16_t encode(double c) {
    return std::uint16_t(clamp(std::nearbyint((c+273.15)*100.),1.,65535.));
}
static inline void map(const double* m,const double* v,double* y) {
    for(int i=0;i<3;i++)y[i]=(v[0]*m[i]+v[1]*m[i+3])+v[2]*m[i+6];
}
static inline double protein(int side,int part,const double* h,const double* dim,
                             const double* frac,const double* const* fields){
    const double scale=std::sqrt(.350/(.2724424316533563+.26676995042720936));
    const double u=(h[0]/dim[0]+side*(.045*scale))/(.1*scale),y=h[1]/dim[1];
    const double mid=.009*std::sin(2.8*u+.3)+.004*std::cos(6*u);
    const double v=(y<mid*scale)?-1.:1.;
    const double breadth=.073*std::sqrt(std::max(.006,1-u*u));
    const double edge=(mid+v*breadth*(1+.065*std::sin(5*u+2*v)+.04*std::cos(11*u-3*v)))*scale;
    const double d=(y-mid*scale)/std::max(.002,v*(edge-mid*scale));
    int i=clamp(int(std::abs(u)*9),0,8), j=clamp(int((d+1)*13/2),0,12);
    int site=13*i+j,layer=part==1?4:0;
    if(part==2){
        double f=(h[2]+fields[1][site]-fields[2][site])/fields[3][site];
        while(layer<4&&frac[layer]<f)++layer;
    }
    return fields[0][site*5+layer];
}
}
extern "C" int live_temperature(const float* depth,const std::uint32_t* labels,const int* code,
    const double* fixed,const double* pose,const double* const* fields,int n,
    int paper_count,unsigned short* out,int* hits){
    using namespace radiometry;
    constexpr int W=288,H=162;
    const double *cam=pose+2,*plate=pose+14,*dim=pose+17,*frac=pose+21,*bodies=pose+25;
    int valid=0;
    for(int k=0;k<H*W;++k){
        auto index=labels[k];
        const double z=depth[k];
        if(index>=std::uint32_t(n)||code[index]<0||!std::isfinite(z)||z<=0)continue;
        hits[index]++;valid++;
        int kind=code[index];
        if(kind==0){out[k]=encode(fixed[index]);continue;}
        double ray[]={((4*(k%W)+2.5-576)/pose[0])*z,((324-4*(k/W)-2.5)/pose[1])*z,-z},p[3];
        map(cam,ray,p);
        for(int j=0;j<3;++j)p[j]+=cam[9+j];
        if(kind==8){
            int i=clamp(int(std::nearbyint((p[0]-plate[0])/plate[2]))+70,0,140);
            int j=clamp(int(std::nearbyint((p[1]-plate[1])/plate[2]))+70,0,140);
            out[k]=encode(fields[8][141*i+j]);
            continue;
        }
        int j=(kind-1)/3;
        auto b=bodies+12*j;
        for(int l=0;l<3;++l)p[l]-=b[l];
        double q[3];map(b+3,p,q);
        if(kind==7){
            double best=1.e20;int arg=0;
            for(int t=0;t<paper_count;++t){
                const double* v=fields[9]+3*t;
                double dx=v[0]-q[0],dy=v[1]-q[1],dz=v[2]-q[2];
                double d=dx*dx+dy*dy+dz*dz;
                if(d<best){best=d;arg=t;}
            }
            out[k]=encode(fields[10][arg]);continue;
        }
        out[k]=encode(protein(j?1:-1,(kind-1)%3,q,dim+2*j,frac,fields+4*j));
    }
    return valid;
}
