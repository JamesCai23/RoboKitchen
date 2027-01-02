// Material-space optical layer only. No shared state, USD calls or simulation
// advancement here. Every bin uses the current mobile mass and centroid.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
using std::max;

extern "C" int layer(int n,int nf,int nb,int leaf,const double *xyz,
    const int *quads,const double *area,const double *normal,const float *grain,
    const double *bins,double vol,double total_area,
    float *surface,int *active,double *alpha,float *opacity,double *stats) {
    thread_local std::vector<double> height,weight;
    height.assign(n,0.);weight.resize(n);
    for(int b=0;b<nb;++b){
        const double *v=bins+4*b;
        if(v[3]<=0)continue;
        const double x=v[0]/v[3], y=v[1]/v[3], z=v[2]/v[3];
        int anchor=0;
        double best=1.e30;
        for(int j=0;j<n;j++){
            const double dx=xyz[3*j]-x,dy=xyz[3*j+1]-y,dz=xyz[3*j+2]-z;
            const double d=dx*dx+dy*dy+dz*dz;
            if(d<best){best=d;anchor=j;}
        }
        const double *a=xyz+3*anchor;
        const double radius=std::clamp(std::sqrt((v[3]+.66*vol)/(3.141592653589793*.00031)),.014,.084);
        double sum=0;
        for(int j=0;j<n;j++){
            const double dx=(xyz[3*j]-a[0])/(leaf?1.35:1.);
            const double dy=(xyz[3*j+1]-a[1])/(leaf?.78:1.32);
            const double dz=xyz[3*j+2]-a[2];
            const double span=dx*dx+dy*dy+dz*dz*1.4;
            const double f=max(0.,1.-span/(radius*radius*2.3)+grain[3*j]+grain[3*j+1]);
            weight[j]=f*std::sqrt(f);
            sum+=weight[j]*area[j];
        }
        sum=max(sum,1.e-20);
        for(int j=0;j<n;j++)height[j]+=v[3]*weight[j]/sum;
    }
    const double cap=max(.00036,vol/total_area*1.09);
    for(int it=0;it<6;it++){
        double excess=0,den=0;
        bool overflow=false;
        for(int j=0;j<n;j++){
            const double e=max(0.,height[j]-cap);
            overflow|=e>0;
            excess+=area[j]*e;
            height[j]-=e;
        }
        if(!overflow)break;
        for(int j=0;j<n;j++){
            weight[j]=(cap-height[j])*(.028+std::sqrt(height[j]/cap));
            den+=weight[j]*area[j];
        }
        const double factor=excess/max(den,1.e-20);
        for(int j=0;j<n;j++)height[j]+=weight[j]*factor;
    }
    double volume=0,covered=0,peak=0,integral=0,mesh=0;
    for(int j=0;j<n;j++){
        height[j]*=grain[3*j+2];
        if(height[j]<.000014)height[j]=0;
        else covered+=area[j];
        volume+=area[j]*height[j];
    }
    if(covered==0)return -1;
    const double scale=vol/max(volume,1.e-20);
    for(int j=0;j<n;j++){
        const double h=height[j]*scale;
        alpha[j]=-std::expm1(-h/.00134);
        const double op=std::clamp(.085+.92*alpha[j],.085,.87);
        opacity[j]=float(op);
        for(int c=3*j;c<3*j+3;c++)surface[c]=float(xyz[c]+normal[c]*(h+.000014));
        peak=max(peak,h);
        integral+=area[j]*op;
        mesh+=area[j]*h;
    }
    stats[0]=mesh;stats[1]=peak;stats[2]=covered;stats[3]=integral;
    int count=0;
    for(int j=0;j<nf;j++,quads+=4){
        if(height[quads[0]] || height[quads[1]] || height[quads[2]] || height[quads[3]]){
            std::copy_n(quads,4,active+4*count++);
        }
    }
    return count;
}

// Blend in double and convert only the final USD attribute to float.
extern "C" void blend(int nr,const int *sizes,const double *const *regions,const double *alpha,float *rgb) {
    constexpr double dressing[3]={.94,.89,.765};
    for(int r=0;r<nr;r++){
        const double *base=regions[r];
        for(int j=0;j<sizes[r];j++){
            double t=.19+.64*alpha[j];
            for(int c=0;c<3;c++)rgb[3*j+c]=float(base[3*j+c]*(1-t)+dressing[c]*t);
        }
        rgb+=3*sizes[r];
        alpha+=sizes[r];
    }
}

// Seat a particle on the same discrete surface, preserving first-winner ties.
extern "C" int seat(int n,const double *xyz,double x,double y,double bias){
    double best=1.e30;
    int index=0;
    for(int j=0;j<n;j++){
        double dx=xyz[3*j]-x,dy=xyz[3*j+1]-y;
        double score=dx*dx+dy*dy-bias*xyz[3*j+2];
        if(score<best){best=score;index=j;}
    }
    return index;
}

// Stable counting sort of visible rays. Sparse/out-of-range instance IDs use
// the general NumPy path. No depth/ID quantization or registration changes.
extern "C" int group_rays(int n,const uint32_t *ids,const float *depth,
                          int64_t *pixels,uint32_t *codes,int64_t *offset){
    constexpr unsigned limit=16384;
    thread_local int next[limit];
    std::fill_n(next,limit,0);
    unsigned largest=0;
    for(int i=0;i<n;i++)if(depth[i]>0 && depth[i]<15){
        if(ids[i]>=limit)return -1;
        largest=max(largest,ids[i]);
        ++next[ids[i]];
    }
    int index=0,groups=0;
    for(unsigned uid=0;uid<=largest;uid++)if(next[uid]){
        codes[groups]=uid;
        offset[groups++]=index;
        auto count=next[uid];
        next[uid]=index;
        index+=count;
    }
    offset[groups]=index;
    for(int i=0;i<n;i++)if(depth[i]>0 && depth[i]<15)pixels[next[ids[i]]++]=i;
    return groups;
}
