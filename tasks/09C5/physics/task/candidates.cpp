// Only cull seeds with a separating hull plane. Resolve actual contact,
// adhesion, speed and impact in the original order and arithmetic in Seeds.
#include <cstdint>
#include <cmath>
#include <algorithm>
extern "C" int nearby(int n, const int64_t *free_ids, const double *xyz,
                      const int64_t *owner, const double *p, const double *r,
                      int faces, const double *eq, double support, int64_t *out){
    int count=0;
    bool possible=false;
    for(int j=0;j<n;++j){
        auto index=free_ids[j];
        if(owner[index]!=-2)continue;
        const double *q=xyz+3*index;
        double x=q[0]-p[0],y=q[1]-p[1],z=q[2]-p[2];
        if(std::abs(x)>=.054||std::abs(y)>=.056||std::abs(z)>=.050)continue;
        // Keep the full original broad-phase array if any grain might
        // hit. NumPy uses different dot products for a one-row batch.
        out[count++]=index;
        if(possible)continue;
        double u=x*r[0]+y*r[3]+z*r[6];
        double v=x*r[1]+y*r[4]+z*r[7];
        double w=x*r[2]+y*r[5]+z*r[8];
        // Any uncertainty at the surface goes to the original matrix test.
        bool separated=false;
        for(int f=0;f<faces;f+=8){
            const double *e=eq+4*f;
            if(u*e[0]+v*e[1]+w*e[2]+e[3]>support+1.e-10){
                separated=true;
                break;
            }
        }
        possible=!separated;
    }
    return possible ? count : 0;
}

// Exact drop planner maxima, without a dense [candidate, sample] skyline.
extern "C" void sweep(int n, int samples, const int64_t *a, const int64_t *b,
                      const int64_t *x, const int64_t *y,const double *height,
                      const double *lower,double *floor,double *peak){
    for(int j=0;j<n;++j){
        const double *h=height+(90+a[j])*181+90+b[j];
        double z=-INFINITY,top=-INFINITY;
        for(int i=0;i<samples;++i){
            double v=h[x[i]*181+y[i]];
            top=std::max(top,v);
            z=std::max(z,v-lower[i]);
        }
        floor[j]=z; peak[j]=top;
    }
}

// Dot products stay in the same NumPy matmul. Reduce all vertical half-space
// intersections directly, without sorting or copying either face subset.
extern "C" void profiles(int m, int n, const double *projected,
                         const double *bias, const double *dz,
                         double *lower, double *upper) {
    for (int i=0;i<m;++i){
        double lo=-INFINITY,hi=INFINITY;
        for(int k=0;k<n;++k){
            if (std::abs(dz[k])<=1.e-7)continue;
            double z=(-bias[k]-projected[i*n+k])/dz[k];
            if (dz[k]<0.)lo=std::max(lo,z);
            else hi=std::min(hi,z);
        }
        lower[i]=lo;
        upper[i]=hi;
    }
}
