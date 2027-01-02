#include <cmath>
#include <cstdint>

// Registered, current optical sample at the centre of each four-pixel cell.
extern "C" int project_regions(const float* depth, const std::int16_t* shape,
        const bool* surface, const double* up, const double* offset,
        const std::uint16_t* code, const double* u, const double* v,
        std::uint16_t* readings, std::int16_t* measured, const int objects) {
    int count=0;
    for (int y=0; y<162; ++y) {
        for (int x=0; x<288; ++x) {
            const int i=288*y+x;
            const double z=depth[i];
            if (!(z>0) || !std::isfinite(z)) {
                readings[i]=0;
                continue;
            }
            const int k=shape[i];
            if (k<0) {
                readings[i]=surface[i] ? 29515 : 0;
                continue;
            }
            if (k>=objects) return -1;
            const double slope=(up[3*k]*u[x]+up[3*k+1]*v[y])+up[3*k+2];
            readings[i]=code[2*k+(offset[k]+z*slope>0.)];
            measured[count++]=static_cast<std::int16_t>(k);
        }
    }
    return count;
}

#include <algorithm>
#include <limits>

// One inventory census per native solve. Preserve the centre screen, the
// actual 36 inclined wall planes, floor and lip limits of Geometry.inside.
extern "C" void inventory(const double* pose, const double* basis,
        const int* actor, const double* vertices, const int* begin,
        const double* planes, double* ranges, int count, int box) {
    const double *R=basis+9*box;
    const double *p=pose+7*box;
    const double *wall=planes+36*4*box;
    for(int i=0;i<count;++i) {
        const double *q=pose+7*actor[i], *M=basis+9*actor[i];
        double c[3], transform[9];
        for(int j=0;j<3;++j) {
            c[j]=(q[0]-p[0])*R[j]+(q[1]-p[1])*R[j+3]+(q[2]-p[2])*R[j+6];
        }
        ranges[2*i]=ranges[2*i+1]=0;
        if(std::abs(c[0])>=.080||std::abs(c[1])>=.080||c[2]<=0.||c[2]>=.056) continue;
        for(int a=0;a<3;++a)for(int j=0;j<3;++j)
            transform[3*a+j]=M[a]*R[j]+M[a+3]*R[j+3]+M[a+6]*R[j+6];
        double lo[3]={1.,1.,1.},hi[3]={-1.,-1.,-1.};
        for(int k=begin[i];k<begin[i+1];++k) {
            const double *v=vertices+3*k;
            for(int j=0;j<3;++j) {
                double u=v[0]*transform[j]+v[1]*transform[3+j]+v[2]*transform[6+j]+c[j];
                lo[j]=std::min(lo[j],u);
                hi[j]=std::max(hi[j],u);
            }
        }
        if(lo[2]<.003||hi[2]>.052) continue;
        bool fits=true;
        for(int h=0;h<36&&fits;++h) {
            const double *n=wall+4*h;
            double bound=0.;
            for(int j=0;j<3;++j) bound+=n[j]*(n[j]<0?hi[j]:lo[j]);
            if(bound-n[3]>=-.001) continue;
            for(int k=begin[i];k<begin[i+1];++k) {
                const double *v=vertices+3*k;
                double distance=0.;
                for(int j=0;j<3;++j)
                    distance+=n[j]*(v[0]*transform[j]+v[1]*transform[j+3]+v[2]*transform[j+6]+c[j]);
                if(distance-n[3]<-.001) { fits=false;break; }
            }
        }
        if(fits){ranges[2*i]=lo[2];ranges[2*i+1]=hi[2];}
    }
}
#include "bond.hpp"
