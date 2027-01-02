// Area-weighted vertex normals. Retain float32 edges and face cross products
// and float64 sums in face-corner order, matching the original bincount.
#include <cmath>
#include <algorithm>
#include <vector>
#include <array>
extern "C" void smooth(const float *p, int n, const int *idx, int m, float *out, float *bounds){
    for(int i=0;i<3;++i) bounds[3+i]=bounds[i]=p[i];
    for(int i=3;i<3*n;i+=3)for(int k=0;k<3;k++){
        bounds[k]=std::min(bounds[k],p[i+k]);
        bounds[3+k]=std::max(bounds[3+k],p[i+k]);
    }
    // Private scratch for each surface worker. All entries are overwritten
    // before use; outputs belong to the exposure, never to this pool.
    static thread_local std::vector<std::array<float,3>> normals;
    static thread_local std::vector<std::array<double,3>> sum;
    normals.resize(m);
    sum.assign(n,{0.,0.,0.});
    for(int i=0;i<m;++i){
        auto a=idx+4*i;
        float x[3],y[3];
        for(int j=0;j<3;j++){
            x[j]=p[3*a[2]+j]-p[3*a[0]+j];y[j]=p[3*a[3]+j]-p[3*a[1]+j];
        }
        normals[i]={x[1]*y[2]-x[2]*y[1],x[2]*y[0]-x[0]*y[2],x[0]*y[1]-x[1]*y[0]};
    }
    for(int k=0;k<4;k++)for(int i=0;i<m;i++){
        auto& v=sum[idx[4*i+k]];
        for(int j=0;j<3;j++)v[j]+=normals[i][j];
    }
    for(int i=0;i<n;i++){
        auto v=sum[i];
        const double mag=std::max(1.e-16,std::sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]));
        for(int j=0;j<3;j++)out[3*i+j]=v[j]/mag;
    }
}
