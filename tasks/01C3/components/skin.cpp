// Evaluate the exact station-indexed float64 surface map and local normals.
// Keep the same order as einsum('ijk,ik->ij') followed by translation.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <cmath>

static double lane(const double* a,const double* b){
    // NumPy 2.5 reduces three contiguous scalars in two lanes.
#if defined(__aarch64__)
    return std::fma(a[2],b[2],a[0]*b[0])+a[1]*b[1];
#else
    return (a[0]*b[0]+a[2]*b[2])+a[1]*b[1];
#endif
}
extern "C" void vertices(int n,const std::int64_t* id,const double* xyz,
    const double* rot,const double* local,const double* normal,
    double* w,double* nw,double* extent){
    for(int j=0;j<3;++j) {
        extent[j]=std::numeric_limits<double>::infinity();
        extent[3+j]=-extent[j];
    }
    for(int i=0;i<n;++i) {
        const int s=int(id[i]);
        const double* r=rot+9*s;
        const double* v=local+3*i;
        const double* m=normal+3*i;
        for(int j=0;j<3;++j,r+=3) {
            double x=xyz[3*s+j]+lane(r,v);
            w[3*i+j]=x;
            nw[3*i+j]=lane(r,m);
            extent[j]=std::min(extent[j],x);
            extent[3+j]=std::max(extent[3+j],x);
        }
    }
}

// Candidate blocks follow the original mesh index order. Reject a block
// only when its exact vertex AABB is strictly farther than the best sample.
// A near tie between different temperatures must use SciPy's own tie order.
static inline double sq(double x){return x*x;}
static inline double d2(const double* x,const double* y){
    return (sq(x[0]-y[0])+sq(x[1]-y[1]))+sq(x[2]-y[2]);
}
extern "C" int sparse_thermal(int n,int m,const double* pts,const double* vals,
                              const double* xyz,double* output) {
    constexpr int B=32;
    const double inf=std::numeric_limits<double>::infinity();
    const double tol=1.+128*std::numeric_limits<double>::epsilon();
    // Maximum size for this direct query is bounded by the Python caller.
    double best[512],second[512];
    if(n<1||m<1||m>512)return 0;
    for(int j=0;j<m;j++){
        best[j]=second[j]=inf;
        output[j]=vals[0];
    }
    for(int k=0;k<n;k+=B){
        int end=std::min(n,k+B);
        double lo[3]={inf,inf,inf},hi[3]={-inf,-inf,-inf};
        for(int i=k;i<end;i++){
            for(int a=0;a<3;a++){
                lo[a]=std::min(lo[a],pts[3*i+a]);
                hi[a]=std::max(hi[a],pts[3*i+a]);
            }
        }
        for(int j=0;j<m;j++){
            const double *x=xyz+3*j;
            double box[3];
            for(int a=0;a<3;a++) box[a]=std::clamp(x[a],lo[a],hi[a]);
            if(d2(x,box)>tol*best[j])continue;
            for(int i=k;i<end;i++){
                const double d=d2(x,pts+3*i);
                if(d<best[j]){
                    if(vals[i]!=output[j])second[j]=best[j];
                    output[j]=vals[i];
                    best[j]=d;
                }else if(vals[i]!=output[j] && d<second[j])second[j]=d;
            }
        }
    }
    for(int j=0;j<m;j++)
        if(!std::isfinite(best[j])||second[j]<=tol*best[j])return 0;
    return 1;
}

// Static bind indices can be published as one launch per animal. Every
// original mesh retains its own extent and its own prim attributes.
extern "C" void parts(int n,const std::int64_t *cuts,const std::int64_t* station,
    const double* xyz,const double* rot,const double* local,const double* normal,
    double* w,double* nw,double* extent){
    for(int i=0;i<n;i++){
        const int v=int(cuts[i]);
        vertices(int(cuts[i+1])-v,station+v,xyz,rot,local+3*v,normal+3*v,
                 w+3*v,nw+3*v,extent+6*i);
    }
}
