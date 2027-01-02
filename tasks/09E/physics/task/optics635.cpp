// CPU display geometry only. Same vertex order, finite differences, clipping,
// normalization and float conversion as the Python USD front end.
#include <algorithm>
#include <cmath>
#include <limits>
#include <cstdint>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

namespace {
using Num = double;
struct Vec { Num x, y, z; };
static_assert(sizeof(Vec) == 3*sizeof(Num));
inline Vec minus(Vec a, Vec b) {return {a.x-b.x,a.y-b.y,a.z-b.z};}
inline Vec direction(Vec a) {
    const Num n = std::max(std::sqrt(a.x*a.x+a.y*a.y+a.z*a.z),1.e-12);
    return {a.x/n,a.y/n,a.z/n};
}
inline Vec lerp(Vec a, Vec b, Num t) {
    return {a.x+t*(b.x-a.x),a.y+t*(b.y-a.y),a.z+t*(b.z-a.z)};
}
inline void store(float *to, Vec v) {to[0]=float(v.x);to[1]=float(v.y);to[2]=float(v.z);}
struct Emit {
    float *xyz,*normal;
    Vec lo{INFINITY,INFINITY,INFINITY}, hi{-INFINITY,-INFINITY,-INFINITY};
    int size=0;
    void put(Vec p, Vec n) {
        store(xyz+3*size,p);
        store(normal+3*size,n);
        lo={std::min(lo.x,p.x),std::min(lo.y,p.y),std::min(lo.z,p.z)};
        hi={std::max(hi.x,p.x),std::max(hi.y,p.y),std::max(hi.z,p.z)};
        size++;
    }
    void extent(float *out) const {store(out,lo);store(out+3,hi);}
};
inline Vec at(const double *v,int p){return {v[3*p],v[3*p+1],v[3*p+2]};}
struct Vertex {Vec xyz,n;};
}

extern "C" void optical_vessel(int rings,int columns,int sides,
    const double *top,const double *wall,float *xyz,float *normal,float *extent) {
    Emit out{xyz,normal};
    for(int i=0;i<rings;i++) for(int j=0;j<columns;j++){
        int p=i*columns+j;
        Vec dr=minus(at(top,p+(i+1<rings ? columns:0)),at(top,p-(i ? columns:0)));
        if(i && i+1<rings) dr={dr.x*.5,dr.y*.5,dr.z*.5};
        Vec da=minus(at(top,p+1-(j+1==columns ? columns:0)),at(top,p-1+(j ? 0:columns)));
        Vec cross={dr.y*da.z-dr.z*da.y,dr.z*da.x-dr.x*da.z,dr.x*da.y-dr.y*da.x};
        out.put(at(top,p),direction(cross));
    }
    for(int i=0;i<sides;i++) for(int j=0;j<columns;j++){
        Vec e=at(top,(rings-1)*columns+j);
        out.put(at(wall,i*columns+j),direction({e.x,e.y,0.}));
    }
    out.extent(extent);
}

// Only the uniform counter grid uses this kernel. The basin keeps its exact
// nonuniform rim derivatives in counter.publish_film. Traverse both triangle
// fans in NumPy enumeration order, including every crossing vertex.
extern "C" int optical_film(int rows,int cols,const double *x,const double *y,const double *h,
    double bed,double level,double dy,double dx,int limit,
    int32_t *counts,float *xyz,float *normal,float *extent,int32_t *nverts){
    Emit out{xyz,normal};
    auto vertex=[&](int p) {
        const int j=p/cols,i=p%cols;
        const int u=i ? p-1:p, v=i+1<cols ? p+1:p;
        const int a=j ? p-cols:p,b=j+1<rows ? p+cols:p;
        const double gx=(h[v]-h[u])/(dx*(v-u));
        const double gy=(h[b]-h[a])/(dy*((b-a)/cols));
        return Vertex{{x[p],y[p],bed+h[p]},direction({-gx,-gy,1.})};
    };
    int nf=0;
    for(int side=0;side<2;side++) for(int j=0;j+1<rows;j++) for(int i=0;i+1<cols;i++){
        int p=j*cols+i, q=side?p+cols+1:p+1, r=side?p+cols:p+cols+1;
        if(!(bed+h[p]>level || bed+h[q]>level || bed+h[r]>level))continue;
        if(nf>=limit) return -1;
        Vertex tri[3]={vertex(p),vertex(q),vertex(r)};
        int before=out.size;
        for(int k=0;k<3;k++) {
            Vertex a=tri[k?k-1:2],b=tri[k];
            bool wet=b.xyz.z>level;
            if((a.xyz.z>level)!=wet){
                double t=(level-a.xyz.z)/(b.xyz.z-a.xyz.z);
                out.put(lerp(a.xyz,b.xyz,t),lerp(a.n,b.n,t));
            }
            if(wet) out.put(b.xyz,b.n);
        }
        counts[nf++]=out.size-before;
    }
    if(nf) out.extent(extent);
    *nverts=out.size;
    return nf;
}
