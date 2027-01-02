// Exact bounded nearest vertex for a single immutable thermal surface.
// The grid only selects candidates. Positions and distances stay in metres.
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdint>
#pragma GCC optimize ("fp-contract=off")
using namespace std;
using Point=double[3];
constexpr double scale=512.; // exactly representable 1.953125 mm cells
static int bin(double x) { return int(floor(x*scale)); }

extern "C" bool nearest(int n,const Point* p,int m,const int64_t* pixels,
                         const float *depth, const Point *axes, double fx,
                         double limit,double* distance,int* index) {
    int lo[3]={},hi[3]={},size[3];
    for(int d=0;d<3;++d){
        double a=p[0][d],b=a;
        for(int i=0;i<n;++i){
            const double x=p[i][d];
            if(!(abs(x)<32))return false;
            a=min(a,x); b=max(b,x);
        }
        lo[d]=bin(a);hi[d]=bin(b);
        size[d]=hi[d]-lo[d]+1;
        if(size[d]>128)return false;
    }
    auto cell=[&](int x,int y,int z){
        return ((z-lo[2])*size[1]+(y-lo[1]))*size[0]+(x-lo[0]);
    };
    vector<int> head(size[0]*size[1]*size[2],-1),next(n);
    for(int i=0;i<n;++i){
        int &h=head[cell(bin(p[i][0]),bin(p[i][1]),bin(p[i][2]))];
        next[i]=h;h=i;
    }
    for(int r=0;r<m;++r){
        // Evaluate the registered ray only as it is queried. Preserve
        // the former NumPy order, half-pixel centres and double arithmetic.
        const auto pixel=pixels[r];
        const double x=((pixel%288)*4+2.5-576)/fx;
        const double y=(324-(pixel/288)*4-2.5)/fx;
        Point q;
        for(int d=0;d<3;++d)
            q[d]=axes[0][d]+(axes[2][d]*x+axes[3][d]*y+axes[1][d])*depth[pixel];
        double best=limit*limit;
        int id=-1;
        bool tie=false;
        auto visit=[&](int c){
            for(int i=head[c];i>=0;i=next[i]){
                double x=p[i][0]-q[0],y=p[i][1]-q[1],z=p[i][2]-q[2];
                double d=x*x+y*y+z*z;
                if(d<best){best=d;id=i;tie=false;}
                else if(d==best && id>=0)tie=true;
            }
        };
        int home[3],a[3],b[3];
        for(int d=0;d<3;++d){
            if(!(abs(q[d])<64))return false;
            home[d]=clamp(bin(q[d]),lo[d],hi[d]);
        }
        int c=cell(home[0],home[1],home[2]);
        visit(c);
        // Include every cell touching the current search sphere, with a
        // conservative margin for roundoff at bin faces. No distance epsilon.
        double reach=sqrt(best)+1e-12;
        for(int d=0;d<3;++d){
            a[d]=max(lo[d],bin(q[d]-reach));
            b[d]=min(hi[d],bin(q[d]+reach));
        }
        for(int z=a[2];z<=b[2];++z)
            for(int y=a[1];y<=b[1];++y)
                for(int x=a[0];x<=b[0];++x){
                    int other=cell(x,y,z);
                    if(other!=c)visit(other);
                }
        if(tie)return false; // retain SciPy's original tie ordering
        distance[r]=id<0?INFINITY:sqrt(best);
        index[r]=id<0?n:id;
    }
    return true;
}

// Stable ascending part-ID buckets, with native scanline order within each
// part. Unknown IDs remain in the list, just as in the NumPy fallback.
extern "C" bool group_pixels(const uint32_t* parts,int n,int64_t* order) {
    constexpr int limit=4096;
    int offset[limit]={};
    for(int i=0;i<n;++i) {
        if(parts[i]>=limit)return false;
        ++offset[parts[i]];
    }
    int pos=0;
    for(auto& count:offset) {
        const int len=count;
        count=pos;
        pos+=len;
    }
    for(int i=0;i<n;++i)order[offset[parts[i]]++]=i;
    return true;
}
