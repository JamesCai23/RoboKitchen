// CPU surface interpolation. Indexed vertices are always from this exposure.
// No downsampling, view-dependent pruning, approximation, or frozen fields.
#include <algorithm>
#include <cmath>
#include <limits>
#include <thread>
#include <vector>
namespace {
constexpr int fields=27;
template<class F> void parallel(int n,F body){
    int count=std::min(4,1+n/2400);
    std::thread pool[3];
    for(int i=1;i<count;i++) pool[i-1]=std::thread(body,i*n/count,(i+1)*n/count);
    body(0,n/count);
    for(int i=1;i<count;i++) pool[i-1].join();
}
struct Point {
    double p[3];
    int idx;
};
struct Node {
    double lo[3],hi[3],split;
    int start,end,axis=-1,l,r;
};
struct Nearest {
    double d2[8];
    int index[8],count=0;
    double limit() const {return count<8?std::numeric_limits<double>::infinity():d2[7];}
    void add(int i,double d){
        if(d>=limit())return;
        int j=std::min(count,7);
        while(j && d<d2[j-1]){
            index[j]=index[j-1]; d2[j]=d2[j-1]; --j;
        }
        d2[j]=d; index[j]=i;
        if(count<8)++count;
    }
};
struct Tree {
    std::vector<Point> pts;
    std::vector<Node> nodes;
    Tree(const double *inputs,int m):pts(m){
        for(int i=0;i<m;i++){
            auto p=inputs+i*fields;
            pts[i]={{p[0],p[1],p[2]},i};
        }
        nodes.reserve(2*m);
        build(0,m);
    }
    int build(int start,int end){
        int index=int(nodes.size());
        Node &node=nodes.emplace_back();
        node.start=start;node.end=end;
        for(int j=0;j<3;j++)node.lo[j]=node.hi[j]=pts[start].p[j];
        for(int i=start+1;i<end;i++)for(int j=0;j<3;j++){
            node.lo[j]=std::min(node.lo[j],pts[i].p[j]);
            node.hi[j]=std::max(node.hi[j],pts[i].p[j]);
        }
        if(end-start<=12)return index;
        int a=0;
        for(int j=1;j<3;j++)if(node.hi[j]-node.lo[j]>node.hi[a]-node.lo[a])a=j;
        int mid=(start+end)/2;
        std::nth_element(pts.begin()+start,pts.begin()+mid,pts.begin()+end,
                         [a](const Point &p,const Point &q){return p.p[a]<q.p[a];});
        node.axis=a; node.split=pts[mid].p[a];
        node.l=build(start,mid);node.r=build(mid,end);
        return index;
    }
    void find(int index,const float *x,Nearest &best) const {
        const Node &node=nodes[index];
        double lower=0;
        for(int i=0;i<3;i++){
            double v=std::max(0.,std::max(node.lo[i]-x[i],x[i]-node.hi[i]));
            lower+=v*v;
        }
        if(lower>best.limit())return;
        if(node.axis>=0){
            bool left=x[node.axis]<node.split;
            find(left?node.l:node.r,x,best);
            find(left?node.r:node.l,x,best);
            return;
        }
        for(int i=node.start;i<node.end;i++){
            auto &p=pts[i];
            double u=p.p[0]-x[0],v=p.p[1]-x[1],w=p.p[2]-x[2];
            best.add(p.idx,u*u+v*v+w*w);
        }
    }
};
}
#include "fields.h"
extern "C" void sample_cpu(const float *v,int n,const double *mix,int m,
                           const double *axes,const double *base,int label,int pale,SampleField *out) {
    const Tree tree(mix,m);
    parallel(n,[&](int start,int end){
        for(int i=start;i<end;i++){
            Nearest near;
            tree.find(0,v+3*i,near);
            for(int j=0;j<near.count;j++)near.d2[j]=std::sqrt(near.d2[j]);
            evaluate(v+3*i,near.count,near.index,near.d2,mix,axes,base,label,pale,out[i]);
        }
    });
}
