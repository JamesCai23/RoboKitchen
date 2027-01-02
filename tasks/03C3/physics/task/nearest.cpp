// A per-instance cell list for the measured 3-D ray hits. The unvisited
// region is discarded only when its XY lower bound exceeds the 3-D best.
// Outliers return -1 to request a full tree query with the same vertices.
#include <cmath>
#include <vector>
#include <algorithm>
extern "C" void closest(const float* p,int n,const double* q,int m,int* indices,double* distance){
    constexpr double scale=512.;
    auto cell=[](double x){return int(std::floor(x*scale));};
    int x0=512,y0=512,x1=-512,y1=-512;
    std::fill(indices,indices+m,-1);
    for(int i=0;i<n;i++){
        if(!(std::abs(p[3*i])<1 && std::abs(p[3*i+1])<1))return;
        int x=cell(p[3*i]),y=cell(p[3*i+1]);
        x0=std::min(x,x0);y0=std::min(y,y0);x1=std::max(x,x1);y1=std::max(y,y1);
    }
    int ny=y1-y0+1;
    std::vector<int> head((x1-x0+1)*ny,-1),next(n);
    for(int i=n-1;i>=0;i--){
        int k=(cell(p[3*i])-x0)*ny+cell(p[3*i+1])-y0;
        next[i]=head[k];head[k]=i;
    }
    for(int j=0;j<m;j++,q+=3){
        if(!(std::abs(q[0])<1 && std::abs(q[1])<1))continue;
        int ix=cell(q[0]),iy=cell(q[1]),id=-1;
        double best=1.e30;
        for(int r=0;r<=4;r++){
            for(int x=std::max(ix-r,x0);x<=std::min(ix+r,x1);x++){
                for(int y=std::max(iy-r,y0);y<=std::min(iy+r,y1);y++){
                    if(std::max(std::abs(x-ix),std::abs(y-iy))!=r)continue;
                    for(int i=head[(x-x0)*ny+y-y0];i>=0;i=next[i]){
                        double dx=q[0]-p[3*i],dy=q[1]-p[3*i+1],dz=q[2]-p[3*i+2];
                        double d=dx*dx+dy*dy+dz*dz;
                        if(d<best){best=d;id=i;}
                    }
                }
            }
            double bound=std::min({q[0]-(ix-r)/scale,(ix+r+1)/scale-q[0],
                                   q[1]-(iy-r)/scale,(iy+r+1)/scale-q[1]});
            if(best<bound*bound){
                indices[j]=id;distance[j]=std::sqrt(best);break;
            }
        }
    }
}
