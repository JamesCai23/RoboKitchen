// Independent surface intersection against the native camera, row-vector USD matrices.
#include <cmath>
#include <algorithm>
#include <vector>
struct Vertex {double x,y,d;};
extern "C" void project(const float *p, int n, const int *f, int nf, int id, const double *m,
                        const double *proj, float *zbuf, unsigned short *ids){
    auto raster=[&](Vertex a,Vertex b,Vertex c){
        int x1=std::max(0,(int)ceil(std::min({a.x,b.x,c.x}))),x2=std::min(287,(int)floor(std::max({a.x,b.x,c.x})));
        int y1=std::max(0,(int)ceil(std::min({a.y,b.y,c.y}))),y2=std::min(161,(int)floor(std::max({a.y,b.y,c.y})));
        double dx=b.x-a.x,dy=b.y-a.y,ex=c.x-a.x,ey=c.y-a.y,D=dx*ey-dy*ex;
        if(std::abs(D)<1.e-10)return;
        for(int y=y1;y<=y2;y++)for(int x=x1;x<=x2;x++){
            double u=((x-a.x)*ey-(y-a.y)*ex)/D,w=((y-a.y)*dx-(x-a.x)*dy)/D;
            if(u<0||w<0||u+w>1)continue;
            double d=1/((1-u-w)/a.d+u/b.d+w/c.d);
            int h=x+288*y;
            if(d<zbuf[h]){zbuf[h]=d; ids[h]=id;}
        }
    };
    constexpr double nearZ=.015;
    // Keep homogeneous coordinates for vertices behind the near plane.
    // A long utensil may cross that plane. Clip, never drop the whole face.
    std::vector<Vertex> v(n);
    double minX=288,minY=162,maxX=-1,maxY=-1;
    bool crossing=false;
    for(int i=0;i<n;i++,p+=3){
        auto co=[&](int k){return p[0]*m[k]+p[1]*m[4+k]+p[2]*m[8+k]+m[12+k];};
        double d=-co(2);
        if(d<nearZ){
            v[i]={144*proj[0]*co(0),-81*proj[5]*co(1),d};
            crossing=true;
        }else{
            v[i]={144*(1+proj[0]*co(0)/d)-.625,81*(1-proj[5]*co(1)/d)-.625,d};
            minX=std::min(minX,v[i].x);maxX=std::max(maxX,v[i].x);
            minY=std::min(minY,v[i].y);maxY=std::max(maxY,v[i].y);
        }
    }
    if(!crossing && (maxX<0 || minX>287 || maxY<0 || minY>161))return;
    auto cut=[&](Vertex front,Vertex back){
        const double u=(nearZ-back.d)/(front.d-back.d);
        auto axis=[&](double a,double b,double center){
            return center+(b+u*((a-center)*front.d-b))/nearZ;
        };
        return Vertex{axis(front.x,back.x,143.375),axis(front.y,back.y,80.375),nearZ};
    };
    for(int t=0;t<2*nf;t++){
        auto face=f+(t/2)*4;
        Vertex a=v[face[0]],b=v[face[1+t%2]],c=v[face[2+t%2]];
        if(std::min({a.d,b.d,c.d})>=nearZ){raster(a,b,c);continue;}
        if(std::max({a.d,b.d,c.d})<nearZ)continue;
        Vertex poly[4];int count=0;
        Vertex prev=c;
        for(Vertex cur:{a,b,c}){
            if(cur.d>=nearZ){
                if(prev.d<nearZ)poly[count++]=cut(cur,prev);
                poly[count++]=cur;
            }else if(prev.d>=nearZ)poly[count++]=cut(prev,cur);
            prev=cur;
        }
        for(int i=2;i<count;++i)raster(poly[0],poly[i-1],poly[i]);
    }
}


#include <omp.h>
#include <cstdint>
struct Geometry {const float *points;const int *quads;int64_t n,nf,id;};
// Independent depth audit, never a replacement for native first-hit IDs.
extern "C" void batch(int count,const Geometry *g,const double *mat,const double *proj,float *z,unsigned short *ids){
    constexpr int n=162*288;
    #pragma omp parallel num_threads(3)
    {
        int w=omp_get_thread_num();
        #pragma omp for schedule(dynamic,2)
        for(int j=0;j<count;j++){
            auto &b=g[j];
            project(b.points,b.n,b.quads,b.nf,b.id,mat,proj,z+w*n,ids+w*n);
        }
        #pragma omp for
        for(int i=0;i<n;i++){
            for(int k=i+n;k<3*n;k+=n)
                if(z[k]<z[i]){z[i]=z[k];ids[i]=ids[k];}
        }
    }
}
