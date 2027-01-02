// Geometry kernels for the 03M free surface. SI metres, double precision.
// Vertex, face and impact order are the order of the original triangulation
// and solver. No coarser mesh, interpolation, temporal subsampling or culling.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <array>

extern "C" void accumulate_faces(const double *xyz, const int32_t *faces, int nf,
                                 double *normal, const uint8_t *wet, uint8_t *through) {
    for (int f=0; f<nf; ++f) {
        const auto *corner = faces + 3*f;
        const auto *a = xyz + 3*corner[0];
        const auto *c = xyz + 3*corner[1];
        const auto *d = xyz + 3*corner[2];
        const double x=c[0]-a[0], y=c[1]-a[1], z=c[2]-a[2];
        const double u=d[0]-a[0], v=d[1]-a[1], w=d[2]-a[2];
        const double nx=y*w-z*v, ny=z*u-x*w, nz=x*v-y*u;
        for (int j=0; j<3; ++j) {
            auto *sum = normal + 3*corner[j];
            sum[0]+=nx; sum[1]+=ny; sum[2]+=nz;
        }
        through[f] = wet[corner[0]] | wet[corner[1]] | wet[corner[2]];
    }
}

extern "C" void wave_slopes(const double *xy, const int32_t *order, int n,
                            const double *waves, int count, double *slope) {
    // Index exact material points in a uniform plane grid. Each impact still
    // contributes in substep and event order. Include all points within reach.
    constexpr int N=64;
    constexpr double inv=250.;  // 4 mm cells
    double ox=INFINITY,oy=INFINITY;
    for(int i=0;i<n;i++){ox=std::min(ox,xy[2*i]);oy=std::min(oy,xy[2*i+1]);}
    const auto cell=[](double x){return std::clamp(int(std::floor(x*inv)),0,N-1);};
    std::array<int,N*N> first;
    first.fill(-1);
    std::vector<int> next(n);
    for(int i=0;i<n;i++){
        int b=cell(xy[2*i]-ox)+N*cell(xy[2*i+1]-oy);
        next[i]=first[b]; first[b]=i;
    }
    for(int i=0;i<count;++i){
        const auto *v=waves+5*i;
        const double x0=v[0],y0=v[1],ring=v[2],width=v[3],amp=v[4];
        const double reach=ring+3*width;
        int x1=cell(x0-reach-ox),x2=cell(x0+reach-ox),y2=cell(y0+reach-oy);
        for(int cy=cell(y0-reach-oy);cy<=y2;++cy){
            for(int cx=x1;cx<=x2;++cx){
                for(int j=first[cx+N*cy];j>=0;j=next[j]){
                    const double x=xy[2*j]-x0,y=xy[2*j+1]-y0;
                    const double rr=x*x+y*y;
                    if(rr>reach*reach)continue;
                    const double r=std::sqrt(rr),u=(r-ring)/width;
                    const double ds=amp*u*std::exp(-.5*u*u)/std::max(r,.0005);
                    slope[2*j]+=ds*x;slope[2*j+1]+=ds*y;
                }
            }
        }
    }
}

extern "C" void optical_fields(const double *xyz, const double *normal,
                               const double *waves, const double *eye, int n,
                               const double *absorption, double ior, double floor,
                               double depth, double roughness, double f0,
                               double *path, double *attenuation, double *rough, double *coat) {
    for (int i=0; i<n; ++i) {
        const double x=eye[0]-xyz[3*i], y=eye[1]-xyz[3*i+1], z=eye[2]-xyz[3*i+2];
        const auto *v=normal+3*i;
        const double a=(x*v[0]+y*v[1]+z*v[2])/std::sqrt(x*x+y*y+z*z);
        const double b=std::sqrt(1.-(1.-a*a)/(ior*ior));
        const double h=xyz[3*i+2]-floor;
        path[i]=h/b;
        for (int j=0; j<3; ++j) attenuation[3*i+j]=std::exp(-2.*path[i]*absorption[j]);
        const double wet=1.-std::exp(-h/.00058);
        const double xw=waves[2*i], yw=waves[2*i+1];
        const double glint=std::clamp(6.*std::sqrt(xw*xw+yw*yw)+std::abs(h-depth)/.00042,0.,1.);
        rough[i]=roughness*(1.-.10*wet-.23*glint);
        coat[i]=.06+(f0/.04-.06)*(1.-(1.-wet)*(1.-glint));
    }
}

// Swept spherical droplets against all finite tissue, lip and well triangles.
// Use the original face, edge and vertex order for equal-time witnesses.
namespace {
struct Vec {double x,y,z;
    Vec operator+(Vec b)const{return {x+b.x,y+b.y,z+b.z};}
    Vec operator-(Vec b)const{return {x-b.x,y-b.y,z-b.z};}
    Vec operator*(double t)const{return {x*t,y*t,z*t};}
    double dot(Vec b)const{return x*b.x+y*b.y+z*b.z;}
    Vec cross(Vec b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
};
double approach(Vec x, Vec v, double radius){
    const double a=v.dot(v), b=x.dot(v), c=x.dot(x)-radius*radius;
    if(c<=0.)return 0.;
    double disc=b*b-a*c;
    if(b>=0.||disc<0.)return INFINITY;
    double t=c/(-b+std::sqrt(disc));
    return t<=1.?t:INFINITY;
}
}
extern "C" void contact_sphere(int np,const Vec* start,const Vec* end,const double* radius,
    int nf,const Vec* tri,const Vec* lower,const Vec* upper,double* times,int32_t* faces,Vec* hits){
    // Keep input triangle order and exact swept bounds. Contiguous blocks
    // cover neighbouring rings on the lip and each posed food surface.
    // Rebuild from this call's bounds so no moved skin can be stale.
    constexpr int block=16;
    struct Bounds {
        Vec low{INFINITY,INFINITY,INFINITY},high{-INFINITY,-INFINITY,-INFINITY};
        void expand(Vec a, Vec b){
            low={std::min(low.x,a.x),std::min(low.y,a.y),std::min(low.z,a.z)};
            high={std::max(high.x,b.x),std::max(high.y,b.y),std::max(high.z,b.z)};
        }
        bool disjoint(Vec a, Vec b)const{
            return low.z>b.z || high.z<a.z || low.x>b.x || high.x<a.x || low.y>b.y || high.y<a.y;
        }
    };
    Bounds all;
    std::vector<Bounds> nodes((nf+block-1)/block);
    for(int j=0;j<nf;j++)nodes[j/block].expand(lower[j],upper[j]);
    for(const auto& box:nodes)all.expand(box.low,box.high);
    for(int i=0;i<np;++i){
        const Vec p=start[i],q=end[i],v=q-p;
        double r=radius[i],t=INFINITY;
        const Vec low={std::min(p.x,q.x)-r,std::min(p.y,q.y)-r,std::min(p.z,q.z)-r};
        const Vec high={std::max(p.x,q.x)+r,std::max(p.y,q.y)+r,std::max(p.z,q.z)+r};
        if(all.disjoint(low,high)){
            times[i]=INFINITY;
            continue;
        }
        for(int j=0;j<nf;++j){
            if(j%block==0 && nodes[j/block].disjoint(low,high)){
                j+=block-1;
                continue;
            }
            Vec lo=lower[j],hi=upper[j];
            if(lo.z>high.z||hi.z<low.z||lo.x>high.x||hi.x<low.x||lo.y>high.y||hi.y<low.y)continue;
            const Vec* a=tri+j*3;
            const Vec e[]={a[1]-a[0],a[2]-a[1],a[0]-a[2]};
            Vec n=e[0].cross(e[1]);
            n=n*(1./std::max(1.e-25,std::sqrt(n.dot(n))));
            const double offset=(p-a[0]).dot(n),speed=v.dot(n);
            double face=std::max(0.,std::abs(offset)-r)/std::max(1.e-25,std::abs(speed));
            if(face<t && face<=1.&&(offset*speed<0.||face==0.)){
                const Vec x=p+v*face;
                bool inside=true;
                for(int k=0;k<3;++k)inside&=e[k].cross(x-a[k]).dot(n)>=-1.e-16;
                if(inside){t=face;faces[i]=j;hits[i]=x-n*((x-a[0]).dot(n));}
            }
            for(int k=0;k<3;++k){
                const Vec x=p-a[k];
                double d=std::max(1.e-25,e[k].dot(e[k]));
                double along=x.dot(e[k])/d,rate=v.dot(e[k])/d;
                double side=approach(x-e[k]*along,v-e[k]*rate,r);
                double u=along+std::min(1.,side)*rate;
                if(side<t&&u>=0.&&u<=1.){t=side;faces[i]=j;hits[i]=a[k]+e[k]*u;}
            }
            for(int k=0;k<3;++k){
                double vertex=approach(p-a[k],v,r);
                if(vertex<t){t=vertex;faces[i]=j;hits[i]=a[k];}
            }
        }
        times[i]=t;
    }
}

// Produce the exact posed triangles, bounds and oriented displaced-volume
// quadrature in one pass. Keep the per-face order used by the collision code.
extern "C" void make_patch(const Vec *points,const int32_t *index,int nf,double floor,
    Vec *tri,Vec *lower,Vec *upper,double *height,double *area) {
    for(int i=0;i<nf;++i) {
        const Vec a=points[index[3*i]], b=points[index[3*i+1]], c=points[index[3*i+2]];
        tri[3*i]=a;tri[3*i+1]=b;tri[3*i+2]=c;
        lower[i]={std::min({a.x,b.x,c.x}),std::min({a.y,b.y,c.y}),std::min({a.z,b.z,c.z})};
        upper[i]={std::max({a.x,b.x,c.x}),std::max({a.y,b.y,c.y}),std::max({a.z,b.z,c.z})};
        height[i]=std::max(0.,(a.z+b.z+c.z)/3.-floor);
        area[i]=.5*((b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x))*1.e6;
    }
}

// Exact nearest-vertex distance. Equal projected positions are one
// candidate even when several incident triangles share that vertex.
extern "C" void patch_distance(const double *xy,const int32_t *index,int n,
    const double *samples,int m,double *out){
    using Pt=std::array<double,2>;
    std::vector<Pt> cloud(m);
    for(int k=0;k<m;++k) cloud[k]={samples[2*k],samples[2*k+1]};
    std::sort(cloud.begin(),cloud.end());
    cloud.erase(std::unique(cloud.begin(),cloud.end()),cloud.end());
    for(int i=0;i<n;i++){
        const double *p=xy+2*index[i];
        double best=INFINITY;
        auto mid=std::lower_bound(cloud.begin(),cloud.end(),p[0],
                                  [](Pt x,double a){return x[0]<a;});
        auto update=[&](Pt a){
            const double dx=p[0]-a[0],dy=p[1]-a[1];
            if(dx*dx>best)return false;
            best=std::min(best,dx*dx+dy*dy);return true;
        };
        for(auto it=mid;it!=cloud.end()&&update(*it);++it){}
        for(auto it=mid;it!=cloud.begin()&&update(*--it);){}
        out[i]=std::sqrt(best);
    }
}

// Original ascending vertex IDs, original triangle order, one bit per
// wet face. All triangles remain in the optical product.
extern "C" int split_mesh(const int32_t *faces,const uint8_t *immersed,int nf,int nv,int wet,
                           int32_t *used,int32_t *tri){
    std::vector<int32_t> lookup(nv,-1);
    int count=0;
    for(int j=0;j<nf;++j)if(immersed[j]==wet)
        for(int k=0;k<3;k++)lookup[faces[3*j+k]]=1;
    for(int j=0;j<nv;++j)if(lookup[j]>0){used[count]=j;lookup[j]=count++;}
    for(int j=0;j<nf;++j)if(immersed[j]==wet)
        for(int k=0;k<3;k++)*tri++=lookup[faces[3*j+k]];
    return count;
}
extern "C" void compact_fields(const int32_t *used,int n,const Vec *v,const Vec *normal,
    const Vec *attenuation,const double *rough,const double *coat,const double *steel,
    float *p,float *norm,float *colour,float *roughness,float *clearcoat,float *bounds){
    double low[3]={INFINITY,INFINITY,INFINITY},high[3]={-INFINITY,-INFINITY,-INFINITY};
    for(int i=0;i<n;++i){
        const int j=used[i];
        const double t[3]={v[j].x,v[j].y,v[j].z};
        const double a[3]={attenuation[j].x,attenuation[j].y,attenuation[j].z};
        const double s[3]={normal[j].x,normal[j].y,normal[j].z};
        for(int k=0;k<3;k++){
            p[3*i+k]=t[k]; norm[3*i+k]=s[k]; colour[3*i+k]=a[k]*steel[k];
            low[k]=std::min(low[k],t[k]);high[k]=std::max(high[k],t[k]);
        }
        roughness[i]=rough[j];clearcoat[i]=coat[j];
    }
    for(int k=0;k<3;k++){bounds[k]=low[k];bounds[k+3]=high[k];}
}

// Assemble first hits, retaining lip, well, posed foods and plane order.
// The broad phase, finite-triangle solver and strict tie convention are
// unchanged. Hits remain in insertion order for reaction and sound.
extern "C" int first_witness(int np,const Vec* p,const Vec* q,const double* r,
    int ns,const std::uintptr_t* skins,double level,const double* center,double basin,
    int32_t* order,int32_t* object,int32_t* face,double* t,Vec* x){
    std::vector<double> u(np);std::vector<Vec> y(np);std::vector<int32_t> f(np);
    int count=0;
    std::fill(t,t+np,INFINITY);
    auto offer=[&](int i,int body,int tri,double a,Vec b){
        if(a>=t[i])return;
        if(t[i]==INFINITY)order[count++]=i;
        t[i]=a;x[i]=b;face[i]=tri;object[i]=body;
    };
    for(int j=0;j<ns;j++){
        const auto *s=skins+j*4;
        contact_sphere(np,p,q,r,int(s[0]),reinterpret_cast<const Vec*>(s[1]),
                       reinterpret_cast<const Vec*>(s[2]),reinterpret_cast<const Vec*>(s[3]),
                       u.data(),f.data(),y.data());
        for(int i=0;i<np;i++)if(u[i]<t[i])offer(i,j,f[i],u[i],y[i]);
    }
    for(int i=0;i<np;i++){
        if(q[i].z-r[i]>level || q[i].z>=p[i].z)continue;
        double a=std::max(0.,(p[i].z-r[i]-level)/(p[i].z-q[i].z));
        Vec v=p[i]+(q[i]-p[i])*a;
        v.z=level;
        double dx=v.x-center[0],dy=v.y-center[1];
        if(std::sqrt(dx*dx+dy*dy)<=basin)offer(i,-1,-1,a,v);
    }
    return count;
}

// Evaluate the original vertex and waterline distances on every posed
// tissue in a single call, with the same driven radius, height and border.
extern "C" void submerged(int n,const double* xy,const int32_t* scan,int ns,
    const std::uintptr_t* skins,double level,double through_limit,
    double* distance,uint8_t* through){
    std::vector<int32_t> active;std::vector<double> vertices,waterline,d;
    active.reserve(n);
    for(int j=0;j<ns;j++){
        const auto *s=skins+j*4;
        auto *tri=reinterpret_cast<const Vec*>(s[1]);
        auto *lo=reinterpret_cast<const Vec*>(s[2]);
        double x0=INFINITY,x1=-INFINITY,y0=INFINITY,y1=-INFINITY;
        vertices.clear();waterline.clear();
        for(int f=0;f<int(s[0]);f++){
            if(lo[f].z>level)continue;
            const auto *t=tri+3*f;
            for(int k=0;k<3;k++){
                Vec a=t[k],b=t[(k+2)%3];
                x0=std::min(x0,a.x);x1=std::max(x1,a.x);
                y0=std::min(y0,a.y);y1=std::max(y1,a.y);
                if(a.z<=level){vertices.push_back(a.x);vertices.push_back(a.y);}
                if((a.z<=level)!=(b.z<=level)){
                    Vec step=b-a;
                    Vec hit=a+step*((level-a.z)/step.z);
                    waterline.push_back(hit.x);waterline.push_back(hit.y);
                }
            }
        }
        if(vertices.empty())continue;
        active.clear();
        for(int k=0;k<n;k++){
            int i=scan[k];
            if(xy[2*i+1]<=y0-.014)continue;
            if(xy[2*i+1]>=y1+.014)break;
            if(xy[2*i]>x0-.014 && xy[2*i]<x1+.014)active.push_back(i);
        }
        d.resize(active.size());
        patch_distance(xy,active.data(),int(d.size()),vertices.data(),int(vertices.size()/2),d.data());
        for(size_t k=0;k<active.size();k++)through[active[k]]|=d[k]<through_limit;
        if(waterline.empty())continue;
        patch_distance(xy,active.data(),int(d.size()),waterline.data(),int(waterline.size()/2),d.data());
        for(size_t k=0;k<active.size();k++)distance[active[k]]=std::min(distance[active[k]],d[k]);
    }
}

#include "catch_refine.h"
