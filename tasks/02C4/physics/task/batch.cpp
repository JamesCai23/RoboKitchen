// Local geometry in metres. Keep reaction order (body, then contact rank).
#include "parallel.h"
#include <vector>
using namespace strands;
using I=int64_t;
struct Matrix { V row[3]; V operator()(V x)const{return {row[0].dot(x),row[1].dot(x),row[2].dot(x)};} };
static inline double lerp(double y,const double *a,const double *b,int n){
    if(y<=a[0])return b[0];
    for(int j=1;j<n;j++)if(y<a[j])return b[j-1]+(b[j]-b[j-1])/(a[j]-a[j-1])*(y-a[j-1]);
    return b[n-1];
}
struct Tines{
    const double *tx,*ty,*tz;
    inline V closest(V p,double limit,double& radius)const{
        double y=std::clamp(p.y,ty[0],ty[7]);
        double dy=.39*(lerp(y,ty,tz,8)-p.z);
        y=std::clamp(y+std::clamp(dy,-limit,limit),ty[0],ty[7]);
        double x=tx[0];
        for(int j=1;j<4;j++)if(fabs(p.x-tx[j])<fabs(p.x-x))x=tx[j];
        constexpr double ay[]={-.013,.003,.021},ax[]={.83,1.,1.04};
        constexpr double by[]={-.013,.005,.021},br[]={.00085,.00139,.00185};
        radius=lerp(y,by,br,3);
        return {x*lerp(y,ay,ax,3),y,lerp(y,ty,tz,8)};
    }
};
extern "C" void sample_tines(int n,const V* pts,const double*tx,const double*ty,const double*tz,
                              V*axis,double*r){
    Tines t{tx,ty,tz};
    for(int j=0;j<n;j++)axis[j]=t.closest(pts[j],.003,r[j]);
}
struct Edge { V p,e;double sq,r;int id; };
// One candidate list for the full fork. Test every material vertex of each
// reachable piece. The tissue and the tine may reach minima at different points.
extern "C" void roll(int count,const I *ids,const I *start,const V *vertices,const V *xyz,
    const Matrix *orient,const double *scale,const V *center,const Matrix *inv,
    const double *tx,const double *ty,const double *tz,int n,const I *edges,const V *x,
    const double *u,double *output){
    Tines tool{tx,ty,tz};
    // Each candidate uses one independent row. No events or impulses
    // until the complete ordered array is returned to wet_roll.
    #pragma omp parallel for num_threads(3) if(count>=6) schedule(dynamic,2)
    for(int j=0;j<count;j++){
        double *out=output+6*j;
        int h=ids[j],m=0;
        Edge local[42];
        out[0]=-1;
        // A piece can bridge only gaps <= 0.48 mm. Bound ALL its material
        // vertices by a sphere in the rigid frame, allowing round-off in R.
        double reach2=0;
        for(I l=start[h];l<start[h+1];l++)reach2=max(reach2,vertices[l].sq());
        double reach=sqrt(reach2)*fabs(scale[j])+.000480001;
        for(int k=0;k<n;k++){
            int i=edges[k];
            V e=x[i+1]-x[i];
            V d=xyz[h]-x[i];
            if(d.length()>=.023)continue;
            double r=.0009*(1+.28*u[i]),sq=max(1.e-12,e.sq());
            if(e.sq()>=1.e-12 && (d-e*unit(d.dot(e)/sq)).sq()>(reach+r)*(reach+r))continue;
            local[m++]={x[i],e,sq,r,i};
        }
        if(!m)continue;
        double metal=1.e20,best=.000480001;
        for(I l=start[h];l<start[h+1];l++){
            V tissue=xyz[h]+orient[j](vertices[l]*scale[j]);
            for(int k=0;k<m;k++){
                auto &b=local[k];
                V d=tissue-b.p; double t=unit(d.dot(b.e)/b.sq);
                double dist2=(d-b.e*t).sq(),bound=best+b.r+1.e-12;
                if(bound<0 || dist2>bound*bound)continue;
                double gap=sqrt(dist2)-b.r;
                if(gap<best){
                    best=gap;out[0]=b.id;out[1]=gap;out[2]=tissue.x;out[3]=tissue.y;out[4]=tissue.z;
                }
            }
        }
        // Rejected bridges consume neither metal distance nor tissue ID.
        // A surviving one needs the independent minimum over every vertex.
        if(out[0]<0 || best>.00048 || (V{out[2],out[3],out[4]}-*center).sq()>.024000001*.024000001){
            out[0]=-1;continue;
        }
        for(I l=start[h];l<start[h+1];l++){
            V tissue=xyz[h]+orient[j](vertices[l]*scale[j]);
            V p=(*inv)(tissue-*center);
            // Axes are inside the swept tine envelope. A point outside
            // this padded box cannot be within the 5.5 mm metal tolerance.
            if(fabs(p.x)>.016 || p.y<-.021 || p.y>.029 || p.z<-.012 || p.z>.017)continue;
            double rad;
            auto a=tool.closest(p,1.e20,rad);
            metal=min(metal,(p-a).length()-rad);
        }
        out[5]=metal;
    }
}
extern "C" void bed(int,I*,I*,I*,double*,V*,double*,double*,double*,V*,V*,V*,double*,double);
// Keep the exact k nearest midpoint order. Compact before computing impulses,
// with no broadcast arrays proportional to bodies * neighbours * coordinates.
extern "C" void wet_bed(int count,int ranks,I* ids,I* index,I* segments,I* well,V* xyz,
    V* x,double* u,double* radius,double* fm,double* mass,V* v,V* temp,V* delta,double* slip,double dt){
    for(int j=0;j<count;j++){
        I h=ids[j];
        for(int a=0;a<ranks;a++){
            I i=segments[*index++];
            V d=xyz[h]-x[i],e=x[i+1]-x[i];
            double t=unit(d.dot(e)/max(1.e-12,e.sq()));
            d-=e*t;double dist=d.length(),gap=dist-radius[h]-.0009*(1+.28*u[i]);
            if(gap>=.00018)continue;
            double norm=max(dist,1.e-8);
            V normal={d.x/norm,d.y/norm,d.z/norm};
            bed(1,&h,&i,well+j,&t,&normal,&gap,fm,mass,v,temp,delta,slip,dt);
        }
    }
}
extern "C" void clearance(int n,const float*p,const double*b,double*summary){
    double lo=1.e20;int hit=0,below=0;
    for(int j=0;j<n;j++,p+=3){
        if(p[0]<b[0]||p[0]>b[1]||p[1]<b[2]||p[1]>b[3])continue;
        double h=p[2]-b[4];lo=min(h,lo);hit++;below+=h<0;
    }
    summary[0]=hit;summary[1]=below;summary[2]=lo;
}
// In-pan parcels. Nobody farther away than the largest collision radius
// can affect the response. One exact nearest neighbour per material node.
extern "C" int in_pan(int n,const I *available,const V *food,const double *radius,
      const V *pan,const V *node,I *indices,I *body,double *distance){
    // All parcels marked in-pan occupy a compact prism. Scatter directly
    // to the exact 27 cell keys. No hash aliases, no copies of the same
    // source-cell coordinates, and no change to tie priority.
    constexpr int side=32,depth=16;
    struct Bin {int id,next;};
    struct Grid {int head[side*side*depth]; Bin bins[317*27]; Cell src[317];};
    static thread_local Grid g;
    double width=.012;
    for(int i=0;i<n;i++)width=max(width,radius[available[i]]+.0011);
    auto cell=[&](V p){return Cell{int(floor(p.x/width)),int(floor(p.y/width)),int(floor(p.z/width))};};
    Cell mid=cell(*pan);
    auto key=[&](Cell p){return (p.x-mid.x+16)*side*depth+(p.y-mid.y+16)*depth+p.z-mid.z+5;};
    auto inside=[&](Cell p,int border){
        return abs(p.x-mid.x)<=15-border && abs(p.y-mid.y)<=15-border
               && p.z-mid.z>=-5+border && p.z-mid.z<=10-border;
    };
    if(n>317)return -1;
    std::fill_n(g.head,side*side*depth,-1);
    int cursor=0;
    for(int j=0;j<n;j++){
        int id=available[j];
        if(unsigned(id)>=317)return -1;
        Cell c=g.src[id]=cell(food[id]);
        if(!inside(c,1))return -1;
        int origin=key(c);
        for(int a=-1;a<=1;a++)for(int b=-1;b<=1;b++)for(int z=-1;z<=1;z++){
            int h=origin+a*side*depth+b*depth+z;
            g.bins[cursor]={id,g.head[h]};g.head[h]=cursor++;
        }
    }
    int count=0;
    for(int i=0;i<N;i++){
        V p=node[i];
        if(fabs(p.x-pan->x)>=.14||fabs(p.y-pan->y)>=.14||p.z>=pan->z+.075)continue;
        Cell c=cell(p),src{};int id=-1;double best=width*width;
        if(!inside(c,0))continue;
        for(int k=g.head[key(c)];k>=0;k=g.bins[k].next){
            const auto &e=g.bins[k];
            double d=(p-food[e.id]).sq();
            if(d>best)continue;
            auto q=g.src[e.id];
            if(d==best && (id<0 || q.x>src.x || (q.x==src.x && (q.y>src.y || (q.y==src.y && q.z>=src.z)))))continue;
            id=e.id;src=q;best=d;
        }
        if(id>=0&&sqrt(best)<radius[id]+.0011){
            indices[count]=i;body[count]=id;distance[count++]=sqrt(best);
        }
    }
    return count;
}

#include "bed_search.h"

// Keep the original ten material coordinates per edge. Only touched
// edges cross back to Python, for impulse accumulation and ordered pickup.
extern "C" int fork_samples(const V*x,const V*center,const Matrix*inv,const double*u,
    const double*tx,const double*ty,const double*tz,const double*fractions,
    I*edges,double*out){
    const auto heights=std::minmax_element(tz,tz+8);
    Tines tool{tx,ty,tz};
    int n=0;
    for(int i=0;i<N;i++){
        if(i%K==K-1 || (x[i]-*center).sq()>=.042*.042)continue;
        V e=x[i+1]-x[i];
        // All ten samples are inside the segment. Cull only if the
        // complete segment is outside one slab enclosing every tapered
        // tine. Pad far beyond double transform roundoff in the kitchen.
        V a=(*inv)(x[i]-*center),b=(*inv)(x[i+1]-*center);
        double pad=.00185001+.0009*(1+.28*u[i]);
        auto apart=[pad](double lo,double hi,double l,double r){
            return min(l,r)>hi+pad || max(l,r)<lo-pad;
        };
        if(apart(tx[0]*1.04,tx[3]*1.04,a.x,b.x) ||
           apart(ty[0],ty[7],a.y,b.y) || apart(*heights.first,*heights.second,a.z,b.z))continue;
        bool touching=false;
        for(int j=0;j<10;j++){
            V p=(*inv)(x[i]+e*fractions[j]-*center);
            double radius;
            V axis=tool.closest(p,.003,radius),d=p-axis;
            double length=d.length();
            radius+=.0009*(1+.28*u[i]);
            double gap=length-radius;
            touching|=gap<=0.;
            auto q=out+10*(10*n+j);
            q[0]=gap;q[1]=length;q[2]=radius;
            q[3]=axis.x;q[4]=axis.y;q[5]=axis.z;
            q[6]=d.x;q[7]=d.y;q[8]=d.z;
        }
        if(touching)edges[n++]=i;
    }
    return n;
}

// The selected node IDs are unique and ascending. Preserve the same
// binary64 order for the velocity and the equal/opposite parcel reaction.
// Repeated food IDs accumulate in node order, exactly as np.add.at.
extern "C" void pan_impulses(int n,const I*idx,const I*owner,const double*dist,
        const V*node,const V*body,const double*radius,const double*u,V*v,
        V*reaction,V*loads,double dt,double dry){
    for(int j=0;j<n;j++){
        int i=idx[j],h=owner[j];
        V d=node[i]-body[h];
        double r=max(dist[j],1.e-9);
        double push=min(.20,max(0.,(radius[h]+.0011-dist[j])/dt));
        V dv=V{d.x/r,d.y/r,d.z/r}*push;
        v[i]+=dv;
        V f=dv*(-(dry*(1.+u[i])));
        reaction[j]={f.x/dt,f.y/dt,f.z/dt};
        if(loads)loads[h]+=reaction[j];
    }
}
#include "plated.h"

// Create this thread's bounded team before the controller narrows its mask.
extern "C" int warm_plate(){
    (void)plate_worker(); // inherit the full assigned CPU set once
    int n=0;
    #pragma omp parallel num_threads(3) reduction(+:n)
    n+=1;
    return n;
}
