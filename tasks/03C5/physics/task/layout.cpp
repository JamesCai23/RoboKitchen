// Optical surface selection. The only outputs are indices into this tick's
// solved boundary. Never used by the physics or by either camera annotator.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <omp.h>
using namespace std;
namespace {
constexpr int W=576,H=324,N=W*H;
constexpr float guard=12; // 24 RGB pixels around the projection
struct Point {float x,y,z;};
struct Tri {int a,b,c;};
struct Lens {
    Point eye,ex,ey,ez;
    float f;
    explicit Lens(const double* a) {
        auto read=[](const double* b){return Point{float(b[0]),float(b[1]),float(b[2])};};
        eye=read(a);ex=read(a+3);ey=read(a+6);ez=read(a+9);f=float(.5*a[12]);
    }
    Point project(Point p)const{
        float x=p.x-eye.x,y=p.y-eye.y,z=p.z-eye.z;
        auto dot=[=](Point axis){return x*axis.x+y*axis.y+z*axis.z;};
        float d=dot(ez),s=f/max(d,.006f);
        return {W*.5f+dot(ex)*s,H*.5f+dot(ey)*s,d};
    }
};
struct Box {
    float x0=1e9f,y0=1e9f,z0=1e9f,x1=-1e9f,y1=-1e9f,z1=-1e9f;
    void add(Point p){
        x0=min(x0,p.x);y0=min(y0,p.y);z0=min(z0,p.z);
        x1=max(x1,p.x);y1=max(y1,p.y);z1=max(z1,p.z);
    }
    bool outside()const{
        return z1<.006f || z0>15 || (z0>=.006f &&
               (x1< -guard || x0>W+guard || y1< -guard || y0>H+guard));
    }
    // Retain contact shadows, depth discontinuities and uncertainties at
    // silhouettes. Never remove a patch that straddles the near plane.
    bool covered(const float *depth,float gap)const{
        if(z0<=.006f || x0<2 || y0<2 || x1>W-2 || y1>H-2)return false;
        float limit=z0-gap;
        if(depth[int(y0+y1)/2*W+int(x0+x1)/2]>=limit)return false;
        for(int y=int(y0)-1;y<=int(y1)+1;++y)
            for(int x=int(x0)-1;x<=int(x1)+1;++x)
                if(depth[y*W+x]>=limit)return false;
        return true;
    }
};
// Coarse occluder bins are private scratch space for geometry culling.
// Maximum triangle depth (never its near point) makes steep edges conservative.
inline void occlude(float *bins,Point a,Point b,Point c,const Box& box){
    if(box.z0<.006f || box.x1<0 || box.y1<0 || box.x0>=W || box.y0>=H)return;
    int l=max(0,int(box.x0+.5f)),r=min(W-1,int(box.x1-.5f));
    int t=max(0,int(box.y0+.5f)),d=min(H-1,int(box.y1-.5f));
    if(l>r || t>d)return;
    float u=b.x-a.x,v=b.y-a.y,w=c.x-a.x,h=c.y-a.y;
    float det=u*h-w*v;
    if(abs(det)<1.e-6f)return;
    if(det<0){swap(u,w);swap(v,h);det=-det;}
    for(int y=t;y<=d;++y){
        float dy=y+.5f-a.y;
        for(int x=l;x<=r;++x){
            float dx=x+.5f-a.x;
            float s=dx*h-dy*w,q=dy*u-dx*v;
            if(s>=0 && q>=0 && s+q<=det)bins[y*W+x]=min(bins[y*W+x],box.z1);
        }
    }
}
// Use the original chipped ridges at selected latitudes and longitudes.
// Collapse the near-pole fan once, without inventing a synthetic radius.
struct Profile {
    int stride;
    vector<Tri> tri[4];
    vector<int> points[4];
    Profile(int w,int h,initializer_list<pair<int,int>> levels):stride(w*h){
        int l=0;
        for(auto [nx,ny]:levels){
            auto id=[=](int i,int j){
                int y=(i*(h-1)+(ny-1)/2)/(ny-1);
                int x=(i==0 || i==ny-1)?0:((j%nx)*w+nx/2)/nx;
                return y*w+x;
            };
            for(int y=0;y<ny-1;++y)for(int x=0;x<nx;++x){
                int a=id(y,x),b=id(y,x+1),c=id(y+1,x+1),d=id(y+1,x);
                if(a!=b)tri[l].push_back({a,b,c});
                if(c!=d)tri[l].push_back({a,c,d});
            }
            for(int i=0;i<ny;++i)
                for(int j=0;j<((i==0 || i==ny-1)?1:nx);++j)points[l].push_back(id(i,j));
            ++l;
        }
    }
};
const Profile profiles[]={
    {1,1,{}},
    {23,16,{{9,7},{13,9},{17,12}}},       // nuclei, near field uses original pores
    {10,7,{{5,3},{6,5},{8,5},{10,7}}},    // grist
    {6,5,{{4,3},{6,3},{6,4},{6,5}}},      // fines
    {6,4,{{4,3},{5,3},{6,4},{6,4}}},      // caster
    {15,12,{{7,5},{9,7},{12,9},{15,12}}}, // liquid drops
    {5,4,{{4,3},{5,3},{5,4},{5,4}}}       // lenticels
};
struct Coating {
    const double *centre,*radius,*pigment,*local,*shade,*coat,*origin;
    float *position,*rgb;
    int* source;
    Point point(int g,int idx)const{
        auto axis=[&](int k){return float(centre[3*g+k]+radius[3*g+k]*local[3*idx+k]+origin[k]);};
        return {axis(0),axis(1),axis(2)};
    }
    void publish(int g,int idx,int dest)const{
        auto pt=point(g,idx);
        position[3*dest]=pt.x;position[3*dest+1]=pt.y;position[3*dest+2]=pt.z;
        for(int k=0;k<3;++k)rgb[3*dest+k]=float(clamp(
            pigment[3*g+k]*shade[idx]*coat[3*idx+k],.002,1.));
    }
};
struct Job {
    const Point *v;
    const Tri *faces;
    const int *parent;
    int *indices;
    Tri *out;
    const Coating *grain;
    const int *order;
    int n,m,type,groups,blocks,used,nt,visible;
};
struct Patch {
    Job *job;
    vector<Point> p;
    vector<Tri> candidates;
    vector<int> mapping;
    // Large apple and film patches must not serialize the whole camera.
    // Each stripe owns its mask. Compaction below stays in source order.
    vector<unsigned char> visible;
    bool dense;
    void screen(int first,int end,float *bins){
        if(!dense)return;
        for(int i=first;i<end;++i){
            Tri t=job->faces[i];
            Point a=p[t.a],b=p[t.b],c=p[t.c];
            Box box;box.add(a);box.add(b);box.add(c);
            visible[i]=!box.outside();
            if(visible[i] && job->blocks)occlude(bins,a,b,c,box);
        }
    }
    void hide(int first,int end,const float *bins){
        if(!dense)return;
        for(int i=first;i<end;++i)if(visible[i]){
            Tri t=job->faces[i];
            Box b;b.add(p[t.a]);b.add(p[t.b]);b.add(p[t.c]);
            if(b.covered(bins,.00135f))visible[i]=2;
        }
    }
    void prepare(Job &j,const Lens &lens,float *bins){
        job=&j;
        // Scratch never escapes select_surfaces. Only read points emitted
        // by this invocation, including after topology or packet changes.
        if(int(p.size())<j.n)p.resize(j.n);
        candidates.clear();dense=false;
        if(!j.grain){
            Box bounds;
            for(int i=0;i<j.n;++i){
                p[i]=lens.project(j.v[i]);
                bounds.add(p[i]);
            }
            if(bounds.outside())return;
        }
        if(!j.type){
            dense=true;
            if(int(visible.size())<j.m)visible.resize(j.m);
            return;
        }
        candidates.reserve(j.m/3);
        auto emit=[&](Tri t){
            Point a=p[t.a],b=p[t.b],c=p[t.c];
            Box box;box.add(a);box.add(b);box.add(c);
            if(box.outside())return;
            if(j.blocks && j.type!=1)occlude(bins,a,b,c,box);
            candidates.push_back(t);
        };
        const Profile& profile=profiles[j.type];
        int stride=profile.stride;
        vector<unsigned char> detailed(j.groups);
        bool pores=false;
        for(int i=0;i<j.groups;++i){
            int g=j.order?j.order[i]:i;
            // A coating stripe stores only its own projected vertices.
            int base=(j.grain?i:g)*stride;
            Box box;
            float diameter;
            if(j.grain){
                auto& grain=*j.grain;
                auto r=grain.radius+3*g;
                if(*r<=0)continue;
                auto a=grain.centre+3*g;
                Point q=lens.project({float(a[0]+grain.origin[0]),float(a[1]+grain.origin[1]),
                                      float(a[2]+grain.origin[2])});
                // The normalized relief radius is bounded by 1.355, the
                // power warp by 3^(.21/2), shear by hypot(.31,.28) and
                // stretch by 1.15. Use the larger sphere only for rejection.
                float radius=float(max({r[0],r[1],r[2]}));
                float extent=2.4f*radius;
                if(q.z+extent<.006f)continue;
                if(q.z-extent>.006f){
                    float gain=extent/(q.z-extent);
                    float x=abs(q.x-W*.5f),y=abs(q.y-H*.5f);
                    if(x>W*.5f+guard+gain*(lens.f+x) || y>H*.5f+guard+gain*(lens.f+y))continue;
                }
                diameter=4.f*lens.f*radius/max(.006f,q.z);
                box.z0=q.z-extent;
            }else{
                for(int k=base;k<base+stride;++k)box.add(p[k]);
                if(box.outside())continue;
                diameter=2*max(box.x1-box.x0,box.y1-box.y0);
            }
            int level=j.type==1 ? (diameter>58?3:diameter>39?2:diameter>22?1:0)
                     : j.type==5 ? (diameter>40?3:diameter>23?2:diameter>12?1:0)
                     : (diameter>14?3:diameter>7?2:diameter>3.4f?1:0);
            if(box.z0<.006f)level=3;
            if(j.type==1 && level==3){detailed[g]=1;pores=true;continue;}
            if(j.grain)for(int k:profile.points[level])
                p[base+k]=lens.project(j.grain->point(g,g*stride+k));
            for(Tri t:profile.tri[level])emit({t.a+base,t.b+base,t.c+base});
        }
        if(pores)for(int i=0;i<j.m;++i){
            Tri t=j.faces[i];
            if(detailed[j.parent[t.a]-j.parent[0]])emit(t);
        }
    }
    void nucleus(int lo,int hi,float* bins,bool test){
        hi=min(hi,int(candidates.size()));
        for(int i=lo;i<hi;++i){
            Tri t=candidates[i];
            auto a=p[t.a],b=p[t.b],c=p[t.c];
            Box box;box.add(a);box.add(b);box.add(c);
            if(!test)occlude(bins,a,b,c,box);
            else if(box.covered(bins,.00135f))candidates[i].a=-1;
        }
    }
    void trim(const float *bins){
        Job& j=*job;
        if(int(mapping.size())<j.n)mapping.resize(j.n);
        if(!dense && candidates.empty())return;
        std::fill_n(mapping.begin(),j.n,-1);
        auto get=[&](int src){
            int &pos=mapping[src];
            if(pos<0){
                pos=j.used++;
                j.indices[pos]=src;
            }
            return pos;
        };
        if(dense){
            for(int i=0;i<j.m;++i){
                if(!visible[i])continue;
                ++j.visible;
                if(visible[i]==2)continue;
                Tri t=j.faces[i];
                j.out[j.nt++]={get(t.a),get(t.b),get(t.c)};
            }
            return;
        }
        j.visible=int(candidates.size());
        if(j.type==1){
            for(Tri t:candidates)if(t.a>=0)j.out[j.nt++]={get(t.a),get(t.b),get(t.c)};
            return;
        }
        float gap=j.type==3?.00065f:.00135f;
        for(Tri t:candidates){
            Box b;b.add(p[t.a]);b.add(p[t.b]);b.add(p[t.c]);
            if(b.covered(bins,gap))continue;
            j.out[j.nt++]={get(t.a),get(t.b),get(t.c)};
        }
    }
};
// A grain has no vertices shared with any neighbour. Split a large
// packet in Morton order, cull against the common depth, then prefix
// the disjoint vertex and triangle ranges in exactly that order.
struct Strip {
    Job piece;
    Patch patch;
    vector<int> ids;
    vector<Tri> tris;
    int points,faces;
    void start(Job& j,int begin,int end,const Lens& lens,float *bins) {
        piece=j;
        piece.order+=begin;
        piece.groups=end-begin;
        piece.n=(j.n/j.groups)*piece.groups;
        piece.m=(j.m/j.groups)*piece.groups;
        if(int(tris.size())<piece.m)tris.resize(piece.m);
        piece.out=tris.data();
        if(int(ids.size())<piece.n)ids.resize(piece.n);
        piece.indices=ids.data();
        patch.prepare(piece,lens,bins);
    }
    void prefix(Job& j){
        points=j.used;faces=j.nt;
        j.used+=piece.used;j.nt+=piece.nt;j.visible+=piece.visible;
    }
    void emit(Job& j,int vertexOffset,int faceOffset)const{
        int stride=profiles[j.type].stride;
        for(int i=0;i<piece.used;++i){
            int id=ids[i],g=piece.order[id/stride],src=g*stride+id%stride;
            j.grain->publish(g,src,vertexOffset+points+i);
            j.indices[vertexOffset+points+i]=j.parent[g];
            if(j.grain->source)j.grain->source[points+i]=src;
        }
        for(int i=0;i<piece.nt;++i){
            Tri t=piece.out[i];
            int offset=vertexOffset+points;
            j.out[faceOffset+faces+i]={t.a+offset,t.b+offset,t.c+offset};
        }
    }
};
struct Stripe{int job,first,end;};
struct GrainLayer {
    vector<Stripe> partitions;
    vector<Strip> sectors;
    vector<float> grid,depth;
    vector<int> vertices,faces;
    Patch moving;
};
}
extern "C" GrainLayer* grain_layer(){return new GrainLayer;}
extern "C" void release_layer(GrainLayer *g){delete g;}

// Project the solved granular packets while independent fruit and film
// surfaces are being built. Their private depth minimum is associative.
// Final occlusion tests always use the entire current camera boundary.
extern "C" void project_layer(GrainLayer* g,const double* camera,int count,Job* jobs) {
    const Lens lens(camera);
    constexpr int lanes=4;
    auto& partitions=g->partitions;
    partitions.clear();
    for(int i=0;i<count;++i){
        int width=jobs[i].type==2?96:256;
        for(int j=0;j<jobs[i].groups;j+=width)
            partitions.push_back({i,j,min(j+width,jobs[i].groups)});
    }
    int parts=partitions.size();
    if(int(g->sectors.size())<parts)g->sectors.resize(parts);
    g->grid.resize(lanes*N);
    float *bins=g->grid.data();
    #pragma omp parallel num_threads(lanes)
    {
        int worker=omp_get_thread_num();
        #pragma omp for schedule(static)
        for(int i=0;i<lanes*N;++i)bins[i]=1e8f;
        #pragma omp for schedule(dynamic,1)
        for(int i=0;i<parts;++i){
            auto a=partitions[i];g->sectors[i].start(jobs[a.job],a.first,a.end,lens,bins+worker*N);
        }
        #pragma omp for schedule(static)
        for(int i=0;i<N;++i){
            float z=bins[i];
            for(int k=1;k<lanes;++k)z=min(z,bins[k*N+i]);
            bins[i]=z;
        }
    }
}
extern "C" void select_surfaces(const double *camera,int count,Job *jobs,GrainLayer* g,int save,int packets) {
    const Lens lens(camera);
    constexpr int threads=6;
    // Share this call's storage explicitly with the OpenMP team. No
    // thread-local object is accessed by name inside the parallel region.
    static thread_local vector<float> grid(threads*N);
    static thread_local vector<Patch> pool;
    if(int(pool.size())<count)pool.resize(count);
    auto* batches=pool.data();
    auto* bins=grid.data();
    vector<Stripe> strips;
    for(int i=0;i<count;++i)if(jobs[i].type<=1)
        for(int j=0;j<jobs[i].m;j+=4096)
            strips.push_back({i,j,min(j+4096,jobs[i].m)});
    int n=strips.size();
    const auto& partitions=g->partitions;
    int parts=partitions.size();
    auto* sectors=g->sectors.data();
    auto& vertices=g->vertices;auto& faces=g->faces;
    vertices.resize(packets);faces.resize(packets);
    #pragma omp parallel num_threads(threads)
    {
        int worker=omp_get_thread_num();
        #pragma omp for schedule(static)
        for(int i=0;i<threads*N;++i)bins[i]=1e8f;
        #pragma omp for schedule(dynamic,1)
        for(int i=0;i<count;++i)batches[i].prepare(jobs[i],lens,bins+worker*N);
        #pragma omp for schedule(dynamic,1)
        for(int i=0;i<n;++i){
            auto s=strips[i];
            if(jobs[s.job].type==1)batches[s.job].nucleus(s.first,s.end,bins+worker*N,false);
            else batches[s.job].screen(s.first,s.end,bins+worker*N);
        }
        #pragma omp for schedule(static)
        for(int i=0;i<N;++i){
            float z=min(g->grid[i],bins[i]);
            for(int k=1;k<threads;++k)z=min(z,bins[k*N+i]);
            bins[i]=z;
        }
        // Process granular compaction concurrently with large skin masks.
        #pragma omp for schedule(dynamic,1) nowait
        for(int i=0;i<count;++i)if(jobs[i].type>1)batches[i].trim(bins);
        #pragma omp for schedule(dynamic,1) nowait
        for(int i=0;i<parts;++i){
            auto& unit=sectors[i];
            unit.piece.used=unit.piece.nt=unit.piece.visible=0;
            unit.patch.trim(bins);
        }
        #pragma omp for schedule(dynamic,1)
        for(int i=0;i<n;++i){
            auto s=strips[i];
            if(jobs[s.job].type==1)batches[s.job].nucleus(s.first,s.end,bins,true);
            else batches[s.job].hide(s.first,s.end,bins);
        }
        #pragma omp single
        {
            for(int i=0;i<parts;++i)sectors[i].prefix(jobs[count+partitions[i].job]);
            // Each material has one freshly allocated destination. Publish
            // directly in original packet order without a second gather or
            // an index-rebasing pass. Source IDs stay packet-relative.
            int nv[2]={},nf[2]={};
            for(int i=0;i<packets;++i){
                const auto& job=jobs[count+i];
                int k=job.type-2;
                vertices[i]=nv[k];faces[i]=nf[k];
                nv[k]+=job.used;nf[k]+=job.nt;
            }
        }
        #pragma omp for schedule(dynamic,1) nowait
        for(int i=0;i<count;++i)if(jobs[i].type<=1)batches[i].trim(bins);
    }
    if(save)g->depth.assign(bins,bins+N);
}

// Output allocation follows compaction, so invisible surfaces never
// reserve a full-resolution position, index or colour array.
extern "C" void emit_layer(GrainLayer* g,Job* jobs){
    int parts=g->partitions.size();
    #pragma omp parallel for num_threads(6) schedule(dynamic,1)
    for(int i=0;i<parts;++i){
        int j=g->partitions[i].job;
        g->sectors[i].emit(jobs[j],g->vertices[j],g->faces[j]);
    }
}

#include "refit.cpp"
