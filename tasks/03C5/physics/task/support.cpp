#include <omp.h>
// Same donor sweep and disjoint checkerboard ordering as Film.advance.
// SI units. Heights in metres, parcel volumes in m^3 and energy in joules.
#include <algorithm>
#include <cmath>
#include <vector>

extern "C" int advance(double* h, const double* z, double* v, int n, int width, double* loss) {
    const int size=width*width;
    bool moving=false;
    for (int step=0;step<15;++step) {
        moving=false;
        for (int axis=0;axis<2;++axis) {
            const int stride=axis ? 1:width;
            for (int shift=0;shift<2;++shift) {
                double transfer=0.,dissipation=0.;
                for (int y=axis ? 0:shift;y<width-(1-axis);y+=axis ? 1:2) {
                    for (int x=axis ? shift:0;x<width-axis;x+=axis ? 2:1) {
                        int l=y*width+x,r=l+stride;
                        const double delta=(z[l]-z[r])+h[l]-h[r];
                        const double donor=delta>0 ? h[l]:h[r];
                        const double flux=std::min(.41*(std::abs(delta)-.00054),.45*(donor-.00036));
                        if (flux<=.000025) continue;
                        moving=true;
                        transfer+=flux;
                        dissipation+=flux*(std::abs(delta)-flux);
                        const double rate=flux/donor;
                        for (int j=0;j<n;++j) {
                            auto parcel=v+j*size;
                            const double amount=(delta>0 ? parcel[l]:-parcel[r])*rate;
                            parcel[l]-=amount;
                            parcel[r]+=amount;
                        }
                        const double dh=std::copysign(flux,delta);
                        h[l]-=dh;
                        h[r]+=dh;
                    }
                }
                loss[0]+=transfer*(.002*.002);
                loss[1]+=(990.*9.81*(.002*.002))*dissipation;
            }
        }
        if (!moving) break;
    }
    return moving;
}

// Maximum at the original 1 mm bins before applying the capillary filter.
extern "C" void deposit(double* z, const double* p, int n, const double* centers) {
    for (int j=0;j<n;++j,p+=3) {
        const int i=(p[0]>.371)+2*(p[1]<-.213);
        const double x=p[0]-centers[3*i],y=p[1]-centers[3*i+1];
        if (x*x+y*y>=.093*.093) continue;
        int col=std::nearbyint(x*1000+96), row=std::nearbyint(y*1000+96);
        auto& cell=z[(193*i+row)*193+col];
        cell=std::max(cell,p[2]-centers[3*i+2]);
    }
}

// Fine support without materializing millions of world-space points.
struct Coat { const double *p,*r,*local; int n,m; };
extern "C" void coat_support(double* z,const double* centers,int count,const Coat *packets) {
    // Each lane accumulates exact maxima, including overlap between lots.
    constexpr int lanes=4, size=4*193*193;
    static thread_local std::vector<double> pool(lanes*size);
    double *grid=pool.data();
    #pragma omp parallel num_threads(lanes)
    {
        #pragma omp for schedule(static)
        for(int i=0;i<lanes*size;++i)grid[i]=0.;
        int lane=omp_get_thread_num();
        for(int a=0;a<count;++a){
            const Coat &q=packets[a];
            #pragma omp for schedule(static) nowait
            for(int i=0;i<q.n;++i){
                auto p=q.p+3*i,r=q.r+3*i;
                if(r[0]<=0.)continue;
                for(int j=i*q.m;j<(i+1)*q.m;++j){
                    double x=p[0]+q.local[3*j]*r[0],y=p[1]+q.local[3*j+1]*r[1];
                    int k=(x>.371)+2*(y<-.213);
                    x-=centers[3*k];y-=centers[3*k+1];
                    if(x*x+y*y>=.093*.093)continue;
                    int col=std::nearbyint(x*1000+96),row=std::nearbyint(y*1000+96);
                    auto &cell=grid[lane*size+(193*k+row)*193+col];
                    cell=std::max(cell,p[2]+q.local[3*j+2]*r[2]-centers[3*k+2]);
                }
            }
        }
        #pragma omp barrier
        #pragma omp for schedule(static)
        for(int i=0;i<size;++i)for(int j=0;j<lanes;++j)z[i]=std::max(z[i],grid[j*size+i]);
    }
}

// Keep the three scatter-add passes in source order to avoid rounding
// differences in the area-weighted vertex normals.
extern "C" void normals(const float* v, const int* tri, float* out, int n, int m) {
    static thread_local std::vector<float> face;
    if(int(face.size())<3*m)face.resize(3*m);
    for (int k=0;k<3*m;k+=3) {
        const float *a=v+tri[k]*3, *b=v+tri[k+1]*3, *c=v+tri[k+2]*3;
        float x=b[0]-a[0],y=b[1]-a[1],z=b[2]-a[2];
        float u=c[0]-a[0],w=c[1]-a[1],t=c[2]-a[2];
        face[k]=y*t-z*w;
        face[k+1]=z*u-x*t;
        face[k+2]=x*w-y*u;
    }
    for (int i=0;i<3;++i) for (int k=0;k<3*m;k+=3) {
        float* p=out+3*tri[k+i];
        p[0]+=face[k];p[1]+=face[k+1];p[2]+=face[k+2];
    }
    for (int k=0;k<n;++k,out+=3) {
        float d=std::max(1.e-12f,std::sqrt(out[0]*out[0]+out[1]*out[1]+out[2]*out[2]));
        out[0]/=d;out[1]/=d;out[2]/=d;
    }
}

// Refit a hierarchy over contiguous tissue patches. Points are never
// subsampled. Queries descend both sides whenever the far side can win.
struct Box { float lo[3],hi[3]; };
static inline double bound(const Box& b,const double* p) {
    double d=0.;
    for(int k=0;k<3;++k) {
        double delta=std::max(0.,std::max(b.lo[k]-p[k],p[k]-b.hi[k]));
        d+=delta*delta;
    }
    return d;
}
// Order short vertex runs spatially as well. Packing by material alone leaves
// the pore walls and overlaid apple sections far apart in storage.
static unsigned spread(unsigned x) {
    x=(x|(x<<16))&0x030000ff;
    x=(x|(x<<8))&0x0300f00f;
    x=(x|(x<<4))&0x030c30c3;
    return (x|(x<<2))&0x09249249;
}
static Box join(Box a,const Box& b){
    for(int k=0;k<3;++k){
        a.lo[k]=std::min(a.lo[k],b.lo[k]);
        a.hi[k]=std::max(a.hi[k],b.hi[k]);
    }
    return a;
}
struct Tree {
    static constexpr int run=16;
    int n,leaves;
    std::vector<Box> boxes;
    std::vector<int> order,first,next;
    unsigned slots=1;
    Tree(const float* v,int count):n(count),leaves((count+run-1)/run),boxes(2*leaves),order(leaves) {
        std::vector<Box> raw(leaves);
        for(int i=0;i<leaves;++i){
            int start=run*i;
            Box& b=raw[i];
            for(int k=0;k<3;++k)b.lo[k]=b.hi[k]=v[3*start+k];
            for(int j=start+1;j<std::min(n,start+run);++j)
                for(int k=0;k<3;++k){
                    b.lo[k]=std::min(b.lo[k],v[3*j+k]);
                    b.hi[k]=std::max(b.hi[k],v[3*j+k]);
                }
            order[i]=i;
        }
        if(leaves>64){
            Box scene=raw[0];
            for(auto b:raw)scene=join(scene,b);
            std::vector<unsigned> keys(leaves);
            std::vector<int> aux(leaves);
            float gain[3];
            for(int k=0;k<3;++k)gain[k]=511.f/std::max(1e-9f,scene.hi[k]-scene.lo[k]);
            for(int i=0;i<leaves;++i)for(int k=0;k<3;++k){
                float mid=(raw[i].hi[k]-scene.lo[k])+(raw[i].lo[k]-scene.lo[k]);
                keys[i]|=spread(unsigned(mid*gain[k]))<<k;
            }
            for(int b=0;b<30;b+=10){
                int starts[1025]={};
                for(auto key:keys)++starts[((key>>b)&1023)+1];
                for(int j=1;j<1024;++j)starts[j]+=starts[j-1];
                for(int i:order)aux[starts[(keys[i]>>b)&1023]++]=i;
                order.swap(aux);
            }
        }
        for(int i=0;i<leaves;++i)boxes[leaves+i]=raw[order[i]];
        for(int j=leaves-1;j>0;--j)boxes[j]=join(boxes[2*j],boxes[2*j+1]);
    }
    void nearest(int node,const float* v,const double* p,double& best,int& index) const {
        if(node>=leaves) {
            int start=order[node-leaves]*run;
            for(int j=start;j<std::min(start+run,n);++j) {
                double a=v[3*j]-p[0],b=v[3*j+1]-p[1],c=v[3*j+2]-p[2];
                double d=a*a+b*b+c*c;
                if(d<best || (d==best && j<index)) {best=d;index=j;}
            }
            return;
        }
        int i=2*node,j=i+1;
        double l=bound(boxes[i],p),r=bound(boxes[j],p);
        if(r<l){std::swap(i,j);std::swap(l,r);}
        if(l<=best)nearest(i,v,p,best,index);
        if(r<=best)nearest(j,v,p,best,index);
    }
};
extern "C" Tree* spatial_index(const float *v,int n){return new Tree(v,n);}
extern "C" void dispose_index(Tree *tree){delete tree;}
// Seed the exact nearest query from a dyadic 1/512 m grid. A complete
// 3x3x3 search gives a certificate only inside one cell width. Outside
// that radius use the original full hierarchy, including all ties.
static unsigned cell(int x,int y,int z,unsigned mask){
    return ((unsigned(x)*73856093u)^(unsigned(y)*19349663u)^(unsigned(z)*83492791u))&mask;
}
extern "C" void lookup(Tree* tree,const float* v,const double* pos,int m,double* distances,int* indices) {
    constexpr double scale=512;
    bool dense=m>900 && tree->n>=256;
    // Owned by the same immutable vertex array as the exact BVH.
    // One thermal FIFO populates the grid before the parallel read phase.
    auto& first=tree->first;
    auto& next=tree->next;
    auto& slots=tree->slots;
    if(dense && first.empty()){
        while(slots<unsigned(3*tree->n))slots*=2;
        first.assign(slots,-1);next.resize(tree->n);
        for(int j=0;j<tree->n;++j){
            auto p=v+3*j;
            auto k=cell(std::floor(p[0]*scale),std::floor(p[1]*scale),std::floor(p[2]*scale),slots-1);
            next[j]=first[k];first[k]=j;
        }
    }
    #pragma omp parallel for schedule(static) num_threads(4) if(m>650)
    for(int i=0;i<m;++i){
        double d=INFINITY;auto p=pos+3*i;int idx=-1;
        if(dense){
            int x=std::floor(p[0]*scale),y=std::floor(p[1]*scale),z=std::floor(p[2]*scale);
            for(int u=x-1;u<=x+1;++u)for(int w=y-1;w<=y+1;++w)for(int h=z-1;h<=z+1;++h){
                int j=first[cell(u,w,h,slots-1)];
                for(;j!=-1;j=next[j]){
                    double a=v[3*j]-p[0],b=v[3*j+1]-p[1],c=v[3*j+2]-p[2];
                    double r=a*a+b*b+c*c;
                    if(r<d || (r==d && j<idx)){d=r;idx=j;}
                }
            }
        }
        if(d>=1/(scale*scale))tree->nearest(1,v,p,d,idx);
        distances[i]=std::sqrt(d);indices[i]=idx;
    }
}

// Exact vertical intersections on both deformed cut faces. Input layout
// [side,wedge,triangle,corner,xyz]. Preserve the original determinant cutoff.
extern "C" void pierce(const double *faces, const double *xy,const long *ids,
                       int n,int tris,double *top,double *low){
    for(int j=0;j<n;++j){
        const long i=ids[j];
        top[j]=-INFINITY; low[j]=INFINITY;
        for(int k=0;k<2;++k){
            auto a=faces+9*tris*(k*48+i);
            for(int l=0;l<tris;++l,a+=9){
                double ex=a[3]-a[0],ey=a[4]-a[1],fx=a[6]-a[0],fy=a[7]-a[1];
                double dx=xy[2*i]-a[0],dy=xy[2*i+1]-a[1],det=ex*fy-ey*fx;
                if(std::abs(det)<1e-12)continue;
                double u=(dx*fy-dy*fx)/det,v=(ex*dy-ey*dx)/det;
                if(u>=0 && v>=0 && u+v<=1){
                    double h=a[2]+u*(a[5]-a[2])+v*(a[8]-a[2]);
                    top[j]=std::max(top[j],h);low[j]=std::min(low[j],h);
                }
            }
        }
    }
}

// Same 2 mm support reduction as the hydraulic solver, before filtering.
extern "C" void film_bed(double *z,const double *v,int count,const double *plate){
    for(int i=0;i<count;++i,v+=3){
        double x=v[0]-plate[0],y=v[1]-plate[1];
        if(std::sqrt(x*x+y*y)>=.093)continue;
        int u=std::nearbyint(x/.002+48),w=std::nearbyint(y/.002+48);
        double &q=z[97*w+u];
        q=std::max(q,v[2]-plate[2]);
    }
}

// Interpolate the 97-point finite volume grid onto the original 193-point
// optical grid. Keep scipy order=1's four terms and summation order.
extern "C" void half_grid(const double *src,double *out) {
    for(int y=0;y<193;++y){
        const double* r=src+(y/2)*97;
        const double* s=y<192?r+97:r;
        for(int x=0;x<193;++x){
            int i=x/2,j=x<192?i+1:i;
            if(y&1) {
                if(x&1)*out++=r[i]*.25+r[j]*.25+s[i]*.25+s[j]*.25;
                else *out++=r[i]*.5+s[i]*.5;
            }else *out++=x&1?r[i]*.5+r[i+1]*.5:r[i];
        }
    }
}
// Symmetric separable ndimage correlate1d. Reflect and visit pairs in
// precisely the same order, from outermost to innermost.
extern "C" void film_filter(const double *in,double *out,int radius,const double* kernel) {
    static thread_local std::vector<double> tmp(193*193);
    auto mirror=[](int i){return i<0?-1-i:i>=193?385-i:i;};
    for(int axis=0;axis<2;++axis){
        double* dst=axis?out:tmp.data();
        for(int y=0;y<193;++y){
            auto row=in+193*y;
            auto dest=dst+193*y;
            for(int x=0;x<193;++x)dest[x]=row[x]*kernel[radius];
            for(int j=radius;j>0;--j){
                double c=kernel[radius-j];
                if(axis){
                    for(int x=0;x<j;++x)dest[x]+=(row[mirror(x-j)]+row[x+j])*c;
                    for(int x=j;x<193-j;++x)dest[x]+=(row[x-j]+row[x+j])*c;
                    for(int x=193-j;x<193;++x)dest[x]+=(row[x-j]+row[mirror(x+j)])*c;
                }else{
                    auto a=in+193*mirror(y-j),b=in+193*mirror(y+j);
                    for(int x=0;x<193;++x)dest[x]+=(a[x]+b[x])*c;
                }
            }
        }
        in=tmp.data();
    }
}
// Scan active cells and generate the original lexicographic half-edge
// ordering without allocating dense triangle and nonzero index arrays.
extern "C" int wet_faces(const double* z,int* points,int* faces,int* edge,int* lengths){
    constexpr int w=193,N=w*w;
    static thread_local std::vector<int> map(N);
    static thread_local std::vector<signed char> boundary(3*N);
    std::fill(map.begin(),map.end(),-1);
    std::fill(boundary.begin(),boundary.end(),0);
    int m=0;
    auto add=[&](int a,int b,int c){
        map[a]=map[b]=map[c]=0;
        faces[m++]=a;faces[m++]=b;faces[m++]=c;
    };
    for(int j=0;j<N-w;++j)if(j%w!=w-1){
        if((z[j]+z[j+1]+z[j+w+1])/3>.000083){
            add(j,j+1,j+w+1);
            ++boundary[3*j];++boundary[3*(j+1)+1];--boundary[3*j+2];
        }
    }
    for(int j=0;j<N-w;++j)if(j%w!=w-1){
        if((z[j]+z[j+w+1]+z[j+w])/3>.000083){
            add(j,j+w+1,j+w);
            --boundary[3*(j+w)];--boundary[3*j+1];++boundary[3*j+2];
        }
    }
    if(!m)return 0;
    int n=0,e=0;
    for(int i=0;i<N;++i)if(map[i]==0){map[i]=n;points[n++]=i;}
    for(int i=0;i<n;++i)points[n+i]=points[i]+N;
    for(int i=0;i<m;i+=3)for(int j=0;j<3;++j){
        faces[i+j]=map[faces[i+j]];
        faces[m+i+2-j]=faces[i+j]+n;
    }
    for(int i=0;i<n;++i)for(int j=0;j<3;++j){
        int p=points[i],sign=boundary[3*p+j];
        if(!sign)continue;
        int q=map[p+(j==0?1:w+j-1)];
        edge[2*e]=sign>0?i:q;
        edge[2*e+1]=sign>0?q:i;
        ++e;
    }
    for(int i=0;i<e;++i){
        int a=edge[2*i],b=edge[2*i+1];
        auto t=faces+2*m+3*i;
        t[0]=b;t[1]=a;t[2]=a+n;
        t+=3*e;t[0]=b;t[1]=a+n;t[2]=b+n;
    }
    lengths[0]=2*m/3+2*e;lengths[1]=e;
    return 2*n;
}

// Rebuild liquid surfaces plate by plate with private scratch. Keep both
// volume reductions in NumPy so its pairwise reduction order is unchanged.
namespace {
constexpr int width=193,cells=width*width;
struct FilmWork {
    const double *bulk,*head,*wet,*coat,*skin;
    double *base,*area,*depth,*height,*thick;
    int *ids,*tri,*edge,*lengths;
    double *points;
    double scale;
};
}
extern "C" void films(FilmWork* w,int count,int phase,const double* kernel,int radius,
                      const double* axis,const double* center){
    #pragma omp parallel for schedule(static) num_threads(count) if(count>1)
    for(int index=0;index<count;++index){
        auto& f=w[index];
        static thread_local std::vector<double> tmp(2*cells);
        double *src=tmp.data(),*smooth=src+cells;
        if(phase==0){
            for(int j=0;j<cells;++j)src[j]=.77*f.skin[j]+.23*f.bulk[j];
            film_filter(src,f.base,radius,kernel);
            for(int j=0;j<cells;++j){
                int x=j%width,y=j/width;
                auto gradient=[&](int k,int step){
                    if(k==0)return (f.base[j+step]-f.base[j])/.001;
                    if(k==width-1)return (f.base[j]-f.base[j-step])/.001;
                    return (f.base[j+step]-f.base[j-step])/.002;
                };
                double dx=gradient(x,1),dy=gradient(y,width);
                f.area[j]=std::sqrt(1+dx*dx+dy*dy);
                double d=f.wet[j]*(.77*std::max(0.,f.head[j]-f.base[j])+.23*f.coat[j]);
                f.depth[j]=std::min(d,1.55*f.coat[j]);
            }
        }else if(phase==1){
            for(int j=0;j<cells;++j){
                f.depth[j]*=f.scale;
                src[j]=f.base[j]+f.depth[j];
            }
            film_filter(src,smooth,radius,kernel);
            for(int j=0;j<cells;++j){
                double norm=f.depth[j]/f.area[j];
                double top=src[j]+(smooth[j]-src[j])*std::clamp(norm/.002,0.,1.)*.83;
                f.height[j]=(std::max(f.base[j]+.21*f.depth[j],top)-f.base[j])*f.wet[j];
            }
        }else{
            for(int j=0;j<cells;++j){
                f.height[j]*=f.scale;
                f.thick[j]=f.height[j]/f.area[j];
            }
            int n=wet_faces(f.thick,f.ids,f.tri,f.edge,f.lengths)/2;
            f.lengths[2]=n;
            if(!n)continue;
            auto plate=center+3*index;
            std::fill_n(src,2*n,0.);
            for(int i=0;i<n;++i){
                int j=f.ids[i];
                auto top=f.points+3*i,bottom=top+3*n;
                top[0]=bottom[0]=axis[j%width]+plate[0];
                top[1]=bottom[1]=axis[j/width]+plate[1];
                top[2]=(f.base[j]+f.height[j])+plate[2];
                bottom[2]=(f.base[j]-.00004)+plate[2];
            }
            // Preserve the two scatter-add sweeps, including repeated indices.
            for(int side=0;side<2;++side)for(int i=0;i<f.lengths[1];++i){
                int a=f.edge[2*i],b=f.edge[2*i+1];
                for(int k=0;k<2;++k){
                    double shift=.22*(f.points[3*b+k]-f.points[3*a+k]);
                    src[2*(side?b:a)+k]+=side?-shift:shift;
                }
            }
            for(int i=0;i<n;++i)for(int k=0;k<2;++k){
                double offset=std::clamp(src[2*i+k],-.00032,.00032);
                f.points[3*i+k]+=offset;
                f.points[3*(i+n)+k]+=offset;
            }
        }
    }
}

// Independent materials, unchanged per-mesh summation and primitive order.
extern "C" void limits(const float*,int,float*);
struct Derived {
    const float *points;
    const int *faces;
    float *extent,*directions;
    int n,m;
};
extern "C" int derived(Derived *work,int count) {
    int invalid=0;
    #pragma omp parallel for num_threads(6) schedule(dynamic,1) if(count>=3) reduction(|:invalid)
    for(int i=0;i<count;++i){
        auto& d=work[i];
        if(d.extent)limits(d.points,d.n,d.extent);
        if(!d.directions)continue;
        bool bad=false;
        for(int j=0;j<3*d.m;++j)bad|=unsigned(d.faces[j])>=unsigned(d.n);
        if(bad){invalid=1;continue;}
        normals(d.points,d.faces,d.directions,d.n,d.m);
    }
    return invalid;
}
