// 180 full strands, each a pair of 13-node beams. Double precision throughout.
// CPU component test and CUDA graph share every projection and collision law.
#include <cmath>
#include <algorithm>
#include <cstdint>
#ifdef __CUDACC__
#define F __device__ __forceinline__
#else
#define F inline
using std::min;
using std::max;
#endif
namespace strands {
constexpr int REFRESH=4, RELINEARIZE=5;
constexpr int N=4680,K=13,H=65536,MAXPAIRS=524288;
using U=unsigned long long;
F double unit(double x){return min(1.,max(0.,x));}
struct V {
 double x,y,z;
 F V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
 F V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
 F V operator*(double s)const{return {x*s,y*s,z*s};}
 F V& operator+=(V b){return *this=*this+b;}
 F V& operator-=(V b){return *this=*this-b;}
 F double dot(V b)const{return x*b.x+y*b.y+z*b.z;}
 F double sq()const{return dot(*this);}
 F double length()const{return sqrt(sq());}
 F V cap(double d)const{return sq()>d*d?*this*(d/length()):*this;}
};
F V mix(V* p,int i,double t){return p[i]+(p[i+1]-p[i])*t;}
F int fetch_add(int* p,int n){
#ifdef __CUDA_ARCH__
 return atomicAdd(p,n);
#else
 int old=*p;*p+=n;return old;
#endif
}
// Accumulate to <0.06 pm resolution. Integer reductions make the contact
// impulses independent of the order of thread block execution.
// Input is already range-checked by the caller. Round each value
// separately before the integer sum, including split endpoint forces.
F U small44(double a){
#ifdef __CUDA_ARCH__
 constexpr double bias=0x1.8p8;
 return U(__double_as_longlong(__dadd_rn(a,bias)))-U(__double_as_longlong(bias));
#else
 double x=a+0x1.8p8;U u;__builtin_memcpy(&u,&x,8);return u-0x4078000000000000ULL;
#endif
}
F void add_small(U* p,double a){
#ifdef __CUDA_ARCH__
 atomicAdd(p,small44(a));
#else
 *p+=small44(a);
#endif
}
F U fixed44(double a){
#if defined(__CUDA_ARCH__) || defined(TEST_DEVICE_LAYOUT)
 if(fabs(a)<128.)return small44(a);
#endif
 return (U)(long long)llrint(a*0x1p44);
}
F void deposit(U* p,double a){
 U value=fixed44(a);
#ifdef __CUDA_ARCH__
 if(value)atomicAdd(p,value);
#else
 *p+=value;
#endif
}
F double value(U a){
#ifdef __CUDA_ARCH__
 // Signed displacement sums and the usual small positive incidence
 // sums. Do not assume a maximum number of contacts on a shared node.
 if(a+(1ULL<<51)<(1ULL<<52))
    return __dadd_rn(__longlong_as_double(a+0x4078000000000000ULL),-0x1.8p8);
#elif defined(TEST_DEVICE_LAYOUT)
 if(a+(1ULL<<51)<(1ULL<<52)){
    U bits=a+0x4078000000000000ULL;double x;__builtin_memcpy(&x,&bits,8);return x-0x1.8p8;
 }
#endif
 return (long long)a*0x1p-44;
}
struct VecSum{
 U x,y,z;
 F void add(V v){deposit(&x,v.x);deposit(&y,v.y);deposit(&z,v.z);}
 F void bounded_add(V v){add_small(&x,v.x);add_small(&y,v.y);add_small(&z,v.z);}
 F V read(){return {value(x),value(y),value(z)};}
};
struct Patch{double i,t,limit; V goal,force;double err;};
struct Data{
 V x[N],v[N];
 double u[N],mass[N],boundary[33];
 Patch patches[14];
 int count,error;
 VecSum support[2];
};
struct Cell{int x,y,z; F int hash(){return (x*73856093u^y*19349663u^z*83492791u)&(H-1);}};

// Edge in a hash bin. The mask records the axes on which this cell
// is *above* the first cell of that edge. A pair is canonical exactly
// when no axis is above both first cells. Preserve the full cell key.
struct alignas(16) Link{int index,next;unsigned key,mask;};
F unsigned cell_id(Cell c){
 // Floor coordinates are in [-801,800] after the finite-world guard.
 // x and y take 11 bits each, z takes 10 bits plus one in mask.
 return (unsigned(c.x+1024)<<21)|(unsigned(c.y+1024)<<10)|(unsigned(c.z+1024)&1023u);
}
// Conservative 1/3000 m support boxes. The +/-10 m finite world
// fits signed 16 bits. pad_i + pad_j >= radius + 1.04 mm, strictly
// outside the exact 0.98 mm discovery band, including rounding.
struct alignas(16) Bounds {
 short lx,ly,lz,hx,hy,hz;
 F bool overlaps(Bounds b)const{
    return !(lx>b.hx || ly>b.hy || lz>b.hz || hx<b.lx || hy<b.ly || hz<b.lz);
 }
};
struct Pair{int i,j;double t,u,gap,w;V normal,previous;};
// A warp repeatedly reads the same fields of 32 consecutive contacts.
// Store those fields together, without changing pair count or precision.
// The serial-layout reference uses the same equations and integer impulses.
#if defined(__CUDACC__) || defined(TEST_DEVICE_LAYOUT)
struct alignas(128) ContactBlock {
    int i[32],j[32];
    double t[32],u[32],gap[32],w[32],nx[32],ny[32],nz[32],px[32],py[32],pz[32];

};
// The fixed normal solve visits each contact up to 18 times. Group rows
// by the two endpoint cases and by their initial separation. Sorting ONLY
// changes the order of independent Jacobi proposals. Even widely separated
// pairs must be evaluated again on every sweep, including the last one.
// A full-capacity overflow region retains every skewed or dense list.
#define STRAND_GROUPS 1
struct Contacts {
    static constexpr int groups=16, span=4096, extra=groups*span;
    ContactBlock blocks[(MAXPAIRS+extra)/32];
    int counts[groups+1], warps, tiles[(MAXPAIRS+extra)/32];
    F void reset(int i){
        if(i<=groups)counts[i]=0;
        if(!i)warps=0;
    }
    F int insert_fixed(int group){
#ifdef __CUDA_ARCH__
        unsigned mask=__match_any_sync(__activemask(),group);
        int leader=__ffs(mask)-1,lane=threadIdx.x&31;
        int base=leader==lane?atomicAdd(counts+group,__popc(mask)):0;
        int rank=__shfl_sync(mask,base,leader)+__popc(mask&((1u<<lane)-1));
#else
        int rank=counts[group]++;
#endif
        if(rank>=span){
            group=groups;
            rank=fetch_add(counts+group,1);
        }
        int row=group*span+rank;
        // Publish exactly one tile for every occupied warp. No consumer
        // until resolve has finished, so no cross-warp wait is needed.
        if(!(rank&31))tiles[fetch_add(&warps,1)]=row;
        return row;
    }
    F int fixed_row(int index){
        int start=tiles[index>>5],group=min(groups,start/span);
        int row=start+(index&31);
        return row-group*span<counts[group]?row:-1;
    }
    F Pair get(int r){
        auto &b=blocks[r/32];int k=r%32;
        return {b.i[k],b.j[k],b.t[k],b.u[k],b.gap[k],b.w[k],
                {b.nx[k],b.ny[k],b.nz[k]},{b.px[k],b.py[k],b.pz[k]}};
    }
    F void set(int r,Pair p,bool fresh){
        auto &b=blocks[r/32];int k=r%32;
        if(fresh){
            b.i[k]=p.i;b.j[k]=p.j;b.gap[k]=p.gap;
            b.px[k]=p.previous.x;b.py[k]=p.previous.y;b.pz[k]=p.previous.z;
        }
        b.t[k]=p.t;b.u[k]=p.u;b.w[k]=p.w;
        b.nx[k]=p.normal.x;b.ny[k]=p.normal.y;b.nz[k]=p.normal.z;
    }
};
// Only nonzero projections need a second pass for shared-node
// relaxation. Adjacent active lanes emit adjacent packets. Keep the
// full fixed/contact geometry for the next relinearization.
struct alignas(128) MovingBlock {
    unsigned edge[32];
    double t[32],u[32],w[32],x[32],y[32],z[32];
};
#else
struct Contacts {
    Pair pair[MAXPAIRS];
    V delta[MAXPAIRS];
    F Pair get(int r){return pair[r];}
    F void set(int r,Pair p,bool){pair[r]=p;}
    F void push(int r,V v){delta[r]=v;}
    F V motion(int r){return delta[r];}
};
#endif
struct State {
 Data d;
 V prior[N],initial[14],sum[14];
 double rad[N],rest[N],bend[N],bottom[N],mu[N];
 int heads[H],links,pairs,allocated,candidates;
 // At most one canonical common cell per unordered pair, even with
 // hash collisions. Store every potential edge pair, never truncate.
 static constexpr int E=N/K*(K-1), capacity=E*(E-1)/2;
#if defined(__CUDACC__) || defined(TEST_DEVICE_LAYOUT)
 unsigned potential[capacity];
 MovingBlock moving[MAXPAIRS/32];
 int live;

 // Immutable for the initial closest-point search of this rebuild only.
 // Four diagonal slab intervals per edge. Compute from BOTH endpoints
 // in double; binned limits need only be monotone. An expanded Cartesian
 // box of radius pad also covers every unit diagonal projection with
 // half-width sqrt(3)*pad in unnormalized coordinates.
 struct alignas(16) Slabs{
    short lo[4],hi[4];
    F bool overlaps(Slabs b)const{
        bool valid=true;
        #pragma unroll
        for(int j=0;j<4;j++)valid&=(lo[j]<=b.hi[j] && b.lo[j]<=hi[j]);
        return valid;
    }
 } diagonal[N];
 V segment[N];
 double length2[N];
#endif
 static constexpr int storage=H*2;
 Link bins[storage],link[storage];Contacts contact;
 double slope[8],scale[8],flex[N];
 V curvature[N];
 int old_dishes[N],patchAt[N/K];
 Bounds extent[N];
 // Conservative Verlet list for pressure searches within ONE material
 // step. Only candidate IDs survive, never an old contact or a pressure.
 static constexpr double shell=.00045;
 V anchor[N];
 int rebuild;
 F bool escaped(int i){
   V dlt=d.x[i]-anchor[i];
   return !(fabs(dlt.x)<=shell && fabs(dlt.y)<=shell && fabs(dlt.z)<=shell);
 }
 unsigned char closed[MAXPAIRS];
 VecSum offset[N];
 U weight[N];

 VecSum support[2][N];
 F void init(int i){
#if defined(__CUDACC__) || defined(TEST_DEVICE_LAYOUT)
   if(!i)live=0;
#endif
   if(i<N/K){
     int patch=-1;
     for(int a=0;a<d.count;a++)if(int(d.patches[a].i)/K==i)patch=a;
     patchAt[i]=patch;
   }
   support[0][i]={};support[1][i]={};
   if(i>0 && i<8){
     const double*r=d.boundary+12,*z=r+8;
     slope[i]=(z[i]-z[i-1])/(r[i]-r[i-1]);
     scale[i]=1./sqrt(1.+slope[i]*slope[i]);
   }
   flex[i]=.00042+.0014*max(0.,1.-d.u[i]/1.43);
   double u=unit(d.u[i]/1.43);
   rad[i]=.00090*(1+.28*d.u[i]); rest[i]=.125/(K-1)*(1+.035*u);
   bend[i]=.024+.38*(1-u)*(1-u)*(1-u);
   if(i<d.count){
    Patch &p=d.patches[i]; initial[i]=mix(d.x,(int)p.i,p.t); p.force={};
   }
 }
 F void advance(int i,double h){
   if(i<d.count)sum[i]={};
   V& v=d.v[i]; V& x=d.x[i];double*b=d.boundary;
   prior[i]=x;
   int mask=0;
   for(int j=6;j<=9;j+=3){
     double dx=x.x-b[j],dy=x.y-b[j+1];
     if(fabs(dx)<=b[19] && fabs(dy)<=b[19] && hypot(dx,dy)<=b[19])mask|=1<<j;
   }
   old_dishes[i]=mask;
   if(x.x<b[6]+.135){v.z-=9.81*h;v=v*exp(-5.*h);}
   x+=v*h;
   double*g=b+28;
   double z=(x.x>=g[0]&&x.x<=g[1]&&x.y>=g[2]&&x.y<=g[3])?g[4]:.889;
   if(max(prior[i].z,x.z)>b[2]-.007 && fabs(x.x-b[0])<.141){
     double r=hypot(x.x-b[0],x.y-b[1]);
     if(r<.14)z=b[2]+.043*pow(unit((r-.099)/.04),1.7);
   }
   if(fabs(x.x-b[3])<.17&&fabs(x.y-b[4])<.118)z=b[5];
   bottom[i]=z+rad[i];mu[i]=x.x<b[6]+.135?.54:.23;
   offset[i]={};weight[i]=0;
 }
 F int bounds(int i,bool first,Cell &l,Cell &r,bool buffer=false){
   if(buffer)anchor[i]=d.x[i];
   if(first && i%K && i%K!=K-1)
     curvature[i]=(prior[i-1]+prior[i+1])*.5-prior[i];
   if(i%K==K-1)return 0;
   V p=d.x[i],q=d.x[i+1];
   // Non-finite positions and exploded edges must stop before cell conversion.
   if(!(p.sq()<100. && q.sq()<100. && (q-p).sq()<.10*.10 && rad[i]>0. && rad[i]<.005)){
       return -1;
   }
#if defined(__CUDACC__) || defined(TEST_DEVICE_LAYOUT)
   segment[i]=q-p;length2[i]=max(1.e-16,segment[i].sq());
#endif
   double pad=max(rad[i],rad[i+1])+.00052+(buffer?shell:0.);
#if defined(__CUDACC__) || defined(TEST_DEVICE_LAYOUT)
   // |point|<10 from the guard above. +/-sqrt(3)*10 plus padding
   // fits signed int16 at 1800 bins/m. The small outward margin also
   // protects the exact 0.98 mm band against endpoint roundoff.
   double extra=1.732051*pad;
   double a[4]={p.x+p.y+p.z,p.x-p.y+p.z,p.x+p.y-p.z,p.x-p.y-p.z};
   double b[4]={q.x+q.y+q.z,q.x-q.y+q.z,q.x+q.y-q.z,q.x-q.y-q.z};
   Slabs slab;
   #pragma unroll
   for(int j=0;j<4;j++){
      slab.lo[j]=short(floor((min(a[j],b[j])-extra)*1800));
      slab.hi[j]=short(floor((max(a[j],b[j])+extra)*1800));
   }
   diagonal[i]=slab;
#endif
   extent[i]={short(floor((min(p.x,q.x)-pad)*3000)),short(floor((min(p.y,q.y)-pad)*3000)),
              short(floor((min(p.z,q.z)-pad)*3000)),short(floor((max(p.x,q.x)+pad)*3000)),
              short(floor((max(p.y,q.y)+pad)*3000)),short(floor((max(p.z,q.z)+pad)*3000))};
   l={int(floor((min(p.x,q.x)-pad)*80)),int(floor((min(p.y,q.y)-pad)*80)),int(floor((min(p.z,q.z)-pad)*80))};
   r={int(floor((max(p.x,q.x)+pad)*80)),int(floor((max(p.y,q.y)+pad)*80)),int(floor((max(p.z,q.z)+pad)*80))};
   int n=(r.x-l.x+1)*(r.y-l.y+1)*(r.z-l.z+1);
   return n;
 }
 F void insert(int i,bool first=true,bool buffer=false){
   Cell l,r;
   int n=bounds(i,first,l,r,buffer);
   if(n<0){d.error=3;return;}
   if(!n)return;
   int start=fetch_add(&links,n);

   if(start<0 || n<=0 || n>storage || start>storage-n){d.error=1;return;}
   for(int a=l.x;a<=r.x;a++)for(int b=l.y;b<=r.y;b++)for(int c=l.z;c<=r.z;c++){
     Cell at{a,b,c};int h=at.hash();
     // Keep cell identity in case distinct cells hash to the same bin.
     int rank=fetch_add(heads+h,1);
     unsigned mask=(a>l.x)|((b>l.y)<<1)|((c>l.z)<<2)|(((c+1024)>>10)<<3);
     // The hash is needed once for scattering. Keep it above bit 3.
     bins[start++]={i,rank,cell_id(at),mask|(unsigned(h)<<4)};
   }
 }
 // Each hash bin gets an exclusive contiguous interval. An edge visiting
 // many bins keeps its per-bin rank. No dependent pointer walk per pair.
 F void reserve_bin(int h){
   int n=heads[h];
   if(n)heads[h]=fetch_add(&allocated,n);
 }
 F void pack(int id){
   if(id>=links || links>storage)return;
   Link e=bins[id];
   int start=heads[e.mask>>4];
   link[start+e.next]={e.index,start,e.key,e.mask&15u};
 }
 F void discover(int id,bool current=false,int lane=0,int stride=1){
   if(id>=links || links>storage)return;
   Link e0=link[id];int i=e0.index;

   Bounds bound=extent[i];
   // Enumerate each unordered pair once, in the lowest common cell.
   for(int h=e0.next+lane;h<id;h+=stride){
     Link o=link[h]; int j=o.index;
     if(o.key!=e0.key || ((o.mask^e0.mask)&8) || (o.mask&e0.mask&7))continue;
     if(abs(i-j)<=2 && j/K==i/K)continue;
     if(!bound.overlaps(extent[j]))continue;
#if defined(__CUDACC__) || defined(TEST_DEVICE_LAYOUT)
     if(!diagonal[i].overlaps(diagonal[j]))continue;
     int row=reserve_rows(&candidates);
     if(row<capacity)potential[row]=(unsigned(i)<<16)|unsigned(j);
     else overflow();
#else
     accept(i,j,current);
#endif
   }
 }
 F int reserve_rows(int *counter){
#ifdef __CUDA_ARCH__
   unsigned group=__activemask();
   int leader=__ffs(group)-1,laneId=threadIdx.x&31;
   int base=laneId==leader?atomicAdd(counter,__popc(group)):0;
   return __shfl_sync(group,base,leader)+__popc(group&((1u<<laneId)-1));
#else
   return __atomic_fetch_add(counter,1,__ATOMIC_RELAXED);
#endif
 }
 F void overflow(){
#ifdef __CUDA_ARCH__
   atomicExch(&d.error,2);
#else
   __atomic_store_n(&d.error,2,__ATOMIC_RELAXED);
#endif
 }
 F void accept(int i,int j,bool current,int pressure=0){
   Pair candidate;bool touching;int band;
   if(!narrow(i,j,current,candidate,touching,band))return;
   int row=reserve_rows(&pairs);
   if(row>=MAXPAIRS){overflow();return;}
   if(current)closed[row]=touching;
#ifdef STRAND_GROUPS
   else{
     const double t=candidate.t,u=candidate.u;
     int kind=int(t==0.||t==1.)+2*int(u==0.||u==1.);
     row=contact.insert_fixed(kind*4+band);
   }
#endif
#if defined(__CUDACC__) || defined(TEST_DEVICE_LAYOUT)
   if(current){
     // A pressure relinearization needs IDs, gap and the last normal
     // (for a degenerate segment). Never reload old t,u,w or slip.
     auto &a=contact.blocks[row>>5];int k=row&31;
     a.i[k]=candidate.i;a.j[k]=candidate.j;a.gap[k]=candidate.gap;
     a.nx[k]=candidate.normal.x;a.ny[k]=candidate.normal.y;a.nz[k]=candidate.normal.z;
   }else
#endif
   contact.set(row,candidate,true);
#if defined(__CUDACC__) || defined(TEST_DEVICE_LAYOUT)
   // Nothing can move a node between the last discovery and the first
   // proposal. Accumulate only integer weights here. No row reads any
   // other row or weight until the next kernel boundary.
   if(pressure)first_pressure(row,candidate,touching,pressure);
#endif
 }
#if defined(__CUDACC__) || defined(TEST_DEVICE_LAYOUT)
 F void resolve(int k,bool current,int pressure=0){
    unsigned p=potential[k];
    if(current && !rebuild && (!extent[p>>16].overlaps(extent[p&65535u]) ||
                                !diagonal[p>>16].overlaps(diagonal[p&65535u])))return;
    accept(p>>16,p&65535u,current,pressure);
 }
#endif
 F bool narrow(int i,int j,bool current,Pair &candidate,bool &touching){
     int unused;
     return narrow(i,j,current,candidate,touching,unused);
 }
 F bool narrow(int i,int j,bool current,Pair &candidate,bool &touching,int &band){
     double radius=rad[i]+rad[j],limit=radius+.00098;
     // Canonical indices also determine how parallel segments are handled.
     int s=max(i,j),b=min(i,j);
#if defined(__CUDACC__) || defined(TEST_DEVICE_LAYOUT)
     V E=segment[s],B=segment[b],R=d.x[s]-d.x[b];
     double ee=length2[s],ff=length2[b],ef=E.dot(B),er=E.dot(R),fr=B.dot(R);
#else
     V E=d.x[s+1]-d.x[s],B=d.x[b+1]-d.x[b],R=d.x[s]-d.x[b];
     double ee=max(1e-16,E.sq()),ff=max(1e-16,B.sq()),ef=E.dot(B),er=E.dot(R),fr=B.dot(R);
#endif
     double det=ee*ff-ef*ef;
     double t=det>1e-19?unit((ef*fr-er*ff)/det):.5,u=(ef*t+fr)/ff;
     if(u<0||u>1){u=unit(u);t=unit((ef*u-er)/ee);}
     V q=R+E*t-B*u;
     if(q.sq()>=limit*limit)return false;
     V old=current?V{}:mix(prior,s,t)-mix(prior,b,u);
     if(!current && old.dot(q)<0 && old.sq()>.00045*.00045)q=old;
     V normal=q.sq()>1e-22?q*(1./q.length()):V{0.,0.,1.};
     touching=q.sq()<radius*radius;
#ifdef STRAND_GROUPS
     if(!current){
        // Only a scheduling key. The gap and all predicates used for
        // forces are the original doubles computed on the live coordinates.
        double lo=radius-.00025,hi=radius+.00032;
        band=touching?int(q.sq()>=lo*lo):2+int(q.sq()>=hi*hi);
     }
#endif
     candidate={s,b,t,u,radius,1./(2-2*(t*(1-t)+u*(1-u))),normal,old};
     return true;
 }
 template<int direction=-1> F void internal(int row,int it){
   // Same alternating Gauss-Seidel sweep along each individual half.
   int b=row*K;
   V x[K];
   #pragma unroll
   for(int j=0;j<K;j++)x[j]=d.x[b+j];
   #pragma unroll
   for(int j=1;j<K-1;j++){
     V c=(x[j-1]+x[j+1])*.5-x[j],z=c*bend[b+j];
     if(x[j].x<d.boundary[6]+.135){
       z=(c-curvature[b+j])*.12+c*flex[b+j];
     }
     x[j]+=z;x[j-1]-=z*.5;x[j+1]-=z*.5;
   }
   #pragma unroll
   for(int j=0;j<K-1;j++){
     int i=(direction<0 ? it%2 : direction)?j:K-2-j;V a=x[i+1]-x[i];
     V p=a*(.52*(1-rest[b+i]/max(1.e-9,a.length())));
     x[i]+=p;x[i+1]-=p;
   }
   #pragma unroll
   for(int j=0;j<K;j++)d.x[b+j]=x[j];
 }
 F bool inactive(int){return false;}
 F void emit(int row,Pair &p,V v){
#if defined(__CUDACC__) || defined(TEST_DEVICE_LAYOUT)
   // One emission at most per candidate row, same capacity as contact.
   // Reserve within the active warp. All deposits remain integer sums.
   // Geometry and slip have already used the original mix(), even at
   // t=1. Only for scattering, direct a unit weight to its sole incident
   // node. Never fetch the unused neighbour (which can be past node N-1).
   if(p.t==1.){++p.i;p.t=0.;}
   if(p.u==1.){++p.j;p.u=0.;}
   int index=reserve_rows(&live);
   auto& b=moving[index>>5];int k=index&31;
   b.edge[k]=(unsigned(p.i)<<16)|unsigned(p.j);
   b.t[k]=p.t;b.u[k]=p.u;b.w[k]=p.w;
   b.x[k]=v.x;b.y[k]=v.y;b.z[k]=v.z;
#else
   contact.push(row,v);
#endif
 }
 F void first_pressure(int row,Pair p,bool touching,int refine){
   if(!touching){inactive(row);return;}
   V diff=mix(d.x,p.i,p.t)-mix(d.x,p.j,p.u);
   double pen=p.gap-diff.dot(p.normal);
   pen-=(refine==2?.20:.025)*p.gap;
   if(pen<=0){inactive(row);return;}
   emit(row,p,p.normal*(min(pen,.00060)*p.w));
   tally_pair(p,weight);
 }
 F void tally_pair(Pair p,U* tally){
#ifdef STRAND_GROUPS
   // The segment parameters are clamped to [0,1] in narrow/propose.
   add_small(tally+p.i,1-p.t);
   add_small(tally+p.j,1-p.u);
   if(p.t!=0.)add_small(tally+p.i+1,p.t);
   if(p.u!=0.)add_small(tally+p.j+1,p.u);
#else
   if(p.t!=1.)deposit(tally+p.i,1-p.t);
   if(p.t!=0.)deposit(tally+p.i+1,p.t);
   if(p.u!=1.)deposit(tally+p.j,1-p.u);
   if(p.u!=0.)deposit(tally+p.j+1,p.u);
#endif
 }
 F bool propose(int row,int refine,U* tally,bool justFound=false){
#if defined(__CUDACC__) || defined(TEST_DEVICE_LAYOUT)
   if(refine && row>=pairs)return false;
#endif
   Pair p{};
#if defined(__CUDACC__) || defined(TEST_DEVICE_LAYOUT)
   auto &block=contact.blocks[row>>5];int lane=row&31;
   p.i=block.i[lane];p.j=block.j[lane];p.gap=block.gap[lane];
   if(!refine||justFound){
     p.t=block.t[lane];p.u=block.u[lane];
     p.normal={block.nx[lane],block.ny[lane],block.nz[lane]};
     if(justFound)p.w=block.w[lane];
   }
#else
   p=contact.get(row);
#endif
   // The first pressure pass immediately follows discover(current).
   // Its endpoint clamps, gap and normal are already exact for THIS x.
   // Every subsequent pass re-minimizes on the displaced segments.
   if(justFound){
     if(!closed[row])return inactive(row);
   }else if(refine){
     // Segment distance is not a constraint on a fixed pair of material
     // points. Re-minimize it after each move, including clamped end contacts.
     int i=p.i,j=p.j;
     V e=d.x[i+1]-d.x[i],f=d.x[j+1]-d.x[j],r=d.x[i]-d.x[j];
     double ee=max(1e-16,e.sq()),ff=max(1e-16,f.sq()),ef=e.dot(f),er=e.dot(r),fr=f.dot(r);
     double det=ee*ff-ef*ef;
     double t=det>1e-19?unit((ef*fr-er*ff)/det):.5,u=(ef*t+fr)/ff;
     if(u<0||u>1){u=unit(u);t=unit((ef*u-er)/ee);}
     V q=r+e*t-f*u;
     if(q.sq()>=p.gap*p.gap)return inactive(row);
     p.t=t;p.u=u;
     p.w=1./(2-2*(t*(1-t)+u*(1-u)));
     if(q.sq()>1.e-22)p.normal=q*(1./q.length());
#if defined(__CUDACC__) || defined(TEST_DEVICE_LAYOUT)
     auto &a=contact.blocks[row>>5];int k=row&31;
     // Only coincident segments consume the last normal. The next
     // relinearization still needs the normal even for zero pressure.
     if(q.sq()<=1.e-22)p.normal={a.nx[k],a.ny[k],a.nz[k]};
     else {a.nx[k]=p.normal.x;a.ny[k]=p.normal.y;a.nz[k]=p.normal.z;}
#else
     contact.set(row,p,false);
#endif
   }
   V diff=mix(d.x,p.i,p.t)-mix(d.x,p.j,p.u);
   double pen=p.gap-diff.dot(p.normal);
   // Complementarity sweeps close normal gaps left by curvature, the rim,
   // and concurrent contacts. Friction is already charged in the coupled solve.
   // In the last pressure sweep, shared nodes with many compressed
   // neighbours should not be held immobile by incidental light touches.
   if(refine)pen-=(refine==2?.20:.025)*p.gap;
   if(pen<=0)return inactive(row);
   V dp;
   if(refine)dp=p.normal*(min(pen,.00060)*p.w);
   else {
#if defined(__CUDACC__) || defined(TEST_DEVICE_LAYOUT)
     // Do not fetch the slip vector and reduced weight on an open gap.
     p.previous={block.px[lane],block.py[lane],block.pz[lane]};
     p.w=block.w[lane];
#endif
     V slip=diff-p.previous;
     V tangent=slip-p.normal*slip.dot(p.normal);
     if(d.x[p.i].x<d.boundary[6]+.135)dp=(p.normal*pen-tangent.cap(.46*pen)).cap(.0006)*(.86*p.w);
     else dp=(p.normal*pen-tangent.cap(.32*pen))*(.89*p.w);
   }
   emit(row,p,dp);
   tally_pair(p,tally);
   return true;
 }
 F void apply(int row,VecSum* result){
#if defined(__CUDACC__) || defined(TEST_DEVICE_LAYOUT)
   auto& block=moving[row>>5];int k=row&31;
   unsigned ij=block.edge[k];
   Pair p={int(ij>>16),int(ij&65535u),block.t[k],block.u[k],0.,block.w[k],{},{}};
   V dp={block.x[k],block.y[k],block.z[k]};
   const double size2=dp.sq();if(size2==0.)return;
#else
   if(row>=pairs)return;
   V dp=contact.motion(row);if(dp.sq()==0.)return;
   Pair p=contact.get(row);
#endif
   // Simultaneous contacts use a common relaxation on BOTH sides. Preserve
   // equal and opposite motion even at a node shared by several constraints.
#ifdef STRAND_GROUPS
   double a=value(weight[p.i]),b=value(weight[p.j]);
   if(p.t!=0.)a=a*(1-p.t)+value(weight[p.i+1])*p.t;
   if(p.u!=0.)b=b*(1-p.u)+value(weight[p.j+1])*p.u;
   dp=dp*(1./max(1.,.64*(a+b)*p.w));
   // Test the vector once before relaxation. Neither the relaxation nor
   // either segment fraction can increase a component. Leave a large
   // margin to the bias limit and retain the general path on outliers.
   if(size2<100.){
     result[p.i].bounded_add(dp*(1-p.t));
     result[p.j].bounded_add(dp*(p.u-1));
     if(p.t!=0.)result[p.i+1].bounded_add(dp*p.t);
     if(p.u!=0.)result[p.j+1].bounded_add(dp*(-p.u));
     return;
   }
#else
   double a=value(weight[p.i])*(1-p.t)+value(weight[p.i+1])*p.t;
   double b=value(weight[p.j])*(1-p.u)+value(weight[p.j+1])*p.u;
   dp=dp*(1./max(1.,.64*(a+b)*p.w));
#endif
   if(p.t!=1.)result[p.i].add(dp*(1-p.t));
   if(p.t!=0.)result[p.i+1].add(dp*p.t);
   if(p.u!=1.)result[p.j].add(dp*(p.u-1));
   if(p.u!=0.)result[p.j+1].add(dp*(-p.u));
 }
 F void accumulate(int i,int j,V dp,double h){
       // Round per contact before summing, exactly as for the two global
       // atomics. Each node now owns its own pressure accumulator.
       V fz=dp*(-d.mass[i]/h); auto &load=support[(j-6)/3][i];
       load.x+=fixed44(fz.x);
       load.y+=fixed44(fz.y);
       load.z+=fixed44(fz.z);
 }
 F void boundaries(int i,double h){
#if defined(__CUDACC__) || defined(TEST_DEVICE_LAYOUT)
   // This kernel runs after all contribution reads, before any emit.
   if(!i)live=0;
#endif
   V& p=d.x[i]; V old=prior[i];
   p+=offset[i].read();offset[i]={};weight[i]=0;
   double*b=d.boundary;
   if(p.x<b[6]+.135){
     const double*r=b+12,*z=r+8;
     for(int j=6;j<=9;j+=3){
       double dx=p.x-b[j],dy=p.y-b[j+1];
       bool outside=!(old_dishes[i]&(1<<j));
       if(outside && fabs(dx)>r[7]+rad[i]+1.e-12)continue;
       // Flat central well. The conservative interior test cannot
       // reject a penetrating point, including at the first slope.
       double rr=dx*dx+dy*dy;
       if(p.z>b[j+2]+z[7]+rad[i]+.001)continue;
       if(rr<r[1]*r[1]-1.e-14 && z[0]==z[1]){
         // Flat well, exact vertical normal and the same tangential cap.
         double pen=rad[i]-(p.z-b[j+2]-z[0]);
         if(pen<=0.)continue;
         V delta=p-old;delta.z=0.;
         V dp=V{0.,0.,pen}-delta.cap(.44*pen);
         p+=dp;
         accumulate(i,j,dp,h);
         continue;
       }
       double rho=sqrt(rr);
       if(rho>r[7]+rad[i] && outside)continue;
       int m=1;while(m<7&&rho>r[m])++m;
       double slope=this->slope[m],scale=this->scale[m];
       double z0=z[m-1]+slope*(min(rho,r[7])-r[m-1]);
       double pen=rad[i]-(p.z-b[j+2]-z0)*scale;
       if(pen<=0)continue;
       double f=-slope*scale/max(1.e-10,rho);
       V normal={f*dx,f*dy,scale},delta=p-old;
       V tangent=delta-normal*delta.dot(normal);
       V dp=normal*pen-tangent.cap(.44*pen);
       p+=dp;
       accumulate(i,j,dp,h);
     }
   }
   double pen=bottom[i]-p.z;if(pen<=0)return;
   p.z=bottom[i];V slide=p-old;slide.z=0;p-=slide.cap(mu[i]*pen);
 }
 F void fork(int a,int sub,int pieces,double h,int it,int passes){
   if(a>=d.count)return;
   Patch&p=d.patches[a];int i=(int)p.i;
   V goal=initial[a]+(p.goal-initial[a])*((sub+1.)/pieces);
   double wa=(1-p.t)/d.mass[i],wb=p.t/d.mass[i+1];
   V req=(goal-mix(d.x,i,p.t))*(1./(h*h*((1-p.t)*wa+p.t*wb)));
   V f=(sum[a]+req).cap(p.limit)-sum[a];
   sum[a]+=f;d.x[i]+=f*(wa*h*h);d.x[i+1]+=f*(wb*h*h);
   if(it==passes-1)p.force+=sum[a]*(1./pieces);
 }
 // The unique patch per beam accesses only the two nodes of that
 // beam. Defer its nonfinal projection to the head of the next sweep,
 // after the same boundary barrier, before reading any beam coordinates.
 template<int direction=-1> F void sweep(int row,int it,int sub,int pieces,double h,int passes){
   if(it && patchAt[row]>=0)fork(patchAt[row],sub,pieces,h,it-1,passes);
   internal<direction>(row,it);
 }
 F void rim(int i,double h){
   V& p=d.x[i];double*b=d.boundary;
   double dx=p.x-b[0],dy=p.y-b[1];
   double z=p.z-b[2]-rad[i];
   if(z<=-.004 || z>=.044 || fabs(dx)>.142)return;
   double r=hypot(dx,dy);
   if(r>.098&&r<.141&&z>-.004&&z<.044){
     double stop=.099+.040*pow(unit(z/.043),1./1.7);
     double slide=max(0.,r-stop);
     if(p.z<=bottom[i]+.00002)slide+=min(.00024,h*h*6.);
     p.x-=slide*dx/r;p.y-=slide*dy/r;
   }
 }
 F void report(int i){
   for(int j=0;j<2;j++){
     VecSum a=support[j][i];
     if(!(a.x|a.y|a.z))continue;
     VecSum& dest=d.support[j];
#ifdef __CUDA_ARCH__
     atomicAdd(&dest.x,a.x);atomicAdd(&dest.y,a.y);atomicAdd(&dest.z,a.z);
#else
     dest.x+=a.x;dest.y+=a.y;dest.z+=a.z;
#endif
   }
 }
 F void finish(int i,double h){
   d.v[i]=((d.x[i]-prior[i])*(1./h)).cap(1.85);
 }
 F void relax(int row){
   for(int i=row*K+1;i<(row+1)*K;i++)if(d.x[i].x<d.boundary[6]+.135){
     V exchange=(d.v[i]-d.v[i-1])*.20;
     d.v[i]-=exchange;d.v[i-1]+=exchange;
   }
   if(row<d.count){
     Patch&p=d.patches[row];
     p.err=(mix(d.x,(int)p.i,p.t)-p.goal).length();
   }
 }
};
}
