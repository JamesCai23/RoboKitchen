// Group the original ordered pair stream into a dependency graph. Each SIMD
// lane works on two disjoint points. A shared endpoint always imposes a
// strict order on its projections, including heat and oil exchange.
namespace contacts {
using Vec=__m256d;
struct alignas(32) Sample {V p;double pressure;};
struct alignas(32) Batch {
 int a[4],b[4];
 Vec radius,portion,mass;
};
static Sample point[4104],previous[4104];
static vector<Batch> batches;
static vector<unsigned char> joined;
static int used;
static void prepare(bool onDish){
 static int level[4096],offset[4096*128+1],rank[4096*128];
 fill(level,level+N,0);
 int levels=0;
 offset[0]=0;
 for(int j=0;j<int(pairs.size());++j){
   Pair p=pairs[j];int l=max(level[p.a],level[p.b]);
   if(l==levels)offset[levels++]=0;
   rank[j]=l;offset[l]++;
   level[p.a]=level[p.b]=l+1;
 }
 used=0;
 for(int j=0;j<levels;++j){
   int count=offset[j];offset[j]=used*4;used+=(count+3)/4;
 }
 batches.resize(used);
 // Connectivity only grows during a substep. Never carry a connection
 // across substeps or use it to omit a mechanical contact or exchange.
 if(onDish)joined.assign(used,0);
 // Each padding lane owns two private, separated unit-mass points.
 for(int k=0;k<8;++k){
   previous[N+k]=point[N+k]={{double(k),0.,0.},0.};weight[N+k]=1.;
 }
 for(int j=0;j<int(pairs.size());++j){
   int l=offset[rank[j]]++;auto &b=batches[l/4];
   b.a[l%4]=pairs[j].a;b.b[l%4]=pairs[j].b;
 }
 for(int j=0;j<levels;++j){
   int l=offset[j];
   if(l%4)for(int k=l%4;k<4;++k){
     batches[l/4].a[k]=N+k;batches[l/4].b[k]=N+k+4;
   }
 }
 for(int j=0;j<used;++j){
   auto &q=batches[j];
   for(int k=0;k<4;k++){
     int a=q.a[k],b=q.b[k];
     q.radius[k]=a<N?n[a].r+n[b].r:0.;
     q.mass[k]=weight[a];
     q.portion[k]=weight[b]/(weight[a]+weight[b]);
   }
 }
 for(int k=0;k<na;k++){
   int i=active[k];auto p=prevp[i];previous[i]={p,0.};
 }
}
struct Four {Vec x,y,z,w;};
inline Four transpose(Vec a,Vec b,Vec c,Vec d){
 auto l=_mm256_unpacklo_pd(a,b),m=_mm256_unpackhi_pd(a,b);
 auto r=_mm256_unpacklo_pd(c,d),s=_mm256_unpackhi_pd(c,d);
 return {_mm256_permute2f128_pd(l,r,32),_mm256_permute2f128_pd(m,s,32),
         _mm256_permute2f128_pd(l,r,49),_mm256_permute2f128_pd(m,s,49)};
}
inline Four get(const Sample *p,const int *i){
 return transpose(_mm256_load_pd(&p[i[0]].p.x),_mm256_load_pd(&p[i[1]].p.x),
                  _mm256_load_pd(&p[i[2]].p.x),_mm256_load_pd(&p[i[3]].p.x));
}
inline void put(const int *i,Four v){
 Four p=transpose(v.x,v.y,v.z,v.w);
 _mm256_store_pd(&point[i[0]].p.x,p.x);_mm256_store_pd(&point[i[1]].p.x,p.y);
 _mm256_store_pd(&point[i[2]].p.x,p.z);_mm256_store_pd(&point[i[3]].p.x,p.w);
}
template<bool plate,bool exchange> static void solve(){
 for(int j=0;j<used;j++){
   const auto &q=batches[j];
   Four a=get(point,q.a),b=get(point,q.b);
   Vec x=a.x-b.x,y=a.y-b.y,z=a.z-b.z,d2=x*x+y*y+z*z;
   Vec activeMask=_mm256_and_pd(_mm256_cmp_pd(d2,q.radius*q.radius,_CMP_LT_OQ),
                               _mm256_cmp_pd(d2,_mm256_set1_pd(1.e-15),_CMP_GE_OQ));
   int bits=_mm256_movemask_pd(activeMask);
   if(!bits)continue;
   Vec one=_mm256_set1_pd(1.);
   Vec d=_mm256_sqrt_pd(_mm256_blendv_pd(one,d2,activeMask)),inv=one/d;
   Vec p=_mm256_and_pd(q.radius-d,activeMask);
   x*=inv;y*=inv;z*=inv;
   Four u=get(previous,q.a),v=get(previous,q.b);
   Vec sx=(a.x-u.x)-(b.x-v.x),sy=(a.y-u.y)-(b.y-v.y),sz=(a.z-u.z)-(b.z-v.z);
   Vec along=sx*x+sy*y+sz*z;
   sx-=x*along;sy-=y*along;sz-=z*along;
   Vec len=_mm256_sqrt_pd(sx*sx+sy*sy+sz*sz),limit=.18*p;
   Vec sliding=_mm256_cmp_pd(len,limit,_CMP_GT_OQ);
   Vec mu=_mm256_blendv_pd(one,limit/_mm256_blendv_pd(one,len,sliding),sliding);
   Vec dx=x*(p*.96)-sx*mu,dy=y*(p*.96)-sy*mu,dz=z*(p*.96)-sz*mu;
   Vec f=q.portion,r=one-f,force=p*f*q.mass/(h*h);
   put(q.a,{a.x+dx*f,a.y+dy*f,a.z+dz*f,a.w+force});
   put(q.b,{b.x-dx*r,b.y-dy*r,b.z-dz*r,b.w+force});
   if constexpr(plate && !exchange)bits&=~joined[j];
   if constexpr(plate||exchange)while(bits){
     int lane=__builtin_ctz(bits);bits&=bits-1;
     int ia=q.a[lane],ib=q.b[lane];Node &a=n[ia],&b=n[ib];
     if constexpr(plate)if(a.owner==DISH && b.owner==DISH){
       if(root[ia]!=root[ib])bindPair(ia,ib);
       joined[j]|=1<<lane;
     }
     if constexpr(exchange)if(a.owner==WOK && b.owner==WOK){
       double transfer=.025*(a.surf-b.surf)*min(weight[ia],weight[ib]);
       a.surf-=transfer/weight[ia];b.surf+=transfer/weight[ib];
       double oil=.025*(a.oil/a.m0-b.oil/b.m0)*min(a.m0,b.m0);a.oil-=oil;b.oil+=oil;
       double flow=.05*(a.coat/a.m0-b.coat/b.m0)*min(a.m0,b.m0);a.coat-=flow;b.coat+=flow;
     }
   }
 }
}
static void project(bool onDish,bool exchange){
 if(onDish){
   if(exchange)solve<true,true>();else solve<true,false>();
 }else{
   if(exchange)solve<false,true>();else solve<false,false>();
 }
}
// The bond and collision sweeps share a packed position/pressure buffer.
// No projection reads another lane's points (except the inert sentinels).
static inline void sweep(int count){
 for(int j=0;j<count;j++){
  const auto &l=lanes[j];
  Four a=get(point,l.a),b=get(point,l.b);
  Vec x=a.x-b.x,y=a.y-b.y,z=a.z-b.z;
  Vec d=_mm256_sqrt_pd(x*x+y*y+z*z);
  Vec r=_mm256_loadu_pd(l.rest),k=_mm256_loadu_pd(l.scale);
  Vec scale=_mm256_and_pd(_mm256_cmp_pd(d,_mm256_set1_pd(1.e-9),_CMP_GE_OQ),k*(d-r)/d);
  x*=scale;y*=scale;z*=scale;
  put(l.a,{a.x-x,a.y-y,a.z-z,a.w});
  put(l.b,{b.x+x,b.y+y,b.z+z,b.w});
 }
}
}
