// Compact each bucket in descending edge order for the strict tie rule.
// Ray groups reuse endpoint differences and squared lengths. Keep binary64
// division, the original hash (including collisions), and all original edges.
#include <immintrin.h>
struct RayEdge { V p,d; double len; };
extern "C" void localize(int n,V*world,V*x,int32_t*edge,double*coord,double*err){
 struct Grid {
    int counts[H],offset[H+1],active[H],next[46656],first[H];
    RayEdge line[N];
    vector<int> edges;
 };
 static thread_local Grid g;
 constexpr double tol=.0038;
 fill_n(g.first,H,-1);
 int m=0;
 for(int j=n-1;j>=0;--j){
    V v=world[j];Cell c{int(floor(v.x*100)),int(floor(v.y*100)),int(floor(v.z*100))};
    int h=c.hash();if(g.first[h]<0){g.active[m++]=h;g.counts[h]=0;}
    g.next[j]=g.first[h];g.first[h]=j;
 }
 struct Ref {int h,i;};
 static thread_local vector<Ref> refs;refs.clear();
 for(int i=N-1;i>=0;i--)if(i%K<K-1){
    V p=x[i],q=x[i+1],d=q-p;
    g.line[i]={p,d,max(1.e-12,d.sq())};
    for(int a=floor((min(p.x,q.x)-tol)*100);a<=floor((max(p.x,q.x)+tol)*100);a++)
     for(int b=floor((min(p.y,q.y)-tol)*100);b<=floor((max(p.y,q.y)+tol)*100);b++)
      for(int c=floor((min(p.z,q.z)-tol)*100);c<=floor((max(p.z,q.z)+tol)*100);c++){
        int h=Cell{a,b,c}.hash();
        if(g.first[h]>=0){refs.push_back({h,i});g.counts[h]++;}
      }
 }
 int off=0;
 for(int j=0;j<m;j++){int h=g.active[j];g.offset[h]=off;off+=g.counts[h];g.counts[h]=0;}
 g.edges.resize(off);
 for(auto ref:refs)g.edges[g.offset[ref.h]+g.counts[ref.h]++]=ref.i;
 // Worker threads use the invoking thread's grid through an explicit pointer.
 auto grid=&g;
 #pragma omp parallel for num_threads(3) if(n>1024) schedule(dynamic,8)
 for(int l=0;l<m;l++){
    int h=grid->active[l],j=grid->first[h];
    while(j>=0){
      int ids[4],k=0;
      do{ids[k++]=j;j=grid->next[j];}while(k<4 && j>=0);
      for(int a=k;a<4;a++)ids[a]=ids[0];
      auto fill=[](double x){return _mm256_set1_pd(x);};
      auto read=[&](double V::*a){return _mm256_set_pd(world[ids[3]].*a,world[ids[2]].*a,world[ids[1]].*a,world[ids[0]].*a);};
      auto X=read(&V::x),Y=read(&V::y),Z=read(&V::z);
      auto best=fill(tol*tol),idx=fill(-1.),t=fill(0.);
      for(int b=0;b<grid->counts[h];b++){
        int i=grid->edges[grid->offset[h]+b];auto &s=grid->line[i];
        auto a=X-fill(s.p.x),q=Y-fill(s.p.y),c=Z-fill(s.p.z);
        auto dx=fill(s.d.x),dy=fill(s.d.y),dz=fill(s.d.z);
        auto u=_mm256_min_pd(fill(1.),_mm256_max_pd(fill(0.),(a*dx+q*dy+c*dz)/fill(s.len)));
        a-=dx*u;q-=dy*u;c-=dz*u;
        auto r=a*a+q*q+c*c;auto take=_mm256_cmp_pd(r,best,_CMP_LT_OQ);
        idx=_mm256_blendv_pd(idx,fill(i),take);t=_mm256_blendv_pd(t,u,take);
        best=_mm256_blendv_pd(best,r,take);
      }
      auto gap=_mm256_sqrt_pd(best);
      for(int a=0;a<k;a++){int y=ids[a];edge[y]=int(idx[a]);coord[y]=t[a];err[y]=gap[a];}
    }
 }
}
