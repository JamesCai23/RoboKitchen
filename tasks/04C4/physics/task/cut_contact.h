// Gravity constraint for the cut-plane orientations in Seating.
// A gap over two intersecting projected triangles is affine. Its extremum
// is at a contained vertex or an edge crossing, including long thin gills.
// The BVH only culls pairs. All final heights come from triangle witnesses.
#include <cstring>
#ifdef __AVX2__
#include <immintrin.h>
#endif
struct Box {
 V lo,hi;
 void include(const V& p){
  for(int k=0;k<3;++k){lo[k]=min(lo[k],p[k]);hi[k]=max(hi[k],p[k]);}
 }
};
using Face=array<int,3>;
struct Node {
 Box box;
 int l=-1,r=-1,first=0,end=0;
};
struct Skin {
 vector<Node> tree;
 vector<Face> face;
 const V *x=nullptr;
 vector<V> owned;
 // The solver releases the strip buffer at the following control.
 // Hold an independent copy for comparing complete per-portion inputs.
 void strip(const V *p,const Face *start,int n,int count) {
  if(int(owned.size())==count && !memcmp(owned.data(),p,sizeof(V)*count))return;
  owned.assign(p,p+count);
  update(owned.data(),start,n,false);
 }
 int build(int a,int b,bool spatial){
  int id=tree.size();tree.emplace_back();
  tree[id].first=a;tree[id].end=b;
  if(b-a>5){
   int mid=(a+b)/2;
   if(spatial){
    Box q{x[face[a][0]],x[face[a][0]]};
    for(int i=a;i<b;i++)for(int t:face[i])q.include(x[t]);
    int dim=0;
    for(int k=1;k<3;k++)if(q.hi[k]-q.lo[k]>q.hi[dim]-q.lo[dim])dim=k;
    auto key=[&](Face f){return x[f[0]][dim]+x[f[1]][dim]+x[f[2]][dim];};
    nth_element(face.begin()+a,face.begin()+mid,face.begin()+b,
                [&](Face f,Face g){return key(f)<key(g);});
   }
   int l=build(a,mid,spatial),r=build(mid,b,spatial);
   tree[id].l=l;tree[id].r=r;
  }
  return id;
 }
 void update(const V *p,const Face *start,int n,bool spatial){
  x=p;
  if(tree.empty()){
   face.assign(start,start+n);
   build(0,n,spatial);
  }
  for(int i=int(tree.size())-1;i>=0;--i){
   Node& v=tree[i];
   if(v.l>=0){
    v.box=tree[v.l].box;
    v.box.include(tree[v.r].box.lo);v.box.include(tree[v.r].box.hi);
   }else{
    V a=x[face[v.first][0]];
    v.box={a,a};
    for(int j=v.first;j<v.end;j++)for(int k:face[j])v.box.include(x[k]);
   }
  }
 }
};
inline V minus3(V a,V b){return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
inline double cross2(V a,V b){return a[0]*b[1]-a[1]*b[0];}
struct Under {
 const Skin& a; // lower surface
 const Skin& b; // upper surface
 V delta; // upper origin minus lower origin, only x,y used
 double best;
 V point{}; // witness in lower frame
 // Last witness only seeds a conservative lower bound. Both faces
 // are tested again at the current relative displacement.
 int first=-1,second=-1;
 double feasible=-1.e10;
 void record(V p,double z){
  double h=p[2]-z;
  if(h>best){best=h;point=p;}
 }
 void vertices(V *u,V *w,bool lower){
  V e=minus3(w[1],w[0]),f=minus3(w[2],w[0]);
  double d=cross2(e,f);
  if(abs(d)<1e-18)return;
#ifdef __AVX2__
  // Test all three barycentric pairs together. Retain winding order for
  // coincident witnesses, and the original double divisions (no inverse).
  using Lane=double __attribute__((vector_size(32)));
  Lane x=Lane{u[0][0],u[1][0],u[2][0],0.}-w[0][0];
  Lane y=Lane{u[0][1],u[1][1],u[2][1],0.}-w[0][1];
  Lane l=(x*f[1]-y*f[0])/d,m=(e[0]*y-e[1]*x)/d;
  auto valid=(l>=-1.e-9)&(m>=-1.e-9)&(l+m<=1.000000001);
  int bits=_mm256_movemask_pd((__m256d)valid)&7;
  while(bits){
   int i=__builtin_ctz(bits);bits&=bits-1;
   double z=w[0][2]+l[i]*e[2]+m[i]*f[2];
   if(lower)record(u[i],z);
   else record({u[i][0],u[i][1],z},u[i][2]);
  }
#else
  for(int i=0;i<3;i++){
   V q=minus3(u[i],w[0]);
   double l=cross2(q,f)/d,m=cross2(e,q)/d;
   if(l< -1e-9||m< -1e-9||l+m>1.000000001)continue;
   double z=w[0][2]+l*e[2]+m*f[2];
   if(lower)record(u[i],z);
   else record({u[i][0],u[i][1],z},u[i][2]);
  }
#endif
 }
 void triangles(Face f,Face g){
  V p[3],q[3];
  for(int k=0;k<3;k++){
   p[k]=a.x[f[k]];q[k]=b.x[g[k]];
   q[k][0]+=delta[0];q[k][1]+=delta[1];
  }
  if(max({p[0][2],p[1][2],p[2][2]})-min({q[0][2],q[1][2],q[2][2]})<=best)return;
  for(int h=0;h<2;h++){
   if(max({p[0][h],p[1][h],p[2][h]})+1e-10<min({q[0][h],q[1][h],q[2][h]})||
      max({q[0][h],q[1][h],q[2][h]})+1e-10<min({p[0][h],p[1][h],p[2][h]}))return;
  }
  vertices(p,q,true);vertices(q,p,false);
  // Batch the three opposing edges in double precision. Commit
  // witnesses in the original winding order, including exact ties.
#ifdef __AVX2__
  using Lane=double __attribute__((vector_size(32)));
  Lane x{q[0][0],q[1][0],q[2][0],0},y{q[0][1],q[1][1],q[2][1],0};
  Lane vx=Lane{q[1][0],q[2][0],q[0][0],0}-x;
  Lane vy=Lane{q[1][1],q[2][1],q[0][1],0}-y;
  for(int i=0;i<3;i++){
   V e=minus3(p[(i+1)%3],p[i]);
   Lane wx=x-p[i][0],wy=y-p[i][1];
   Lane det=e[0]*vy-e[1]*vx;
   auto valid=(det>=1e-18)|(det<=-1e-18);
   Lane denom=valid?det:Lane{1.,1.,1.,1.};
   Lane s=(wx*vy-wy*vx)/denom,t=(wx*e[1]-wy*e[0])/denom;
   auto mask=valid & (s>=0.) & (s<=1.) & (t>=0.) & (t<=1.);
   int bits=_mm256_movemask_pd((__m256d)mask);
   while(bits){
    int j=__builtin_ctz(bits);bits&=bits-1;
    double z=q[(j+1)%3][2]-q[j][2];
    record({p[i][0]+s[j]*e[0],p[i][1]+s[j]*e[1],p[i][2]+s[j]*e[2]},q[j][2]+t[j]*z);
   }
  }
#else
  for(int i=0;i<3;i++){
   V e=minus3(p[(i+1)%3],p[i]);
   for(int j=0;j<3;j++){
    V v=minus3(q[(j+1)%3],q[j]),w=minus3(q[j],p[i]);
    double d=cross2(e,v);
    if(abs(d)<1e-18)continue;
    double s=cross2(w,v)/d,t=cross2(w,e)/d;
    if(s<0||s>1||t<0||t>1)continue;
    record({p[i][0]+s*e[0],p[i][1]+s*e[1],p[i][2]+s*e[2]},q[j][2]+t*v[2]);
   }
  }
#endif
 }
 void seeded(array<int,2>& history) {
  if(history[0]){
   double initial=best;
   triangles(a.face[history[0]-1],b.face[history[1]]);
   feasible=best-1.e-10;
   best=initial;
  }
  search();
  if(first>=0)history={first+1,second};
 }
 void search(int i=0,int j=0){
  auto& u=a.tree[i];auto& w=b.tree[j];
  if(u.box.hi[2]-w.box.lo[2]<=max(best+1e-12,feasible))return;
  for(int k=0;k<2;k++)
   if(u.box.hi[k]<w.box.lo[k]+delta[k]||u.box.lo[k]>w.box.hi[k]+delta[k])return;
  if(u.l<0&&w.l<0){
   for(int h=u.first;h<u.end;h++){
    auto f=a.face[h];
    const auto &x=a.x[f[0]],&y=a.x[f[1]],&z=a.x[f[2]];
    if(max({x[2],y[2],z[2]})-w.box.lo[2]<=best)continue;
    if(max({x[0],y[0],z[0]})+1.e-10<w.box.lo[0]+delta[0] ||
       min({x[0],y[0],z[0]})>w.box.hi[0]+delta[0]+1.e-10 ||
       max({x[1],y[1],z[1]})+1.e-10<w.box.lo[1]+delta[1] ||
       min({x[1],y[1],z[1]})>w.box.hi[1]+delta[1]+1.e-10)continue;
    for(int k=w.first;k<w.end;k++){
     double old=best;triangles(f,b.face[k]);
     if(best>old){first=h;second=k;}
    }
   }
  }else if(w.l<0||(u.l>=0&&u.end-u.first>=w.end-w.first)){
   int l=u.l,r=u.r;
   if(a.tree[l].box.hi[2]<a.tree[r].box.hi[2])swap(l,r);
   search(l,j);search(r,j);
  }else{
   int l=w.l,r=w.r;
   if(b.tree[l].box.lo[2]>b.tree[r].box.lo[2])swap(l,r);
   search(i,l);search(i,r);
  }
 }
};

// Projected bounds are constant for a single wet solve. Remember
// leaf pairs that could matter within a neighbourhood of XY. Rebuild
// whenever the height bound loosens, the poses change or XY escapes.
struct Nearby {
 // The height of a node pair is invariant throughout a wet solve.
 // Keep leaf bounds next to the indices to avoid chasing two distant
 // trees for every leaf, especially during a serial near-tie replay.
 struct Leaf {double upper; int i,j;};
 V resolvedXY{},resolvedPoint{};
 double resolvedFrom=1.e10,resolvedBest=0.;

 V d{};
 double floor=1.e10;
 vector<Leaf> leaves;
 V last_delta{},point{};
 double minimum=1.e10,highest=-1.e10;
 static constexpr double margin=.000045;
 void find(const Under &q,int i,int j){
  auto &u=q.a.tree[i],&w=q.b.tree[j];
  if(u.box.hi[2]-w.box.lo[2]<floor)return;
  for(int t=0;t<2;t++)
   if(u.box.hi[t]+margin<w.box.lo[t]+d[t]||u.box.lo[t]-margin>w.box.hi[t]+d[t])return;
  if(u.l<0&&w.l<0)leaves.push_back({u.box.hi[2]-w.box.lo[2],i,j});
  else if(w.l<0||(u.l>=0&&u.end-u.first>=w.end-w.first)){
   int l=u.l,r=u.r;
   if(q.a.tree[l].box.hi[2]<q.a.tree[r].box.hi[2])swap(l,r);
   find(q,l,j);find(q,r,j);
  }else{
   int l=w.l,r=w.r;
   if(q.b.tree[l].box.lo[2]>q.b.tree[r].box.lo[2])swap(l,r);
   find(q,i,l);find(q,i,r);
  }
 }
 bool covers(const Under& q,double limit) const {
  return floor<=limit && abs(q.delta[0]-d[0])<=.99*margin && abs(q.delta[1]-d[1])<=.99*margin;
 }
 void replay(Under &q) const {
  // Same order as search(). Each leaf is inside both ancestor boxes.
  // A pruned ancestor cannot admit a child with a better upper bound.
  double limit=max(q.best+1.e-12,q.feasible);
  for(const auto &pair:leaves){
   if(pair.upper<=limit)continue;
   q.search(pair.i,pair.j);
   limit=max(q.best+1.e-12,q.feasible);
  }
 }
 void resolve(Under &q){
  // Distinct from the speculative witness. Exact bit-for-value query
  // on the current lateral displacement and the resolved height only.
  if(resolvedFrom==q.best && resolvedXY[0]==q.delta[0] && resolvedXY[1]==q.delta[1]){
   q.best=resolvedBest;q.point=resolvedPoint;return;
  }
  resolvedFrom=q.best;resolvedXY=q.delta;
  if(covers(q,q.best))replay(q);
  else q.search();
  resolvedBest=q.best;resolvedPoint=q.point;
 }
 void test(Under &q,array<int,2> &history){
  // A cached witness is local to two unchanged skins. Translation
  // along Z changes the query bound only, never the relative XY geometry.
  // Re-test ambiguous near-ties and any previously unsearched heights.
  if(last_delta[0]==q.delta[0] && last_delta[1]==q.delta[1]
     && (q.best>=minimum || highest>minimum+2.e-12)
     && abs(highest-q.best)>2.e-12){
   if(highest>q.best){q.best=highest;q.point=point;}
   return;
  }
  double initial=q.best,limit=q.best;
  if(history[0]){
   q.triangles(q.a.face[history[0]-1],q.b.face[history[1]]);
   limit=max(limit,q.best-1.e-10);
   q.best=initial;q.feasible=limit;
  }
  if(!covers(q,limit)){
   // Build and consume the leaf batch once. With sliding cuts the
   // lateral bounds may expire before the next substep.
   floor=limit-.000002;
   d=q.delta;
   leaves.clear();
   find(q,0,0);
  }
  replay(q);
  last_delta=q.delta;minimum=initial;highest=q.best;point=q.point;
  if(q.first>=0)history={q.first+1,q.second};
 }
};
struct Cuts {
 Nearby cache[60][60];
 Skin cuts[60],ribbons[4];
 array<int,2> last[60][60]{},bed[4][60]{};
 // After the dice and their supporting nodes have slid, process the
 // slices in vertical order so the bottom layer takes the entire stack.
 double normal(V *p,V *v,double *g,int *support,double dt,double *rows){
  constexpr double film=.000032;
  int order[60];
  iota(order,order+60,0);
  stable_sort(order,order+60,[&](int i,int j){return p[i][2]<p[j][2];});
  // XY is invariant during vertical projection. Run candidate triangle
  // searches concurrently with a conservative lower bound. If a lower
  // cut actually rose farther, search again at the resolved height.
  struct Trial {int a,b;double from,best;V xy;};
  Trial jobs[1770];int lookup[1770];fill(lookup,lookup+1770,-1);
  int count=0;
  for(int h=0;h<60;++h)for(int k=0;k<h;++k){
   int i=order[h],j=order[k];
   auto &l=cuts[j].tree[0].box;auto &u=cuts[i].tree[0].box;
   double bound=p[i][2]-p[j][2]-film-.00085;
   if(l.hi[2]-u.lo[2]<=bound)continue;
   V d=minus3(p[i],p[j]);
   if(l.hi[0]<u.lo[0]+d[0]||l.lo[0]>u.hi[0]+d[0]||
      l.hi[1]<u.lo[1]+d[1]||l.lo[1]>u.hi[1]+d[1])continue;
   lookup[h*(h-1)/2+k]=count;
   jobs[count++]={i,j,bound,bound,{}};
  }
  #pragma omp parallel for num_threads(4) schedule(dynamic,2)
  for(int k=0;k<count;k++){
   auto &u=jobs[k];
   Under q{cuts[u.b],cuts[u.a],minus3(p[u.a],p[u.b]),u.from};
   cache[u.b][u.a].test(q,last[u.b][u.a]);u.best=q.best;u.xy=q.point;
  }

  double sound=0.;
  for(int h=0;h<60;h++){
   int i=order[h],hit=-1;
   double z0=p[i][2],stop=z0;
   V witness{};
   double *row=rows+i*7;
   fill(row,row+7,0.);row[0]=-1;
   for(int k=0;k<h;k++){
    int j=order[k];
    double bound=stop-p[j][2]-film;
    if(cuts[j].tree[0].box.hi[2]-cuts[i].tree[0].box.lo[2]<=bound)continue;
    V d=minus3(p[i],p[j]);
    Under probe{cuts[j],cuts[i],d,bound};
    auto &l=cuts[j].tree[0].box;auto &u=cuts[i].tree[0].box;
    if(l.hi[0]<u.lo[0]+d[0]||l.lo[0]>u.hi[0]+d[0]||
       l.hi[1]<u.lo[1]+d[1]||l.lo[1]>u.hi[1]+d[1])continue;
    // The speculative list follows the stable order. Skip jobs that
    // have since fallen below the new bound.
    int pos=h*(h-1)/2+k;
    int ix=lookup[pos];
    // If the parallel query already found a strict maximum above
    // its floor, lowering the floor cannot increase that maximum.
    if(ix>=0 && (jobs[ix].from<=bound || jobs[ix].best>jobs[ix].from+2.e-12)
         && abs(jobs[ix].best-bound)>2.e-12){
     probe.best=jobs[ix].best;probe.point=jobs[ix].xy;
    }else cache[j][i].resolve(probe);
    if(probe.best>bound){
     hit=j;stop=p[j][2]+probe.best+film;
     for(int d=0;d<3;d++)witness[d]=p[j][d]+probe.point[d];
    }
   }
   if(hit<0)continue;
   support[i]=hit;
   p[i][2]=stop;
   row[0]=hit;copy(witness.begin(),witness.end(),row+1);
   row[4]=stop-z0;
   row[5]=.001*g[i]*row[4]/dt;
   double approach=v[hit][2]-v[i][2];
   if(approach>.095)sound+=min(row[5],.001*approach*g[i]*g[hit]/(g[i]+g[hit]));
  }
  for(int k=59;k>=0;--k){
   double *row=rows+order[k]*7;
   row[6]+=row[5];
   if(row[0]>=0)rows[int(row[0])*7+6]+=row[6];
  }
  return sound;
 }
};
extern "C" Cuts *create_cuts(){return new Cuts;}
extern "C" void destroy_cuts(Cuts *data){delete data;}
extern "C" void cut_mesh(Cuts *data,V *p,Face *f,int *offset){
 for(auto &r:data->cache)for(auto &c:r)c.floor=c.minimum=c.resolvedFrom=1.e10;
 #pragma omp parallel for num_threads(4) schedule(static)
 for(int i=0;i<60;i++)data->cuts[i].update(p,f+offset[i],offset[i+1]-offset[i],true);
}
// Contact with the hydrated strips uses the very same 13-point sections
// as the visible mesh. Centres follow the substeps in Seating.step.
extern "C" void ribbon_bed(Cuts *data,V *vertices,Face *faces,int n,int points,
                            V *pred,int *portion,double *height){
 #pragma omp parallel for num_threads(4) schedule(static)
 for(int k=0;k<4;k++)data->ribbons[k].strip(vertices+k*points,faces,n,points);
 #pragma omp parallel for num_threads(4) schedule(dynamic,2)
 for(int i=0;i<60;i++){
  if(portion[i]<0)continue;
  Under q{data->ribbons[portion[i]],data->cuts[i],pred[i],-10.};
  q.seeded(data->bed[portion[i]][i]);
  if(q.best>0)height[i]=q.best+.000032;
 }
}
