// Vertical unilateral constraints on the actual triangulated food and ware.
// For a projected triangle pair z_lower - z_upper is affine, so its maximum
// is at a projected vertex or an edge crossing. Keep both heights and IDs.
#include <vector>
#include <array>
namespace plates {
struct Point {
 double x,y,z;
 Point operator-(Point a) const{return {x-a.x,y-a.y,z-a.z};}
 double cross(Point b)const{return x*b.y-y*b.x;}
 Point along(Point v,double s)const{return {x+s*v.x,y+s*v.y,z+s*v.z};}
};
struct Witness {
 double lift=-1e6,x=0,y=0,low=0,high=0;
 int below=-1,above=-1;
 void add(Point p,double z,double h,int t,int u){
  if(z-h>lift)*this={z-h,p.x,p.y,z,h,t,u};
 }
};
struct Triangle {int i[3];};
struct Node {
 Point a,b;
 int start,end,left=-1,right=-1;
 void include(Point p){
  a={min(a.x,p.x),min(a.y,p.y),min(a.z,p.z)};
  b={max(b.x,p.x),max(b.y,p.y),max(b.z,p.z)};
 }
};
struct Mesh {
 vector<Point> local,p;
 vector<Triangle> tri;
 vector<int> order;
 vector<Node> tree;
 int revision=0;
 double x=0,y=0,r=0,h=0;
 int build(int i,int j){
  int id=tree.size();tree.push_back({{},{},i,j});
  if(j-i<=6)return id;
  Point a=local[tri[order[i]].i[0]],b=a;
  for(int t=i+1;t<j;t++){
   Point q=local[tri[order[t]].i[0]];
   a={min(a.x,q.x),min(a.y,q.y),min(a.z,q.z)};
   b={max(b.x,q.x),max(b.y,q.y),max(b.z,q.z)};
  }
  Point span=b-a;
  auto coord=[&](int t){
   Point q=local[tri[t].i[0]];
   return span.x>=max(span.y,span.z)?q.x:span.y>=span.z?q.y:q.z;
  };
  int m=(i+j)/2;
  nth_element(order.begin()+i,order.begin()+m,order.begin()+j,[&](int s,int t){return coord(s)<coord(t);});
  int l=build(i,m),u=build(m,j);
  tree[id].left=l;tree[id].right=u;return id;
 }
 void update(double X,double Y,double R,double H,bool exact=false){
  // Translation in z cancels from a pair query. Refit for in-plane
  // displacement or rotation, with less than 0.3 micron cache tolerance.
  // An exact witness still requires a refit for any changed input.
  // Repeating it at exactly the same transform must not invalidate all pairs.
  if(revision && x==X && y==Y && r==R && h==H)return;
  if(revision && !exact && abs(x-X)+abs(y-Y)+.15*(abs(R-r)+abs(H-h))<.0000003)return;
  ++revision;x=X;y=Y;r=R;h=H;
  double c=cos(r),s=sin(r),u=cos(h),v=sin(h);
  for(size_t j=0;j<p.size();j++){
   Point a=local[j];double t=c*a.y-s*a.z;
   p[j]={x+u*a.x-v*t,y+v*a.x+u*t,s*a.y+c*a.z};
  }
  for(int k=int(tree.size())-1;k>=0;--k){
   auto &n=tree[k];
   if(n.left<0){
    n.a=n.b=p[tri[order[n.start]].i[0]];
    for(int j=n.start;j<n.end;j++)for(int i:tri[order[j]].i)n.include(p[i]);
   }else{
    n.a=tree[n.left].a;n.b=tree[n.left].b;
    n.include(tree[n.right].a);n.include(tree[n.right].b);
   }
  }
 }
};
inline void test(Point *a,Point *b,int i,int j,Witness &w){
 for(int side=0;side<2;side++){
  Point *s=side?a:b,*t=side?b:a;
  Point d=t[1]-t[0],e=t[2]-t[0];double det=d.cross(e);
  if(abs(det)<1e-18)continue;
  for(int k=0;k<3;k++){
   Point u=s[k]-t[0];double alpha=u.cross(e)/det,beta=d.cross(u)/det;
   if(alpha<0||beta<0||alpha+beta>1)continue;
   double z=t[0].z+d.z*alpha+e.z*beta;
   w.add(s[k],side?s[k].z:z,side?z:s[k].z,i,j);
  }
 }
 for(int k=0;k<3;k++)for(int l=0;l<3;l++){
  Point u=a[(k+1)%3]-a[k],v=b[(l+1)%3]-b[l],d=b[l]-a[k];
  double det=u.cross(v);if(abs(det)<1e-18)continue;
  double s=d.cross(v)/det,t=d.cross(u)/det;
  if(s<0||s>1||t<0||t>1)continue;
  Point p=a[k].along(u,s);
  w.add(p,p.z,b[l].z+t*v.z,i,j);
 }
}
void visit(const Mesh &lower,int i,const Mesh &upper,int j,Witness &w){
 auto &a=lower.tree[i],&b=upper.tree[j];
 if(a.b.z-b.a.z<=w.lift||a.a.x>b.b.x||b.a.x>a.b.x||a.a.y>b.b.y||b.a.y>a.b.y)return;
 if(a.left>=0 && (b.left<0||a.end-a.start>=b.end-b.start)){
  int f=a.left,g=a.right;
  if(lower.tree[f].b.z<lower.tree[g].b.z)swap(f,g);
  visit(lower,f,upper,j,w);visit(lower,g,upper,j,w);
 }else if(b.left>=0){
  int f=b.left,g=b.right;
  if(upper.tree[f].a.z>upper.tree[g].a.z)swap(f,g);
  visit(lower,i,upper,f,w);visit(lower,i,upper,g,w);
 }else{
  for(int s=a.start;s<a.end;s++)for(int t=b.start;t<b.end;t++){
   int l=lower.order[s],u=upper.order[t];Point p[3],q[3];
   for(int k=0;k<3;k++){p[k]=lower.p[lower.tri[l].i[k]];q[k]=upper.p[upper.tri[u].i[k]];}
   if(max({p[0].z,p[1].z,p[2].z})-min({q[0].z,q[1].z,q[2].z})<=w.lift)continue;
   // A triangle pair can contribute only in its common XY projection.
   if(max({p[0].x,p[1].x,p[2].x}) < min({q[0].x,q[1].x,q[2].x}) ||
      max({q[0].x,q[1].x,q[2].x}) < min({p[0].x,p[1].x,p[2].x}) ||
      max({p[0].y,p[1].y,p[2].y}) < min({q[0].y,q[1].y,q[2].y}) ||
      max({q[0].y,q[1].y,q[2].y}) < min({p[0].y,p[1].y,p[2].y}))continue;
   test(p,q,l,u,w);
  }
 }
}
struct Pair {int a=0,b=0;Witness w;};
struct World {
 Mesh mesh[53];Pair pairs[53][49];
 bool refitted=false;
 Witness query(int below,int above){
  Mesh &a=mesh[below],&b=mesh[above];Pair &p=pairs[below][above];
  if(a.revision!=p.a||b.revision!=p.b){
   p.a=a.revision;p.b=b.revision;p.w=Witness{};
   visit(a,0,b,0,p.w);
  }
  return p.w;
 }
};
extern "C" World *new_surfaces(){return new World;}
extern "C" void free_surfaces(World *world){delete world;}
extern "C" void install(World *world,int i,int n,Point *points,int nt,Triangle *tris){
 Mesh &m=world->mesh[i];m.local.assign(points,points+n);m.p.resize(n);
 m.tri.assign(tris,tris+nt);m.order.resize(nt);for(int t=0;t<nt;t++)m.order[t]=t;
 m.build(0,nt);m.update(0,0,0,0);
}
// Exact inspection touches the union of the reported supports and the
// requested diagnostic pair. First refit each mesh once, then work on
// independent cache rows, keeping the original traversal and tie order.
extern "C" void inspect_set(World *world,Body *b,int a,int other){
 bool used[49]={};used[a]=used[other]=true;
 int lower[49]={};
 for(int i=1;i<=48;i++){
  int t=int(b[i][SUPPORT]);
  if(t>=1&&t<=48){used[t]=true;lower[i]=t;}
  else if(t>=-10&&t<=-7)lower[i]=49-7-t;
  else continue;
  used[i]=true;
 }
 #pragma omp parallel num_threads(5)
 {
  #pragma omp for schedule(dynamic)
  for(int i=1;i<=48;i++)if(used[i])
   world->mesh[i].update(b[i][X],b[i][Y],b[i][R],b[i][H],true);
  #pragma omp for schedule(dynamic)
  for(int i=1;i<=48;i++)if(lower[i])world->query(lower[i],i);
 }
 world->refitted=true;
}
extern "C" void inspect(World *world,Body *b,int lower,int upper,double *out){
 for(int t:{lower,upper})if(t<49)world->mesh[t].update(b[t][X],b[t][Y],b[t][R],b[t][H],true);
 auto w=world->query(lower,upper);
 out[0]=w.below;out[1]=w.above;out[2]=w.x;out[3]=w.y;
 out[4]=w.low+(lower<49?b[lower][Z]:0);out[5]=w.high+b[upper][Z];
}
inline bool candidate(const Body &d,const Body &f){
 return f[WELD]!=d[WELD]&&!f[GRIP]&&f[Z]<d[Z]&&abs(d[X]-f[X])<=.165&&abs(d[Y]-f[Y])<=.165;
}
inline void support(World *world,Body *b,int i,double &level,int &who,bool frozen=false){
 Body &d=b[i];if(!frozen)world->mesh[i].update(d[X],d[Y],d[R],d[H]);
 int ceramic=49+(-7-who);
 level=world->query(ceramic,i).lift;
 for(int t=1;t<=48;t++){
  Body &f=b[t];
  if(!candidate(d,f))continue;
  if(!frozen)world->mesh[t].update(f[X],f[Y],f[R],f[H]);
  // Refit both trees as usual. Their extrema give a conservative
  // upper bound on the height constraint, including the lower body's Z.
  const auto &low=world->mesh[t].tree[0], &high=world->mesh[i].tree[0];
  if(f[Z]+(low.b.z-high.a.z)<level-1.e-12)continue;
  double z=f[Z]+world->query(t,i).lift;
  if(z>level){level=z;who=t;}
 }
}
// A large exact refit invalidates many lower/upper pairs. Revisit them
// only when the solver requests the constraint, at this substep's pose.
inline void refreshed_supports(World *world,Body *b,int *ids,int n,double *level,int *who){
 bool used[49]={};
 for(int j=0;j<n;j++){
  int i=ids[j];used[i]=true;
  for(int t=1;t<=48;t++)if(candidate(b[i],b[t]))used[t]=true;
 }
 for(int i=1;i<=48;i++)if(used[i])
  world->mesh[i].update(b[i][X],b[i][Y],b[i][R],b[i][H]);
 #pragma omp parallel for schedule(dynamic) num_threads(5)
 for(int j=0;j<n;j++){
  int i=ids[j];support(world,b,i,level[i],who[i],true);
 }
 world->refitted=false;
}
}
