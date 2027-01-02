// Vertical configuration-space distance between two triangulated solids.
// Extremum of an affine height difference on the common projected polygon is
// at an enclosed vertex or an intersection between two projected edges.
#include <vector>
#include <algorithm>
#include <cmath>
#include <numeric>
using namespace std;
struct V {double x,y,z; V operator-(V a)const{return {x-a.x,y-a.y,z-a.z};}};
double cross(V a,V b){return a.x*b.y-a.y*b.x;}
static inline void maximum(double value,V point,double& top,V* witness){
 if(value<=top)return;
 top=value;
 if(witness)*witness=point;
}
struct T{
 int face;V p[3];double xl,yl,zl,xh,yh,zh,d;
 void setup(const V*v,const int*f){
  for(int j=0;j<3;j++)p[j]=v[f[j]];
  auto a=p[0],b=p[1],c=p[2];
  xl=min({a.x,b.x,c.x});xh=max({a.x,b.x,c.x});
  yl=min({a.y,b.y,c.y});yh=max({a.y,b.y,c.y});
  zl=min({a.z,b.z,c.z});zh=max({a.z,b.z,c.z});
  d=cross(b-a,c-a);
 }
 void point(V q,double sign,double &top,V* witness)const{
  if(q.x<xl||q.x>xh||q.y<yl||q.y>yh||fabs(d)<1.e-16)return;
  V x=p[1]-p[0],y=p[2]-p[0],v=q-p[0];
  double a=cross(v,y)/d,b=cross(x,v)/d;
  if(a>=-1e-9&&b>=-1e-9&&a+b<=1.000000001){
   double dz=x.z*a+y.z*b-v.z;
   maximum(sign*dz,{q.x,q.y,q.z+(sign>0?dz:0.)},top,witness);
  }
 }
 void pair(const T&b,double &top,V* witness)const{
  if(zh-b.zl<=top||b.xh<xl||b.xl>xh||b.yh<yl||b.yl>yh)return;
  for(auto a:p)b.point(a,-1,top,witness);
  for(auto a:b.p)point(a,1,top,witness);
  if(zh-b.zl<=top)return;
  for(int i=0;i<3;i++){
   V x=p[(i+1)%3]-p[i];
   for(int j=0;j<3;j++){
    V y=b.p[(j+1)%3]-b.p[j],u=b.p[j]-p[i];
    double h=cross(x,y);if(fabs(h)<1.e-16)continue;
    double s=cross(u,y)/h,t=cross(u,x)/h;
    if(s>=0&&s<=1&&t>=0&&t<=1)
     maximum(x.z*s-y.z*t-u.z,{p[i].x+x.x*s,p[i].y+x.y*s,p[i].z+x.z*s},top,witness);
   }
  }
 }
};
struct Node{
 int start,end,left=-1,right=-1;double x0=1e8,y0=1e8,x1=-1e8,y1=-1e8,z0=1e8,z1=-1e8;
};
struct Mesh{
 vector<T> ts;
 vector<Node> tree;
 int split(int a,int b){
  int id=tree.size();tree.push_back({a,b});
  auto&n=tree[id];
  for(int j=a;j<b;j++){
   auto&t=ts[j];n.x0=min(n.x0,t.xl);n.y0=min(n.y0,t.yl);n.z0=min(n.z0,t.zl);
   n.x1=max(n.x1,t.xh);n.y1=max(n.y1,t.yh);n.z1=max(n.z1,t.zh);
  }
  if(b-a>10){
   int mid=(a+b)/2;
   bool x=n.x1-n.x0>n.y1-n.y0;
   nth_element(ts.begin()+a,ts.begin()+mid,ts.begin()+b,[x](const T&i,const T&j){return x?i.xl+i.xh<j.xl+j.xh:i.yl+i.yh<j.yl+j.yh;});
   int l=split(a,mid),r=split(mid,b);tree[id].left=l;tree[id].right=r;
  }
  return id;
 }
 Mesh(const V*v,const int*f,int num):ts(num){
  tree.reserve(num);
  for(int i=0;i<num;i++){ts[i].face=i;ts[i].setup(v,f+3*i);}
  split(0,num);
 }
 void refit(const V*v,const int*f){
  for(auto&t:ts)t.setup(v,f+t.face*3);
  for(int k=(int)tree.size()-1;k>=0;--k){
   auto& n=tree[k];int l=n.left,r=n.right;
   if(l>=0){
    n.x0=min(tree[l].x0,tree[r].x0);n.x1=max(tree[l].x1,tree[r].x1);
    n.y0=min(tree[l].y0,tree[r].y0);n.y1=max(tree[l].y1,tree[r].y1);
    n.z0=min(tree[l].z0,tree[r].z0);n.z1=max(tree[l].z1,tree[r].z1);
   }else{
    n.x0=n.y0=n.z0=1e9;n.x1=n.y1=n.z1=-1e9;
    for(int j=n.start;j<n.end;j++){
     auto&t=ts[j];
     n.x0=min(n.x0,t.xl);n.y0=min(n.y0,t.yl);n.z0=min(n.z0,t.zl);
     n.x1=max(n.x1,t.xh);n.y1=max(n.y1,t.yh);n.z1=max(n.z1,t.zh);
    }
   }
  }
 }
 void scan(const Mesh&b,int i,int j,double&top,V* witness=nullptr,int* pair=nullptr)const{
  auto&u=tree[i];auto&v=b.tree[j];
  if(u.x0>v.x1||u.x1<v.x0||u.y0>v.y1||u.y1<v.y0||u.z1-v.z0<=top)return;
  if(u.left<0&&v.left<0){
   for(int x=u.start;x<u.end;x++)for(int y=v.start;y<v.end;y++){
    double previous=top;
    ts[x].pair(b.ts[y],top,witness);
    if(pair && top>previous){pair[0]=x;pair[1]=y;}
   }
  }else if(v.left<0||(u.left>=0&&u.end-u.start>=v.end-v.start)){
   int a=u.left,c=u.right;if(tree[a].z1<tree[c].z1)swap(a,c);
   scan(b,a,j,top,witness,pair);scan(b,c,j,top,witness,pair);
  }else{
   int a=v.left,c=v.right;if(b.tree[a].z0>b.tree[c].z0)swap(a,c);
   scan(b,i,a,top,witness,pair);scan(b,i,c,top,witness,pair);
  }
 }
};
extern "C" void* make_mesh(const V*v,const int*f,int n){return new Mesh(v,f,n);}
extern "C" void refit_mesh(Mesh*m,const V*v,const int*f){m->refit(v,f);}
extern "C" void free_mesh(Mesh*m){delete m;}
extern "C" double height(const Mesh*a,const Mesh*b){double z=-100;a->scan(*b,0,0,z);return z;}
extern "C" double supported_above(const Mesh*a,const Mesh*b,int* pair,double minimum){
 // Re-evaluate the formerly supporting triangles on the CURRENT refitted
 // meshes. Their actual overlap is a lower bound for the full search.
 double z=minimum;
 int x=pair[0],y=pair[1];
 if(x>=0 && x<(int)a->ts.size() && y>=0 && y<(int)b->ts.size())
  a->ts[x].pair(b->ts[y],z,nullptr);
 a->scan(*b,0,0,z,nullptr,pair);
 return z;
}
extern "C" double supported_height(const Mesh*a,const Mesh*b,int* pair){
 return supported_above(a,b,pair,-100.);
}
extern "C" void vertex_bounds(const V* vertices,int n,V* bounds){
 V lo=vertices[0],hi=lo;
 for(int i=1;i<n;++i){
  const V p=vertices[i];
  lo.x=min(lo.x,p.x); lo.y=min(lo.y,p.y); lo.z=min(lo.z,p.z);
  hi.x=max(hi.x,p.x); hi.y=max(hi.y,p.y); hi.z=max(hi.z,p.z);
 }
 bounds[0]=lo; bounds[1]=hi;
}
extern "C" double bearing_point(const Mesh*a,const Mesh*b,V* point){
 double z=-100;a->scan(*b,0,0,z,point);return z;
}

// Project the moving fork and everything supported by it in the same substep.
// Both bodies receive the signed impulse. A lower body resting on a hard
// plate transmits its downward reaction into the plate.
static double moving_support(int count,const long long* pair,const double* offset,
 const double* mass,const double* floor,double h,double* q,double* v,
 double* ground,double* reaction,vector<V>& step){
 fill(step.begin(),step.end(),V{});
 double residual=0.;
 for(int iter=0;iter<256;iter++){
  double slip_change=0.;
  for(int j=0;j<count;j++){
   int lower=pair[2*j],upper=pair[2*j+1],a=6*lower,b=6*upper;
   double ia=1./mass[lower],ib=1./mass[upper];
   double gap=q[b+2]-q[a+2]-offset[j];
   bool seated=q[a+2]<=floor[lower]+1e-10 && v[a+2]<=1e-8;
   double before=step[j].z;
   step[j].z=max(0.,before-gap/(h*(ib+(seated?0.:ia))));
   double dn=step[j].z-before;
   if(!seated){
    q[a+2]-=h*dn*ia;v[a+2]-=dn*ia;
   }else ground[a+2]+=dn*ia;
   q[b+2]+=h*dn*ib;v[b+2]+=dn*ib;
   double tx=step[j].x+(v[a]-v[b])/(ia+ib);
   double ty=step[j].y+(v[a+1]-v[b+1])/(ia+ib);
   double scale=min(1.,.34*step[j].z/max(1.e-18,hypot(tx,ty)));
   tx*=scale;ty*=scale;
   double change[2]={tx-step[j].x,ty-step[j].y};
   slip_change=max(slip_change,h*(ia+ib)*hypot(change[0],change[1]));
   step[j].x=tx;step[j].y=ty;
   for(int axis=0;axis<2;axis++){
    double impulse=change[axis];
    q[a+axis]-=h*impulse*ia;v[a+axis]-=impulse*ia;
    q[b+axis]+=h*impulse*ib;v[b+axis]+=impulse*ib;
   }
   for(int body : {lower,upper}){
    int k=6*body+2;
    if(q[k]<floor[body]){
     double correction=(floor[body]-q[k])/h;
     q[k]=floor[body];v[k]+=correction;ground[k]+=correction;
    }
   }
  }
  residual=slip_change;
  for(int j=0;j<count;j++){
   double gap=q[6*pair[2*j+1]+2]-q[6*pair[2*j]+2]-offset[j];
   residual=max(residual,step[j].z>0 ? abs(gap) : max(0.,-gap));
  }
  if(residual<2e-7)break;
 }
 for(int j=0;j<count;j++){
  reaction[3*j]+=step[j].x;reaction[3*j+1]+=step[j].y;reaction[3*j+2]+=step[j].z;
 }
 return residual;
}

// Integrate the station's material coordinates and accumulate impulses
// across all substeps. PhysX-owned coordinates are absent from active[].
extern "C" double advance_cells(int n,int driven,int steps,double dt,
 const long long* active,const long long* picked,const double* targets,
 const double* floors,double* q,double* v,double* applied,double* impulse,
 int links,const long long* pairs,const double* offsets,const double* mass,double* reaction){
 const double h=dt/steps;
 vector<V> step(links);
 double residual=0.;
 for(int k=0;k<steps;k++){
  for(int g=0;g<driven;g++){
   int i=6*picked[g];
   for(int j=0;j<6;j++){
    double a=(targets[6*g+j]-q[i+j])*2100.-v[i+j]*86.;
    if(j==2)a+=9.81;
    double limit=j<3?23.:115.;
    a=clamp(a,-limit,limit);
    v[i+j]+=a*h; applied[i+j]+=a/steps;
   }
  }
  for(int m=0;m<n;m++){
   int a=active[m],i=a*6;
   v[i+2]-=9.81*h;
   for(int j=i;j<i+6;j++)q[j]+=v[j]*h;
   if(q[i+2]>floors[a]+1.e-10)continue;
   double s=max(0.,-v[i+2]);
   impulse[i+2]+=s;
   for(int j=i;j<=i+1;j++){
    double brake=clamp(-v[j],-.34*s,.34*s);
    v[j]+=brake; impulse[j]+=brake;
   }
   v[i+2]+=s;q[i+2]=floors[a];
   for(int j=i+3;j<i+6;j++)v[j]*=.70;
  }
  if(links)residual=max(residual,moving_support(links,pairs,offsets,mass,floors,h,q,v,impulse,reaction,step));
 }
 return residual;
}

// Vessel bearing against the lathed cooking surfaces. Evaluate contracted
// angular sectors to account for the faceted inner wall at every vertex.
extern "C" double vessel_height(const V*v,int n,double x,double y,int bowl) {
 double high=-1.;
 for(int i=0;i<n;i++){
  double u=v[i].x-x,t=v[i].y-y,r=u*u+t*t;
  double z=bowl?.005:.007;
  if(r>(bowl?.08275*.08275:.10391*.10391)){
   double a=atan2(t,u),half=M_PI/(bowl?120.:144.);
   r=sqrt(r)*cos(remainder(a-half,half*2))/cos(half);
   if(bowl){
    z=r<=.08848?.005+max(0.,r-.08288)/5.6:
      r<=.09856?.006+(r-.08848)*(.049/.01008):
      min(.093,.055+(r-.09856)*(.036/.00744));
   }else{
    z=r<=.112?.007+max(0.,r-.104)*.0625:
      r<=.118?.0075+(r-.112)*.75:
      r<=.125?.012+(r-.118)*(.011/.007):
      min(.055,.023+(r-.125)*2.5);
   }
  }
  high=max(high,z-v[i].z);
 }
 return high;
}

// First intersection in a vertical sweep of the refitted contact meshes.
// x,y are station coordinates. Mesh z is relative to the translating body.
static void cast_down(const Mesh& m, int id, V top, double& z, int& face, V& slope) {
 const auto& n=m.tree[id];
 if(top.x<n.x0 || top.x>n.x1 || top.y<n.y0 || top.y>n.y1 ||
    n.z1<=z || n.z0>top.z) return;
 if(n.left>=0){
  cast_down(m,n.left,top,z,face,slope);
  cast_down(m,n.right,top,z,face,slope);
  return;
 }
 for(int j=n.start;j<n.end;++j){
  const auto& t=m.ts[j];
  if(fabs(t.d)<1.e-16||t.zh<=z||t.zl>top.z) continue;
  V a=t.p[1]-t.p[0], b=t.p[2]-t.p[0], c=top-t.p[0];
  double s=cross(c,b)/t.d, u=cross(a,c)/t.d;
  if(s< -1.e-9||u< -1.e-9||s+u>1.000000001) continue;
  double h=t.p[0].z+s*a.z+u*b.z;
  if(h>z && h<=top.z){
   z=h; face=t.face;
   slope={(a.z*b.y-a.y*b.z)/t.d,(a.x*b.z-a.z*b.x)/t.d,0.};
  }
 }
}
extern "C" void sample_bed(int count, const Mesh* const* meshes, const double* offsets,
                           int rays, const V* origin, double* result) {
 for(int k=0;k<rays;++k){
  double* r=result+5*k;
  r[0]=-1.;r[1]=-1.;r[2]=-1.;r[3]=r[4]=0.;
  for(int i=0;i<count;++i){
   V o=origin[k];o.z-=offsets[i];
   int f=-1;V d{};double h=r[2]-offsets[i];
   cast_down(*meshes[i],0,o,h,f,d);
   if(f>=0){r[0]=i;r[1]=f;r[2]=h+offsets[i];r[3]=d.x;r[4]=d.y;}
  }
 }
}

// Follow the exact same twelve downhill probes, in the original order,
// without allocating short NumPy arrays for each 0.78 mm step.
extern "C" int trace_film(int count,const Mesh* const* meshes,const double* offsets,
                         int owner,const double* directions,double budget,double* state) {
 const double step=.00078;
 V p{state[0],state[1],state[2]};
 double dx=state[3],dy=state[4],head=state[5],down=state[6];
 int action=1;
 while (budget>0.) {
  V queries[12];double r[12][5];
  for(int k=0;k<12;++k)
   queries[k]={p.x+step*directions[2*k],p.y+step*directions[2*k+1],p.z+.003};
  sample_bed(count,meshes,offsets,12,queries,r[0]);
  int best=-1;
  double score=-1.;
  for(int k=0;k<12;++k){
   const double dir=directions[2*k]*dx+directions[2*k+1]*dy;
   if(r[k][0]<0.||r[k][2]>down+head||dir<=-.32)continue;
   const double s=min(p.z-r[k][2],.0016)+(.00018+.32*head)*dir;
   if(s>score){score=s;best=k;}
  }
  if(best<0||head<=0.){action=0;break;}
  dx=.3*dx+.7*directions[2*best];
  dy=.3*dy+.7*directions[2*best+1];
  p.x=queries[best].x;p.y=queries[best].y;
  double drop=p.z-r[best][2];
  head=min(.0018,head-.023*step+.25*drop);
  down=min(down,r[best][2]);
  if(drop>.0015||int(r[best][0])!=owner){
   p.z=max(p.z,r[best][2]);action=2;break;
  }
  p.z=r[best][2];
  budget-=hypot(step,drop);
 }
 state[0]=p.x;state[1]=p.y;state[2]=p.z;state[3]=dx;state[4]=dy;
 state[5]=head;state[6]=down;
 return action;
}

// Independent per-body geometry and BVH updates. Each thread writes only
// the corresponding mesh and vertex array. Contacts remain serial.
#include <cstdint>
extern "C" void wilt_batch(int count, const uintptr_t *params) {
 #pragma omp parallel for num_threads(4) schedule(dynamic,1) if(count>=5)
 for(int j=0;j<count;++j){
  const auto *k=params+j*13;
  const V* rest=(const V*)k[0];
  const int* tri=(const int*)k[1];
  V* world=(V*)k[2];
  Mesh* m=(Mesh*)k[3];
  const double* c=(const double*)k[4];
  const double* rv=(const double*)k[5];
  const double* ripple=(const double*)k[6];
  const double* rods=(const double*)k[7];
  const int* ids=(const int*)k[8];
  const double* tips=(const double*)k[9];
  const double* data=(const double*)k[10];
  int body=k[11],n=k[12];
  const double *up=rv+6;
  double scale=data[2];
  double phase=rods?.718*body:1.91*body;
  double tx=-up[2],tz=up[1];
  const double proj=max(1e-8,hypot(up[1],up[2]));
  for(int l=0;l<n;++l){
   V p=rest[l];p.z-=.0025*scale*ripple[l];
   if(rods){
    double span=p.x-(c[0]<0.?-.054:0.);
    double az=rods[2*l],cv=rods[2*l+1];
    p.x+=scale*(.011*sin(79*p.z+63*p.y+phase)+.005*sin(az*26+phase));
    double dx=p.x-c[0],dy=p.y-c[1],dz=p.z-c[2];
    double angle=scale*(.53*sin(43*dx+phase)-.24*sin(phase));
    double cs=cos(angle),sn=sin(angle);
    double sag=.011*scale*min(1.,dx*dx*815.);
    p.y=c[1]+(1.-.20*scale)*(cs*dy-sn*dz)+.004*scale*(sin(60*dx+phase)-sin(phase))-sag*up[1];
    p.z=c[2]+(1.-.12*scale)*(sn*dy+cs*dz)+.003*scale*(cos(49*dx+phase)-cos(phase))-sag*up[2];
    double half=.5*scale*cv*span,dir=scale*az+half;
    const double q=M_PI*(half/M_PI);
    double length=span*(q==0.?1.:sin(q)/q);
    double lateral=length*sin(dir)/proj;
    p.x+=length*cos(dir)-span;p.y-=lateral*up[2];p.z+=lateral*up[1];
    double packing=.46*scale*((p.y-c[1])*up[1]+(p.z-c[2])*up[2]);
    p.y-=packing*up[1];p.z-=packing*up[2];
    double u=clamp((span-(c[0]<0.?.009:0.))/(c[0]<0.?.045:.086),0.,1.);
    double f=.5*u*u*(3.-u);
    p.y+=tips[2*ids[l]]*f;p.z+=tips[2*ids[l]+1]*f;
    double side=tx*(p.y-c[1])+tz*(p.z-c[2]);
    double rel=p.x-c[0],wilted=scale*scale,bunch=phase+5.3*az+.061*cv;
    rel+=wilted*(-.178*rel+.0037*sin(148*side+bunch));
    double wave=.0040*sin(92*rel+bunch)+.0024*cos(150*rel+2.6*bunch);
    double shift=wilted*(-.265*side+wave+.00105*sin(246*side+50*rel+phase));
    p.x=rel+c[0];p.y+=shift*tx;p.z+=shift*tz;
   }else{
    double along=p.y-c[1],side=p.z-c[2];
    p.x=p.x*(1.-.29*scale)+scale*(.0036*sin(phase)*(along/.029)*(along/.029)+.0018*cos(phase+63*along)*side/.024);
    p.z=p.z*(1.-.105*scale)+.0025*scale*sin(phase+74*along);
   }
   world[l]={rv[0]*p.x+rv[1]*p.y+rv[2]*p.z+data[0],
             rv[3]*p.x+rv[4]*p.y+rv[5]*p.z+data[1],
             rv[6]*p.x+rv[7]*p.y+rv[8]*p.z};
  }
  m->refit(world,tri);
 }
}
