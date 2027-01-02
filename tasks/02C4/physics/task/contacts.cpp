// World m, kg, s. Position-based Cosserat centre lines with capsule contact.
// Contact interpolation is also the interpolation of a fork loading point.
#include <algorithm>
#include <immintrin.h>
#include <vector>
#include <array>
#include <cmath>
#include <cstdint>
using namespace std;
struct V {
 double x,y,z;
 V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
 V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
 V operator*(double s)const{return {x*s,y*s,z*s};}
 V& operator+=(V b){return *this=*this+b;}
 V& operator-=(V b){return *this=*this-b;}
 double dot(V b)const{return x*b.x+y*b.y+z*b.z;}
 double sq()const{return dot(*this);}
 double length()const{return sqrt(sq());}
 V cap(double d)const{return sq()>d*d?*this*(d/length()):*this;}
};
static inline double unit(double a){return clamp(a,0.,1.);}
static inline V mix(V* x,int i,double t){return x[i]+(x[i+1]-x[i])*t;}
struct Pair {int a,b;double t,u,gap,w;V n;};
struct Link {int idx,next;};
struct Patch {double i,t,limit,tx,ty,tz,fx,fy,fz,err;};
static double profile(double r,const double* a){
 for(int i=1;i<8;i++)if(r<=a[i])return a[7+i]+(a[8+i]-a[7+i])*(r-a[i-1])/(a[i]-a[i-1]);
 return a[15];
}
static void manifold(int n,int k,V*x,V*old,double*rad,vector<Pair>&pairs,double*stats){
 // Segment AABB grid. Suppress duplicates by query stamp and verify
 // narrow phase with the continuous closest point of both segments.
 int heads[32768];fill_n(heads,32768,-1);
 vector<int> seen(n,-1);vector<Link> links;links.reserve(n*6);
 pairs.clear();
 for(int i=0;i<n;i++){
  if(i%k==k-1)continue;
  V p=x[i],q=x[i+1],e=q-p;
  double pad=rad[i]+.00052;
  int lo=int(floor((min(p.x,q.x)-pad)*80)),hi=int(floor((max(p.x,q.x)+pad)*80));
  int bot=int(floor((min(p.y,q.y)-pad)*80)),top=int(floor((max(p.y,q.y)+pad)*80));
  int rear=int(floor((min(p.z,q.z)-pad)*80)),front=int(floor((max(p.z,q.z)+pad)*80));
  for(int a=lo;a<=hi;a++)for(int b=bot;b<=top;b++)for(int c=rear;c<=front;c++){
   int h=(a*73856093u^b*19349663u^c*83492791u)&32767;
   for(int l=heads[h];l>=0;l=links[l].next){
    int j=links[l].idx;
    if(seen[j]==i||i==j||(j/k==i/k&&i-j<=2))continue;
    seen[j]=i;
    V f=x[j+1]-x[j],r=p-x[j];
    double radius=rad[i]+rad[j],limit=radius+.00098;
    V mid=r+(e-f)*.5;
    if(abs(mid.x)>.5*(abs(e.x)+abs(f.x))+limit||
       abs(mid.y)>.5*(abs(e.y)+abs(f.y))+limit||
       abs(mid.z)>.5*(abs(e.z)+abs(f.z))+limit)continue;
    double ee=max(1e-16,e.sq()),ff=max(1e-16,f.sq()),ef=e.dot(f),er=e.dot(r),fr=f.dot(r);
    double det=ee*ff-ef*ef;
    double t=det>1e-19?unit((ef*fr-er*ff)/det):.5;
    double u=(ef*t+fr)/ff;
    if(u<0||u>1){u=unit(u);t=unit((ef*u-er)/ee);}
    V d=r+e*t-f*u;
    if(d.sq()>=limit*limit)continue;
    double dist=d.length();
    if(old!=x){
    V prior=mix(old,i,t)-mix(old,j,u);
    if(prior.dot(d)<0 && prior.sq()>.00045*.00045)d=prior;
    V normal=d.sq()>1e-22?d*(1/d.length()):V{0.,0.,1.};
    pairs.push_back({i,j,t,u,radius,1./(2-2*(t*(1-t)+u*(1-u))),normal});
    }
    if(dist<radius){stats[0]++;stats[1]+=radius-dist;stats[2]=max(stats[2],radius-dist);}
    if(dist<radius*.5)stats[3]++;
   }
   links.push_back({i,heads[h]});heads[h]=int(links.size())-1;
  }
 }
}
// A read-only contact query can test different leading edges at once.
// Save the preceding bin head at insertion. This preserves exactly the
// old visitation order, including duplicate stamps and hash collisions.
struct RayBounds { V lo,hi,e;double sq,rad; };
extern "C" void observe(int n,int k,V*x,double*hydr,double*stats){
    static thread_local vector<Link> links;
    static thread_local vector<int> starts;
    static thread_local vector<RayBounds> boxes;
    static thread_local vector<vector<double>> depths;
    starts.resize(n+1);boxes.resize(n);depths.resize(n);links.clear();
    // Count prior entries, then pack each bin in reverse insertion order.
    // Each link stores the length of its own prefix, even on a hash clash.
    int heads[32768]={};
    static thread_local vector<short> planes[6];
    static thread_local vector<int> member;
    static thread_local vector<array<short,6>> key;
    key.resize(n);
    auto encode=[](double x){return short(clamp(x*16384.,-32768.,32767.));};
    for(int i=0;i<n;i++){
        starts[i]=int(links.size());
        if(i%k==k-1)continue;
        V p=x[i],q=x[i+1],e=q-p;
        double rad=.00090*(1+.28*hydr[i]),pad=rad+.00052;
        V lo{min(p.x,q.x)-pad,min(p.y,q.y)-pad,min(p.z,q.z)-pad};
        V hi{max(p.x,q.x)+pad,max(p.y,q.y)+pad,max(p.z,q.z)+pad};
        boxes[i]={lo,hi,e,max(1e-16,e.sq()),rad};
        key[i]={encode(lo.x),encode(lo.y),encode(lo.z),encode(hi.x),encode(hi.y),encode(hi.z)};
        for(int a=floor(lo.x*80);a<=floor(hi.x*80);a++)
        for(int b=floor(lo.y*80);b<=floor(hi.y*80);b++)
        for(int c=floor(lo.z*80);c<=floor(hi.z*80);c++){
            int h=(a*73856093u^b*19349663u^c*83492791u)&32767;
            links.push_back({h,heads[h]++});
        }
    }
    starts[n]=int(links.size());
    int end=0;
    for(int &v:heads){end+=v;v=end;}
    for(auto &v:planes)v.resize(end+16);
    member.resize(end);
    for(int i=0;i<n;i++)for(int l=starts[i];l<starts[i+1];l++){
        Link &e=links[l];int dst=heads[e.idx]-e.next-1;
        e.idx=dst+1;
        member[dst]=i;
        for(int k=0;k<6;k++)planes[k][dst]=key[i][k];
    }
    auto link=links.data();auto start=starts.data();auto box=boxes.data();auto hits=depths.data();
    auto keys=key.data();auto ids=member.data();
    short* rows[6];for(int j=0;j<6;j++)rows[j]=planes[j].data();
    int deep=0;
    #pragma omp parallel num_threads(3) reduction(+:deep)
    {
      vector<int> seen(n,-1);
      #pragma omp for schedule(static,32)
      for(int i=0;i<n;i++){
        auto &out=hits[i];out.clear();auto &a=box[i];
        if(start[i]==start[i+1])continue;
        __m256i bounds[6];
        for(int q=0;q<6;q++)bounds[q]=_mm256_set1_epi16(keys[i][q]);
        for(int t=start[i];t<start[i+1];t++)
        for(int l=link[t].idx,stop=l+link[t].next;l<stop;l+=16){
            // A monotone encoding can only add false positives. Resolve
            // those with the original doubles before the distance test.
            auto at=[&](int q){return _mm256_loadu_si256((const __m256i*)(rows[q]+l));};
            auto separate=[&](int q){return _mm256_cmpgt_epi16(at(q),bounds[q+3])|
                                              _mm256_cmpgt_epi16(bounds[q],at(q+3));};
            unsigned mask=~unsigned(_mm256_movemask_epi8(separate(0)|separate(1)|separate(2)))&0x55555555u;
            for(;mask;mask&=mask-1){
            int slot=l+__builtin_ctz(mask)/2;
            if(slot>=stop)break;
            int j=ids[slot];
            if(seen[j]==i||i==j||(j/k==i/k&&i-j<=2))continue;
            seen[j]=i;
            auto &b=box[j];
            if(a.lo.x>b.hi.x || a.hi.x<b.lo.x || a.lo.y>b.hi.y || a.hi.y<b.lo.y ||
               a.lo.z>b.hi.z || a.hi.z<b.lo.z)continue;
            V e=a.e,f=b.e,r=x[i]-x[j];
            double radius=a.rad+b.rad;
            double ee=a.sq,ff=b.sq,ef=e.dot(f),er=e.dot(r),fr=f.dot(r);
            double det=ee*ff-ef*ef;
            double t0=det>1e-19?unit((ef*fr-er*ff)/det):.5,u=(ef*t0+fr)/ff;
            if(u<0||u>1){u=unit(u);t0=unit((ef*u-er)/ee);}
            double sq=(r+e*t0-f*u).sq();
            if(sq>=radius*radius)continue;
            double dist=sqrt(sq);
            if(dist<radius)out.push_back(radius-dist);
            if(dist<radius*.5)deep++;
            }
        }
      }
    }
    fill_n(stats,4,0.);stats[3]=deep;
    for(auto &v:depths)for(double z:v){stats[0]++;stats[1]+=z;stats[2]=max(stats[2],z);}
}
// Finite inner ceramic surface. Project along the local profile normal,
// with Coulomb friction on the two tangents. A submerged tip cannot skip
// the full wall when it crosses two profile intervals in one step.
static inline void ceramic(V& p,V old,double rad,double* boundary,double* impulses,double m_h){
 const double*r=boundary+12,*z=r+8;
 for(int j=6;j<=9;j+=3){
  double dx=p.x-boundary[j],dy=p.y-boundary[j+1];
  double rho=sqrt(dx*dx+dy*dy);
  if(rho>r[7]+rad && hypot(old.x-boundary[j],old.y-boundary[j+1])>r[7])continue;
  if(p.z>boundary[j+2]+z[7]+rad+.001)continue;
  int m=1;while(m<7 && rho>r[m])++m;
  double slope=(z[m]-z[m-1])/(r[m]-r[m-1]);
  double scale=1./sqrt(1.+slope*slope);
  double h=z[m-1]+slope*(min(rho,r[7])-r[m-1]);
  double pen=rad-(p.z-boundary[j+2]-h)*scale;
  if(pen<=0)continue;
  double factor=-slope*scale/max(1.e-10,rho);
  V normal={factor*dx,factor*dy,scale};
  V delta=p-old;
  V tangent=delta-normal*delta.dot(normal);
  V dp=normal*pen-tangent.cap(.44*pen);
  p+=dp;
  // The opposite contact impulse flows to the fixed stoneware support.
  double* q=impulses+j-6;
  q[0]-=dp.x*m_h;q[1]-=dp.y*m_h;q[2]-=dp.z*m_h;
 }
}
extern "C" void solve(int n,int k,V*x,V*v,double*hydr,double*mass,double dt,int pieces,
                    double*boundary,int count,Patch*patch,double*stats,int passes){
 vector<V> prior(n),start(count),sum(count),total(count);
 vector<double> rad(n),rest(n),bend(n),bottom(n),mu(n);
 vector<Pair> pairs;pairs.reserve(n*3);
 fill_n(stats,4,0.);
 for(int i=0;i<n;i++){
  double u=unit(hydr[i]/1.43);
  rad[i]=.00090*(1+.28*hydr[i]);
  rest[i]=.125/(k-1)*(1+.035*u);
  bend[i]=.024+.38*pow(1-u,3);
 }
 if(!pieces){manifold(n,k,x,x,rad.data(),pairs,stats);return;}
 double h=dt/pieces;
 for(int a=0;a<count;a++){
   auto&p=patch[a]; start[a]=mix(x,int(p.i),p.t);
 }
 for(int sub=0;sub<pieces;sub++){
  fill(sum.begin(),sum.end(),V{});
  for(int i=0;i<n;i++){
   prior[i]=x[i];
   if(x[i].x<boundary[6]+.135){
    v[i].z-=9.81*h;
    v[i]=v[i]*exp(-5.*h);
   }
   x[i]+=v[i]*h;
   V p=x[i];
   double r=hypot(p.x-boundary[0],p.y-boundary[1]);
   const double* glass=boundary+28;
   double floor=(p.x>=glass[0] && p.x<=glass[1] && p.y>=glass[2] && p.y<=glass[3]) ? glass[4] : .889;
   if(r<.14&&max(prior[i].z,p.z)>boundary[2]-.007)
      floor=boundary[2]+.043*pow(unit((r-.099)/.04),1.7);
   if(abs(p.x-boundary[3])<.17&&abs(p.y-boundary[4])<.118)floor=boundary[5];

   bottom[i]=floor+rad[i];mu[i]=(p.x<boundary[6]+.135?.54:.23);
  }
  manifold(n,k,x,prior.data(),rad.data(),pairs,stats);
  for(int it=0;it<passes;it++){
   for(int b=0;b<n;b+=k){
    for(int j=b+1;j<b+k-1;j++){
     // Starch relaxes under sustained curvature. Viscous bending
     // resists rapid local shape changes without ironing out coils.
     V curvature=(x[j-1]+x[j+1])*.5-x[j];
     V z=curvature*bend[j];
     if(x[j].x<boundary[6]+.135){
       V old=(prior[j-1]+prior[j+1])*.5-prior[j];
       z=(curvature-old)*.12+curvature*(.00042+.0014*max(0.,1.-hydr[j]/1.43));
     }
     x[j]+=z;x[j-1]-=z*.5;x[j+1]-=z*.5;
    }
    for(int z=0;z<k-1;z++){
     int i=b+(it%2?z:k-2-z);
     V d=x[i+1]-x[i];double len=d.length();
     V p=d*(.52*(1-rest[i]/max(1e-9,len)));x[i]+=p;x[i+1]-=p;
    }
   }
   for(auto &p:pairs){
    V d=mix(x,p.a,p.t)-mix(x,p.b,p.u);
    double pen=p.gap-d.dot(p.n);
    if(pen<=0)continue;
    V slip=d-(mix(prior.data(),p.a,p.t)-mix(prior.data(),p.b,p.u));
    V tangent=slip-p.n*slip.dot(p.n);
    V dp=(p.n*pen-tangent.cap(.32*pen))*(.89*p.w);
    if(x[p.a].x<boundary[6]+.135)dp=(p.n*pen-tangent.cap(.46*pen)).cap(.0006)*(.86*p.w);
    x[p.a]+=dp*(1-p.t);x[p.a+1]+=dp*p.t;
    x[p.b]-=dp*(1-p.u);x[p.b+1]-=dp*p.u;
   }
   for(int i=0;i<n;i++){
    if(x[i].x<boundary[6]+.135)ceramic(x[i],prior[i],rad[i],boundary,stats+4,mass[i]/h);
    double pen=bottom[i]-x[i].z;
    if(pen<=0)continue;
    x[i].z=bottom[i];
    V slide=x[i]-prior[i];slide.z=0;
    x[i]-=slide.cap(mu[i]*pen);
   }
   for(int a=0;a<count;a++){
    auto&p=patch[a];int i=int(p.i);
    V goal=start[a]+(V{p.tx,p.ty,p.tz}-start[a])*((sub+1.)/pieces);
    double wa=(1-p.t)/mass[i],wb=p.t/mass[i+1];
    V req=(goal-mix(x,i,p.t))*(1./(h*h*((1-p.t)*wa+p.t*wb)));
    V f=(sum[a]+req).cap(p.limit)-sum[a];
    sum[a]+=f;x[i]+=f*(wa*h*h);x[i+1]+=f*(wb*h*h);
   }
  }
  for(int a=0;a<count;a++)total[a]+=sum[a]*(1./pieces);
  for(int i=0;i<n;i++){
   // Project along the inner wall normal, including radial slip down
   // the flared pan. Free above the lip during pickup and transfer.
   double dx=x[i].x-boundary[0],dy=x[i].y-boundary[1];
   double r=hypot(dx,dy),z=x[i].z-boundary[2]-rad[i];
   if(r>.098 && r<.141 && z>-.004 && z<.044){
    double stop=.099+.040*pow(unit(z/.043),1./1.7);
    double slide=max(0.,r-stop);
    if(x[i].z<=bottom[i]+.00002)slide+=min(.00024,h*h*6.);
    x[i].x-=slide*dx/r;x[i].y-=slide*dy/r;
   }
   v[i]=((x[i]-prior[i])*(1./h)).cap(1.85);
   // Fully wet strand contacts dissipate closing speed. Couple
   // adjacent nodes only, leaving the rigid velocity mode untouched.
   if(x[i].x<boundary[6]+.135 && i%k){
     V exchange=(v[i]-v[i-1])*.20;
     v[i]-=exchange; v[i-1]+=exchange;
   }
  }
 }
 for(int a=0;a<count;a++){
  auto&p=patch[a];p.fx=total[a].x;p.fy=total[a].y;p.fz=total[a].z;
  p.err=(mix(x,int(p.i),p.t)-V{p.tx,p.ty,p.tz}).length();
 }
}

// One pass over the frozen coordinates. No spatial binning for mass or
// clearance observations, including dropped, airborne or occluded nodes.
extern "C" void support_distances(const V *x,const V *plates,const V *pan,
                                 double *dist,double *rho,int64_t *closest,double *radial){
    auto r=[](V a,V b){
        double dx=a.x-b.x,dy=a.y-b.y;
        return sqrt(dx*dx+dy*dy);
    };
    for(int i=0;i<4680;i++){
        double a=r(x[i],plates[0]),b=r(x[i],plates[1]);
        dist[2*i]=a;dist[2*i+1]=b;
        rho[i]=min(a,b);closest[i]=b<a;
        radial[i]=r(x[i],*pan);
    }
}
