// SI. Sequential normal and dry friction impulses, rotation of composite particles,
// blade traction on cohesive interfaces, supported platens and force driven tools.
// Internal coordinates have the quartz top at z=0.
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <vector>
#include <algorithm>
#include <cmath>
#include <immintrin.h>
#include <array>
#include <cstdint>

using namespace Eigen;
using namespace std;
using V=Vector3d;
using Q=Quaterniond;
using M=Matrix3d;
const V Z(0,0,1),O(0,0,0);
constexpr double dt=1./480;
V bound(V a,double b){double s=a.squaredNorm();if(s>b*b)a*=b/sqrt(s);return a;}
M rotation(V e){
 return (AngleAxisd(e[2],Z)*AngleAxisd(e[1],V::UnitY())*AngleAxisd(e[0],V::UnitX())).toRotationMatrix();
}
struct Particle {
 V p,ref=O,v=O,w=O;Q q=Q::Identity();
 int lot,board,root,attached=0;double m,inv=0,ii=0,rad,freed=-1;bool fixed,trim=false;
 double radial_water=-1.;
 double landed=-1,J=0,approach=0;V site=O;int partner=-1;
};
struct Node{int id;V ref,off,x;double r;};
struct Tool {
 V p,e,v=O,w=O,load=O,tau=O,grip=O,trq=O;M R=M::Identity();
 double m,r0,r1,h,support=0,held=0;bool loose=false;
 void add(V point,V f){load+=f;tau+=(point-p).cross(f);}
};
struct Bond {int a,b,axis;V p;double area,W=0,travel=0,limit,when=-1;};
#include "impulses.h"
// Avoid fetching the 27 bucket indices, neighbor list and material data
// of every candidate just to reject it by distance.
struct alignas(32) Sphere { V center; double radius; };
struct Cache {
    int x,y,z;
    bool valid=false;
    int buckets[27];
    vector<int> near;
};
// Keep only the scalar encounter order and the wall application point.
// The packet owns each contact Jacobian and the resulting impulse.
struct Pair {int i,j,wall,packet,lane; V site; int node,other;};
struct Engine {
 vector<Particle> b;vector<Node> nodes;Tool t[15];vector<Bond> links;vector<Pair> cons;
 // Horizontal centre of mass of the unbound liquid, relative to the bowl.
 V shift=O,drift=O,previous_v=O;
 double last_pool=0;
 // Broad-phase predecessors, four per link. Traverse cells in the
 // original stencil order and each chain newest first. The SIMD test
 // rejects distant anchors only; the exact scalar test remains below.
 struct alignas(32) Block {
   double x[4]{},y[4]{},z[4]{},r[4]{};
   int id[4],previous,used;
 };
 int head[32768],nxt[4096];
 vector<Block> grid;
 // Last compressive impulses per collision node, never per serving.
 struct Seed {int other; V normal,tangent; double impulse;};
 vector<vector<Seed>> prior;
 vector<Cache> cache;
 vector<Sphere> anchors,current;
 vector<Speed> speed;
 vector<Packet> jac;
 vector<int> next_packet;
 unsigned char dirty[32768];
 // Reverse the stencil once per moved cell. Any true neighbour is
 // covered by the same 27-cell stencil, including both sides of a
 // boundary crossing. Hash collisions only request extra rebuilds.
 void invalidate(const Cache& h){
   for(int cell:h.buckets)dirty[cell]=1;
 }
double* f;double time=0;
 int active;double *out,*stat;bool external;
 V tipv[2];
 Engine(double* tools,double* food,int n,double* balls,int count,double* joints,int jl){
   f=food;
   for(int i=0;i<15;i++){
     auto u=tools+32*i;Tool& a=t[i];a.p=Map<V>(u);a.e=Map<V>(u+3);
     a.m=u[12];a.r0=u[13];a.r1=u[14];a.h=u[15];
   }
   for(int i=0;i<n;i++){
     Particle a;auto g=f+24*i;a.p=a.ref=Map<V>(g);a.lot=g[13];a.board=g[14];a.m=g[15];a.rad=g[16];
     a.fixed=a.board>=6 && a.board<=9;a.root=i;b.push_back(a);if(a.fixed)t[a.board].held+=a.m;
   }
   for(int i=0;i<count;i++){auto g=balls+5*i;nodes.push_back({int(g[0]),Map<V>(g+1),O,O,g[4]});}
   for(int i=0;i<jl;i++){
     auto g=joints+i*10;Bond a{int(g[0]),int(g[1]),int(g[5]),Map<V>(g+2),g[6]};
     // Estimated effective cleavage energies (J/m2), softer cheese.
     a.limit=(a.axis==3?1.15:6.)*a.area;g[7]=a.limit;links.push_back(a);
     b[a.a].attached++;b[a.b].attached++;
   }
   grid.resize(nodes.size());cons.reserve(n*7);cache.resize(nodes.size());anchors.resize(nodes.size());current.resize(nodes.size());speed.resize(n+8);next_packet.resize(n);jac.resize(n*2);
 }
 int root(int i){while(b[i].root!=i)i=b[i].root;return i;}
 void release(int board){
   t[board].loose=true;t[board].held=0;
   for(auto& link:links) if(b[link.a].board==board && link.when<0) b[root(link.b)].root=root(link.a);
   for(int i=0;i<int(b.size());i++) if(b[i].board==board){
     if(b[i].trim && b[i].attached==0){t[board].held+=b[i].m;continue;}
     if(b[i].fixed)b[i].freed=time;
     b[i].fixed=false;b[i].root=root(i);
   }
   for(auto& n:nodes)if(b[n.id].board==board){
     auto i=b[n.id].root;n.ref+=b[n.id].ref-b[i].ref;n.id=i;
   }
   for(int i=0;i<int(b.size());i++)if(b[i].board==board && b[i].root!=i){
     auto& body=b[b[i].root];body.m+=b[i].m;body.rad=max(body.rad,(b[i].p-body.p).norm());
   }
 }
 void fracture(){
   if(active!=11 && active!=13)return;
   Tool& tool=t[active];V u=tool.R.col(0),l=tool.R.col(1),h=tool.R.col(2);
   int axis=abs(u.x())>.9995?0:abs(u.y())>.9995?1:abs(u.z())>.9995?2:-1;
   for(auto& j:links){
     if(j.when>=0 || !b[j.a].fixed)continue;
     V p=j.p-tool.p;double speed=0,F=0;
     if(j.axis==3 && active==13){
       // Tip compresses a column over its local footprint. Tangential drag
       // under compression propagates the crack to the board side.
       double rho=hypot(p.x()/.012,p.y()/.008);
       double indent=.028-tool.p.z()-.004*rho*rho;
       if(rho>=1 || indent<=0)continue;
       speed=max(0.,-tool.v.z())+.45*tool.v.head<2>().norm();
       F=min(.14,7.e5*indent*j.area)*(1-.65*rho);
       V reaction=Z*F-bound(V(tool.v.x(),tool.v.y(),0)*8,.38*F);
       tool.add(j.p,reaction);t[9].add(j.p,-reaction);
     }else if(active==11 && axis==j.axis){
       if(abs(u.dot(p))>.00175 || abs(l.dot(p))>.089)continue;
       double span=sqrt(j.area)*.5;
       if(abs(h.dot(p))>span+.00025)continue;
       speed=max(0.,-tool.v.dot(h));
       F=14.*j.area/(span*2);
       tool.add(j.p,h*F);t[b[j.a].board].add(j.p,-F*h);
     }else continue;
     j.travel+=speed*dt;j.W+=F*speed*dt;
     stat[0]+=F*.5;stat[1]+=F*speed*dt;
     if(j.W>=j.limit && (j.axis==3 || h.dot(p)>=0)){
       j.when=time;stat[2]+=j.W;
       // A crumbled cell has no remaining hold-down path. It immediately
       // participates in spoon, board and inter-curd impulses under gravity.
       for(int id:{j.a,j.b}){
         auto& a=b[id];
         if(--a.attached==0 && j.axis==3){
           a.fixed=false;a.freed=time;t[a.board].held=max(0.,t[a.board].held-a.m);
           a.inv=1./a.m;a.ii=a.inv/(.48*a.rad*a.rad);
         }
       }
     }
   }
 }
 void drive(int i, V goal,V angle,double cargo){
   auto& a=t[i];a.grip=a.trq=O;
   if(i==active){
     double mass=a.m+cargo+a.held;
     V fb=(goal-a.p)*4200.-a.v*126.;
     // Bounded tracking, no state prescription. The previous reaction is
     // fed forward for the load-bearing lift axes.
     bool carrier=i<10 || i==14;
     a.grip=bound(mass*(fb+9.81*Z)-a.load*(carrier?.94:.18),carrier?42.:16.);
     double I=i==11?.00051:(i<6 || i==14?.0028:.001);
     a.trq=bound((4200.*(angle-a.e)-126.*a.w)*I-a.tau*.92,2.8);
   }
   a.load=a.tau=O;a.support=0;
 }
 void integrate(int i,double cargo){
   auto& a=t[i];
   double m=a.m+cargo+a.held;
   if(i==active){
     // Lift fixtures allow a single tilt axis, or blade pitch and yaw.
     a.v+=dt*((a.grip+a.load)/m-9.81*Z);
     double I=i==11?.00051:(i<6 || i==14?.0028:.001);
     a.w+=dt*(a.trq+a.tau)/I;
     a.w.x()=0;if(i!=11)a.w.z()=0;
     if(i==10 || i==12 || i==13)a.w=O;
   }else{
     // A stationary base on the counter is supported in normal and static
     // friction. Angular guide reactions are borne by the blade dock/rack.
     a.v.z()+=dt*((a.load.z()/m)-9.81);
     a.v.head<2>()*=max(0.,1.-.55*9.81*dt/max(1.e-9,a.v.head<2>().norm()));
     a.w*=.6;
   }
   double floor=0;
   if(i==10 && (a.p-t[0].p).head<2>().norm()<.010)floor=t[0].p.z()+t[0].h;
   if(i==11 && abs(a.e.y())<.03){
     for(int j=6;j<10;j++)if(abs(t[j].p.x()-a.p.x())<.11 && abs(t[j].p.y()-a.p.y())<.077)
       floor=t[j].p.z()+.012;
   }
   if((i==12 || i==13) && (a.p-V(i==12?-.412:-.333,.343,0)).head<2>().norm()<.029)floor=.008;
   double dv=(floor-a.p.z())/dt-a.v.z();
   if(dv>0){a.support=dv*m/dt;a.v.z()+=dv;}
   a.p+=dt*a.v;a.e+=dt*a.w;a.R=rotation(a.e);
 }
 int first=0,count=0;
 void contact(int i,int other,int wall,const V& arm,const V& leg,const V& normal,
              const V& u,double gap,double mu,int node,int peer=-1){
   int slot=max(first,next_packet[i]);
   if(other>=0)slot=max(slot,next_packet[other]);
   while(slot<count && jac[slot].used==4)++slot;
   if(slot==count){
     if(count==int(jac.size()))jac.resize(count+64);
     jac[count++].clear(b.size());
   }
   auto& j=jac[slot];int l=j.used++;
   while(first<count && jac[first].used==4)++first;
   j.i[l]=i;next_packet[i]=slot+1;
   j.store(j.arm,l,arm);j.store(j.n,l,normal);j.mu[l]=mu;
   if(other>=0){
     j.j[l]=other;next_packet[other]=slot+1;j.store(j.leg,l,leg);
   }else j.store(j.u,l,u);
   j.bias[l]=gap>=0?gap/dt:max(-.095,gap*.21/dt);
   cons.push_back({i,other,wall,slot,l,other<0?leg:O,node,other<0?-2-wall:peer});
 }
 void plane(Node& n,int j,V normal,double d,double mu){
   if(d>.00022)return;
   auto& a=t[j];V arm=n.off-normal*b[n.id].rad;
   if(b[n.id].lot!=0)arm=n.off-normal*n.r;
   V q=b[n.id].p+arm;
   // The broad curd footprint resists rolling on maple. Use the flat
   // support limit (balanced contact moment) instead of a rolling ball.
   if(j==9 && b[n.id].lot==4)arm=O;
   V w=a.R*a.w;
   contact(n.id,-1,j,arm,q,normal,a.v+w.cross(q-a.p),d,mu,int(&n-nodes.data()));
 }
 void vessel(Node& n,int j,double r){
   auto& a=t[j];V p=a.R.transpose()*(n.x-a.p);
   if(p.z()>a.h+r+.001 || p.z()<.004-r-.001)return;
   double rho=p.head<2>().norm();
   if(rho>a.r1+r+.0004)return;
   if(rho<a.r0+.002)plane(n,j,a.R.col(2),p.z()-.004-r,.43);
   if(rho<a.r0-r-.0004)return;
   double dr=a.r1-a.r0,dz=a.h-.004;
   double l=clamp(((rho-a.r0)*dr+(p.z()-.004)*dz)/(dr*dr+dz*dz),0.,1.);
   double x=a.r0+l*dr-rho,z=p.z()-(.004+l*dz);
   if(abs(x)>r+.00025 || abs(z)>r+.00025)return;
   double gap=hypot(x,z);
   if(gap>r+.00025 || gap<1.e-9)return;
   V normal=V(-p.x()*x/rho,-p.y()*x/rho,z)/gap;
   plane(n,j,a.R*normal,gap-r,.36);
 }
 void stir(Node& n,int j,double r){
   auto& a=t[j];V p=n.x-a.p;
   if(abs(p.x())>.027 || abs(p.y())>.029 || p.z()<-r || p.z()>.058)return;
   double z=clamp(p.z(),.0014,j==12?.039:.047);
   double x=0.,y=0.,edge;
   if(j==12){
     x=clamp(round(p.x()/.0053-.5)+.5,-1.5,1.5)*.0053;
     y=.013*(1.-exp(-z/.015));edge=.0014;
   }else{
     // Closest point on the curved spoon bowl. Projecting only onto Y
     // would remove the upward component of the scooping impulse.
     x=clamp(p.x(),-.0154,.0154);edge=.0016;
     for(int step=0;step<4;step++){
       y=.011*(1-pow((z-.023)/.025,2)-pow(x/.016,2));
       double sx=-.022*x/(.016*.016),sz=-.022*(z-.023)/(.025*.025);
       double err=(p.y()-y+sx*(x-p.x())+sz*(z-p.z()))/(1+sx*sx+sz*sz);
       x=p.x()+sx*err;z=clamp(p.z()+sz*err,.0014,.0468);
       double rho=hypot(x/.0154,(z-.023)/.024);
       if(rho>1){x/=rho;z=.023+(z-.023)/rho;}
     }
     y=.011*(1-pow((z-.023)/.025,2)-pow(x/.016,2));
   }
   V sep=p-V(x,y,z);double d=sep.norm();
   if(d>1e-9)plane(n,j,sep/d,d-r-edge,.40);
 }
 inline int hash(int x,int y,int z){return ((x*3911)^(y*859)^(z*61))&32767;}
 void contacts(){
   first=count=0;fill(next_packet.begin(),next_packet.end(),0);
   cons.clear();fill_n(head,32768,-1);int nextBlock=0;
   // Neighbour skin is valid until either sample moves or expands by
   // more than 1.1 mm in total, or the cell/activation changes. Each list
   // for k contains only predecessors m < k. Invalidate both buckets at
   // each change before testing k. Later nodes cannot affect this list.
   memset(dirty,0,sizeof dirty);
   constexpr double skin=.0011;
   for(int k=0;k<int(nodes.size());k++){
     auto& n=nodes[k];auto& a=b[n.id];auto& h=cache[k];
     if(a.fixed && (a.lot!=4 || active!=13)){
       if(h.valid){invalidate(h);h.valid=false;}
       continue;
     }
     if(a.lot==0){
       // A grain has one node at its center, even after swelling.
       n.r=a.rad;n.off=O;n.x=a.p;
     }else{
       n.off=a.q*n.ref;n.x=a.p+n.off;
     }
     current[k]={n.x,n.r};
     auto& anchor=anchors[k];
     int x=floor(n.x.x()/.014),y=floor(n.x.y()/.014),z=floor(n.x.z()/.014);
     bool changed=!h.valid||x!=h.x||y!=h.y||z!=h.z;
     double limit=skin-abs(n.r-anchor.radius);
     if(changed||limit<=0||(anchor.center-n.x).squaredNorm()>=limit*limit){
        if(changed && h.valid)invalidate(h);
        anchor=current[k];h.valid=true;
        if(changed){
            h.x=x;h.y=y;h.z=z;int m=0;
            for(int dx=-1;dx<=1;dx++)for(int dy=-1;dy<=1;dy++)for(int dz=-1;dz<=1;dz++)
                h.buckets[m++]=hash(x+dx,y+dy,z+dz);
        }
        invalidate(h);
     }
     double r=n.r;
     // Vessels have an open rim. Both the donor and receiving surfaces
     // participate during tipping. Loose particles also see the worktop.
     if(!a.fixed){
     for(int j:{0,1,2,4,14}){
       if(abs(t[j].p.x()-n.x.x())>t[j].r1+t[j].h+r || abs(t[j].p.y()-n.x.y())>t[j].r1+r)continue;
       vessel(n,j,r);
     }
     if(a.board>=6 && a.board<=9){
       auto& board=t[a.board];V p=board.R.transpose()*(n.x-board.p);
       if(abs(p.x())<.1095 && abs(p.y())<.0765 && p.z()>0)
         plane(n,a.board,board.R.col(2),p.z()-.012-r,.44);
     }
     if(n.x.z()<r+.0001)contact(n.id,-1,-1,n.off-Z*r,n.x-Z*r,Z,O,n.x.z()-r,.60,k);
     if(active==12 || active==13)stir(n,active,r);
     }
     if(dirty[h.buckets[13]]){
       h.near.clear();
       if(active!=13){
         for(int cell:h.buckets)for(int m=head[cell];m!=-1;m=nxt[m]){
           const auto& q=anchors[m];
           double rr=anchor.radius+q.radius+.00019+2*skin+1.e-12;
           if((anchor.center-q.center).squaredNorm()<=rr*rr)h.near.push_back(m);
         }
       }else{
         const Vec ax=_mm256_set1_pd(anchor.center.x()),ay=_mm256_set1_pd(anchor.center.y());
         const Vec az=_mm256_set1_pd(anchor.center.z()),cut=_mm256_set1_pd(anchor.radius+.00019+2*skin+2.e-12);
         for(int cell:h.buckets)for(int idx=head[cell];idx!=-1;idx=grid[idx].previous){
           const auto& group=grid[idx];
           Vec dx=ax-_mm256_load_pd(group.x),dy=ay-_mm256_load_pd(group.y),dz=az-_mm256_load_pd(group.z);
           Vec rmax=cut+_mm256_load_pd(group.r);
           unsigned bits=_mm256_movemask_pd(_mm256_cmp_pd(dx*dx+dy*dy+dz*dz,rmax*rmax,_CMP_LE_OQ));
           bits&=(1u<<group.used)-1;
           while(bits){
             int lane=31-__builtin_clz(bits);bits^=1u<<lane;
             int m=group.id[lane];
             const auto& q=anchors[m];
             double rr=anchor.radius+q.radius+.00019+2*skin+1.e-12;
             if((anchor.center-q.center).squaredNorm()<=rr*rr)h.near.push_back(m);
           }
         }
       }
     }
     for(int m:h.near){
         const auto& other=current[m];
         V diff=n.x-other.center;double rr=r+other.radius,d2=diff.squaredNorm();
         if(d2>(rr+.00019)*(rr+.00019)||d2<1e-16)continue;
         auto& q=nodes[m];if(q.id==n.id || (a.fixed && b[q.id].fixed))continue;
         double d=sqrt(d2);V normal=diff/d;
         contact(n.id,q.id,-1,n.off-normal*r,q.off+normal*q.r,normal,O,d-rr,.51,k,m);
       }
     auto& front=head[h.buckets[13]];
     if(active!=13){nxt[k]=front;front=k;continue;}
     if(front<0 || grid[front].used==4){
       auto& fresh=grid[nextBlock];fresh.previous=front;fresh.used=0;front=nextBlock++;
     }
     auto& group=grid[front];int lane=group.used++;
     group.id[lane]=k;group.x[lane]=anchor.center.x();group.y[lane]=anchor.center.y();
     group.z[lane]=anchor.center.z();group.r[lane]=anchor.radius;
   }
 }
 // Capillary bridge, weaker after mechanical working.
 static double bridge(const double* u,const double* g){
   return dt*.00033*min(1.,min(u[15],g[15])/.00018)*min(u[17]/u[15],g[17]/g[15])/(1+u[19]+g[19]);
 }
 void solve(){
   for(size_t i=0;i<b.size();i++){
     auto& a=b[i];
     speed[i]={_mm256_setr_pd(a.v[0],a.v[1],a.v[2],a.inv),
               _mm256_setr_pd(a.w[0],a.w[1],a.w[2],a.ii)};
   }
   fill(speed.begin()+b.size(),speed.end(),Speed{});
   for(int k=0;k<count;k++)jac[k].prepare(speed.data());
   // A free pile on the plate otherwise rebuilds every static friction
   // impulse from zero every 2 ms. Warm-start only persistent contacts.
   // Prepare above still samples pre-impulse closing speeds for sound.
   const bool settle=active<0 && any_of(cons.begin(),cons.end(),
       [](const Pair& c){return c.wall==1;});
   if(!settle)prior.clear();
   else {
     prior.resize(nodes.size());
     for(const auto& c:cons){
       auto& h=jac[c.packet];int l=c.lane;
       V n=Packet::load(h.n,l);
       for(auto& last:prior[c.node]){
         if(last.other!=c.other || last.impulse<=0 || n.dot(last.normal)<.99)continue;
         h.imp[l]=last.impulse;
         Packet::store(h.c,l,last.tangent-n*n.dot(last.tangent));
         last.impulse=0; // at most one match at a vessel seam
         break;
       }
     }
     for(int k=0;k<count;k++)jac[k].warm(speed.data());
   }
   for(int pass=0;pass<6;pass++)for(int k=0;k<count;k++)jac[k].project(speed.data());
   if(settle){
     // Resolve the reaction to wet cohesion within this same substep.
     // Use compressive pairs from the ordinary six sweeps. Apply each
     // bridge once, then refine the constraints before transport/drift.
     for(const auto& c:cons){
       const auto& h=jac[c.packet];int l=c.lane;
       if(c.j<0 || h.imp[l]<=0 || b[c.i].lot!=0 || b[c.j].lot!=0)continue;
       auto u=f+24*c.i,g=f+24*c.j;
       if(u[17]<=0 || g[17]<=0)continue;
       V J=Packet::load(h.n,l)*bridge(u,g);
       for(int k=0;k<3;k++){
         speed[c.i].v[k]-=J[k]*b[c.i].inv;
         speed[c.j].v[k]+=J[k]*b[c.j].inv;
       }
     }
     for(int pass=0;pass<18;pass++)for(int k=0;k<count;k++)jac[k].project(speed.data());
     for(auto& row:prior)row.clear();
     for(const auto& c:cons){
       const auto& h=jac[c.packet];int l=c.lane;
       // An intact multipiece body solves all of its nodes about one
       // root. Reusing individual nodal impulses can amplify a residual
       // couple on those long arms. Start those constraints cold.
       if(b[c.i].attached || (c.j>=0 && b[c.j].attached))continue;
       if(h.imp[l]>0)prior[c.node].push_back(
          {c.other,Packet::load(h.n,l),Packet::load(h.c,l),h.imp[l]});
     }
   }
   for(size_t i=0;i<b.size();i++){
     auto& s=speed[i];b[i].v=V(s.v[0],s.v[1],s.v[2]);b[i].w=V(s.w[0],s.w[1],s.w[2]);
   }
   // Material transfers, forces, audio events and contact log keep their
   // original scalar order, including in the physical contrast branches.
   for(auto& c:cons){
     const auto& packet=jac[c.packet];int l=c.lane;
     const double imp=packet.imp[l];
     if(imp<=0)continue;
     V normal=Packet::load(packet.n,l);
     auto& a=b[c.i];auto u=f+24*c.i;
     if(c.j>=0){
       auto g=f+24*c.j;
       if(a.fixed)t[a.board].add(a.p+Packet::load(packet.arm,l),(normal*imp+Packet::load(packet.c,l))/dt);
       if(b[c.j].fixed)t[b[c.j].board].add(b[c.j].p+Packet::load(packet.leg,l),-(normal*imp+Packet::load(packet.c,l))/dt);
       if(!settle && a.lot==0 && b[c.j].lot==0 && u[17]>0 && g[17]>0){
         double J=bridge(u,g);
         a.v-=normal*J*a.inv;b[c.j].v+=normal*J*b[c.j].inv;
       }
       double cap=u[15]+u[17],cap2=g[15]+g[17];
       double ratio=cap*cap2/(cap+cap2);
       if(u[18]!=0. || g[18]!=0.){
         double speed=(a.v-b[c.j].v).norm();
         double flux=(u[18]/cap-g[18]/cap2)*ratio*min(.3,dt*(.28+36.*speed));
         u[18]-=flux;g[18]+=flux;
       }
       double heat=(u[20]-g[20])*ratio*dt*.12;
       u[20]-=heat/cap;g[20]+=heat/cap2;
     }else if(c.wall>=0){
       auto& tool=t[c.wall];V load=normal*imp+Packet::load(packet.c,l);
       tool.add(c.site,-load/dt);
       if(c.wall==12 || c.wall==13){
         double work=abs(load.dot(Packet::load(packet.u,l)));stat[0]+=imp/(2*dt);stat[1]+=work;
         u[19]+=work*2600.;u[21]+=imp;
       }
       u[22]=c.wall;u[23]=imp;
     }
     if(a.lot==5 && a.landed<0 && (c.wall==1 ||
          (c.j>=0 && (b[c.j].lot!=5 || b[c.j].landed>=0)))){
       V hit=a.p+Packet::load(packet.arm,l),rel=hit-t[1].p;
       if(rel.head<2>().norm()<t[1].r1 && rel.z()>=.002 && rel.z()<.11){
         a.landed=time;a.site=hit;a.J=imp;a.approach=packet.closing[l];
         a.partner=c.wall==1?-2:c.j;
       }
     }
     // Nuts appear last in the broadphase. In a nut-nut collision either
     // participant can already be resting on the plate.
     if(c.j>=0 && b[c.j].lot==5 && b[c.j].landed<0 && a.landed>=0){
       auto& other=b[c.j];V hit=other.p+Packet::load(packet.leg,l),rel=hit-t[1].p;
       if(rel.head<2>().norm()<t[1].r1 && rel.z()>=.002 && rel.z()<.11){
         other.landed=time;other.site=hit;other.J=imp;other.approach=packet.closing[l];other.partner=c.i;
       }
     }
     double impact=imp*clamp((packet.closing[l]-.062)/.13,0.,1.);
     stat[3]+=impact;if(impact>stat[4]){stat[4]=impact;Map<V>(stat+5)=a.p;}
   }
 }
 // First damped free-surface mode. Incident horizontal momentum drives
 // the liquid, the opposite restoring force acts on the bowl. Vertical
 // momentum stops at the wetted bed. Absorbate travels in particle u[17].
 void liquid(double mass,double* hyd){
   Tool& bowl=t[0];
   V accel=(bowl.v-previous_v)/dt;previous_v=bowl.v;
   V force=O,jet=Map<V>(hyd);
   if(mass>1.e-10){
     const double r=bowl.r0,depth=mass/(1000*M_PI*r*r);
     const double k=1.841/r,omega=sqrt(9.81*k*tanh(k*depth));
     if(mass>last_pool)drift*=last_pool/mass;
     V restoring=-omega*omega*shift-(1.3*omega+2.)*drift;
     drift+=dt*(restoring-accel+jet/mass);drift.z()=0;
     shift+=dt*drift;
     force=-mass*((9.81+accel.z())*Z+restoring);
     bowl.add(bowl.p+shift+(.004+.5*depth)*Z,force);
     if(jet.z()!=0){
       bowl.add(Map<V>(hyd+3),jet.z()*Z);
       force+=jet.z()*Z;
     }
   }else shift=drift=O;
   last_pool=mass;
   Map<V>(hyd+6)=force;Map<V>(hyd+9)=shift;Map<V>(hyd+12)=drift;
 }
 // Native forks and spoons have no granular interaction unless their
 // own actuator is selected (the only calls to stir / fracture). In
 // split mode postpone their two external extrapolations AND outputs,
 // never extrapolate from stale measurements. The other 13 tool rows
 // have no dependence on either passive row.
 void finish_tool(int i,double* tools,double carried){
   auto& a=t[i];auto u=tools+32*i;
   if(!external || i<12 || i==14)integrate(i,carried);
   else {a.p+=a.v*dt;}
   if(i==10 && a.support>0 && (a.p-t[0].p).head<2>().norm()<.010)
     t[0].add(a.p,-a.support*Z);
   Map<V>(u+0)=a.p;Map<V>(u+3)=a.e;Map<V>(u+6)=a.v;Map<V>(u+9)=a.w;
   Map<V>(u+16)=a.grip;Map<V>(u+19)=a.trq;Map<V>(u+22)=a.load;Map<V>(u+25)=a.tau;
   u[30]=a.held;u[28]=a.support;u[29]=a.grip.dot(a.v)+a.trq.dot(a.w);
 }
 void step(V target,V angle,double* hyd,double* tools,bool split){
   time+=dt;
   // The jug and pesto cup carry their remaining dose even when parked.
   // Free broth instead acts as a force and moment, never as extra tare.
   auto cargo=[&](int i){return (i==3 || i==5)?tools[32*i+31]:0.;};
   for(int i=0;i<15;i++){
     if(split && (i==12 || i==13))continue;
     auto& tool=t[i];
     if(i>=6 && i<10 && !tool.loose && tool.e.y()>.76)release(i);
     drive(i,target,angle,cargo(i));
   }
   liquid(tools[31],hyd);
   for(int i=0;i<int(b.size());i++){
     auto& a=b[i];auto u=f+i*24;
     if(a.fixed){
       // Finite traction of the hold-down on each board. Constrained
       // material follows the velocity of its support until tilt release.
       Tool& pad=t[a.board];V v=pad.v+pad.w.cross(a.p-pad.p);
       V F=bound(a.m*((v-a.v)/dt+9.81*Z),38.*a.m);
       a.v+=dt*(F/a.m-9.81*Z);a.w=pad.w;
       a.p+=dt*a.v;
       if(a.w.norm()>1.e-12)a.q=(Q(AngleAxisd(a.w.norm()*dt,a.w.normalized()))*a.q).normalized();
       // Reaction is implicit in the reduced mass of the held assembly.
       continue;
     }
     if(a.root!=i)continue;
     if(a.lot==0 && a.radial_water!=u[17]){
       a.rad=u[16]*cbrt(1+u[17]/a.m*.805);
       a.radial_water=u[17];
     }
     a.inv=1./(a.m+u[17]+u[18]);
     a.ii=a.inv/(.48*a.rad*a.rad);
     a.v-=dt*9.81*Z;u[22]=-1;u[23]=0;
   }
   fracture();contacts();solve();
   for(int i=0;i<int(b.size());i++){
     auto& a=b[i];if(a.fixed || a.root!=i)continue;
     a.v*=exp(-dt*.61);a.w*=exp(-dt*23.);
     a.p+=a.v*dt;
     double om=a.w.norm();
     if(om>1.e-9)a.q=(Q(AngleAxisd(om*dt,a.w/om))*a.q).normalized();
   }
   // Seat reaction is internal to the lid-bowl assembly.
   for(int i:{10,0,1,2,3,4,5,6,7,8,9,11,12,13,14}){
     if(split && (i==12 || i==13))continue;
     finish_tool(i,tools,cargo(i));
   }
 }
};
extern "C" Engine* init(double*t,double*f,int n,double*s,int m,double*l,int j){return new Engine(t,f,n,s,m,l,j);}
extern "C" Engine* branch(Engine* source,double* food){
 auto e=new Engine(*source);e->f=food;return e;
}
extern "C" int contact_log(Engine* e,double* rows,int capacity){
 int count=0;
 for(auto& c:e->cons){
   const auto& packet=e->jac[c.packet];int l=c.lane;
   if(packet.imp[l]<=0)continue;
   if(count<capacity){
     auto u=rows+count*10;
     u[0]=c.i;u[1]=c.j;u[2]=c.wall;u[3]=packet.imp[l];
     Map<V>(u+4)=Packet::load(packet.n,l);Map<V>(u+7)=Packet::load(packet.c,l);
   }
   count++;
 }
 return count;
}
extern "C" void events(Engine* e,double* rows){
 for(auto& a:e->b){
   rows[0]=a.freed;rows[1]=a.landed;rows[2]=a.partner;rows[3]=a.J;rows[4]=a.approach;
   Map<V>(rows+5)=a.site;rows+=8;
 }
}
extern "C" void advance(Engine* e,int active,double* target,double* hyd,double* tools,double* stats,int external){
 e->stat=stats;e->active=active;e->external=external;
 const bool split=external==2 && active!=12 && active!=13;
 if(external && !split)for(int j=12;j<=13;j++){
   auto u=tools+32*j;e->t[j].p=Map<V>(u);e->t[j].v=Map<V>(u+6);
 }
 V loads[2]={O,O};
 for(int n=0;n<2;n++){
   e->step(Map<V>(target),Map<V>(target+3),hyd,tools,split);
   if(split)continue;
   for(int i=12;i<14;i++)loads[i-12]+=(e->t[i].grip+e->t[i].load)*.5;
 }
 if(!split)for(int i=12;i<14;i++)Map<V>(tools+i*32+19)=loads[i-12];
}
extern "C" int passive_prefix(Engine* e,int active,double* targets,double* hyd,
                              double* tools,double* stats,double* history){
 if(active==12 || active==13 || active< -1 || active>=15)return 0;
 // One GIL release for these eleven exact 240 Hz calls. The per-step
 // statistics and the tool row used for audio/force logging are retained.
 for(int j=0;j<11;j++){
   advance(e,active,targets+6*j,hyd,tools,stats+8*j,2);
   if(active>=0)copy_n(tools+32*active,32,history+32*j);
 }
 return 1;
}
extern "C" int passive_step(Engine* e,double* tools){
 if(!e->external || e->active==12 || e->active==13)return 0;
 // Same read, reset, two granular-clock extrapolations and writeback
 // as advance(...,1), in order, before EACH actual 240 Hz PhysX step.
 for(int i=12;i<14;i++){
   auto u=tools+32*i;e->t[i].p=Map<V>(u);e->t[i].v=Map<V>(u+6);
   V load=O;
   for(int n=0;n<2;n++){
     e->drive(i,O,O,0.);
     e->finish_tool(i,tools,0.);
     load+=(e->t[i].grip+e->t[i].load)*.5;
   }
   Map<V>(u+19)=load;
 }
 return 1;
}
extern "C" void readback(Engine* e,double* links){
 for(int i=0;i<int(e->b.size());i++){
   auto& a=e->b[i];auto u=e->f+24*i;
   auto& p=e->b[a.root];
   V off=O;if(a.root!=i)off=p.q*(a.ref-p.ref);
   Map<V>(u+0)=p.p+off;Map<Vector4d>(u+3)=p.q.coeffs();Map<V>(u+7)=p.v;Map<V>(u+10)=p.w;
 }
 for(auto& a:e->links){links[8]=a.W;links[9]=a.when;links+=10;}
}
extern "C" void retain_stem(Engine* e,int i){e->b.at(i).trim=true;}
extern "C" void finish(Engine* e){delete e;}
