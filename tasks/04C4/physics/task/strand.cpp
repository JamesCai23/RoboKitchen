// Per-strand position constraints in SI. All nodes have equal mass within a
// portion. The fork shares the inverse-mass solve only through closed contacts.
#include <cmath>
#ifdef __AVX2__
#include <immintrin.h>
#endif
#include <vector>
#include <algorithm>
#include <array>
using namespace std;
struct V {
 double x,y,z;
 V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
 V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
 V operator*(double a)const{return {x*a,y*a,z*a};}
 double sq()const{return x*x+y*y+z*z;}
 double norm()const{return sqrt(sq());}
 V cap(double lim)const{double n=norm();return n>lim?*this*(lim/n):*this;}
 V spin(double a)const{return {x*cos(a)-y*sin(a),y*cos(a)+x*sin(a),z};}
};
constexpr int L=33,N=L*24, sub=8, iters=9;
constexpr double dt=.05/sub, mf=.145;
const V g={0,0,-9.81};
struct Link {int i,j; double rest;};
struct Pack {
 V x[N],v[N],prev[N],offset[N];
 int tine[N];
 vector<Link> strand,curvature,packing,patch,bridges;
 vector<V> bearing;
 int dry0=0, ruptures=0;
 double water=0;
 // Dissolve the nest bonds progressively, starting with exposed turns.
 // A wet contact has no memory of the dry packing distance or partners.
 void soak(double hyd){
  if(hyd<=water)return;
  water=hyd;
  packing.erase(remove_if(packing.begin(),packing.end(),[&](Link e){
   double exposed=clamp((e.rest-.0057)/.0051,0.,1.);
   double critical=.54-.32*exposed+.12*sin(.71*e.i+2.31*e.j);
   return hyd>=critical;
  }),packing.end());
 }
 // A short starch bridge can form only between touching wet strips.
 // Limited area for tack per node. Tension only, rupture on separation.
 void wet_contacts(double hyd){
  if(hyd<.18)return;
  int count[N]={},first[N],second[N];
  auto bind=[&](int i,int j){
   if(count[i]++==0)first[i]=j;else second[i]=j;
  };
  auto limit=[](int i){return (i%L<2||i%L>=L-2)?1:1+int(i%3!=0);};
  double contact=.0059+.00235*hyd;
  auto w=bridges.begin();
  int k=0;
  for(auto e:bridges){
   V axis=bearing[k++];
   if((x[e.i]-x[e.j]).sq()>1.48*1.48*contact*contact){++ruptures;continue;}
   bind(e.i,e.j);bind(e.j,e.i);
   bearing[w-bridges.begin()]=axis;
   *w++={e.i,e.j,contact};
  }
  bridges.erase(w,bridges.end());
  bearing.resize(bridges.size());
  for(auto e:patch){
   int a=e.i,b=e.j;
   if(a/L==b/L || count[a]>=limit(a)||count[b]>=limit(b))continue;
   if((x[a]-x[b]).sq()>1.025*1.025*contact*contact)continue;
   if((count[a]&&first[a]==b)||(count[a]>1&&second[a]==b))continue;
   bridges.push_back({a,b,contact});bearing.push_back(x[a]-x[b]);bind(a,b);bind(b,a);
  }
 }
 // Elastic tangential memory up to the film's shear yield. Allow rolling
 // and sliding beyond that displacement, and discard memory on rupture.
 void wet_friction(bool update,double lubricated){
  int k=0;
  for(auto e:bridges){
   V d=x[e.i]-x[e.j];
   V& axis=bearing[k++];
   V slip=d-axis;
   double proj=(d.x*slip.x+d.y*slip.y+d.z*slip.z)/max(1.e-12,d.sq());
   V tangent=(slip-d*proj).cap(.00065);
   if(update)axis=d-tangent;
   V dx=tangent*(.29-.17*lubricated);
   x[e.i]=x[e.i]-dx;x[e.j]=x[e.j]+dx;
  }
 }
 // Refresh the short-range steric pairs in a 12 mm spatial hash. Overlaps
 // are unilateral and may separate without pulling the neighbour along.
 // Candidate skin only. Measured substep positions select the exact
 // 10 mm pairs anew, including on every substep of an unloaded bowl.
 // With each node within 0.49 mm of its reference, a contacting pair
 // was strictly within 11 mm (inside the original 12 mm bucket range).
 V reference[N];
 vector<Link> candidates;
 bool valid=false;
 void neighbours(double hyd){
  if(valid){
   for(int i=0;i<N;++i){
    if((x[i]-reference[i]).sq()>.00049*.00049){valid=false;break;}
   }
  }
  if(valid){
   patch.clear();
   for(auto e:candidates)if((x[e.i]-x[e.j]).sq()<.000100)
    patch.push_back({e.i,e.j,.0059+hyd*.00235});
   return;
  }
  // On a fast transfer use the original direct query. The choice
  // changes only how many additional broad-phase pairs we keep.
  bool retain=true;
  for(const V& u:v)if(u.sq()>.12*.12){retain=false;break;}
  auto &list=retain?candidates:patch;
  if(retain)copy(x,x+N,reference);
  const double radius2=retain?.011*.011:.000100;
  constexpr int dim=1<<13;
  int heads[dim],next[N];
  fill(heads,heads+dim,-1);
  list.clear();
  for(int i=0;i<N;i++){
   auto low=list.size();
   int ix=floor(x[i].x/.012),iy=floor(x[i].y/.012),iz=floor(x[i].z/.012);
   auto bin=[](int a,int b,int c){return (a+39*b+1543*c)&(dim-1);};
   for(int c=iz-1;c<=iz+1;++c)for(int b=iy-1;b<=iy+1;++b){
    int middle=bin(ix,b,c);
    if((heads[(middle-1)&(dim-1)] & heads[middle] & heads[(middle+1)&(dim-1)])==-1)continue;
    for(int a=-1;a<=1;++a)for(int j=heads[(middle+a)&(dim-1)];j>=0;j=next[j]){
     if(i/L==j/L&&i-j<=2)continue;
     if((x[i]-x[j]).sq()<radius2)list.push_back({i,j,.0059+hyd*.00235});
    }
   }
   sort(list.begin()+low,list.end(),[](Link a,Link b){return a.j<b.j;});
   int k=bin(ix,iy,iz);
   next[i]=heads[k];heads[k]=i;
  }
  if(retain){
   valid=true;
   patch.clear();
   for(auto e:candidates)if((x[e.i]-x[e.j]).sq()<.000100)patch.push_back(e);
  }
 }
 V tool,vel{};double yaw=0,omega=0,load=0;
 // Positive contact ids persist only while the spring grip is closed.
 bool closed=false;
 double supportN=0;
 Pack(V* p,V home):tool(home){
  for(int i=0;i<N;i++){
   x[i]=p[i];v[i]={};tine[i]=-1;
   if(i%L)strand.push_back({i,i-1,(x[i]-x[i-1]).norm()});
   if(i%L>1)curvature.push_back({i,i-2,(x[i]-x[i-2]).norm()});
   // Initial dry nest contacts.
   for(int j=0;j<i;j++)if(i/L!=j/L){
    double d=(x[i]-x[j]).norm();
    if(d<.0108)packing.push_back({i,j,max(d,.0057)});
   }
  }
  dry0=packing.size();
 }
 static V pin(int k){return {.016*(k%5-2),.019*(k/5-1),0};}
 static int closest(V a){
  return clamp(int(round(a.x/.016))+2,0,4)+5*clamp(int(round(a.y/.019))+1,0,2);
 }
 void close(double rad){
  // Serrated steel grip. Require an actual capsule overlap. Pick spaced
  // contacts, leaving hanging loops and free tips between the loaded points.
  closed=true;
  for(int i=0;i<N;i+=L){
   int last=-20;
   for(int j=i;j<i+L;j++){
    V local=(x[j]-tool).spin(-yaw);
    int k=closest(local);V d=local-pin(k);
    if(d.z<.0002||d.z>.068||hypot(d.x,d.y)>rad+.00014||j-last<9)continue;
    tine[j]=k;offset[j]=local;last=j;
   }
  }
 }
 void relax(const vector<Link>&edges,double scale,double k,double stretch){
  for(auto e:edges){
   V u=x[e.i]-x[e.j];double D=u.norm();
   if(D<1e-9)continue;
   double a=D-e.rest*scale;
   V dx=u*(.5*a*(a>0?stretch:k)/D);
   x[e.i]=x[e.i]-dx;x[e.j]=x[e.j]+dx;
  }
 }
 // The two intraribbon solves have disjoint chains, each visited in
 // the original root-to-tip order. Four lanes work on separate ribbons.
 // Keep the same multiplication order and the short-link guard.
 template<int stride> void elastic(const vector<Link>& links,double scale,double k){
#ifdef __AVX2__
  using D=double __attribute__((vector_size(32)));
  struct Triple {D x,y,z;};
  constexpr int M=L-stride;
  for(int group=0;group<24;group+=4){
   V *base=x+group*L;
   auto load=[&](int i){
    auto a=base+i;
    return Triple{{a[0].x,a[L].x,a[2*L].x,a[3*L].x},
                  {a[0].y,a[L].y,a[2*L].y,a[3*L].y},
                  {a[0].z,a[L].z,a[2*L].z,a[3*L].z}};
   };
   auto store=[&](int i,Triple v){
    for(int j=0;j<4;++j)base[i+j*L]={v.x[j],v.y[j],v.z[j]};
   };
   Triple last[stride];
   for(int j=0;j<stride;j++)last[j]=load(j);
   for(int j=0;j<M;++j){
    Triple f=load(j+stride),b=last[j%stride];
    D u=f.x-b.x,v=f.y-b.y,w=f.z-b.z;
    D len=_mm256_sqrt_pd(u*u+v*v+w*w);
    const auto e=links.data()+group*M+j;
    D rest{e[0].rest,e[M].rest,e[2*M].rest,e[3*M].rest};
    auto skip=len<1e-9;
    D gain=.5*(len-rest*scale)*k/(skip?D{1,1,1,1}:len);
    D dx=u*gain,dy=v*gain,dz=w*gain;
    store(j,{skip?b.x:b.x+dx,skip?b.y:b.y+dy,skip?b.z:b.z+dz});
    last[j%stride]={skip?f.x:f.x-dx,skip?f.y:f.y-dy,skip?f.z:f.z-dz};
   }
   for(int j=M;j<L;j++)store(j,last[j%stride]);
  }
#else
  relax(links,scale,k,k);
#endif
 }
 // Inner surfaces, including a shallow bed of softened solids in the pan.
 static double support(V p,V* surfaces){
  double h=-1.;
  for(int j=0;j<7;j++){
   V d=p-surfaces[j];
   if(abs(d.x)>.148 || abs(d.y)>.148)continue;
   // Only the curved rims and boundary tests need a Euclidean radius.
   // The inner square is strictly inside even the smallest flat bottom.
   if(j==0){
    if(abs(d.x)<.111&&abs(d.y)<.107)h=surfaces[j].z;
    continue;
   }
   if(abs(d.x)<.064 && abs(d.y)<.064){
    h=surfaces[j].z+(j==1?.001:j==2?.003:0.);
    continue;
   }
   double r=hypot(d.x,d.y);
   if(j==1&&r<.124)h=surfaces[j].z+.001;
   if(j==2&&r<.148)h=surfaces[j].z+.003+max(0.,r-.113)*1.25;
   if(j>2&&r<.121)h=surfaces[j].z+max(0.,r-.091)*.65+max(0.,r-.109)*1.75;
  }
  return h;
 }
 void advance(double *params,V *surfaces,V* out,int *ids,double *obs,V *trace){
  double mass=params[0],hyd=params[1],rad=.0051+.0011*hyd;
  soak(hyd);
  double m=mass/N;
  V goal={params[2],params[3],params[4]},paddle={params[7],params[8],params[9]};
  V dp={params[10],params[11],params[12]};
  bool grip=params[5]>0, active=params[5]>=0;
  if(!grip&&closed){closed=false;fill(tine,tine+N,-1);}
  double az=params[6],depth=params[13],shear=params[14];
  // The film lowers shear traction on glazed ceramic. Test actual
  // support under the wet bundle. The pot and skillet keep their grip.
  double lubricated=0;
  for(int k=3;k<7;k++){
   V d=x[N/2]-surfaces[k];
   if(hypot(d.x,d.y)<.12 && d.z<.10)lubricated=params[15];
  }
  double impulse=0,work=0,peak=0,rub=0,friction=0,normImp=0,peakF=0,twist=0;
  V J={},padJ={};double angleJ=0;
  double zbase[N],radii[N];int adj[N];
  for(int ss=0;ss<sub;ss++){
   if(grip&&!closed)close(rad);
   V prevTool=tool;double angle0=yaw;
   if(active){
    V F=((goal-tool)*2050.-vel*85.-g)*mf+V{0,0,load};
    F=F.cap(17.);
    peak=max(peak,F.norm());
    vel=vel+(g+F*(1/mf))*dt;tool=tool+vel*dt;
    double t=clamp((az-yaw)*.71-omega*.042,-.34,.34);
    omega+=dt*t/.00095;
    yaw+=omega*dt;
    work+=dt*(F.x*vel.x+F.y*vel.y+F.z*vel.z+t*omega);
    twist=max(twist,abs(t));
   }
   for(int i=0;i<N;i++){
    prev[i]=x[i];
    // Buoyant fraction only for a submerged material point.
    double b=clamp((depth-x[i].z)*170.,0.,1.);
    v[i]=v[i]*(1.-dt*(1.9+7.*b))+g*(dt*(1-.74*b));
    if(shear>0){
     V D=x[i]-paddle;
     double w=1-D.x*D.x/.0021-D.y*D.y/.00079-D.z*D.z/.00053;
     if(w>0){
      V dv=((dp-v[i])*(.16*w)).cap(.06);
      v[i]=v[i]+dv;padJ=padJ+dv*m;
     }
    }
    x[i]=x[i]+v[i]*dt;
    zbase[i]=support(x[i],surfaces)+.0038+.00048*hyd;
    adj[i]=-1;radii[i]=0;
    if(active&&tine[i]<0){
     V q=(x[i]-tool).spin(-yaw);
     if(q.z>-.005&&q.z<.070 && abs(q.x)<.04 &&abs(q.y)<.027) {
      int k=closest(q);V d=q-pin(k);d.z=min(d.z,0.);
      if(d.sq()<.000086){adj[i]=k;radii[i]=rad;}
     }
    }
   }
   // Jaw rotation is constant during the nine sequential projections.
   V contact[N];
   for(int i=0;i<N;i++){
    if(tine[i]>=0)contact[i]=offset[i].spin(yaw);
    else if(adj[i]>=0)contact[i]=pin(adj[i]).spin(yaw);
   }
   V stepJ={};double tau=0;
   neighbours(hyd);
   wet_contacts(hyd);
   double prevNorm=normImp; V inbound={};
   for(auto vi:v)inbound=inbound+vi*(1./N);
   for(int iter=0;iter<iters;iter++){
    elastic<2>(curvature,1.+hyd*.082,.52-.47*hyd);
    relax(packing,1.+hyd*.132,.56,.42-.355*hyd);
    relax(bridges,1.,0.,.30-.165*lubricated);
    if(iter%2==0)wet_friction(iter==iters-1,lubricated);
    if(iter%2==0)relax(patch,1.,.35,0.);
    elastic<1>(strand,1.+hyd*.093,.96);
    for(int i=0;i<N;i++){
     if(tine[i]>=0||adj[i]>=0){
      V d=x[i]-tool,dx;
      if(tine[i]>=0){
       V delta=contact[i]-d;
       // Local elastic jaw pads, force bounded per loaded contact.
       dx=(delta*(.86*mf/(mf+m))).cap(.48*dt*dt/(iters*m));
       rub+=delta.norm()/iters;
      }else{
       V a=d-contact[i];a.z=min(0.,a.z);
       double D=a.norm();
       if(D>=radii[i]||D<1e-9)continue;
       dx=a*((radii[i]-D)*.83/D);
       friction+=min(.001,dx.norm());
      }
      x[i]=x[i]+dx;tool=tool-dx*(m/mf);
      stepJ=stepJ+dx*(m/dt);
      tau+=(d.x*dx.y-d.y*dx.x)*m/dt;
     }
     if(x[i].z<zbase[i]){
      double dz=zbase[i]-x[i].z;

      x[i].z=zbase[i];normImp+=m*dz/dt;
      V slip=x[i]-prev[i];slip.z=0;
      x[i]=x[i]-slip.cap((.63-.36*lubricated)*dz);
     }
    }
   }
   copy(x,x+N,trace+ss*N);
   if(active){
    tool.z=max(tool.z,support(tool,surfaces)+.0003);
    vel=(tool-prevTool)*(1/dt);
    omega=(yaw-angle0)/dt-tau/.00095;
    J=J+stepJ;angleJ+=tau;
    peakF=max(peakF,stepJ.norm()/dt);
    load=clamp(.88*load+.12*stepJ.z/dt,0.,6.);
   }
   // The acoustic impulse belongs to the receiving surface. Only
   // previously unloaded support and incoming momentum excite it.
   double Nnew=(normImp-prevNorm)/dt;
   if(supportN<.06*mass*9.81 && Nnew>.06*mass*9.81 && inbound.z<-.105)
    impulse+=min(Nnew*dt,-mass*(inbound.z+9.81*dt));
   supportN=Nnew;
   V com={};
   for(int i=0;i<N;i++){
    v[i]=((x[i]-prev[i])*(1/dt)).cap(2.8);
    com=com+v[i]*(1./N);
   }
   // Internal viscous dissipation preserves linear momentum.
   const double damp=.13+.32*hyd;
   for(int i=0;i<N;i++) v[i]=v[i]*(1.-damp)+com*damp;
  }
  int hits=0,count=0;double maxGap=0,maxSpeed=0;
  for(int i=0;i<N;i++){
   out[i]=x[i];ids[i]=tine[i];maxSpeed=max(maxSpeed,v[i].norm());
   if(tine[i]>=0){
    count++;maxGap=max(maxGap,((x[i]-tool)-offset[i].spin(yaw)).norm());
    if(i%L==0||none_of(tine+i-i%L,tine+i,[](int j){return j>=0;})) hits++;
   }
  }
  double a[]={tool.x,tool.y,tool.z,vel.x,vel.y,vel.z,yaw,omega,J.x*20,J.y*20,J.z*20,
    peak,work,impulse,double(count),double(hits),maxGap,maxSpeed,normImp*20,
    friction*.4+rub*.02,peakF,angleJ*20,twist,padJ.x*20,padJ.y*20,padJ.z*20,
    double(dry0),double(packing.size()),double(bridges.size()),double(ruptures),mass*1000};
  copy(begin(a),end(a),obs);
 }
};
extern "C" Pack* make_pack(V* x,V* home){return new Pack(x,*home);}
extern "C" void move_pack(Pack* p,double *args,V* surfaces,V *out,int* ids,double* obs,V* trace){p->advance(args,surfaces,out,ids,obs,trace);}
extern "C" void free_pack(Pack *p){delete p;}
// The four solves have disjoint bodies, loads, contacts and output storage.
// Their reaction and acoustic sums are still reduced in serving order.
extern "C" void advance_packs(Pack** pack,double *args,V *surfaces,V *out,int *ids,double *obs,V *trace,int *use){
 int cnt=0;
 for(int i=0;i<4;i++)cnt+=use[i];
 #pragma omp parallel for num_threads(4) if(cnt>1) schedule(static)
 for(int i=0;i<4;i++)if(use[i])
  pack[i]->advance(args+i*16,surfaces,out+i*N,ids+i*N,obs+i*31,trace+i*N*sub);
}
