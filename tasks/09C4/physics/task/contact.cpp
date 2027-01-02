// SI mechanical kernel. Particle positions are world centres. Tank coordinates
// refer to the inside bottom, tilt around +y. A moving open cup has no top.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
using namespace std;
constexpr double g=9.81,dt=1./240,pi=M_PI;
constexpr int K=28, N=16;
struct V{
 double x,y,z;
 V operator+(V b)const{return{x+b.x,y+b.y,z+b.z};}
 V operator-(V b)const{return{x-b.x,y-b.y,z-b.z};}
 V operator*(double w)const{return{x*w,y*w,z*w};}
 double d(V v)const{return x*v.x+y*v.y+z*v.z;}
 double norm()const{return sqrt(d(*this));}
 double rad()const{return sqrt(x*x+y*y);}
 V lim(double b)const{return *this*min(1.,b/(norm()+1e-20));}
};
const V Z={0,0,1};
struct Body{
 V p; double a; V v; double w;
 double R,H,m,floor,tare,temp,hold,cap;
 V goal;double angle;
 V F;double tau,work,load,impact,wet,head,mu,spin,heat;
 double mass[N],solid,disp,liq,press,swash,shear,torqmax,grip;
 // 56 doubles
};
struct Piece {
 V p,v; double tank,k,r,h,m,theta,top,core,set,water,damage,wet,hot,pressure,orig,lot;
 double shade,base,firm,loss,warm,spin,slip,skin;
 double pitch,omega,immersed;
 bool fish()const{return k>=3&&k<=5;}
};
bool bowl(int t){return t>=1&&t<=4;}
// Per substep, before forces and after contact projection. SI, radians.
struct Sample {
 double from,to,z0,vz0,pitch0,omega0,base,surface,sub,drag,
        z,vz,pitch,omega,ladle_a,ladle_w;
};
struct Drop{V p,v; double m,T,src,lot[N];};
struct Frame{
 V p,v;double c,s,w;
 Frame()=default;
 Frame(Body& b):p(b.p),v(b.v),c(cos(b.a)),s(sin(b.a)),w(b.w){}
 V rot(V a)const{return {c*a.x+s*a.z,a.y,-s*a.x+c*a.z};}
 V loc(V a)const{V d=a-p;return {c*d.x-s*d.z,d.y,s*d.x+c*d.z};}
 V vel(V x)const{V d=x-p;return v+V{d.z,0,-d.x}*w;}
};
extern "C" int arity(int i){return (i==0?sizeof(Body):i==1?sizeof(Piece):sizeof(Drop))/8;}
inline double sq(double x){return x*x;}
inline double pos(double x){return max(0.,x);}
inline double sat(double x){return clamp(x,0.,1.);}
inline double area(Body& b){return pi*sq(b.R);}
double liquid(Body& b){double l=0;for(auto q:b.mass)l+=q;return l;}
// kg/m3, loose fill. A tablespoon of flour is 15 cm3 before wetting.
double bulk(int lot){
 return lot==9?.008/.000015:lot==11?460.:lot==12?520.:lot==14?1200.:510.;
}
void measure(Body*b,Piece*q,int n,Drop*d,int nd){
 for(int i=0;i<K;i++){
  Body&u=b[i];u.liq=liquid(u);u.solid=u.disp=0;
  if(i==9||i==12){
   u.solid=u.liq;u.liq=0;
   for(int k=0;k<N;k++)u.disp+=u.mass[k]/bulk(k);
  }
 }
 // Negative origin means a dry aggregate on the wet surface, before absorption.
 for(int i=0;i<nd;i++)if(d[i].m>0 && d[i].src<0){
  b[0].solid+=d[i].m;
  for(int k=0;k<N;k++)b[0].disp+=d[i].lot[k]/bulk(k);
 }
 for(int j=0;j<n;j++){
  Piece& x=q[j];int t=x.tank;if(t<0)continue;
  b[t].solid+=x.m;
  b[t].disp+=x.m/1050.*(bowl(t)?x.immersed:1.);
 }
 for(int i=0;i<K;i++){
  auto&u=b[i];u.m=u.tare+u.solid+u.liq;
  if(u.R<=0)continue;
  u.head=(u.liq/1018.+u.disp)/area(u);
  u.press=(i==9||i==12)?u.solid*g/area(u):1018*g*u.head;
 }
}
// Cut-plane capacity below the lower rim. Integrate circular segments.
double keep(Body&u){
 if(u.a<.001)return area(u)*u.H;
 if(u.a>=pi/2)return 0.;
 double z=0,t=tan(u.a);
 for(int i=0;i<24;i++){
  double x=(i+.5)/12.-1;
  z+=sqrt(1.-x*x)*pos(u.H-u.R*(1-x)*t);
 }
 return z*sq(u.R)/6.;
}
void mix(Body&u,const double* mass,double T,double m){
 u.temp=(u.temp*u.liq+T*m)/max(1e-15,u.liq+m);
 for(int i=0;i<N;i++)u.mass[i]+=mass[i];
 u.liq+=m;
}
void flux(Body&from,Body*to,Drop*d,double rate){
 if(from.liq<1e-11)return;
 double dm=min(from.liq,pos(rate)*dt);
 if(dm<1e-12)return;
 double lot[N];
 for(int i=0;i<N;i++){
  lot[i]=from.mass[i]*(dm/from.liq);from.mass[i]-=lot[i];
 }
 from.liq-=dm;
 if(to)mix(*to,lot,from.temp,dm);
 else{d->m=dm;d->T=from.temp;memcpy(d->lot,lot,sizeof lot);}
}
// Discrete avalanches at the downhill arc, with a friction angle and finite travel
// time. Each parcel has one dry lot. No fluid head or jet velocity in this path.
void sift(Body&u,int src,Drop*d,int nd,double*e){
 if(!u.hold||u.solid<1e-12)return;
 double repose=src==9?.61:.56;
 double slope=u.a-repose-atan2(pos(u.H-u.head),u.R);
 if(slope<=0)return;
 double rate=(src==9?.035:.0057)*sat(sqrt(slope/.49));
 double share=min(1.,rate*dt/u.solid);
 Frame f(u);
 int l=0;
 for(int k:{9,11,12,14,15}){
  if(u.mass[k]<=0)continue;
  double mass=u.mass[k]*share;
  int count=src==9?14:4;
  for(int j=0;j<count;j++){
   while(l<nd&&d[l].m>0)l++;
   if(l>=nd)return;
   auto&h=d[l++];h={};h.src=src;h.T=u.temp;
   h.lot[k]=h.m=mass/count;
   double ph=12347*u.a+6.254*k+11.23*j;
   double beta=(src==9?.57:.43)*sin(ph*1.33)*cos(ph*.232);
   h.p=u.p+f.rot({u.R*cos(beta),u.R*sin(beta),u.H});
   h.v=f.vel(h.p)+V{.074+.097*cos(ph),.123*sin(ph*.79),-.085-.113*sqrt(slope)-.069*sin(ph)};
   e[9]+=h.m;
  }
  u.mass[k]-=mass;u.solid-=mass;
 }
}
int hit(V p,Body*b,double r=0){
 for(int i=0;i<5;i++){
  V x=p-b[i].p;
  if(x.rad()<=b[i].R+.0005 && x.z<=max(b[i].head,b[i].H)+r && x.z>-.01)return i;
 }
 return -1;
}
void drive(Body&u){
 V old=u.v;double I=u.m*(.0015+sq(u.R)*.44+sq(u.H)*.2);
 V a=(u.goal-u.p)*1225.-u.v*68.;
 V f=((a+Z*g)*u.m).lim(u.cap);
 double t=clamp(I*(1369*(u.angle-u.a)-70*u.w),-u.torqmax,u.torqmax);
 if(!u.hold){f={};t=0;}
 u.F=f;u.tau=t;u.v=u.v+(f*(1./u.m)-Z*g)*dt;
 u.w+=(t/I)*dt;
 u.p=u.p+u.v*dt;u.a+=u.w*dt;
 u.work+=dt*(abs(f.d(u.v))+abs(t*u.w));
 if(u.p.z<=u.floor+.0000001){
  u.impact+=u.m*pos(-u.v.z-g*dt);
  u.p.z=u.floor;u.v.z=0;
  if(!u.hold)u.v=u.v*max(0.,1-.6*g*dt/(u.v.rad()+1e-10));
 }
 u.load+=pos(u.m*(g+(u.v.z-old.z)/dt)-f.z)/12.;
 u.swash=clamp(.985*u.swash-.016*(u.v.x-old.x),-.006,.006);
}
// Vessel membership only selects the frame. It must not disable contact
// across the scoop. Use both tilted ellipsoid support functions on the common
// normal. This conservative separation also works above the open lip.
void rimContacts(const Frame& lad,Piece*q,const int* inside,int ni,const int* outside,int no,double*e){
 for(int i=0;i<ni;i++){
  Piece &x=q[inside[i]];
  for(int k=0;k<no;k++){
   Piece &y=q[outside[k]];V delta=x.p-y.p;
   double rr=max(x.r,x.h)+max(y.r,y.h)+.00012;
   if(delta.d(delta)>=rr*rr)continue;
   double len=delta.norm();
   V normal=len>1.e-12?delta*(1./len):Z;
   double ca=lad.s*normal.x+lad.c*normal.z;
   double rx=sqrt(sq(x.r)+(sq(x.h)-sq(x.r))*sq(ca));
   double ry=sqrt(sq(y.r)+(sq(y.h)-sq(y.r))*sq(normal.z));
   double pen=rx+ry+.00012-len;
   if(pen<=0)continue;
   double inverse=1/(x.m+y.m);
   x.p=x.p+normal*(pen*y.m*inverse);y.p=y.p-normal*(pen*x.m*inverse);
   double impulse=pen*x.m*y.m*inverse/dt;
   double pressure=impulse/(12*dt*pi*sq(min(x.r,y.r)));
   x.pressure+=pressure;y.pressure+=pressure;
   e[11]+=impulse;e[12]+=1;e[13]=max(e[13],pen);
  }
 }
}
// Support the entire edible surface in the ladle frame. Its inside is
// convex up to the rolled lip. Keeping the mesh vertices in that bore also
// keeps every edge and triangle in it. Distances below are in metres.
struct Section { double x,y,z,fold; };
struct CupProfile {
 vector<V> points;
 double angle=0,outer=0,below=0,tilt=1e6,up=0,down=0;
 V foot={};
 // Deformation depends only on the heat/material state at the start
 // of advance(). Yaw and pitch still follow every mechanical substep.
 vector<V> local;
 void deform(const Piece& x,const Section *start,const Section *end){
  if(!local.empty())return;
  local.reserve(end-start);
  double scale=1.-.33*x.loss/x.orig-.06*x.damage;
  for(auto v=start;v!=end;++v){
   // Same shrinkage, curling, seam opening and yaw as Anatomy.snapshot.
   double y=v->y*x.r*scale, a=v->x*x.r*scale+(x.k==6?.23*x.damage*y:0.);
   double z=v->z*x.h*scale;
   if(x.k>=3&&x.k<=5)z*=1-.048*x.set*v->fold;
   if(x.k==1)z+=x.h*x.set*(.18*sin(v->x*4)+.14*v->fold);
   local.push_back({a,y,z});
   outer=max(outer,sq(a)+sq(y));below=max(below,-z);
  }
  outer=sqrt(outer);
 }
 void update(const Piece& x,const Section *start,const Section *end){
  if(!points.empty() && x.theta==angle)return;
  deform(x,start,end);
  angle=x.theta;points.clear();points.reserve(local.size());
  double c=cos(angle),s=sin(angle);
  for(auto v:local)points.push_back({v.x*c-v.y*s,v.x*s+v.y*c,v.z});
 }
 // At a bowl only the two support heights and the low point are
 // queried. Project the same vertices directly, in original tie order.
 double bowlYaw=1e6;
 void bowlBounds(const Piece& x,const Section *start,const Section *end){
  if(x.theta==bowlYaw && abs(x.pitch-tilt)<1.e-9)return;
  deform(x,start,end);
  bowlYaw=x.theta;tilt=x.pitch;up=down=0;
  double c=cos(tilt),s=sin(tilt),cy=cos(bowlYaw),sy=sin(bowlYaw);
  // Project every vertex. Reduce height separately from the contact point
  // so SIMD lanes do not race over the first minimum on a flat cut face.
  constexpr int block=128;
  int count=int(local.size()),winner=-1;
  for(int first=0;first<count;first+=block){
   int last=min(first+block,count);
   double high=0,low=0;
   #pragma omp simd reduction(max:high,low)
   for(int k=first;k<last;k++){
    auto v=local[k];
    double a=v.x*cy-v.y*sy,z=c*v.z-s*a;
    high=max(high,z);low=max(low,-z);
   }
   up=max(up,high);
   if(low>down){down=low;winner=first;}
  }
  if(winner>=0){
   for(int k=winner;k<min(winner+block,count);k++){
    auto v=local[k];
    double a=v.x*cy-v.y*sy,z=c*v.z-s*a;
    if(-z==down){foot={c*a+s*v.z,v.x*sy+v.y*cy,z};break;}
   }
  }
 }
 void support(Body& u,Piece& x,const Frame& f,double *impulse)const{
  V p=f.loc(x.p);
  // 64-sided rolled lip (centre R+.45*3mm, section radius .54*3mm)
  // and the 96-sided inner lathe. Include a 50 micron contact skin.
  constexpr double skin=.00005;
  const double bore=(u.R-.00027)*cos(pi/64)-skin;
  double rad=p.rad(),dr=0,dz=pos(below+skin-p.z);
  if(rad+outer>bore && rad>1.e-10){
   double nx=p.x/rad, ny=p.y/rad;
   // Intersect the ray of centre motion with the allowed disk for each
   // material point. The most restrictive point sets the radial impulse.
   double limit=rad;
   for(auto v:points){
    double along=nx*v.x+ny*v.y,tangent=nx*v.y-ny*v.x;
    if(sq(limit+along)+sq(tangent)>sq(bore))
     limit=min(limit,sqrt(pos(sq(bore)-sq(tangent)))-along);
   }
   dr=rad-limit;p.x-=dr*nx;p.y-=dr*ny;
  }
  if(p.z-below<.005+skin && rad-dr+outer>.88*u.R*cos(pi/96)){
   for(auto v:points){
    if(p.z+v.z+dz>=.005+skin)continue;
    double rho=(p+v).rad()/cos(pi/96);
    double floor=max(.001*(rho/u.R-.88)/.09,.001+.004*(rho/u.R-.97)/.03);
    dz=max(dz,floor+skin-p.z-v.z);
   }
  }
  if(dr>0||dz>0){
   p.z+=dz;x.p=u.p+f.rot(p);
   impulse[0]+=x.m*dr/dt;impulse[1]+=x.m*dz/dt;
   x.pressure+=x.m*sqrt(dr*dr+dz*dz)/(12*sq(dt)*pi*sq(x.r));
  }
 }
 bool clear(const Body& u,double height)const{
  // The orientation is continuous across detachment. The tilted trailing
  // edge, measured in the cup frame, must clear the full rolled lip.
  return height-u.H-.00142-.00005>below;
 }
};
// Interpolate the polar mesh used by Gallery. The 20 Hz capillary and wave
// offsets ride on the current 240 Hz liquid volume and displacement.
double waveOffset(const Body& u,int t,V p,const double *relief){
 V d=p-u.p;
 double r=clamp((d.rad()/(u.R-.0002)-.0002)*95/.9988,0.,95.);
 double a=atan2(d.y,d.x)*126/pi;if(a<0)a+=252;
 int i=min(94,int(r)),j=int(a)%252,k=(j+1)%252;
 const double *z=relief+((t-1)*96+i)*252;
 double f=r-i,g=a-floor(a);
 return (1-f)*((1-g)*z[j]+g*z[k])+f*((1-g)*z[252+j]+g*z[252+k]);
}
double broth(const Body& u,int t,V p,const double *relief){
 if(u.liq<1.e-7)return u.p.z;
 return u.p.z+clamp(u.head+waveOffset(u,t,p,relief),0.,u.H);
}
// Thin floating leaves respond within a few substeps. A one-step lag in
// displaced volume feeds energy back into their common vertical motion.
// Solve A*h = V_liquid + sum(V_i * immersion_i(h)) at current positions.
// Keep the previous immersions intact for the swept entry drag below.
void floatingHead(Body& u,int t,Piece*q,int n,CupProfile*profile,
                  const Section*mesh,const int*start,const double*relief){
 if(u.liq<1.e-7)return;
 struct Slice{double base,height,wave,volume;};
 Slice slices[512];int count=0;
 for(int i=0;i<n;i++)if(q[i].tank==t){
  auto&x=q[i];auto&shape=profile[i];
  shape.bowlBounds(x,mesh+start[i],mesh+start[i+1]);
  slices[count++]={x.p.z-shape.down,shape.down+shape.up,
                   waveOffset(u,t,x.p+shape.foot,relief),x.m/1050.};
 }
 double water=u.liq/1018.,A=area(u);
 double lo=water/A,hi=(water+u.solid/1050.)/A;
 while(hi-lo>1.e-12){
  double h=(lo+hi)*.5,volume=water;
  for(int i=0;i<count;i++){
   auto&s=slices[i];
   double surface=u.p.z+clamp(h+s.wave,0.,u.H);
   volume+=s.volume*sat((surface-s.base)/s.height);
  }
  if(volume>A*h)lo=h;else hi=h;
 }
 u.head=(lo+hi)*.5;
 u.disp=A*u.head-water;
 u.press=1018*g*u.head;
}
// In air there is no applied torque. Wet rotation loses angular momentum
// to the broth, with a weak righting moment from the immersed broad face.
void rotateFree(Piece& x,double sub,bool supported){
 if(x.omega==0 && x.pitch==0)return;
 double wet=sat(sub);
 x.omega-=dt*23.*wet*(1-wet)*sin(2*x.pitch);
 x.omega*=exp(-dt*(13.*wet+(supported?19.:0.)));
 x.pitch+=x.omega*dt;
}
extern "C" void advance(Body*b,Piece*q,int n,Drop*d,int nd,double *e,int settling,
                        const Section *mesh,const int *start,double *contact,
                        const double *relief,Sample *trace){
 CupProfile profile[512];
 memset(contact,0,2*n*sizeof(double));
 memset(e,0,16*sizeof(double));
 for(int i=0;i<K;i++){auto&u=b[i];u.load=u.impact=u.shear=0;}
 for(int i=0;i<n;i++)q[i].pressure=0;
 V prev[512];double last[512];
 auto&P=b[0];auto&L=b[5];auto&S=b[16];auto&knife=b[18];
 for(int j=0;j<12;j++){
  measure(b,q,n,d,nd);
  // Only drive changes a vessel pose or velocity in this substep.
  Frame frames[K];
  for(int i=0;i<K;i++){
   auto&u=b[i];
   if(i==17)u.floor=(u.p-P.p).rad()<.035?P.p.z+P.H:.916;
   if(i==5)u.floor=(u.p-P.p).rad()<.060?P.p.z+abs(sin(u.a))*u.R+.001:.919;
   drive(u);
   frames[i]=Frame(u);
  }
  bool stirring=(S.p-P.p).rad()<P.R-.012 && S.p.z<P.p.z+P.H;
  if(stirring){
   V a=S.p-P.p;
   double drag=(S.v-P.v).rad()*(.36+P.mu*18);
   P.spin+=sat(.025+P.mu)*((a.x*S.v.y-a.y*S.v.x)/(sq(a.rad())+.0005)-P.spin);
   S.shear+=drag/12; e[2]+=drag*S.v.rad()*dt;
   S.wet=min(1.,S.wet+dt*4);
  }
  P.spin*=exp(-dt*(.55+14*P.mu));
  const Frame& fl=frames[5];
  V lip=L.p+fl.rot({L.R,0,L.H});
  V a=lip-P.p;
  bool near=(L.p-P.p).rad()<P.R && L.p.z-P.p.z<P.H+L.R;
  // Free-surface rise due to the immersed ladle including the captured phase.
  double fraction=near?sat((P.head-L.p.z+P.p.z+L.R*sin(L.a))/L.H):0.;
  double rise=fraction*(L.liq/1018.+L.disp+.000012)/area(P);
  double depth=P.head+rise-a.z;
  if(near && L.w<0)depth+=fraction*min(.008,sq(L.v.x-L.w*L.R)/(2*g));
  if(near && depth>0){
   // submerged mouth, pressure difference and displaced volume
   double unmet=area(L)*min(L.H,pos(P.head+rise-(L.p.z-P.p.z)+L.R*sin(L.a)))-L.disp-L.liq/1018.;
   unmet=min(unmet,area(L)*L.H-L.disp*.92-L.liq/1018.);
   double rate=1018*.53*area(L)*sqrt(2*g*depth)/(1+12*P.mu);
   if(unmet>0)flux(P,&L,nullptr,min(rate,unmet*1018./dt));
   else flux(L,&P,nullptr,min(rate,-unmet*1018./dt));
   L.mu=P.mu;L.wet=1;
  }
  for(int i=5;i<=15;i++){
   if(i==9||i==12){sift(b[i],i,d,nd,e);continue;}
   Body& u=b[i];if(u.liq<1e-10||(!u.hold && u.a<.001))continue;
   if(i==5 && near && depth>0)continue;
   double vol=keep(u);
   double excess=u.liq-pos(vol-u.disp*.92)*1018;
   if(i==5 && u.a<.004 && !near && excess<.0015)continue;
   if(excess<=1.e-10)continue;
   double head=min(.085,excess/1018./area(u)+.015*pos(u.a-1.4));
   double rate=1018*(i==5?.93:.53)*u.R*1.35*sqrt(2*g*head)*head/(1+9*u.mu);
   if(u.a>1.63)rate=max(rate,excess*14);
   rate=min(rate,excess/dt);
   if(i==5 && near){
    rate=max(rate,excess*12);
    if(a.z<P.head+rise+.004){flux(u,&P,nullptr,rate);continue;}
   }
   for(int l=0;l<nd;l++)if(d[l].m<=0){
    Drop&h=d[l];const Frame& f=frames[i];
    h.p=u.p+f.rot({u.R,0,u.H});h.v=f.vel(h.p)*.18+V{min(.16,sqrt(g*head)*.35),.003*sin(13*u.a),-.15};
    if(i==13||i==15)h.v.z-=.75*sqrt(2*g*head);
    h.src=i;flux(u,nullptr,&h,rate);break;
   }
  }
  for(int l=0;l<nd;l++)if(d[l].m>0){
   Drop&h=d[l];
   if(h.src<0){
    // Wet clusters advect with the pot. The liquid takes up their mass and heat.
    V rel=h.p-P.p; h.v=P.v+V{-rel.y,rel.x,0}*P.spin;
    h.p=h.p+h.v*dt;
    double floor=P.p.z+P.head;
    h.p.z+=clamp(floor-h.p.z,-.004*dt,.10*dt);
    double a=sat(dt*((h.src==-9?.87:2.4)+4*abs(P.spin)+S.shear*8));
    if(h.m<1.e-10)a=1;
    double uptake[N];
    for(int k=0;k<N;k++){uptake[k]=h.lot[k]*a;h.lot[k]-=uptake[k];}
    mix(P,uptake,h.T,h.m*a);h.m*=1-a;
    double heat=(P.temp-h.T)*dt*3;
    h.T+=heat;P.temp-=heat*h.m/max(.001,P.liq);
    continue;
   }
   if(h.src==9||h.src==12){
    h.v=h.v*(1.-dt*(h.src==9?3.4:1.65));h.v.z-=g*dt;h.p=h.p+h.v*dt;
    double top=P.p.z+P.head;
    if(h.p.z<top+.026 && (h.p-P.p).rad()<P.R){
     for(int k=0;k<n;k++)if(q[k].tank==0){
      V v=h.p-q[k].p;
      if(v.rad()<q[k].r)top=max(top,q[k].p.z+q[k].h*sqrt(pos(1-sq(v.rad()/q[k].r))));
     }
     if(h.p.z<=top){
      e[10]+=h.m*abs(h.v.z);P.impact+=h.m*abs(h.v.z);
      h.src=-h.src;h.v={};h.p.z=top;
     }
    }
    if(h.p.z<.915){e[7]+=h.m;h.m=0;}
    continue;
   }
   h.v.z-=g*dt;h.p=h.p+h.v*dt;
   int t=hit(h.p,b);
   if(t>=0 && h.p.z<=b[t].p.z+b[t].head+.001){
    auto&u=b[t];mix(u,h.lot,h.T,h.m);
    u.impact+=h.m*abs(h.v.z);
    u.swash+=clamp(h.m*h.v.z*.036,-.003,.003);
    e[14]+=h.m*h.p.x;e[15]+=h.m*h.p.y;
    e[0]+=h.m;e[1]+=h.m*sq(h.v.z)*.5;h.m=0;
   }else if(h.p.z<.915){e[7]+=h.m;h.m=0;}
  }
  // Use the coupled solve for each bowl containing the high-buoyancy
  // garnish. Every immersed piece in that bowl contributes separately.
  bool coupled[5]={};
  for(int i=0;i<n;i++)if(q[i].k==9 && bowl(q[i].tank))coupled[int(q[i].tank)]=true;
  for(int t=1;t<=4;t++)if(coupled[t])floatingHead(b[t],t,q,n,profile,mesh,start,relief);
  for(int i=0;i<n;i++){
   auto&x=q[i];V &p=x.p;int t=x.tank;
   prev[i]=p;last[i]=x.v.z;
   Sample &row=trace[j*n+i];
   row={x.tank,x.tank,p.z,x.v.z,x.pitch,x.omega,0,0,0,0,0,0,0,0,L.a,L.w};
   if(t>=6 && !settling && !b[t].hold && x.slip<1.e-5) continue;
   // The mouth only identifies a candidate receiver. It cannot absorb
   // momentum, displace liquid or register a load. Also allow a dry landing
   // on ceramic or another chunk above the liquid.
   int receiver=t;
   if(t<0)for(int k=1;k<=4;k++)if((p-b[k].p).rad()<=b[k].R){receiver=k;break;}
   if(bowl(receiver)){
    auto&u=b[receiver];auto&shape=profile[i];
    shape.bowlBounds(x,mesh+start[i],mesh+start[i+1]);
    row.base=p.z-shape.down;
    row.surface=broth(u,receiver,p+shape.foot,relief);
    row.sub=u.liq>=1.e-7?sat((row.surface-row.base)/(shape.down+shape.up)):0.;
    if(t<0){
     bool touch=row.sub>0||row.base<=u.p.z;
     for(int h=0;h<n&&!touch;h++)if(q[h].tank==receiver){
      auto&y=q[h];V diff=p-y.p;
      touch=sq(diff.rad()/(x.r+y.r))+sq(diff.z/(x.h+y.h))<=1.;
     }
     if(touch)x.tank=t=receiver;
    }
   }
   if(t>=0){
    auto&u=b[t];const Frame& f=frames[t];V d=f.loc(p);V v=f.vel(p);
    bool soup=t<6 && u.liq>.010;
    double sub=bowl(t)?row.sub:(soup?sat(.5+(u.head-d.z)/(2*x.h)):0);
    double buoy=x.k==9?3.0:x.k==2?.964:(x.k>=3?1.13:1.03);
    if(t==0&&near&&d.z<P.head+.02){
     V z=fl.loc(p);
     if(z.rad()<L.R-.15*x.r && z.z>L.H-.005 && z.z<L.H+.027){
      double stream=pos(depth)*8.;
      v=v+fl.rot({-z.x*3,-z.y*3,-min(.25,stream)});
     }
    }
    double drag=(!soup||sub<.05)?(u.a>.24?9.:5.):(12+u.mu*160);
    if(t==0){
     v=v+V{-d.y,d.x,0}*(u.spin*(.2+.8*sub));
     // Rotating liquid's radial pressure gradient acts on displaced volume
     x.v=x.v-V{d.x,d.y,0}*(sq(u.spin)*sub*buoy*dt);
     if(near){
      // volume drawn off along the lifting/dipping path induces return flow
      double zeta=sat((P.head+.025-a.z)/.025);
      double inflow=pos(-L.v.z)+pos(L.v.z)+L.R*abs(L.w);
      V to=(lip-p);to.z=0;
      v=v+to.lim(.08)*(zeta*sub*inflow*10.);
     }
     if(stirring && d.z+x.h>S.p.z-P.p.z){
      V dd=p-S.p; dd.z=0;double dist=dd.rad()+1e-10;
      double push=pos(x.r+.014-dist);
      if(push>0){
       V imp=dd*(min(.48,push*110)/dist);v=v+imp*2;
       x.v=x.v+imp*.45;x.pressure+=push*9200;
       S.shear+=x.m*imp.norm()/dt/12;e[2]+=x.m*imp.norm()*S.v.norm();
      }
     }
    }
    if(bowl(t)){
     // Distribute the old entry attenuation (0.67 at full immersion) over
     // the swept wet fraction. No velocity kick or background drag in air.
     double lambda=(12+u.mu*160)*sub*dt-log(.67)*pos(sub-x.immersed);
     V dv=(v-x.v)*(-expm1(-lambda));
     row.drag=x.m*dv.norm();x.v=x.v+dv;
     u.impact+=x.m*pos(dv.z);e[3]+=row.drag;
     x.immersed=sub;
     rotateFree(x,sub,row.base<=u.p.z+.0002);
    }else{
     x.v=x.v+(v-x.v)*sat(drag*dt);
     if(t==0)rotateFree(x,sub,d.z<=x.h+.0002);
     else{x.pitch=u.a;x.omega=u.w;}
    }
    x.v.z+=g*dt*(sub*buoy-1.);
    x.wet=max(x.wet*.99996,sub);
    x.spin=x.spin*.90+.1*u.spin*sub;
    // gravity along an exposed tipping wall, with static friction at the floor
    if(u.a<.15 && (bowl(t)?row.base<=u.p.z+.0002:d.z<=x.h+.0002) && sub<.5){
     V rel=x.v-v;rel.z=0;
     x.v=x.v-rel.lim(.36*g*dt);
    }
    if(t>=20&&t<=23 && abs(p.x-knife.p.x)<.007 && abs(p.y-knife.p.y)<.023 && abs(p.z-knife.p.z)<.006){
     V drag=knife.v-x.v;
     x.v=x.v+drag.lim(.14);
     knife.shear+=drag.norm()*x.m/dt/12;e[2]+=drag.norm()*x.m*.1;
    }
   }else{
    rotateFree(x,0,false);
    x.v.z-=g*dt;
    int k=hit(p,b,x.h);
    if(k==0){x.tank=k;b[k].impact+=x.m*abs(x.v.z)*.33;e[3]+=x.m*x.v.norm();x.v=x.v*.67;}
   }
   p=p+x.v*dt;
   x.theta+=dt*x.spin;
   if(bowl(receiver)){
    auto&shape=profile[i];
    shape.bowlBounds(x,mesh+start[i],mesh+start[i+1]);
    if(x.tank<0 && p.z-shape.down<=b[receiver].p.z)x.tank=receiver;
   }
   if(x.tank==0&&near){
    V y=fl.loc(p);
    if(y.rad()<L.R-.18*x.r && y.z>=L.H-.012 && y.z<L.H+.0004 && fl.loc(prev[i]).z>=y.z-.0001){
     x.tank=5;x.pitch=L.a;x.omega=L.w;e[4]+=x.m;
    }
   }
  }
  // Unilateral contacts in material coordinates. Projected normal impulses.
  bool bridge=L.solid>0 || near;
  // Ownership stays fixed through the projection iterations. Preserve
  // the exact ascending order of all pairs sharing a container.
  int count[K]={},members[K][512],after[512],outside[512],no=0;
  for(int i=0;i<n;++i)if(q[i].tank>=0){
   int t=int(q[i].tank);
   members[t][count[t]++]=i;
   after[i]=count[t];
   if(t<5)outside[no++]=i;
  }
  for(int it=0;it<(near?9:4);it++){
   for(int i=0;i<n;i++){
    auto&x=q[i];int t=x.tank;
    if(t<0 || (t>=6 && !settling && !b[t].hold && x.slip<1.e-5))continue;
    auto&u=b[t];const Frame& f=frames[t];
    for(int k=after[i];k<count[t];k++){
     auto&y=q[members[t][k]];
     V v=x.p-y.p;double r=x.r+y.r,ht=x.h+y.h;
     if(abs(v.z)>max(r,ht)||abs(v.x)>max(r,ht)||abs(v.y)>r)continue;
     V w={f.c*v.x-f.s*v.z,v.y,f.s*v.x+f.c*v.z};
     double l=(w.x*w.x+w.y*w.y)/sq(r)+sq(w.z/ht);
     if(l>=1.0||l<1e-12)continue;
     V diff=v*(1./sqrt(l)-1);
     double ratio=x.m/(x.m+y.m);
     x.p=x.p+diff*(1-ratio);y.p=y.p-diff*ratio;
     double stress=diff.norm()/dt/dt*ratio*y.m/(pi*sq(min(x.r,y.r)))/12;
     x.pressure+=stress;y.pressure+=stress;
    }
    if(t==0&&near){
     V z=fl.loc(x.p);double r=z.rad()+1e-10;
     if(z.z<L.H-.003 && z.z>-x.h && r<L.R+x.r){
      if(z.z<x.h*.5 && r<L.R+.2*x.r && L.p.z>P.p.z+x.h*2)
       x.p=x.p+fl.rot({0,0,-x.h-z.z});
      else x.p=x.p+fl.rot({z.x/r,z.y/r,0})*min(.003,L.R+x.r-r);
     }
    }
    if(t==5)continue;
    V z=f.loc(x.p);double rad=z.rad()+1e-12;
    if(z.z<u.H+x.h*.6 || t<5){
     double pen=rad+x.r-u.R;
     if(pen>0){
      z.x-=z.x*pen/rad;z.y-=z.y*pen/rad;
      x.pressure+=pen*x.m/(12*sq(dt)*pi*sq(x.r));
     }
     double bottom=bowl(t)?profile[i].down:x.h;
     if(z.z<bottom){
      x.pressure+=(bottom-z.z)*x.m/(12*sq(dt)*pi*sq(x.r));z.z=bottom;
     }
     x.p=u.p+f.rot(z);
    }
   }
   if(bridge)rimContacts(fl,q,members[5],count[5],outside,no,e);
   // Finish each contact iteration with the steel boundary. Cross-vessel
   // impulses cannot push a loaded corner back through the wall.
   if(bridge)for(int k=0;k<count[5];++k){
    int i=members[5][k];
    profile[i].update(q[i],mesh+start[i],mesh+start[i+1]);
    profile[i].support(L,q[i],fl,contact+2*i);
   }
  }
  for(int i=0;i<n;i++){
   Piece&x=q[i];int t=x.tank;
   if(t<0){
    if(x.p.z<.916+x.h){x.p.z=.916+x.h;x.v={};e[8]+=x.m;}
    continue;
   }
   Body&u=b[t];const Frame& f=frames[t];
   V z=f.loc(x.p);
   V v=(x.p-prev[i])*(1./dt);
   V wall=f.vel(x.p);
   x.v=bowl(t)?v:wall+(v-wall).lim(t>=5?.38:1.3);
   bool out=t==5 ? (near||u.a>.65)&&profile[i].clear(u,z.z) :
                   t>5&&u.a>.65&&z.z>u.H+x.h*.59;
   if(out){
    if(t==5&&near){x.tank=0;e[5]+=x.m;}
    else{
     x.tank=-1;
     // Fish inherit the tipping dish's rotation too. Other prep lots
     // retain their r78 orientation convention outside the serving pass.
     if(t!=5&&!x.fish())x.pitch=x.omega=0;
     x.v=V{clamp(x.v.x,-.12,.16),clamp(x.v.y,-.065,.065),min(-.04,x.v.z)};
    }
   }
   if(t<5&&last[i]<-.2&&x.v.z-last[i]>.12+trace[j*n+i].drag/x.m){
    double collision=x.m*(x.v.z-last[i])-trace[j*n+i].drag;
    u.impact+=collision;e[3]+=collision;
   }
   x.slip=(x.v-wall).norm();
   if(t>=6 && !u.hold && x.slip<1.e-5)x.v={};
  }
  for(int i=0;i<n;++i){
   auto &x=q[i];auto &row=trace[j*n+i];
   row.to=x.tank;row.z=x.p.z;row.vz=x.v.z;row.pitch=x.pitch;row.omega=x.omega;
  }
  if(b[17].floor>P.p.z && b[17].p.z<=b[17].floor+1e-6)P.load+=b[17].load/12;
  if(stirring)P.load+=S.shear*.1/12;
  if(near)P.load+=min(L.H,pos(depth))*area(L)*g*1018/12;
 }
 measure(b,q,n,d,nd);
 for(int i=0;i<K;i++)b[i].load+=b[i].impact/.05;
}

// Perspective-correct visible surface registration at RGB pixel centres (4i+2,4j+2).
// Vertex channels xyz linear RGB degC region_id, triangles from the live USD stage.
extern "C" void raster(float* p,int* idx,int count,double* cam,float*out){
 V eye={cam[0],cam[1],cam[2]},right={cam[3],cam[4],cam[5]},up={cam[6],cam[7],cam[8]},fw={cam[9],cam[10],cam[11]};
 for(int k=0;k<count;k++){
  V z[3];float *v[3];bool behind=false;
  for(int i=0;i<3;i++){
   v[i]=p+idx[k*3+i]*8;
   V a=V{v[i][0],v[i][1],v[i][2]}-eye;
   double t=fw.d(a);
   if(t<.008){behind=true;break;}
   z[i]={(576.-2.5+cam[12]*a.d(right)/t)*.25,(324.-2.5-cam[12]*a.d(up)/t)*.25,1./t};
  }
  if(behind)continue;
  auto a=z[0],b=z[1],c=z[2];
  int x1=max(0,(int)ceil(min({a.x,b.x,c.x}))),x2=min(287,(int)floor(max({a.x,b.x,c.x})));
  int y1=max(0,(int)ceil(min({a.y,b.y,c.y}))),y2=min(161,(int)floor(max({a.y,b.y,c.y})));
  if(x1>x2||y1>y2)continue;
  double den=(b.y-c.y)*(a.x-c.x)+(c.x-b.x)*(a.y-c.y);
  if(abs(den)<1.e-11)continue;
  for(int j=y1;j<=y2;j++)for(int i=x1;i<=x2;i++){
   double x=((b.y-c.y)*(i-c.x)+(c.x-b.x)*(j-c.y))/den;
   double y=((c.y-a.y)*(i-c.x)+(a.x-c.x)*(j-c.y))/den;
   double w=1.-x-y;if(min({x,y,w})<-.00001)continue;
   float* dst=out+3*(288*j+i);double depth=1/(x*a.z+y*b.z+w*c.z);
   if(dst[0]!=0 && dst[0]<depth)continue;
   dst[0]=depth;dst[1]=(x*a.z*v[0][6]+y*b.z*v[1][6]+w*c.z*v[2][6])*depth;
   dst[2]=v[(x>y&&x>w)?0:(y>w?1:2)][7];
  }
 }
}
