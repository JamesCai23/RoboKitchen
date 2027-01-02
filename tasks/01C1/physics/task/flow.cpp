// Reduced-coordinate multibody and moving-boundary particle solver. SI, Celsius.
#include <cmath>
#include <algorithm>
#include <vector>
#include <cstring>
#include <thread>
#include <array>
using namespace std;
struct V{
 double x,y,z;
 V operator+(V a)const{return {x+a.x,y+a.y,z+a.z};}
 V operator-(V a)const{return {x-a.x,y-a.y,z-a.z};}
 V operator*(double s)const{return {x*s,y*s,z*s};}
 void operator+=(V a){*this=*this+a;}
 double dot(V a)const{return x*a.x+y*a.y+z*a.z;}
 double len()const{return sqrt(dot(*this));}
};
V lim(V v,double l){return v*(l/max(l,v.len()));}
double sat(double v){return clamp(v,0.,1.);}
double sq(double x){return x*x;}
const double dt=1./240, g=9.81;
struct Body{
 V x,v;double a,w,m,inertia,bottom;
 V reaction;double torque;
 V F;double T,work,jn,jt;
 // 22
 V rot(V u)const{double c=cos(a),s=sin(a);return {u.x*c+u.z*s,u.y,u.z*c-u.x*s};}
 V world(V u)const{return x+rot(u);}
 V local(V p)const{V u=p-x;double c=cos(a),s=sin(a);return {u.x*c-u.z*s,u.y,u.z*c+u.x*s};}
 V vel(V p)const{return v+V{w*(p.z-x.z),0,-w*(p.x-x.x)};}
 void load(V p,V j){reaction+=j; torque+=j.x*(p.z-x.z)-j.z*(p.x-x.x);}
};
struct Cmd{V target;double angle,enabled,maxN,maxT;};
struct Part{
 V x,v; double t,m,r,kind,in,set,yolk,dairy,fat,shear,vap,brown,age,fold;
 // 20
};
struct Aux{V old,local;double h,q,dye,cream,oil;};
static_assert(sizeof(Part)==160&&sizeof(Body)==176);
struct Bond {int other;double length;};
struct Links{int n;Bond b[13];};
// One persistent record per parcel. A domain marks the material that gelled
// around one nucleus. Connectivity itself is given ONLY by the live bonds.
struct Gel{double soft,firm,domain,damage;V reference;};
static_assert(sizeof(Gel)==7*sizeof(double));
struct XY{double x,y;};
struct Sample{float x,y,z,nx,ny,nz,jn,jt;};
struct Face{double distance;V normal;};
// Distance to the extrusion of the actual loaf outline. Average over
// sub-mm pores, preserving the long undulation of the top crust.
struct Slice{
 const XY *edge;int count;
 Face nearest(V q)const{
  double side=-.01;
  V outward{};
  if(abs(q.x)>.047||abs(q.y)>.049){
   bool inside=false;double best=1;
   for(int i=0,j=count-1;i<count;j=i++){
    XY a=edge[j],d=edge[i];
    V e{d.x-a.x,d.y-a.y,0},u{q.x-a.x,q.y-a.y,0};
    if((a.y>q.y)!=(d.y>q.y) && u.x<e.x*u.y/e.y)inside=!inside;
    V v=u-e*sat(u.dot(e)/e.dot(e));double dd=v.dot(v);
    if(dd<best){best=dd;outward=dd<1e-20?V{e.y,-e.x,0}*(1/e.len()):v;}
   }
   side=(inside?-1:1)*sqrt(best);
   if(best>=1e-20)outward=outward*(1/side);
  }
  double phase=q.x*(2/.061)+q.y*(6/.056),dz=.00062*cos(phase);
  V up{-dz*(2/.061),-dz*(6/.056),1};
  double z=(q.z-.016-.00062*sin(phase))/up.len();
  up=up*(1/up.len());
  if(-q.z>z){z=-q.z;up={0,0,-1};}
  if(side>0 && z>0){
   V h=outward*side+up*z;
   return {hypot(side,z),h*(1/h.len())};
  }
  return side>z?Face{side,outward}:Face{z,up};
 }
};
struct Model{
 Links*links;
 Gel*gelState;
 Body*b;Part*p;double*s;int N;
 Slice slice;Sample *record;
 Body oldBread;
 Aux tmp[1400];int head[16384],next[1400];
 // Chemical lot masses stay separate. The free meal has one translational
 // degree of freedom per carrier, including all its attached constituents.
 double mass[1400];
 void carriers(){
  for(int i=0;i<N;i++)mass[i]=p[i].m;
  // Child lots follow their parents in storage. A pepper grain may even
  // attach to an emulsified butter parcel, so reduce leaves first.
  for(int i=N-1;i>=0;--i)if(p[i].in<=-5){
   mass[int(p[i].age)]+=mass[i];
   mass[i]=0.;
  }
 }
 // The liquid jet still uses volume weights. For free mechanical
 // contacts of the gel and deposited liquid use the true carrier inertia.
 bool meal(int i,int j)const{
  const Part &a=p[i],&d=p[j];
  return a.in<0 && d.in<0 &&
         (a.set>0 || d.set>0 || a.in<-1 || d.in<-1 ||
          min(tmp[i].old.z,tmp[j].old.z)<.046);
 }
 void trace(int i,double v){s[40+i]+=v;}
 int key(int x,int y,int z){return ((unsigned)x*73856093u^(unsigned)y*19349663u^(unsigned)z*83492791u)&16383;}
 double floor(int j){
  V x=b[j].x;
  if(j==0)return (x.x<.18?0.:0.)+b[j].bottom;
  if(j==12 && hypot(x.x-.425,x.y+.155)<.05)return .009;
  if((j==6||j==7||j==8||j==9)&&x.z<.042)return .0228;
  return b[j].bottom;
 }
 void rigid(Cmd*c,double blend){
  for(int j=0;j<13;j++){
   Body&o=b[j];Cmd d=c[j],e=c[j+13];double m=o.m;
   if(j>=6&&j<10){int h=6+(j-6)%2;if(b[h+2].x.x-b[h].x.x<.034) m+=(h==6?.02850:.02925);}

   V f{};double tau=0;V v0=o.v;
   if(e.enabled>0){
    V target=d.target*(1-blend)+e.target*blend;
    double ang=d.angle*(1-blend)+e.angle*blend;
    V error=target-o.x;
    double r=j>=6&&j<=9?86.:j==11?105.:74.;
    f=lim((error*(r*r)+(lim((e.target-d.target)*20,1.25)-o.v)*(1.8*r)+V{0,0,g})*m,e.maxN);
    tau=clamp(((ang-o.a)*r*r+(clamp((e.angle-d.angle)*20,-5.,5.)-o.w)*(1.8*r))*o.inertia,-e.maxT,e.maxT);
   }
   o.v+=f*(dt/m)+lim(o.reaction,.5*m)*(1./m)+V{0,0,-g*dt};
   // First moments of imbibed water about the slice's original axis.
   if(j==12)o.torque+=g*dt*o.rot({s[20],0,s[21]}).x;
   o.w+=(tau*dt+clamp(o.torque,-.2*o.inertia,.2*o.inertia))/o.inertia;
   o.reaction={};o.torque=0;
   o.v=lim(o.v,2);o.w=clamp(o.w,-8.,8.);
   // Resolve static support at the start of a substep. Delaying this
   // until after the drift converts a purely static side reaction into
   // irreversible creep over the ceramic.
   V x0=o.x;
   o.x+=o.v*dt;o.a+=o.w*dt;
   double base=floor(j);
   if(j>=6&&j<10){
    int e=(j-6)%2;
    // Impact of a horizontal shell across the near jug rim
    double d=abs(hypot(o.x.x-b[1].x.x,o.x.y-b[1].x.y)-.047);
    if(d<.020 && o.x.z>b[1].x.z+.112){
     base=max(base,b[1].x.z+.112+sqrt(sq(.022)-sq(d)));
     if(o.x.z<base){
      double J=max(0.,-o.v.z*m);s[10+e]+=J;
      b[1].load(o.x,{0,0,-J});
      if(J>.0032&&s[8+e]==0){s[8+e]=J;trace(0,J);s[35+e]=s[0];}
     }
    }
   }
   if(j==11){
    V l=b[0].local(o.x);
    if(hypot(l.x,l.y)<.097&&l.z<.008&&l.z>-.010&&abs(b[0].a)<.2){
     base=b[0].x.z+.008;double J=max(0.,-o.v.z*m);trace(3,J);trace(4,J*hypot(o.v.x,o.v.y));
     b[0].load(o.x,{0,0,-J});
    }
   }
   if(o.x.z<=base){
    double J=max(0.,-o.v.z*m);o.jn+=J;o.x.z=base;o.v.z=max(0.,o.v.z);
    V fr=lim({o.v.x,o.v.y,0},.42*J/m);o.v+=fr*(-1.);o.jt+=fr.len()*m;
    // An existing loaded support is not a fresh acoustic impact.
    const double gap=x0.z-base;
    if(gap>.000025 && J>.12*m)trace(1,J);
    if(j==12 && gap<=0 && !e.enabled){
     o.x+=fr*(-dt);
     // Integrate work only for actual travel against dry friction.
     trace(21,fr.len()*m*hypot(o.v.x,o.v.y));
    }
    if(!e.enabled){
     // Restoring contact at sides of the foot spreads normal impulse.
     double torque_arm=j==0?.072:j<=2?.032:j==12?.051:.013;
     double dw=clamp(-o.w-28*o.a,-J*torque_arm/o.inertia,J*torque_arm/o.inertia);
     o.w+=dw;if(j==12&&gap<=0.)o.a+=dt*dw;
    }
   }
   o.F+=f*(1./12);o.T+=tau/12;o.work+=dt*(f.dot((v0+o.v)*.5)+tau*o.w);
  }
 }
 void pair(int i,int j){
  Part&a=p[i],&d=p[j]; V v=d.x-a.x;double D=v.dot(v); if(D> .000162||D<1e-15)return;
  double l=sqrt(D);V n=v*(1/l);double rad=a.r+d.r;
  if(l>1.58*rad)return;
  bool sac=a.yolk>.96&&d.yolk>.96&&s[30+int(a.kind)]==0&&s[30+int(d.kind)]==0;
  bool solid=a.kind==3&&d.kind==3&&min(a.t,d.t)<32.;
  double gel=min(a.set,d.set);
  const Gel &A=gelState[i],&B=gelState[j];
  bool same=A.domain!=0 && A.domain==B.domain;
  // Only fresh protein at the growth front can make new bridges.
  // Once torn, the interface is wet and can slide, not crosslink again.
  if(same && gel<.49 && A.damage+B.damage==0 && l<rad*1.077 && j<i && a.in==0 && d.in==0){
   Links &list=links[i];
   bool linked=false;
   for(int h=0;h<list.n;h++)if(list.b[h].other==j){linked=true;break;}
   if(!linked&&list.n<13&&l>.87*rad){list.b[list.n++]={j,l};s[12]++;if(!s[16])s[16]=s[0];}
  }
  double c=sac?.13:solid?.2:.003+(same?.084:.055)*gel;
  double overlap=rad-l;
  double k=overlap>0?.58:c*(1-sat(-overlap/(.58*rad)));
  V shift=n*(overlap*k);
  const double liquid=a.m/(a.m+d.m);
  double u=meal(i,j)?mass[i]/(mass[i]+mass[j]):liquid;
  a.x+=shift*(u-1);d.x+=shift*u;
  if(a.in<0 && d.in<0 && overlap>0 && gel>0){
   // Internal sliding friction under compressive load after leaving
   // the pan. Equal and opposite impulses allow a fold to bear shear.
   V rel=(a.x-tmp[i].old)-(d.x-tmp[j].old);
   V slip=lim((rel-n*rel.dot(n))*.58,.61*gel*k*overlap);
   a.x+=slip*(u-1);d.x+=slip*u;
  }
  V drag=lim((d.v-a.v)*dt,.002)*((.042+.083*gel)*sat(2.-l/rad));a.x+=drag*(1-u);d.x+=drag*(-u);
  if(l>1.35*rad)return;
  double z=sat(2.-l/rad);
  // Coarse-grained exchange across the thickness falls in still batter.
  double w=.00135*z;
  if(a.kind<3&&d.kind<3&&a.in<=0&&d.in<=0)
    w=z*(.00030+.00105*sat((a.v-d.v).len()/.16));
  double q=(a.t-d.t)*(a.m*d.m/(a.m+d.m))*w;
  tmp[i].q-=q;tmp[j].q+=q;
  if(a.set>.15||d.set>.15||a.kind==3||d.kind==3)return;
  if((a.yolk>.96&&s[30+int(a.kind)]==0)||(d.yolk>.96&&s[30+int(d.kind)]==0))return;
  double f=min(.07,.014*(a.shear+d.shear)+.027*(a.v-d.v).len())*z;
  u=liquid; // species exchange is between the original liquid lots
  double h=(a.yolk-d.yolk)*f;tmp[i].dye-=h*(1-u);tmp[j].dye+=h*u;
  h=(a.dairy-d.dairy)*f;tmp[i].cream-=h*(1-u);tmp[j].cream+=h*u;
 }
 void fluid(){
  memset(head,-1,sizeof(head));
  for(int i=0;i<N;i++){
   Part&a=p[i]; Aux&t=tmp[i]; t.old=a.x;t.q=t.dye=t.cream=0.;
   if(a.in>=6){
    int n=int(a.in); Body&h=b[n];int e=n-6;
    Body&k=b[n+2];
    if(!s[8+e]||k.x.x-h.x.x < .034){
     a.x=(h.x+k.x)*.5+t.local;a.v=(h.v+k.v)*.5;
     continue;
    }
    a.in=-1;
   }
   if(a.in<=-5)continue;
   a.v.z-=g*dt;
   a.x+=a.v*dt;
   if(a.kind>=4){
    for(int j=i-1;j>=0&&p[j].kind==a.kind;j--){
     if(p[j].in<=-5)continue;
     V u=a.x-p[j].x;double d=u.len();double target=a.r+p[j].r;
     if(d<target&&d>1e-8){V corr=u*(.48*(target-d)/d);a.x+=corr;p[j].x+=corr*(-1.);}
    }continue;
   }
   int ix=floori(a.x.x),iy=floori(a.x.y),iz=floori(a.x.z);
   for(int ax=ix-1;ax<=ix+1;ax++)for(int ay=iy-1;ay<=iy+1;ay++)for(int az=iz-1;az<=iz+1;az++)
   for(int j=head[key(ax,ay,az)];j>=0;j=next[j])pair(i,j);
   int k=key(ix,iy,iz);next[i]=head[k];head[k]=i;
  }
 }
 int floori(double v){return int(100+v/.0128);}
 void boundary(Part&a,Body&o,V n,double gap,double friction,int j){
  if(gap>=0)return;
  V v=a.v-o.vel(a.x);V u=v-n*v.dot(n);V slip=lim(u*dt,friction*-gap);
  V dx=n*(-gap)-slip;a.x+=dx;
  double J=(-gap/dt)*a.m;
  o.load(a.x,dx*(-a.m/dt));o.jn+=J;o.jt+=slip.len()*a.m/dt;
  if(j==0||j==1||j==2){
   trace(5+j,J);if(v.dot(n)<-.2)trace(8+j,J*abs(v.dot(n)));
  }
 }
 void bonds(){
  for(int k=0;k<3;k++)for(int i=0;i<N;i++){
   Links&g=links[i];Part&a=p[i];
   for(int h=0;h<g.n;h++){
    Bond&c=g.b[h];Part&d=p[c.other];
    V r=d.x-a.x;double l=r.len();
    if(a.in>=6||d.in>=6)continue;
    bool sack=a.yolk>.96&&d.yolk>.96;
    // A lifting edge loads links across the blade. Measure differential
    // displacement normal to the pan, not the absolute height of the pile.
    double peel=sat(abs(a.fold-d.fold)/.007);
    double strain=.20+.14*min(a.set,d.set)-.095*peel;
    if((a.kind==3?max(a.t,d.t)>35||l>c.length*2.9:sack?s[30+int(a.kind)]>0:l>c.length*(1+strain))){
     if(a.kind<3&&!sack&&gelState[i].domain){
      gelState[i].damage++;gelState[c.other].damage++;s[17]++;
      trace(22,1.);
     }
     g.b[h--]=g.b[--g.n];s[13]++;continue;
    }
    if(l<1.e-8)continue;
    V delta=r*((1-c.length/l)*(a.kind==3||sack?.46:.125+.19*min(a.set,d.set)));
    double u=meal(i,c.other)?mass[c.other]/(mass[i]+mass[c.other]):d.m/(a.m+d.m);
    a.x+=delta*u;d.x+=delta*(u-1);
   }
  }
 }
 void tools(Part&a){
  V q=b[10].local(a.x);
  if(q.z>-.005&&q.z<.106&&hypot(q.x,q.y)<.034){
   double z=clamp(q.z/.105,0.,1.);
   double R=.028*pow(max(0.,sin(3.14159265*pow(z,.72))),.68);
   double phi=atan2(q.y,q.x);phi=round(phi*6/M_PI)*M_PI/6;
   V d=q-V{R*cos(phi),R*sin(phi),q.z};double l=d.len(),qrad=a.r+.00085;
   if(l<qrad&&l>1e-6){
    double work=(qrad-l)*(b[10].v-a.v).len();
    trace(2,work);a.shear+=work*70;
    if(a.shear>.10&&a.yolk>.96&&s[30+int(a.kind)]==0){s[14]+=a.m*46;s[30+int(a.kind)]=s[0];}
    boundary(a,b[10],b[10].rot(d*(1/l)),(l-qrad)*.46,.25,10);
   }
  }
  q=b[11].local(a.x);
  if(q.z>-.006&&q.z<.064&&abs(q.x)<.026&&abs(q.y)<.032){
   double h=clamp(q.z,0.,.058);double w=.021+.004*sin(h*62)-.012*sat((h-.04)/.018);
   V u={-.25*h,clamp(q.y,-w,w),h};V d=q-u;double l=d.len();
   if(l<.003+a.r&&l>1e-8){
    V n=d*(1/l);n.z+=.39;n=n*(1/n.len());
    double before=a.x.z;
    boundary(a,b[11],n,l-.003-a.r,.41,11);
    a.fold+=max(0.,a.x.z-before);trace(11,max(0.,a.x.z-before)*a.m);
    a.shear+=.04*(b[11].v-a.v).len();
   }
  }
 }
 void gel(int i){
  Part &a=p[i]; Gel &m=gelState[i];
  // Fast-setting soft network and slower firm fraction. Both integrate
  // local temperature through lift, residual cooking and cooling on toast.
  auto react=[&](double &x,double onset,double width,double rate){
   double hot=max(0.,a.t-onset);
   x+=(1-x)*(-expm1(-dt*rate*hot*sat(hot/width)));
  };
  react(m.soft,58.,5.,.025);
  react(m.firm,66.,8.,.006);
  a.set=.71*m.soft+.29*m.firm;
  if(m.domain||a.set<.205||a.in!=0)return;
  // Finite nucleation length in the heated layer. Sites follow the
  // actual parcels, including those that the paddle turns over.
  int nucleus=i;double best=.028;
  for(int j=0;j<N;j++){
   if(gelState[j].domain!=j+1||p[j].in!=0)continue;
   V v=p[j].x-a.x;v.z*=1.45;
   double dist=v.len();
   if(dist<best){best=dist;nucleus=j;}
  }
  m.domain=nucleus+1;
  m.reference=a.x;
  if(nucleus==i)s[18]++;
 }
 bool crumb(int i){
  Part&a=p[i];Body&o=b[12];
  V end=o.local(a.x);
  if(end.z>.028||end.z<-.012||abs(end.x)>.083||abs(end.y)>.09)return false;
  V start=oldBread.local(tmp[i].old),path=end-start;
  Face hit=slice.nearest(end);
  if(hit.distance>=a.r && path.dot(path)<sq(.5*a.r))return false;
  // Locate first impact on the expanded solid along the predicted
  // substep. The normal rotates continuously from crust to upper face.
  // Use a conservative sweep for fast crossings, including grazing hits.
  double t=0;hit=slice.nearest(start);
  double length=path.len();
  for(int k=0;k<12 && hit.distance>a.r+1e-8;k++){
   if(length<1e-12)return false;
   t+=.98*(hit.distance-a.r)/length;
   if(t>=1.)return false;
   hit=slice.nearest(start+path*t);
  }
  if(hit.distance>a.r+1e-7){
   if(slice.nearest(end).distance>=a.r)return false;
   double lo=t,hi=1.;
   for(int k=0;k<12;k++){
    double mid=.5*(lo+hi);
    if(slice.nearest(start+path*mid).distance<a.r)hi=mid;else lo=mid;
   }
   t=lo;hit=slice.nearest(start+path*t);
  }
  V n=hit.normal;
  double vn=path.dot(n),travel=max(0.,a.r-hit.distance-(1-t)*vn);
  if(travel<=0.)return false;
  // Unilateral inelastic impulse and Coulomb friction on the remaining
  // travel. No vertical assignment, velocity overrides or release latch.
  double mu=.16+.78*a.set;
  V friction=lim((path-n*vn)*(t-1),mu*travel);
  const double m=mass[i];
  V impulse=o.rot(n*travel+friction)*(m/dt);
  V nw=o.rot(n);
  a.x+=impulse*(dt/m);
  o.load(a.x-nw*a.r,impulse*(-1));
  s[6]+=impulse.z; // upward component including tangential impulse
  double jn=travel*m/dt,jt=friction.len()*m/dt;
  Sample &h=record[i];h.nx=nw.x;h.ny=nw.y;h.nz=nw.z;h.jn=jn;h.jt=jt;
  trace(18,jn);trace(25,jt);
  if(n.z<.98){trace(26,jn);trace(27,1.);}
  // Use the incoming pre-gravity velocity relative to the moving
  // bread. Constraint projection on an already supported fold does
  // not represent work available to excite an acoustic pulse.
  const double approach=-(a.v+V{0,0,g*dt}-oldBread.vel(tmp[i].old)).dot(nw);
  if(a.kind<3 && a.in!=-4 && approach>.065 && vn<0 && t*length>.00005){
   double energy=min(.5*m*sq(approach),jn*approach);
   trace(23,energy);trace(24,energy*a.x.x);
  }
  double heat=(a.t-s[3])*.03*dt;
  a.t-=heat;s[3]+=heat*a.m*3550./(o.m*2895.);
  if(a.kind<4){
   double loss=min(a.m*.002*dt,max(0.,.002-s[19])*.006*dt);
   a.m-=loss;s[19]+=loss;
   // Absorb at the actual contact point relative to the bread pitch axis.
   V point=a.x-nw*a.r;
   V pore=o.local(point);
   V post=(a.x-tmp[i].old)*(1/dt);
   o.load(point,(post-o.vel(point))*loss);
   o.m+=loss;
   s[20]+=loss*pore.x;
   s[21]+=loss*pore.z;
   o.inertia+=loss*(sq(pore.x)+sq(pore.z));
   mass[i]-=loss;
  }
  return true;
 }
 void surface(int i){
  Part&a=p[i];Aux&t=tmp[i];
  if(a.in>=6)return;
  if(a.in<=-5){Part&parent=p[int(a.age)];if(a.in==-5){
    a.x=parent.x+V{a.yolk,a.dairy,a.fat};
   }else a.x=parent.x;a.v=parent.v;a.t+=dt*(parent.t-a.t)*(a.in==-7?64.:4.);return;}
  a.yolk+=t.dye;a.dairy+=t.cream;a.t+=t.q/a.m;
  if(a.kind==3 && a.t>35 && a.in==0){
   int near=-1; double distance=.00825;
   for(int j=0;j<N&&p[j].kind<3;j++){
    if(p[j].in!=0)continue;
    double d=(a.x-p[j].x).len();if(d<distance){distance=d;near=j;}
   }
   if(near>=0){
    Part &drop=p[near];double c1=drop.m*3550,c2=a.m*2400;
    drop.t=(drop.t*c1+a.t*c2)/(c1+c2);a.t=drop.t;drop.fat+=a.m/drop.m;
    a.in=-7;a.age=near;s[28]+=a.m;return;
   }
  }
  if(a.in==-1&&a.v.z<0&&a.x.z>.021){
   for(int j=0;j<2;j++){
    V q=b[j].local(a.x); double h=j?.112:.046;
    if(q.z<h && q.z>h-.017&&hypot(q.x,q.y)<(j?.047:.105)){a.in=j;break;}
   }
  }
  double heat=0;
  if(a.in>=0){
   int j=int(a.in);Body&o=b[j];V q=o.local(a.x);
   double h=j==0?.046:j==1?.112:j==2?.050:j==3?.022:.017;
   double R=j==0?.078:j==1?.046:j==2?.032:j==3?.021:.016;
   double slope=j==0?.67:j==1?0.:j==2?.22:.28;
   double base=j==0?.008:.003;double dist=hypot(q.x,q.y);
   if(q.z>h+a.r*.35&&dist>R+(h-base)*slope-a.r*2){
    a.in=-1;trace(12+j,a.m);
   }else{
    if(j==0||j==1)tools(a);
    q=o.local(a.x);dist=hypot(q.x,q.y);
    double fric=j==0?.045+.095*a.set:.12;
    if(j==0&&a.kind==3&&a.t>30){
     double wet=sat((a.t-30.)/9.);
     base-=wet*.0030;
     fric=.055-.048*wet;
    }
    double depth=q.z-base-a.r;
    if(depth<0)boundary(a,o,o.rot({0,0,1}),depth,fric,j);
    double pen=R+max(0.,q.z-base)*slope-dist-a.r;
    if(pen<0&&dist>1e-8)boundary(a,o,o.rot(V{-q.x/dist,-q.y/dist,slope}*(1/sqrt(1+slope*slope))),pen/sqrt(1+slope*slope),fric,j);
    if(j==0){
     int ring=dist<.055?1:2;
     double f=exp(-max(0.,min(depth,pen))/(a.kind==3?.0031:.00175));
     heat=(s[ring]-a.t)*(a.kind==3?.33:.218)*f*dt;
     double cp=a.kind==3?2400.:3550.+2400.*a.fat;
     s[ring]-=heat*cp*a.m/(ring==1?164.:221.);
     trace(20,heat*cp*a.m);a.age+=dt*f;
    }
    if(j==1&&a.kind==4&&q.z<.035){
     for(int k=0;k<N;k++)if(p[k].in==1&&p[k].kind<4&&(p[k].x-a.x).len()<p[k].r+a.r){a.age=k;a.in=-6;s[15]+=a.m;return;}
    }
   }
  }
  if(a.in<0){
   if(a.kind==5&&a.in<0){
    for(int k=0;k<N;k++){
     Part&d=p[k];if(d.kind>=4||d.in>0)continue;
     if((a.x-d.x).len()<d.r+a.r+.0008){
       V offset=a.x-d.x;offset.z=max(.0027,offset.z);
       offset=offset*((d.r+.0013)/offset.len());
       a.yolk=offset.x;a.dairy=offset.y;a.fat=offset.z;
       int root=k;
       while(p[root].in<=-5)root=int(p[root].age);
       Part &host=p[root];
       V dv=a.v-host.v;
       double fraction=a.m/(mass[root]+a.m);
       trace(28,.5*mass[root]*fraction*dv.dot(dv));
       host.v+=dv*fraction;
       mass[root]+=a.m;
       a.age=k;a.in=-5;s[25]+=a.m;return;}
    }
   }
   bool toast=crumb(i);
   // Finite ceramic rim and cart. Side impacts cannot promote runoff
   // from counter level onto the plate either.
   V xy{a.x.x-.425,a.x.y+.155,0};
   double rr=xy.len(),slope=sat((rr-.102)/.025);
   double z=.009+.013*pow(slope,1.35);
   int support=-1;
   auto resist=[&](V n,double depth,int code){
    if(depth<=0.)return;
    V step=a.x-t.old;
    V dx=n*depth-lim(step-n*step.dot(n),depth*(.13+.75*a.set));
    a.x+=dx;
    if(code==-3)s[7]+=mass[i]*dx.z/dt; // direct ceramic support
    support=code;
   };
   if(rr<.127+a.r && a.x.z<.022+a.r){
    double side=rr-.127,dz=a.x.z-z;
    if(side>0 && dz>0){
     V outward=xy*(side/rr)+V{0,0,dz};
     resist(outward*(1/outward.len()),a.r-outward.len(),-3);
    }else if(side>dz)resist(xy*(1/rr),a.r-side,-3);
    else {
     V n=V{0,0,1}-xy*(.013*1.35/.025*pow(slope,.35)/max(1e-8,rr));
     resist(n*(1/n.len()),a.r-dz/n.len(),-3);
    }
   }
   resist({0,0,1},a.r-a.x.z,-2);
   a.in=toast?-4:support;
  }
  a.v=lim((a.x-t.old)*(1/dt),2.6);
  // Static support must not lose vertical momentum to bulk drag.
  // On approach only the excess over one step of gravitational speed
  // is subject to normal drag. The contact impulses resolve the rest.
  double freeSpeed=a.in<0 && a.x.z<.075 && (a.set>0 || a.in<-1)
                  ?clamp(a.v.z,-g*dt,g*dt):0.;
  auto damp=[&](double k){
   a.v.x*=k;a.v.y*=k;a.v.z=freeSpeed+(a.v.z-freeSpeed)*k;
  };
  if(a.in==-1)damp(.999);
  if(a.in>=0||a.in<-1)damp(.995-.052*a.set);
  if(a.in<0&&a.x.z<.075)damp(1-.36*a.set);
  double evap=min(a.m*.008*dt,a.m*dt*(max(0.,a.t-63.)*.000008+max(0.,a.t-96.)*.0026));
  if(a.kind==3)evap*=.35;
  a.t+=heat-(a.t-22)*.0013*dt-evap*2257000/(a.m*(a.kind==3?2400.:3550.));
  a.vap+=evap;a.m-=evap;trace(19,evap);
  if(a.kind<3)gel(i);
  a.brown+=dt*max(0.,a.t-112.)*.004;
 }
 void step(Cmd*c,double gas){
  s[6]=s[7]=0.;
  for(int j=0;j<13;j++){b[j].F={};b[j].T=b[j].work=b[j].jn=b[j].jt=0.;}
  for(int j=40;j<72;j++)s[j]=0;
  for(int i=0;i<N;i++)if(p[i].in>=6){
   int j=int(p[i].in);
   tmp[i].local=p[i].x-(b[j].x+b[j+2].x)*.5;
  }
  for(int k=0;k<12;k++){
   oldBread=b[12];
   rigid(c,(k+1.)/12.);
   s[0]+=dt;
   double d=b[0].x.len();s[4]=gas*1365*sat(1.-d/.047);
   double Q=22.*(s[1]-s[2]);
   s[1]+=dt*(.54*s[4]-Q-1.12*(s[1]-22))/164;
   s[2]+=dt*(.46*s[4]+Q-1.45*(s[2]-22))/221;
   s[5]+=dt*s[4]; carriers();fluid();bonds();
   for(int i=0;i<N;i++){
    record[i]={};
    surface(i);
    V x=p[i].x;
    record[i].x=x.x;record[i].y=x.y;record[i].z=x.z;
    if(p[i].kind<3 && p[i].in<0 && x.z<.075){
     s[69]=max(s[69],abs(x.z-tmp[i].old.z));
     s[70]=max(s[70],(x-tmp[i].old).len());
     s[71]=max(s[71],x.z-tmp[i].old.z);
    }
   }
   record+=N;
  }
 }
};
extern "C" void advance(Body*b,Part*p,double*s,int n,Cmd*c,double gas,Links*ln,Gel*history,XY*edge,int ne,Sample*data){Model m{ln,history,b,p,s,n,{edge,ne},data};m.step(c,gas);}
// Surface nets over the mass kernels. Vertices interpolate the same material fields as the solver.
struct Grid{float f;int id;};
extern "C" int skin(Part*p,int n,double *origin,int X,int Y,int Z,double H,float *verts,int *faces,int *nf){
 // Each z slab accumulates contributions in the original parcel order.
 // Reuse capacity only. No field values persist between observations.
 static thread_local vector<Grid> storage;
 auto &data=storage;
 data.resize(X*Y*Z);
 const int x=1,y=X,z=X*Y;
 int m=0;*nf=0;
 V base{origin[0],origin[1],origin[2]};
 struct Kernel{V a;double R,Zr,scale,fat;};
 vector<Kernel> source;
 for(int k=0;k<n;k++){
  V a=(p[k].x-base)*(1./H);
  double melt=p[k].kind==3?sat((p[k].t-25)/14.):0.;
  double R=(.0114-.00165*p[k].set-.0024*sat(p[k].yolk-.4)+.0028*melt)/H;
  source.push_back({a,R,R*(1.-melt*.53),.00975/R/H,1+.24*melt});
 }
 const int count=min(4,1+int(X*Y*Z/180000));
 auto slabs=[&](auto op){
  thread jobs[3];
  for(int i=1;i<count;i++)jobs[i-1]=thread(op,i);
  op(0);
  for(int i=1;i<count;i++)jobs[i-1].join();
 };
 slabs([&](int lane){
  int first=Z*lane/count,last=Z*(lane+1)/count;
  fill(data.begin()+first*z,data.begin()+last*z,Grid{0,-1});
  for(auto &s:source){
   V a=s.a;double R=s.R,Zr=s.Zr;
   int u0=max(0,int(a.x-R)),u1=min(X-1,int(a.x+R));
   for(int w=max(first,int(a.z-Zr));w<min(last,int(a.z+Zr)+1);w++){
    double dz=sq((w-a.z)/Zr);
    for(int v=max(0,int(a.y-R));v<=min(Y-1,int(a.y+R));v++){
     double dy=sq(v-a.y);
     if(1-dy/sq(R)-dz<=0)continue;
     Grid *row=&data[v*y+w*z];
     for(int u=u0;u<=u1;u++){
      double d=1-(sq(u-a.x)+dy)/sq(R)-dz;
      if(d>0)row[u].f+=float(d*d*d*s.scale*s.fat);
     }
    }
   }
  }
 });
 int ax[]={x,y,z}; double t=.528;
 array<vector<int>,4> crossings;
 slabs([&](int lane){
  auto &cells=crossings[lane];
  for(int k=max(1,Z*lane/count);k<min(Z-1,Z*(lane+1)/count);k++)
   for(int j=1;j<Y-1;j++){
    Grid *a=&data[j*y+k*z];
    auto plane=[&](const Grid *v){
     return (v[0].f>t) | ((v[y].f>t)<<1) | ((v[z].f>t)<<2) | ((v[y+z].f>t)<<3);
    };
    int prev=plane(a+1);
    for(int i=1;i<X-1;i++){
     int cur=plane(a+i+1);
     if((prev|cur) && (prev&cur)!=15)cells.push_back(i+j*y+k*z);
     prev=cur;
    }
   }
 });
 for(auto &slab:crossings)for(int pos:slab){
   int k=pos/z,j=(pos-k*z)/y,i=pos-k*z-j*y;
   Grid*a=&data[pos];bool side=a[0].f>t;
   double co[3]{};int ct=0;
   for(int r=0;r<3;r++){
     int b=(r+1)%3,c=(r+2)%3;
     for(int l=0;l<4;l++){
       int uv=(l&1)*ax[b]+(l>>1)*ax[c];
       double d=a[uv].f,e=a[uv+ax[r]].f;
       if((d>t)!=(e>t)){
        co[r]+=(t-d)/(e-d);co[b]+=l&1;co[c]+=l>>1;ct++;
       }
     }
   }
   if(m>=199990)return -1;
   a[0].id=m;
   verts[m*3]=base.x+H*(i+co[0]/ct);verts[m*3+1]=base.y+H*(j+co[1]/ct);verts[m*3+2]=base.z+H*(k+co[2]/ct);
   for(int r=0;r<3;r++)if((a[ax[r]].f>t)!=side){
     int u=ax[(r+1)%3],v=ax[(r+2)%3];if(!side)swap(u,v);
     int q[]={m,a[-u].id,a[-u-v].id,a[-v].id};
     if(q[1]<0||q[2]<0||q[3]<0)continue;
     int *f=faces+(*nf)*3;
     f[0]=q[0];f[1]=q[1];f[2]=q[2];f[3]=q[2];f[4]=q[3];f[5]=q[0];*nf+=2;
   }
   m++;
 }
 return m;
}
