// 04C5. Generalized mass constrained to support normals, with rolling and
// Coulomb slip in the support plane. Free flight uses world coordinates.
#include <cmath>
#include <algorithm>
#include <vector>
using namespace std;
constexpr double g=9.81,h=1./240,pi=M_PI;
double sq(double x){return x*x;}
double sat(double x){return clamp(x,0.,1.);}
double lim(double x,double l){return clamp(x,-l,l);}
struct Body {
 double x,y,z,a,vx,vy,vz,w,gx,gy,gz,ga,held,m,r,d,rim,floor,fx,fy,fz,tau,L,N,W,T,Q,J,S,F,power,type,grip,rest,travel;
};
struct Part {
 double x,y,z,vx,vy,vz,on,k,m,m0,r,H,yaw,roll,b,c,t,set,brown,evap,wet,pressure,Q,roast,grill,slip,flow,turn,spread,id,side,J;
};
struct Foot {double blade,tail,bottom,rise;};
struct Sample {
 double support,centre,tail,edge,gap,underside,blade_z,normal,stop,shear,released,landing;
};
static_assert(sizeof(Body)==35*8 && sizeof(Part)==32*8);
static_assert(sizeof(Foot)==4*8 && sizeof(Sample)==12*8);
struct Mode {double active,cx,cy,ix,iy,sx,sy,vx,vy,left,right;};
struct Pair {double upper,lower,x,y,rise,J;};
struct Load {double pad,bed,received,grip;};
struct Sim {
 Body *B;int M;Part*P;int n;double*u;Foot *foot;Sample *trace;Mode* mode;Pair *pair;int count;Load* loads;
 vector<int> first,last,bed_ids,solids;
 vector<double> variation;
 void index(){
   first.assign(n,count);last.assign(n,0);
   // These are material classes, not a list of resting particles. Support,
   // flight and contact status are always read live within each substep.
   variation.resize(n);
   for(int i=1;i<n;i++){
     variation[i]=sin(P[i].id*2.41)*.08;
     if(i<n-1&&P[i].k<=2)solids.push_back(i);
     if(i<n-1&&P[i].k>=1&&P[i].k<=3)bed_ids.push_back(i);
   }
   for(int l=0;l<count;l++){
     int i=pair[l].upper;
     first[i]=min(first[i],l);last[i]=l+1;
   }
 }
 // Vertical support on the tray and liner. During withdrawal the registered
 // bed can span the moving blade, flight, and the receiving plate.
 double height(int i,int j,int*winner=nullptr){
   double z=(j==4?.0008:0)-foot[i].bottom;
   if((j==5 || j==6) && foot[i].blade==j+16 && P[i].k<=2)
       z=max(z,mode[i].left);
   for(int l=first[i];l<last[i];l++){
     Pair&r=pair[l];int k=r.lower;
     if(r.upper!=i)continue;
     Part&q=P[k];
     double zq=q.z;
     if(q.on!=j){
       if(j!=foot[i].blade||foot[k].blade!=j)continue;
       zq+=(q.on>0?B[int(q.on)].z:0.)-B[j].z;
     }
     if(zq+r.rise>z){
       z=zq+r.rise;
       if(winner)*winner=k;
     }
   }
   return z;
 }
 // Once the plate supports the bed, vertical translation and two first-order
 // bending modes are free. Use implicit inelastic unilateral impulses. Each
 // impulse has an equal opposite reaction on a specific piece of the bed.
 void rest(int i,int j){
   auto &p=P[i];auto &m=mode[i];auto &a=B[j];
   double v=p.vz-g*h,x=m.vx,y=m.vy;
   double inv=1/p.m,ix=inv/m.ix,iy=inv/m.iy;
   auto impulse=[&](Pair&r,double J){
     v+=inv*J;x+=ix*J*r.x;y+=iy*J*r.y;
   };
   vector<int> active;
   for(int l=first[i];l<last[i];l++){
     auto&r=pair[l];
     if(r.upper!=i)continue;
     auto&q=P[int(r.lower)];
     double gap=p.z+m.sx*r.x+m.sy*r.y-q.z-r.rise;
     if(q.on!=j||gap>.001+h*(abs(v)+abs(x*r.x)+abs(y*r.y))){r.J=0;continue;}
     active.push_back(l);
   }
   for(int l:active)impulse(pair[l],pair[l].J);
   for(int it=0;it<96;it++){
     double err=0;
     for(int l:active){
       auto&r=pair[l];auto&q=P[int(r.lower)];
       double gap=p.z+m.sx*r.x+m.sy*r.y-q.z-r.rise;
       double vn=v+x*r.x+y*r.y+gap/h;
       double d=max(-r.J,-vn/(inv+ix*sq(r.x)+iy*sq(r.y)));
       impulse(r,d);r.J+=d;err=max(err,abs(d));
     }
     if(err<2.e-10)break;
   }
   double J=0;
   for(int l:active){
     auto&r=pair[l];J+=r.J;
     loads[int(r.lower)].received+=r.J/h;
   }
   loads[i].bed=J/h;
   if(J>0){
     p.pressure=max(p.pressure,J/(h*pi*sq(p.r)*.65));
     if(p.vz<-.08){
       a.J+=J;p.J=J;trace[j-5].landing=J;
     }
   }
   p.vz=v;p.z+=v*h;m.vx=x;m.vy=y;m.sx+=x*h;m.sy+=y*h;
 }

 bool inside(int j,double x,double y,double pad=0){
  Body &a=B[j];return a.type==1||a.type==2?abs(x)<=a.r-pad&&abs(y)<=a.d-pad:sq(x/(a.r-pad))+sq(y/(a.d-pad))<=1;
 }
 bool wet(int k){return k==5||k==6||k==12;}
 double bed(Part &p,int j,double x,double y){
  if(mode[int(p.id)].active&&j>=4&&j<=6)return height(int(p.id),j);
  double top=j==4?.0008:0;
  if(p.k==1||p.k==0||p.k==13||j==7||j==8||j>=9&&j<=20)return top;
  for(int i:bed_ids){
   auto&q=P[i];if(&q==&p||q.on!=j)continue;
   double X=abs(q.x-x),Y=abs(q.y-y);
   if(q.k==3){
    if(p.k==3||p.k==2||q.id>p.id&&p.k!=7&&p.k!=8)continue;
    if(X<q.r*.85&&Y<.068&&p.id>q.id&&p.side==2){
     auto&m=mode[i];
     top=max(top,q.z+q.H*(.985-.23*sq(X/q.r)-.16*sq(Y/.07))+
                m.sx*(x-q.x-m.cx)+m.sy*(y-q.y-m.cy));
    }
   }else if(q.k==1){
    double dx=X,dy=Y;
    if(p.k==3){dx=max(0.,X-.019);dy=max(0.,Y-.062);}
    if(dx>=q.r||dy>=q.r)continue;
    double l=hypot(dx,dy)/q.r;
    if(l<1)top=max(top,q.z+q.H*(cos(q.roll)>0?.985:sqrt(max(0.,1-l*l))));
   }else if(q.k==2&&p.k!=2&&p.k!=3&&X<q.r+.002&&Y<q.r+.002&&hypot(X,Y)<q.r+.002)top=max(top,q.z+.72*q.H);
   else if(q.k==2&&p.k==3&&X<.018&&Y<.062)top=max(top,q.z+.48*q.H);
  }
  return top;
 }
 void load(){
  for(int j=1;j<M;j++)B[j].L=0;
  for(int i=0;i<n;i++){
   Part &p=P[i];
   if(p.on>0)B[int(p.on)].L+=p.m*g;
  }
  for(int j:{21,22})if(!B[j].held&&abs(B[j].x-B[4].x)<.11&&abs(B[j].y-B[4].y)<.11)B[4].L+=B[j].m*g+B[j].L;
  for(int j=1;j<M;j++){
    Body&a=B[j];a.N=a.held?0:a.m*g+a.L;
  }
 }
 void move(int j){
  Body &a=B[j];
  a.fx=a.fy=a.fz=a.tau=0;
  if(j==25&&!a.held)return;
  if((j==21||j==22)&&!a.held&&abs(a.x-B[4].x)<.115&&abs(a.y-B[4].y)<.119){
   // Static friction on the nested liners, below their slip cone.
   Body &b=B[4];
   a.vx=b.vx;a.vy=b.vy;a.vz=b.vz;a.x+=h*a.vx;a.y+=h*a.vy;a.z+=h*a.vz;return;
  }
  double m=a.m+a.L/g;
  if(a.held){
   double k=52,cap=j==25?5.5:(j>=11&&j<=20?6.:42.);
   auto servo=[&](double d,double v){return lim(k*k*d-2*k*v,15.);};
   a.fx=m*servo(a.gx-a.x,a.vx);a.fy=m*servo(a.gy-a.y,a.vy);a.fz=m*(g+servo(a.gz-a.z,a.vz));
   double scale=cap/max(cap,sqrt(sq(a.fx)+sq(a.fy)+sq(a.fz)));
   a.fx*=scale;a.fy*=scale;a.fz*=scale;
   double I=m*(.32*sq(a.r)+.35*sq(a.rim)+.0002);
   a.tau=lim(I*lim(1300*(a.ga-a.a)-69*a.w,82.),1.55);
   a.w+=h*a.tau/I;a.a+=h*a.w;
   a.vx+=h*a.fx/m;a.vy+=h*a.fy/m;a.vz+=h*(a.fz/m-g);
   a.W+=h*(a.fx*a.vx+a.fy*a.vy+a.fz*a.vz+a.tau*a.w);
   u[22]=max(u[22],sqrt(sq(a.fx)+sq(a.fy)+sq(a.fz)));
  }else{
   a.vz-=h*g;
   double f=max(0.,1-.58*g*h/max(1e-10,hypot(a.vx,a.vy)));a.vx*=f;a.vy*=f;
  }
  if(j==21||j==22){
   // Sweep the full blade rectangle (contains its rounded, bevelled mesh)
   // against both annuli, including the sloping shoulders, at 240 Hz.
   for(int l:{5,6}){
    auto&d=B[l];
    double dx=abs(a.x+.5*h*a.vx-d.x),dy=abs(a.y+.5*h*a.vy-d.y);
    double rx=a.r+.5*h*abs(a.vx),ry=a.d+.5*h*abs(a.vy);
    if(hypot(max(0.,dx-rx),max(0.,dy-ry))>d.r||hypot(dx+rx,dy+ry)<.115)continue;
    double gap=a.z-a.rim-d.z-d.rim;
    double impulse=m*max(0.,-gap/h-a.vz);
    a.vz+=impulse/m;
    a.J+=impulse;d.J+=impulse;
    u[30+j-21]=min(u[30+j-21],gap+min(0.,h*a.vz));
    u[32+j-21]+=impulse;u[34+j-21]++;
   }
  }
  a.x+=h*a.vx;a.y+=h*a.vy;a.z+=h*a.vz;
  if(a.z<=a.floor&&a.vz<0){
   a.N=-m*a.vz/h;a.J+=max(0.,a.N-m*g)*h;a.z=a.floor;a.vz=0;
  }
  a.travel+=h*hypot(hypot(a.vx,a.vy),a.vz);
 }
 void flight(Part &p){
  double last=p.z;
  p.vz-=h*g;p.x+=p.vx*h;p.y+=p.vy*h;p.z+=p.vz*h;
   // Include the moving liner in the sweep. A bottom crossing from above
   // recontacts the blade whenever the projected footprint still overlaps.
   const Foot &f=foot[int(p.id)];
   if(f.blade){
    Body &a=B[int(f.blade)];
    double gap=p.z+f.bottom-a.z;
    if(a.held && abs(p.x-a.x)<a.r+p.r && abs(p.y-a.y)<a.d+f.tail &&
       last+f.bottom>=a.z-h*a.vz-1.e-6 && gap<=0 && p.vz<a.vz){
     p.J=p.m*(a.vz-p.vz);a.J+=p.J;
     p.on=f.blade;p.x-=a.x;p.y-=a.y;p.z=-f.bottom;
     p.vx=p.vy=p.vz=0;
     return;
    }
   }
  if(p.vz>0)return;
  double zbest=0;int hit=0;
  for(int j:{1,2,3,4,5,6,7,8,9}){
   auto&a=B[j];if(a.a>.09||a.z>last+max(0.,f.bottom)+.001||a.z+.080<p.z||!inside(j,p.x-a.x,p.y-a.y))continue;
   double floor=a.z+bed(p,j,p.x-a.x,p.y-a.y);
   if(floor>=p.z&&floor>zbest)zbest=floor,hit=j;
  }
  if(!hit&&p.z>0)return;
  Body&a=B[hit];
  if(p.k==3&&mode[int(p.id)].active&&(hit==5||hit==6)){
    // Convert the pre-impact state once. rest() integrates this substep
    // against the actual plate-side contact manifold, preserving speed.
    p.on=hit;p.x-=a.x;p.y-=a.y;p.z=last-a.z;p.vz+=g*h-a.vz;
    p.vx=p.vy=0;
    return;
  }
  p.on=hit;p.x-=a.x;p.y-=a.y;p.z=zbest-a.z;
  p.J=p.m*abs(p.vz-a.vz);a.J+=p.J;p.pressure=p.J/(h*pi*sq(p.r));p.vz=0;
  double slip=p.k==1?.36:p.k==2?.28:.18;
  p.vx=(p.vx-a.vx)*slip;p.vy=(p.vy-a.vy)*slip;p.flow=0;
  if(wet(p.k))p.spread=.25;
  if(f.blade && p.k==3)trace[int(f.blade)-21].landing=p.J;
 }
 void spill(Part &p,Body&a){
  // Finite parcels on an inclined, flared side. Static angle depends on
  // depth within the reservoir and local material. Bottom friction resists flow.
  double sn=sin(a.a),cs=cos(a.a);
  double slope=wet(p.k)?.068:(p.k==1?.24:.37);
  double r=a.r,edge=sqrt(max(.000001,sq(r)-sq(p.y)));
  double fall=max(0.,sn-slope*max(0.,cs));
  if(a.a<.03||fall<=0)return;
  double vx=min(.43,p.vx+g*h*fall);
  double threshold=atan2(max(0.,a.rim-p.z-p.H*.4),max(.002,edge-p.x));
  // material reservoir: head must first rise above the low lip
  if(p.flow==0&&a.a<threshold*.83+.06)return;
  if(p.flow==0){p.flow=1;p.slip=p.x;p.turn=p.z;}
  if(a.r>.075){p.y*=exp(-3.8*h);edge=sqrt(max(.000001,sq(r)-sq(p.y)));}
  double dx=max(.002,edge-p.slip);
  double dist=hypot(dx,a.rim-p.turn);
  p.vx=vx;p.x+=h*vx*dx/dist;
  double u0=sat((p.x-p.slip)/dx);
  p.z=p.turn+(a.rim-p.turn)*u0*u0;
  if(p.x<edge)return;
  double x=edge*cs+a.rim*sn,z=-edge*sn+a.rim*cs;
  double throwV=vx*(dx*cs+(a.rim-p.turn)*sn)/dist;
  p.x=a.x+x;p.y+=a.y;p.z=a.z+z;
  p.vx=a.vx+throwV+.25*a.w*z;
  p.vy=a.vy+.07*sin(1.71*p.id);
  p.vz=a.vz+vx*((a.rim-p.turn)*cs-dx*sn)/dist-a.w*x;
  p.on=-1;p.flow=0;p.turn=0;p.slip=0;
  a.F+=p.m;
 }
 void stir(Part&p,Body&a){
  for(int t:{23,24}){
   Body &s=B[t];if(!s.held)continue;
   double x=p.x+a.x-s.x,y=p.y+a.y-s.y,z=s.z-a.z-p.z;
   if(z>p.H+.001||z<-.009)continue;
   double d=hypot(x,y),D=p.r+s.r;
   if(d>=D||d<1e-8)continue;
   double rel=((s.vx-p.vx)*x+(s.vy-p.vy)*y)/d;
   double F=min(.95,p.m*max(0.,720*(D-d)+19*rel));
   double J=h*F;
   p.vx+=J*x/(d*p.m);p.vy+=J*y/(d*p.m);
   s.S+=J;a.S+=J;
   double W=J*abs(rel);u[23]+=W;p.pressure+=F/(p.r*p.H*2);
   if(p.k==1&&z<.012){
    p.turn+=J*.57/(p.m*p.r);
    if(p.turn>1.15&&p.vz<=0&&p.z<=.001){
      p.vz=min(.46,.23+abs(rel)*.5);p.turn=0;p.slip=pi;
    }
   }
  }
 }
 void contained(Part&p,int j){
  Body &a=B[j];double fric=p.k==1?.31:p.k==2?.23:.44;
  if(j==3||j==4)stir(p,a);
  double slow=max(0.,1-fric*g*h/max(.00001,hypot(p.vx,p.vy)));
  p.vx*=slow;p.vy*=slow;p.x+=h*p.vx;p.y+=h*p.vy;
  if(p.k==1&&p.slip>0){
   double ang=min(p.slip,h*53);p.roll+=ang;p.slip-=ang;
  }
  if(wet(p.k))p.spread+=h*4*(1-p.spread);
  if(j==3||j==4){
   double pad=p.k==3?.026:p.r;
   if(j==3){
    double R=hypot(p.x,p.y);if(R>a.r-pad){
     double f=(a.r-pad)/R;p.x*=f;p.y*=f;p.vx*=.35;p.vy*=.35;
    }
   }else{
    if(abs(p.x)>a.r-pad)p.vx*=-.25;
    if(abs(p.y)>a.d-pad)p.vy*=-.25;
    p.x=lim(p.x,a.r-pad);p.y=lim(p.y,a.d-pad);
   }
  }
 }
 void contacts(){
  // Solve steric constraints between halves and between leek clusters.
  for(int pass=0;pass<4;pass++)for(int i:solids){
   Part&p=P[i];int j=p.on;if(!(j>=3&&j<=6)||p.k>2||B[j].a>.015)continue;
   // The stirred parcels have now established their in-plane static
   // friction contacts. A 2-D spread correction cannot represent their
   // vertically staggered packing on the tray and on the plate.
   if(mode[i].active)continue;
   for(int l=1;l<i;l++){
    Part&q=P[l];if(q.on!=j||q.k!=p.k||abs(p.z-q.z)>.013)continue;
    double r=(q.r+p.r)*(p.k==1?.985:.76),x=p.x-q.x,y=p.y-q.y;
    if(abs(x)>=r||abs(y)>=r)continue;
    double d=hypot(x,y);if(d>=r||d<1e-9)continue;
    double f=.5*(r-d)/d;p.x+=x*f;p.y+=y*f;q.x-=x*f;q.y-=y*f;
    double dv=min(0.,((p.vx-q.vx)*x+(p.vy-q.vy)*y)/(d*d))*.52;
    p.vx-=x*dv;p.vy-=y*dv;q.vx+=x*dv;q.vy+=y*dv;
   }
   if(j==4){p.x=lim(p.x,B[4].r-p.r);p.y=lim(p.y,B[4].d-p.r);}
   else{double f=min(1.,(B[j].r-(j>=5?.012:0)-p.r)/max(1e-8,hypot(p.x,p.y)));p.x*=f;p.y*=f;}
  }
 }
 // Vertical unilateral contact while a horizontal backstop strips the
 // portion. The fish can settle onto the moving metal as the food under it
 // leaves. Preserve its downward velocity if the edge passes during descent.
 void strip_contact(int i){
  Part &p=P[i];const Foot &f=foot[i];int j=f.blade;
  Body &a=B[j];Sample &s=trace[j-21];
  if(p.on==j && a.held){
   double floor=mode[i].active?height(i,j):max(-f.bottom,bed(p,j,p.x,p.y));
   if(p.k==3){
    for(int l=1;l<n-1;l++){
     if(foot[l].blade!=j || foot[l].rise<=0)continue;
     Part &q=P[l];
     double z=q.z+(q.on>0?B[int(q.on)].z:0.);
     floor=max(floor,z-a.z+foot[l].rise);
    }
   }
   double v=p.vz-g*h;
   p.z+=v*h;p.vz=v;
   if(p.z<=floor){
    double J=p.m*max(0.,-v);
    p.z=floor;p.vz=0;
    a.J+=max(0.,J-p.m*g*h);
    if(p.k==3)s.normal=J/h;
   }
  }
  if(p.k==3){
   double y=p.y,z=p.z;
   if(p.on>0)y+=B[int(p.on)].y,z+=B[int(p.on)].z;
   s.support=p.on;s.centre=y-a.y;s.tail=s.centre-f.tail;
   s.edge=a.d;s.gap=s.tail-a.d;s.underside=z+f.bottom;s.blade_z=a.z;
  }
 }
 void mechanical(){
  load();for(int j=1;j<M;j++)move(j);
  Body &pot=B[1],&col=B[2],&tr=B[4],&gr=B[25];
  Part &water=P[0],&drain=P[n-1];
  // Immersed perforated insert. Drain via net open area with residual film.
  double area=pi*sq(pot.r),level=pot.z+(water.m+drain.m)/(1000*area);
  if(hypot(col.x-pot.x,col.y-pot.y)<.012&&col.z<level){
   level+=.00023/area;
   double entrained=max(0.,(level-col.z)*pi*sq(col.r)*560);
   double gain=clamp(entrained-drain.m,-drain.m,min(water.m,.007));
   drain.c=drain.b=drain.t=water.c;
   water.m-=gain;drain.m+=gain;
  }else if(drain.m>0){
   double dm=min(drain.m,h*.0038*620*sqrt(2*g*drain.m/(1000*pi*sq(col.r))));
   drain.m-=dm;water.m+=dm;col.F+=dm;u[21]+=dm;
  }
  // This parcel borrows water from the pot. Its issued mass is zero.
  // Wetness follows actual water retention, never a ratio to initial mass.
  drain.wet=drain.m>0?1.:0.;
  u[11]=level-pot.z;u[20]=drain.m;
  for(int i=1;i<n-1;i++){
   Part&p=P[i];int j=p.on;p.pressure*=.88;
   if(j<0){flight(p);continue;}
   if(j==0)continue;
   Body&a=B[j];
   if(i==int(u[7])&&j!=25&&gr.held&&hypot(gr.x-p.x-a.x,gr.y-p.y-a.y)<.009&&abs(gr.z-a.z-p.z)<.009){
    // Opposed pads. Closing force capped at 4 N per side.
    p.x+=a.x-gr.x;p.y+=a.y-gr.y;p.z+=a.z-gr.z;p.on=25;gr.grip=min(4.,p.m*25);
    continue;
   }
   if(j==25){
    // A real second grasp over the plate. Keep the jaw force only while
    // the measured trailing edge is still above the withdrawing liner.
    int blade=foot[i].blade;
    if(blade && p.k==3){
      auto& a=B[blade];auto& s=trace[blade-21];
      if(gr.y+p.y-foot[i].tail>a.y+a.d+.001)u[7]=-1;
      if(i!=int(u[7]))s.released=1;
      else {
        loads[i].pad=p.m*gr.fz/(gr.m+gr.L/g);
        loads[i].grip=gr.grip;
        s.normal=loads[i].pad;
      }
    }
    p.pressure=gr.grip/.00072;
    if(i!=int(u[7])||2*.67*gr.grip<p.m*hypot(hypot(gr.fx,gr.fy),gr.fz)/(gr.m+gr.L/g)){
     p.x+=gr.x;p.y+=gr.y;p.z+=gr.z;p.vx=gr.vx;p.vy=gr.vy;p.vz=gr.vz;p.on=-1;gr.grip=0;
    }
    continue;
   }
   if(j==4){
    for(int l:{21,22}){
     Body&s=B[l]; if(!s.held||s.z<tr.z+.00081||s.z>tr.z+.005)continue;
     if(abs(s.y-tr.y-p.y)<.119&&abs(s.x-tr.x-p.x)<.05651){
       p.on=l;p.x+=tr.x-s.x;p.y+=tr.y-s.y;p.z-=.0008;break;
     }
    }
    if(p.on!=4)continue;
   }
   if(j==21||j==22){
    // Flat blade withdraws along -Y. A bounded stop resists sliding
    // on the receiving side, over the dish only.
    int k=j-16;Body&d=B[k];double x=a.x+p.x-d.x,y=a.y+p.y-d.y;
    if(foot[i].blade==j&&a.z-d.z<.024&&a.vy<-.001&&inside(k,x,y)){
      double drag=p.m*g*.23;
      // Static stop balances Coulomb drag once sliding starts.
      double stop=min(.85,drag);
      a.S+=h*min(drag,stop);p.y-=h*a.vy*min(1.,stop/drag);
      if(p.k==3){trace[j-21].stop=stop;trace[j-21].shear=drag;}
      if(p.y-foot[i].tail>a.d){
        if(p.k==3)trace[j-21].released=1;
        p.x+=a.x;p.y+=a.y;p.z+=a.z;p.on=-1;p.vx=p.vy=0;p.vz+=a.vz;
      }
    }continue;
   }
   if(a.a>.015&&(j==2||j==3||j>=9)){spill(p,a);continue;}
   if((j==3||j==4||j==5||j==6)&&p.k!=4)contained(p,j);
  }
  contacts();
  for(int i=1;i<n-1;i++){
   Part&p=P[i];int j=p.on;
   if(j<3||j>6||p.k==4||B[j].a>.015)continue;
   if(p.k>2&&p.k!=3&&j<5&&p.vz==0&&abs(p.vx)+abs(p.vy)<1e-8&&!B[23].held&&!B[24].held)continue;
   if(mode[i].active&&p.k==3&&j>=5){rest(i,j);continue;}
   double z=bed(p,j,p.x,p.y);
   p.vz-=g*h;p.z+=h*p.vz;
   if(p.z<=z){if(p.vz<-.08)B[j].J+=p.m*abs(p.vz);p.z=z;p.vz=0;}
   p.pressure=max(p.pressure,p.m*g/(pi*sq(p.r)*.65));
   if(j==4&&tr.x>1.62&&tr.z<.70)u[28]=min(u[28],.726-tr.z-p.z-p.H);
   u[29]=min(u[29],p.z);
  }
  // Route the downward reaction through the nested rings and potatoes.
  // The aggregate is already included once in the receiving scale's load.
  for(int i=n-2;i>=1;--i){
    auto&p=P[i];int j=p.on;
    if(j<5||j>6||!mode[i].active||p.k>2)continue;
    int base=-1;
    double top=height(i,j,&base);
    if(p.z<=top+1.e-7){
      double force=p.m*g+loads[i].received;
      loads[i].bed=force;
      if(base>0)loads[base].received+=force;
      p.pressure=max(p.pressure,force/(pi*sq(p.r)*.65));
    }
  }
  for(int i=1;i<n-1;i++)if(foot[i].blade && (P[i].on==foot[i].blade||P[i].k==3))strip_contact(i);
 }
 void thermal(double dt){
  Body &pot=B[1],&col=B[2],&pan=B[3],&tr=B[4],&jug=B[10];
  Part&water=P[0];
  u[0]+=dt*((u[2]>0?u[2]:21)-u[0])/(u[2]>0?60:540);
  u[1]+=dt*((u[3]>0?u[3]:u[0])-u[1])/9;
  auto hot=[](Body&a,double x,double y){return abs(a.x-x)<.018&&abs(a.y-y)<.018&&a.z<1.002;};
  bool oven=tr.x>1.81&&abs(tr.y+1.155)<.13&&tr.z<.68&&tr.z>.60;
  double hotW=hot(pot,1.784,-1.457)?u[4]:0;
  double potq=min(hotW,max(0.,(105-water.c)*75.));
  double q=potq-1.6*(water.c-21);
  bool submerged=col.z<pot.z+u[11]&&abs(col.x-pot.x)<.02&&abs(col.y-pot.y)<.02;
  double fry=hot(pan,1.784,-1.155)?u[5]:0;
  double kettle=hot(jug,1.784,-.853)?u[6]:0;
  double panQ=min(980.,max(0.,(fry-pan.T)*22.))-2.35*(pan.T-21);
  double jugQ=min(340.,max(0.,(kettle-jug.T)*24.))-.55*(jug.T-21);
  double trayQ=(oven?6.7:1.18)*((oven?u[0]:21)-tr.T);
  double grill=oven?max(0.,(u[1]-280)*.009):0;
  double mixM=0,mixE=0,sauce=0,boil=0;
  for(int i=1;i<n-1;i++){
   auto&p=P[i];if(p.on==3&&p.k!=5){mixM+=p.m;mixE+=p.c*p.m;if(p.k==6||p.k==12)sauce+=p.m;}
  }
  double mix=mixE/max(1e-12,mixM);
  for(int i=1;i<n;i++){
   Part&p=P[i];int j=p.on,k=p.k;
   if(p.m<1e-10)continue;
   bool fish=k==3,tuber=k==1;
   double cp=(fish?3480:tuber?3600:k==5?1980:3860), C=cp*p.m,cb=C*.22,cc=C*.56;
   double kb=fish?C/1950.:tuber?C/305.:C/8.;
   double base=21,top=21,Hb=C/2200,Ht=C/1600,local=variation[i];
   if(j==1||j==2&&submerged){base=top=water.c;Hb=Ht=C/24.;}
   if(j==2&&!submerged){Hb=Ht=C/1050.;}
   if(j==7)base=B[7].T,Hb=C/185.,Ht=C/1300.;
   if(j==3){
    base=pan.T;top=21;
    Hb=C*(1+local)/(sauce>.015?11.:32.);
    Ht=C/450.;
   }
   if(j==10){base=jug.T;Hb=C/13.;Ht=C/700.;}
   if(j==4){
    base=tr.T;top=oven?u[0]:21;
    Hb=C*(1+local)/(fish?385.:tuber?690.:510.);
    Ht=C*(1+local)/(oven?(fish?800.:tuber?1300.:670.):650.);
    if(fish)base=min(base,102.);
   }
   if(j==5||j==6){base=B[j].T;Hb=C/500.;Ht=C/680.;}
   if(j==21||j==22)base=tr.T,Hb=C/540.;
   double bot=Hb*(base-p.b),up=Ht*(top-p.t);
   if(j==2&&submerged)q-=bot+up;
   if(j==3)panQ-=bot;
   if(j==10)jugQ-=bot;
   if(j==4)trayQ-=bot;
   double ray=j==4?grill*(fish?.013:tuber?.0012:.001)*C*(1+local):0;
   if(oven&&j==4){
     if(grill>0)p.grill+=dt*(ray+bot+up);else p.roast+=dt*(bot+up);
   }

   double exchange=j==3&&sauce>.015&&k!=5?(mix-p.c)*C*.28:0;
   double a=kb*(p.b-p.c),b=kb*(p.t-p.c);
   p.b+=dt*(bot-a)/cb;p.t+=dt*(up+ray-b)/cb;p.c+=dt*(a+b+exchange)/cc;
   if(j==3&&sauce>.06&&p.b>100&&p.k==6)u[24]+=dt*p.m;
   p.Q+=dt*(bot+up+ray+exchange);
   if(!submerged||j!=2){
    double latent=2260000.,loss=0;
    const double fraction=1-exp(-dt*(j==3&&sauce>.015?2.:tuber?.013:fish?.011:.24));
    for(double *v:{&p.b,&p.t}){
     double bound=k==5||k==9||k==10?0:(k==1?.45:fish?.23:k==2?.42:.85);
     double cap=max(0.,p.m0*bound-p.evap-loss);
     double dm=min(cap,max(0.,*v-100.)*cb/latent*fraction);
     if(k==1&&j==2)dm+=min(max(0.,cap-dm),dt*p.m0*sat((*v-38)/60)*.000095);
     *v-=dm*latent/cb;loss+=dm;
    }
    if(tuber&&p.c>99&&p.m>.5*p.m0){
      double dm=(p.c-99)*cc/latent;
      loss+=dm;p.c-=dm*latent/cc;
    }
    p.evap+=loss;p.m-=loss;
    if(j==3||j==4)boil+=loss;
    if(p.m0>0)p.wet=sat(1-p.evap/(p.m0*(fish?.14:tuber?.17:.55)));
   }
   if(k==1||k==2||k==3||k==11){
    double K=max(0.,p.c-(fish?43.:tuber?64.:57.))/(fish?625.:tuber?3750.:2100.);
    p.set+=(1-p.set)*(1-exp(-dt*K));
    double H=max(p.b,p.t);
    p.brown+=(1-p.brown)*(1-exp(-dt*max(0.,H-(fish?105.:109.))/(fish?17000.:10500.)));
   }
  }
  double cap=410.+4180*(water.m+P[n-1].m);
  water.c+=dt*q/cap;
  double vap=min(water.m,max(0.,water.c-100.)*cap/2260000.);
  water.m-=vap;water.evap+=vap;water.c-=vap*2260000/cap;water.b=water.t=pot.T=water.c;
  water.Q+=dt*potq;pot.power=potq;
  if(submerged)col.T=water.c;else col.T+=dt*(21-col.T)/120.;
  pan.T+=dt*panQ/410.;tr.T+=dt*trayQ/416.;jug.T+=dt*jugQ/116.;
  pan.Q+=dt*panQ;tr.Q+=dt*trayQ;
  u[12]=vap/dt;u[13]=boil/dt;u[14]=mix;u[15]=sauce;u[16]=grill;
  u[17]+=dt*oven;u[18]+=dt*(oven&&grill>0);
  u[19]=max(u[19],sauce>.095?mix:0.);
 }
};
extern "C" void tick(Body*b,int m,Part*p,int n,double*u,int steps,int sub,Foot*foot,Sample*out,Mode*mode,Pair*pairs,int count,Load*load){
 Sim s{b,m,p,n,u,foot,out,mode,pairs,count,load};s.index();
 for(int j=1;j<m;j++)b[j].J=b[j].S=b[j].F=0;
 if(!sub){
   u[28]=1;u[29]=0;s.load();return;
 }
 for(int i=0;i<sub;i++){
  s.loads=load+n*i;fill(s.loads,s.loads+n,Load{});
  s.trace=out+2*i;s.trace[0]=s.trace[1]=Sample{};
  s.mechanical();
 }
 for(int i=0;i<steps;i++)s.thermal(.05);
 s.load();
}
// Rasterize material coordinates with perspective correction, checked against
// native optical-Z at the *same* pixel centres. Never assign hidden core values.
extern "C" void surface(float *v,int *faces,int count,float *T,int *ids,float *depth,float *buffer,unsigned short *image,unsigned short *labels,float *visibleC){
 for(int f=0;f<count;f++){
   int i=faces[3*f],j=faces[3*f+1],k=faces[3*f+2];auto a=v+3*i,b=v+3*j,c=v+3*k;
   if(min({a[2],b[2],c[2]})<.012)continue;
   float x=b[0]-a[0],y=b[1]-a[1],X=c[0]-a[0],Y=c[1]-a[1],det=x*Y-y*X;
   if(abs(det)<1e-8)continue;
   int left=max(0,(int)ceil(min({a[0],b[0],c[0]}))),right=min(287,(int)floor(max({a[0],b[0],c[0]})));
   int top=max(0,(int)ceil(min({a[1],b[1],c[1]}))),end=min(161,(int)floor(max({a[1],b[1],c[1]})));
   for(int q=top;q<=end;q++)for(int p=left;p<=right;p++){
     float dx=p-a[0],dy=q-a[1],w=(dx*Y-dy*X)/det,r=(dy*x-dx*y)/det,s=1-w-r;
     if(min({w,r,s})<-.00001)continue;
     int t=q*288+p;
     w/=b[2];r/=c[2];s/=a[2];
     float z=1/(s+w+r);
     if(z>=buffer[t])continue;
     buffer[t]=z;
     if(!isfinite(depth[t])||abs(depth[t]-z)>.0025f){image[t]=labels[t]=0;visibleC[t]=NAN;continue;}
     visibleC[t]=z*(s*T[i]+w*T[j]+r*T[k]);
     double ck=round((273.15+visibleC[t])*100);
     image[t]=ck>=1&&ck<=65535?(unsigned short)ck:0;
     labels[t]=ids[i]<0?-ids[i]:100+ids[i];
   }
 }
}

// Orthographic contact map from the same triangles consumed by the renderer.
// Pairs are local to a participant's bounding box.
extern "C" void envelope(double*v,int*tri,int count,int w,int h,double*lo,double*hi){
 for(int t=0;t<count;t++){
   auto a=v+3*tri[t*3],b=v+3*tri[t*3+1],c=v+3*tri[t*3+2];
   double x=b[0]-a[0],y=b[1]-a[1],X=c[0]-a[0],Y=c[1]-a[1],det=x*Y-y*X;
   if(abs(det)<1e-10)continue;
   int left=max(0,(int)ceil(min({a[0],b[0],c[0]}))),right=min(w-1,(int)floor(max({a[0],b[0],c[0]})));
   int top=max(0,(int)ceil(min({a[1],b[1],c[1]}))),end=min(h-1,(int)floor(max({a[1],b[1],c[1]})));
   for(int j=top;j<=end;j++)for(int i=left;i<=right;i++){
     double dx=i-a[0],dy=j-a[1],r=(dx*Y-dy*X)/det,s=(dy*x-dx*y)/det;
     if(min({r,s,1-r-s})< -1e-9) continue;
     double z=a[2]+r*(b[2]-a[2])+s*(c[2]-a[2]);
     int k=j*w+i;lo[k]=min(lo[k],z);hi[k]=max(hi[k],z);
   }
 }
}

// Position-only evaluation for contact sampling, in the same material
// coordinates as Batch.update. Round once to the published float vertices.
extern "C" void coated_vertices(int n,const double *src,const double *factor,
 const int *ids,const Part *P,const Body *B,const Mode *modes,const double *film,double *out,const unsigned char *active){
 // Body transform, roll and shrinkage are shared by all vertices of
 // a parcel for this solve. Keep the original double arithmetic order.
 struct Local {double scale,cs,sn,ca,sa,cr,sr;};
 vector<Local> cache(ids[n-1]+1);
 for(int i=0;i<n;){
   int id=ids[i];auto &p=P[id];auto &a=B[max(0,int(p.on))];
   if(active[id])cache[id]={cbrt(max(.05,p.m/max(1.e-9,p.m0))),
       cos(p.yaw),sin(p.yaw),cos(a.a),sin(a.a),cos(p.roll),sin(p.roll)};
   i=upper_bound(ids+i,ids+n,id)-ids;
 }
 #pragma omp parallel for num_threads(4) schedule(static) if(n>=30000)
 for(int i=0;i<n;i++){
   if(!active[ids[i]])continue;
   int id=ids[i];auto&p=P[id];auto&a=B[max(0,int(p.on))];auto&t=modes[id];
   double x=src[3*i],y=src[3*i+1],z=src[3*i+2],H=p.H,conv=p.set;
   const Local &q=cache[id];
   double scale=q.scale,oil=film[2*id],cream=film[2*id+1];
   if(p.k==3){
     double opening=conv*factor[i];
     x*=1-.05*conv;y*=1-.065*conv;
     z*=(1+.045*conv-.000006*min(12000.,p.pressure))*scale;
     z-=opening*.00165*max(0.,src[3*i+2]/H);x*=1-.037*opening;
     double high=sat(z/H),X=src[3*i],Y=src[3*i+1];
     double patch=.49+.25*sin(172*Y+cos(207*X+id))+.18*cos(280*X-95*Y);
     double wick=sat((.12+.56*opening+.31*patch+.25-high)*2);
     z+=min(.00028,cream*(.13+1.48*wick)*(.5+.93*patch))*high;
   }else if(p.k==1||p.k==2){
     if(p.k==1){
       x*=scale;y*=scale;z=z*scale-.5*scale*H;
       double sn=q.sr,cs=q.cr,Y=y;
       y=Y*cs-z*sn;z=Y*sn+z*cs+scale*H*(.5+.5*abs(sn));
     }else{
       z*=scale*(1-.34*conv);y*=1-.16*conv;
       x+=.0011*conv*sin(406*src[3*i+1]+id);
       z*=1-.24*conv*(.5+.5*sin(292*src[3*i]+id));
     }
     double high=sat(z/H);
     double mottling=sin(323*x+id+1.4*cos(184*y))+cos(503*y+1.8*sin(276*z+id));
     double wet=min(.00032,cream*clamp(.83+.29*mottling+(.49-high)*.65,.17,1.64)+oil);
     double f=1+wet*(p.k==2?factor[i]:1.)/p.r;
     x*=f;y*=f;z+=wet*high;
   }else{x*=scale;y*=scale;z*=scale;}
   double cs=q.cs,sn=q.sn;
   double X=x*cs-y*sn+p.x,Y=x*sn+y*cs+p.y;z+=p.z;
   if(p.k==3)z+=(X-p.x-t.cx)*t.sx+(Y-p.y-t.cy)*t.sy;
   cs=q.ca;sn=q.sa;
   out[3*i]=float(cs*X+sn*z+a.x);out[3*i+1]=float(Y+a.y);out[3*i+2]=float(-sn*X+cs*z+a.z);
 }
}

// Project disjoint material regions independently. The two passes preserve
// the original grid origin, per-region triangle order and double precision.
extern "C" void contact_grid(double *v,int n,double x,double y,double z,double pitch,int *box){
 double l=INFINITY,b=INFINITY;
 for(int i=0;i<n;i++,v+=3){
   v[0]=(v[0]-x)/pitch;v[1]=(v[1]-y)/pitch;v[2]-=z;
   l=min(l,v[0]);b=min(b,v[1]);
 }
 box[0]=int(floor(l))-3;box[1]=int(floor(b))-3;
 double r=0,t=0;
 for(int i=0;i<n;i++){
   v-=3;v[0]-=box[0];v[1]-=box[1];r=max(r,v[0]);t=max(t,v[1]);
 }
 box[2]=int(ceil(r))+4;box[3]=int(ceil(t))+4;
}
#include <cstdint>
// Same centred five-sample square as minimum_filter(size=5). At the
// edge, reflected duplicates do not change a minimum. Keep raw bottom and
// top grids for the inertia integrals. Each job has its own scratch.
static void apron(int w,int h,const double *lo,double *out){
 vector<double> tmp(size_t(w)*h);
 for(int y=0;y<h;y++){
   auto row=lo+y*w;auto dst=tmp.data()+y*w;
   dst[0]=min({row[0],row[1],row[2]});dst[1]=min(dst[0],row[3]);
   for(int x=2;x<w-2;x++)dst[x]=min(min(row[x-2],row[x-1]),min(row[x],min(row[x+1],row[x+2])));
   dst[w-1]=min({row[w-1],row[w-2],row[w-3]});dst[w-2]=min(dst[w-1],row[w-4]);
 }
 for(int y=0;y<h;y++){
   auto a=tmp.data()+max(0,y-2)*w,b=tmp.data()+max(0,y-1)*w,c=tmp.data()+y*w;
   auto d=tmp.data()+min(h-1,y+1)*w,e=tmp.data()+min(h-1,y+2)*w;
   for(int x=0;x<w;x++)out[y*w+x]=min(min(a[x],b[x]),min(c[x],min(d[x],e[x])));
 }
}
extern "C" void envelopes(int n,const uintptr_t *entries){
 #pragma omp parallel for num_threads(4) schedule(dynamic,1)
 for(int i=0;i<n;i++){
   auto a=entries+8*i;
   envelope((double*)a[0],(int*)a[1],int(a[2]),int(a[3]),int(a[4]),(double*)a[5],(double*)a[6]);
   if(a[7])apron(int(a[3]),int(a[4]),(double*)a[5],(double*)a[7]);
 }
}

// CPU staging, independent of all physics state writes. The un-deformed
// rigid batches use exactly the same support transform and float output
// as surfaces.Batch.update. Hoist per-body trigonometry out of the loop.
extern "C" void rigid106(int n,const double*src,const int*ids,
                         const Body* bodies,float*xyz,float*temp){
 double s[28],c[28];
 for(int j=0;j<28;j++){s[j]=sin(bodies[j].a);c[j]=cos(bodies[j].a);}
 for(int i=0;i<n;i++){
    int j=-ids[i]; auto& body=bodies[j];
    double x=src[3*i],y=src[3*i+1],z=src[3*i+2];
    xyz[3*i]=float(c[j]*x+s[j]*z+body.x);
    xyz[3*i+1]=float(y+body.y);
    xyz[3*i+2]=float(-s[j]*x+c[j]*z+body.z);
    temp[i]=float(body.T);
 }
}
