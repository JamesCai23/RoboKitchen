// Rod contacts, open containers, finite-volume support and depth-tested thermography.
#include <cmath>
#include <vector>
#include <algorithm>
using namespace std;
struct V {
 double x,y,z;
 V operator+(V b)const{return{x+b.x,y+b.y,z+b.z};}
 V operator-(V b)const{return{x-b.x,y-b.y,z-b.z};}
 V operator*(double k)const{return{k*x,k*y,k*z};}
 double l2()const{return x*x+y*y+z*z;}
};
struct Pose{V o; double a;};
struct Frame {
 V o; double a,s,c;
 Frame(Pose p):o(p.o),a(p.a),s(sin(p.a)),c(cos(p.a)){}
 V up()const{return {s,0,c};}
 V right()const{return {c,0,-s};}
 V local(V p)const{V q=p-o;return {q.x*c-q.z*s,q.y,q.z*c+q.x*s};}
 V global(V p)const{return o+right()*p.x+up()*p.z+V{0,p.y,0};}
};
static constexpr int K=7;
// Node-radius offset of the curved maple bowl. The z support of the
// uninflated contact surface is exactly centre - rz, as on the mesh.
struct Spoon {
 double rx,ry,rz,centre,curve;
 V separate(V d,double R,double floor)const{
  if(fabs(d.x)>.055 || fabs(d.y)>.024 || d.z<centre-rz-R || d.z>.15)return d;
  double x=d.x/(rx+R),y=(d.y-curve*x*x)/(ry+R),z=(d.z-centre)/(rz+R);
  double n2=x*x+y*y+z*z;
  if(n2<1.){
   double inv=1./sqrt(max(1e-18,n2));
   // A trapped ribbon must slide sideways instead of crossing the pan.
   double h=max(z*inv,(floor-centre)/(rz+R));
   double r=sqrt(max(0.,1.-h*h));
   double span=hypot(x,y);
   x=span>1e-10?x*r/span:0.;
   y=span>1e-10?y*r/span:r;
   d={x*(rx+R),y*(ry+R)+curve*x*x,centre+h*(rz+R)};
  }
  // Inclined shaft above the bowl, tapering toward the neck.
  if(d.z>.012){
   double u=clamp((-.064*d.x+.235*(d.z-.018))/(.064*.064+.235*.235),0.,1.);
   V stem={-.064*u,0.,.018+.235*u},v=d-stem;
   double a=.006+.0025*u-.002*exp(-65*u)+R,l=sqrt(v.l2());
   if(l<a)d=stem+(l>1e-10?v*(a/l):V{0.,a,0.});
  }
  return d;
 }
};
#include "neighbourhood.hpp"
extern "C" void rods(int N,V* p,V* v,double* L,int* loc,double* soft,double* mass,
 Pose* frames,double* info,const Spoon* spoon,double dt,int it,int onionBegin){
 // loc -1 held in cutting frame, 1 or 2 on board, 3 air over hob, 4 in saucepan, 5 decanted, 6 bowl
 Frame A=frames[0],B=frames[1],P=frames[2],D=frames[3]; V S=frames[4].o;
 // One synchronous food solver per trial. All six workers share the grid.
 static contact::Grid bins;
 static V prev[9716],collision[9716];
 static double r[9716],motion[9716];
 static double rest[9716][2],preferred[9716];
 if(N!=9716||it!=5)abort();
 double force=0,work=0,pressure=0,vmax=0;
 #pragma omp parallel num_threads(6) reduction(+:force,work,pressure) reduction(max:vmax)
 {
 #pragma omp for schedule(static)
 for(int i=0;i<N;i++){
  if(loc[i]<0)continue;
  prev[i]=p[i];collision[i]={};
  r[i]=(.00497-.00096*soft[i/K])*clamp(sqrt(L[i*2]/.009),.75,1.035);
  motion[i]=v[i].l2();
  v[i].z-=9.81*dt;
  p[i]=p[i]+v[i]*dt;
  V q=p[i]*95.;
  bins.cell[i]=contact::key(floor(q.x),floor(q.y),floor(q.z));
  // Thermal state is constant during the five mechanical sweeps.
  double scale=1-soft[i/K]*.065;
  rest[i][0]=L[2*i]*scale;
  rest[i][1]=L[2*i+1]*scale;
  if(i>=onionBegin&&i%K>0&&i%K<K-1){
   double a=L[2*(i-1)],b=L[2*i],chord=L[2*(i-1)+1];
   preferred[i]=sqrt(max(0.,2*(a*a+b*b)-chord*chord))*(1-.16*soft[i/K]);
  }
 }
 #pragma omp single
 { bins.partition(N,loc); }
 #pragma omp for schedule(static)
 for(int i=0;i<N;i++)if(loc[i]>=0)
    bins.nodes[bins.offset[i]]={p[i],prev[i],r[i],i,i/K};
 for(int phase=0;phase<8;++phase){
  #pragma omp for schedule(dynamic,1) nowait
  for(int at=0;at<bins.count[phase];++at)bins.candidates(bins.jobs[phase][at]);
 }
 #pragma omp barrier
 int tid=omp_get_thread_num();
 #pragma omp for
 for(int phase=0;phase<8;phase++)bins.balance(phase,omp_get_num_threads());
 for(int rep=0;rep<it;rep++){
  for(int phase=0;phase<8;++phase){
   // No cross-tile writes within a phase. Synchronize before a node
   // can be owned by one of the neighbouring tiles.
   for(int at=bins.split[phase][tid];at<bins.split[phase][tid+1];++at){
    auto &job=bins.jobs[phase][at];
    for(int j=0;j<job.used;j++){
     auto edge=job.pairs[j];
     auto &a=bins.nodes[edge.i],&b=bins.nodes[edge.j];
     V n=a.p-b.p;double l2=n.l2(),r0=a.r+b.r;
     if(l2<r0*r0&&l2>1e-16){
      double len=sqrt(l2);
      V c=n*(.28*(r0/len-1))-(n-(a.prev-b.prev))*.065;
      a.p=a.p+c;b.p=b.p-c;
      pressure+=mass[max(a.id,b.id)/K]/K*(r0-len)*.28/(dt*dt);
     }
    }
   }
   #pragma omp barrier
  }
  // Intra-ribbon bending is ordered. Only distinct ribbons may run
  // concurrently. Support projection follows all bonds of that ribbon.
  #pragma omp for schedule(static)
  for(int first=0;first<N;first+=K){
   if(loc[first]<0)continue;
   for(int i=first;i<first+K;i++)p[i]=bins.nodes[bins.offset[i]].p;
   for(int i=first;i<first+K;++i){
    for(int d=1;d<=2&&i%K+d<K;d++){
     V n=p[i+d]-p[i];double l=sqrt(n.l2()+1e-16);
     V c=n*((d==1?.46:.21-.14*soft[i/K])*(1-rest[i][d-1]/l));
     p[i]=p[i]+c;p[i+d]=p[i+d]-c;
    }
    if(i%K>0&&i%K<K-1){
     V bend=p[i-1]+p[i+1]-p[i]*2;
     // The raw onion has a non-zero preferred curvature. Derive its
     // second difference from the two segment lengths and chord.
     double gain=.055-.036*soft[i/K];
     if(i>=onionBegin){
      gain*=clamp(1.-preferred[i]/sqrt(bend.l2()+1e-16),-1.,1.);
     }
     V c=bend*gain;
     p[i]=p[i]+c;p[i-1]=p[i-1]-c*.5;p[i+1]=p[i+1]-c*.5;
    }
   }
   for(int i=first;i<first+K;++i){
    int& l=loc[i];double R=r[i]; V old=p[i];
    if(l==1||l==2){
     const Frame& t=l==1?A:B;double rad=l==1?.122:.083; V u=t.local(p[i]);
     if(u.x>rad) l=3;
     else {
      u.z=max(u.z,R);
      u.y=clamp(u.y,-rad+R,rad-R);u.x=max(-rad+R,u.x);
      if(u.z<=R+.0001) u.x-=.15*(u.x-t.local(prev[i]).x);
      p[i]=t.global(u);
     }
    }
    if(l==3&&P.local(p[i]).z<.115)l=4;
    if(l==4||l==5||l==6){
     if(l==4&&P.a>.7&&P.local(p[i]).z>.122)l=5;
     if(l==5&&D.local(p[i]).z<.075)l=6;
     if(l!=5){
      const Frame& t=l==4?P:D;
      V q=t.a==0?p[i]-t.o:t.local(p[i]); double rad=sqrt(q.x*q.x+q.y*q.y+1e-18);
      double bound=(l==4?.14:.123+.45*min(q.z,.075))-R;
      if(rad>bound){q.x*=bound/rad;q.y*=bound/rad;}
      q.z=max(q.z,R);
      if(l==4&&info[4]>0) q.z=min(q.z,.112-R);
      p[i]=t.a==0?q+t.o:t.global(q);
      if(l==4&&S.z<.17&&fabs(S.x-P.o.x)<.14&&fabs(S.y-P.o.y)<.14){
       V diff=p[i]-S;
       V c=spoon->separate(diff,R,P.o.z+R-S.z)-diff;
       force+=sqrt(c.l2())*mass[i/K]/(dt*dt*K);
       p[i]=p[i]+c;
      }
     }
    }
    V dp=p[i]-old;
    if(rep+1<it)bins.nodes[bins.offset[i]].p=p[i];
    collision[i]=collision[i]+dp;
    // Static constraint impulses carry weight without acoustic work.
    work+=sqrt(dp.l2()*(old-prev[i]).l2())*mass[i/K]/(K*dt*dt)*min(1.,motion[i]/.0064);
   }
  }
 }
 #pragma omp for schedule(static)
 for(int i=0;i<N;i++){
  if(loc[i]<0)continue;
  V vel=(p[i]-prev[i])*(1/dt);
  double speed=sqrt(vel.l2());
  double damp=(loc[i]==3||loc[i]==5)?.993:(loc[i]<3?.89:.78);
  if(collision[i].l2()>1.e-10)damp*=.76;
  // Film drag on supported tissue is relative to the moving pan.
  // Use its measured displacement, including rotation, over this solve.
  // Airborne strands and the stationary ceramic keep the world frame.
  if(loc[i]==4 && ((P.o-frames[5].o).l2()>0. || P.a!=frames[5].a)){
   Frame prior=frames[5];
   V surfaceVelocity=(P.global(prior.local(prev[i]))-prev[i])*(1./dt);
   V candidate=surfaceVelocity+(vel-surfaceVelocity)*damp;
   v[i]=candidate*min(1.,1.6/(sqrt(candidate.l2())+1e-10));
  }else v[i]=vel*min(damp,1.6/(speed+1e-10));vmax=max(vmax,sqrt(v[i].l2()));
 }
 }
 info[0]+=force;info[1]+=work;info[2]+=pressure;info[3]=vmax;
}
// Perspective-correct interpolation on current triangulated surface. Input optical x,y,z in native pixels & metres.
extern "C" void visible(int nf,int* f,double* xyzt,int* part,float* predicted,int* ids,float* temp){
 for(int t=0;t<nf;t++,f+=3){
  double *a=xyzt+4*f[0],*b=xyzt+4*f[1],*c=xyzt+4*f[2];
  if(min({a[2],b[2],c[2]})<.01)continue;
  int x0=max(0,(int)ceil((min({a[0],b[0],c[0]})-2.5)/4));
  int xe=min(287,(int)floor((max({a[0],b[0],c[0]})-2.5)/4));
  if(xe<x0)continue;
  int y0=max(0,(int)ceil((min({a[1],b[1],c[1]})-2.5)/4));
  int ye=min(161,(int)floor((max({a[1],b[1],c[1]})-2.5)/4));
  if(ye<y0)continue;
  double x1=b[0]-a[0],y1=b[1]-a[1],x2=c[0]-a[0],y2=c[1]-a[1];
  double det=x1*y2-x2*y1;if(abs(det)<1e-9)continue;
  for(int y=y0;y<=ye;y++)for(int x=x0;x<=xe;x++){
   double dx=x*4+2.5-a[0],dy=y*4+2.5-a[1];
   double u=(dx*y2-dy*x2)/det,v=(dy*x1-dx*y1)/det,w=1-u-v;
   if(min({u,v,w})<-.000001)continue;
   u/=b[2];v/=c[2];w/=a[2];double z=1/(u+v+w);int i=y*288+x;
   if(z<predicted[i]){predicted[i]=z;ids[i]=part[t];temp[i]=z*(u*b[3]+v*c[3]+w*a[3]);}
  }
 }
}


// Hold the current contact geometry fixed during one control, exactly as in
// Kitchen.thermal. Compute its boundary conductances once, still resolving
// every 50 ms material step, including saturation feedback and water exchange.
extern "C" void simmer(int N,int split,int steps,V* xyz,double* mass,double* tg,double* inner,
 double* water,double* soft,double* wet,double* acid,double* s,double* records){
 constexpr double dt=.05;
 auto& [metal,liq,lid,spice,tool,ev,hiss,cond,dissolve,melt,heat,env,elapsed,hold,dumped,
        sauce,film,drip,wat0,added,vin,power,panZ,covered,discard,cooking] =
      *reinterpret_cast<double (*)[26]>(s);
 struct Coeff{double hit,air;};
 static thread_local vector<Coeff> bc;bc.resize(N);
 double sumWater=0;
 for(int i=0;i<N;i++){
  double z=0;for(int j=0;j<K;j++)z+=xyz[i*K+j].z;
  z=max(0.,z/K-panZ);
  bc[i]={.32+exp(-z/.022)*2.+.23*covered,clamp(z/.068,0.,1.)*(covered?.00016:.00064)};
  sumWater+=water[i];
 }
 for(int j=0;j<steps;j++){
  double w=added+(wat0-sumWater)-ev-dumped-cond;
  double Q=power*dt,dQ=(metal-liq)*162*dt,shell=(metal-20)*1.13*dt;
  heat+=Q;metal+=(Q-dQ-shell)/538;env+=shell;
  double airSum=0,exchange=0,lo=1e6,hi=-1e6,core=1e6;
  for(int i=0;i<N;i++){
   double C=max(.01,mass[i]*96+water[i])*3.79,share=.38*C;
   double ex=(liq-tg[i])*bc[i].hit*share*dt/8.;
   double air=(tg[i]-20)*bc[i].air*C*dt;
   double conduct=(tg[i]-inner[i])*C*(.063+.023*(i>=split))*dt;
   tg[i]+=(ex-conduct-air)/share;inner[i]+=conduct/(C-share);
   lo=min(lo,tg[i]);hi=max(hi,tg[i]);core=min(core,inner[i]);airSum+=air;exchange+=ex;
  }
  env+=airSum;
  double steam=(liq-lid)*covered*3.1*dt,lidloss=(lid-20)*.94*dt;
  lid+=(steam-lidloss)/346.;env+=lidloss;
  double cap=max(76.,w*3.43),latent=(liq-20)*(covered?1.05:2.1)*dt;
  env+=latent;liq+=(dQ-exchange-steam-latent)/cap;
  double boiling=98.4+.95*min(1.,ev/114.);
  double g=min(max(0.,w-105.),max(0.,liq-boiling)*cap/2240.+max(0.,liq-67.)*.00052*dt*(covered?.09:1.));
  liq-=g*2240/cap;ev+=g;hiss+=g;
  cond+=max(0.,steam)*.00038-min(cond,cond*dt*.061);
  dissolve+=min(70-dissolve,(70-dissolve)*dt*.026);
  melt+=min(25-melt,max(0.,liq-31.)*.048*dt);
  spice+=(liq-spice)*dt*.038;tool+=(20-tool)*dt*.016;
  double acidity=min(1.,vin/max(100.,w)*4.65),capacity=0,minSoft=1,meanAcid=0;
  sumWater=0;
  for(int i=0;i<N;i++){
   double raw=soft[i],x=clamp((inner[i]-62)/36,0.,1.1);
   soft[i]+=(1-raw)*(x*x)*dt*(.00297+.0006*(i>=split));
   water[i]-=mass[i]*1000*(soft[i]-raw)*(.136+.03*(i>=split));
   wet[i]+=(1-wet[i])*dt*(.041*bc[i].hit);
   acid[i]+=(acidity-acid[i])*wet[i]*dt*(.004+bc[i].hit*.0026);
   capacity+=wet[i]*mass[i]*(.125+.037*soft[i]);
   sumWater+=water[i];minSoft=min(minSoft,soft[i]);meanAcid+=acid[i];
  }
  sauce=added+(wat0-sumWater)-ev-dumped-cond;
  film=min(sauce,capacity*1000);drip=max(0.,sauce-film);elapsed+=dt;
  if(cooking)hold+=dt;
  if(discard && hold<160)dumped+=min(drip,.05*1.35);
  double row[]={hold,elapsed,power,heat,metal,lid,liq,lo,hi,core,sumWater,film,drip,ev,cond,minSoft,meanAcid/N,dumped};
  copy(row,row+18,records+18*j);
 }
}
#include "ribbon.cpp"
