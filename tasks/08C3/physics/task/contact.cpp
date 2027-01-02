// Reduced rigid/contact solver, SI. An index is a persistent material cell.
// Welded cells share a linear velocity and a roll axis until tensile/knife failure.
// Nonpenetration is imposed on velocity, never by rewriting a pose.
#include <cmath>
#include <algorithm>
using namespace std;
enum {X,Y,Z,R,H, VX,VY,VZ,VR,VH, TX,TY,TZ,TR,TH, FX,FY,FZ,FR,FH,
 M, LO,HI,RX,RY, KIND,WELD,GRIP,SUPPORT,J,LOAD,SLIP,WORK,TOUCH,TOOLJ,RUB,STARTZ,
 PAN,DECK,DOSE,STIFF,LOWEST, FREE,COUNT, NC};
using Body=double[NC];
double sq(double x){return x*x;}
const double dt=1./240, g=9.81;
#include "links.h"
#include "surface.h"
#include "preparation.h"
extern "C" void advance(int N, Body *b, int ns, double (*s)[6], int steps,double *q,plates::World *world){
 fill_n(q+20,25,0.);
 double a[128][5],sum[128][6],lo[128],hi[128],base[128],stop[128],delta[128];
 int surf[128],order[128],stack[48];
 double previous[5];for(int j=0;j<5;j++)previous[j]=b[0][j];
 for(int i=0;i<N;i++){
  Body &d=b[i];d[J]=d[LOAD]=d[SLIP]=d[TOOLJ]=d[RUB]=d[PAN]=d[DECK]=0;
  d[SUPPORT]=-100;order[i]=i;
 }
 for(int step=0;step<steps;step++){
  fill_n(&sum[0][0],128*6,0.);
  for(int i=0;i<N;i++){
   Body &d=b[i];int k=d[KIND],w=d[WELD];
   double c=cos(d[R]),z=abs(sin(d[R]))*d[RY];
   lo[i]=(c>=0?d[LO]:d[HI])*abs(c)+z;
   if(i==N-1)lo[i]=scoopBottom(d[R]);
   hi[i]=(c>=0?d[HI]:d[LO])*abs(c)+z;
   double norm=0,ang=0;
   for(int j=0;j<5;j++){
    double val=d[GRIP]?((j<3?2304:1444)*(d[TX+j]-d[j])-(j<3?87:69)*d[VX+j]+(j==Z?g:0)):0;
    if(i==0 && d[GRIP] && j<3) {
      // A damped two-handed sheet grip filters 20 Hz command edges.
      val=(d[TX+j]-d[j])*145.-22.*d[VX+j]+(j==Z?g:0);
    }
    a[i][j]=val;if(j<3)norm+=sq(val);else ang+=sq(val);
   }
   double cap=min(1.,72/sqrt(norm+1e-20)),rcap=min(1.,280/sqrt(ang+1e-20));
   double inertia=max(.000025,(sq(d[RX])+sq(d[RY]))/3);
   for(int j=0;j<5;j++){
    a[i][j]*=j<3?cap:rcap;
    d[FX+j]=d[M]*a[i][j]*(j<3?1:inertia);d[WORK]+=d[FX+j]*d[VX+j]*dt;
   }
   a[i][Z]-=g;
   if(q[0]==1 && i==int(q[1]))scoop(d,q,a[i]);
   if(q[0]>=5 && i==int(q[1]))prepare(b,q,a);
   if(k==8 && d[TOUCH]>=0 && q[0]!=2 && q[0]<5){
    int t=d[TOUCH]; Body &f=b[t];
    double dx=d[X]-f[X],dy=d[Y]-f[Y];
    bool hit=abs(dx)<f[RX]+.005 && abs(dy)<f[RY]+.004;
    if(q[0]==3){
      // The entire transverse seam must be between tip and heel.
      double x1=d[X]+.100*cos(d[H]),y1=d[Y]+.100*sin(d[H]);
      hit=max(abs(d[X]-q[3]),abs(x1-q[3]))<.0015 &&
          min(d[Y],y1)<=q[4] && max(d[Y],y1)>=q[5] && abs(d[R])<.02;
    }else if(q[0]==4)hit=hypot(dx,dy)<.003 && abs(q[16]-.96)<.02;
    if(hit){
     double dist=(q[0]==3?q[6]:f[Z]+hi[t])-d[Z];
     if(dist>0){
      double fn=clamp(d[STIFF]*dist-1.6*(d[VZ]-f[VZ]),0.,11.);
      if(q[0]==3)fn=min(fn,1.8);
      a[i][Z]+=fn/d[M];if(f[KIND]==4 && f[GRIP])f[FZ]+=fn;else a[t][Z]-=fn/f[M];
      d[TOOLJ]+=fn*dt;d[RUB]+=fn*hypot(d[VX]-f[VX],d[VY]-f[VY])*dt;
     }
    }
   }
  }
  // Weld reactions. A fractured edge changes connectivity on the next substep.
  for(int i=0;i<N;i++){
   Body &d=b[i];int w=d[WELD];
   for(int j=0;j<5;j++)sum[w][j]+=d[M]*(d[VX+j]+dt*a[i][j]);
   sum[w][5]+=d[M];stop[w]=-1e6;delta[w]=0;
  }
  if(q[0]==2)clampBreast(b,q,sum);
  int pending=0;
  for(int i=0;i<N;i++){
   Body &d=b[i];int w=d[WELD];
   for(int j=0;j<5;j++)d[VX+j]=sum[w][j]/sum[w][5];
   base[i]=0;surf[i]=-99;
   if(!d[FREE])continue;
   double x=d[X],y=d[Y];
   for(int j=0;j<ns;j++){
    double *p=s[j]; double dx=abs(x-p[0]),dy=abs(y-p[1]);
    if(dx>p[2] || dy>p[3] || p[4]<=base[i] || d[Z]<p[4]-.024)continue;
    double r=hypot(dx,dy)/p[2];
    if(p[5]>=0 && r>1)continue;
    base[i]=p[4]+(p[5]>0 && j!=4?p[5]*clamp((r-.61)/.34,0.,1.):0.);
    surf[i]=-1-j;
   }
   if(i && abs(x-b[0][X])<.154 && abs(y-b[0][Y])<.111 && d[Z]>=b[0][Z] && b[0][Z]+.0025>base[i]){
    base[i]=b[0][Z]+.0025;surf[i]=0;
   }
   // Supporting layers on the mixing bowl and serving plates. A compliant
   // leaf contributes a fraction of its unloaded curvature under a normal load.
   if(world && i>=1 && i<=48 && surf[i]<=-7 && surf[i]>=-10 && !d[GRIP]){
    // Query returns the height constraint on the body origin, including
    // the upper piece's local underside. No global radius or height factor.
    if(world->refitted && q[0]==0)stack[pending++]=i;
    else plates::support(world,b,i,base[i],surf[i]);
    lo[i]=0;
   }else if(d[KIND]!=8 && surf[i]==-6){
    for(int t=1;t<N;t++){
     Body &f=b[t]; if(f[KIND]==8 || f[WELD]==w || f[Z]>=d[Z] || f[GRIP])continue;
     double dx=x-f[X],dy=y-f[Y];
     if(abs(dx)>.108 || abs(dy)>.108)continue;
     auto width=[&](Body &u,double m,double n){
      double c=cos(u[H]),s=sin(u[H]);
      return hypot(u[RX]*(c*m+s*n),u[RY]*(c*n-s*m));
     };
     double r=hypot(dx,dy)+1e-9;
     double rr=(width(d,dx/r,dy/r)+width(f,dx/r,dy/r));
     if(r>.83*rr && r>.002)continue;
     double up=f[Z]+hi[t]*(f[KIND]==3?.42:.95);
     if(up>base[i]){base[i]=up;surf[i]=t;}
    }
   }
   if(q[0]==1 && i==int(q[1]) && base[i]<q[5]){base[i]=q[5];surf[i]=-5;}
   // A catch rail supports the utensil at rest by the underside of its head.
   if(d[KIND]==8 && abs(d[Y]+1.972)<.026 && d[Z]>1.00){base[i]=1.023-lo[i];surf[i]=-30;}
  }
  if(pending)plates::refreshed_supports(world,b,stack,pending,base,surf);
  if(q[0]==7)wall(b,q);
  // Sheet receives the weight of the load, even during acceleration.
  double payload=0;
  for(int i=1;i<N;i++)if(surf[i]==0 && b[i][Z]-lo[i]<base[i]+.0004 && !b[i][GRIP])payload+=b[i][M];
  if(payload>0 && b[0][GRIP]){
   double effective=b[0][M]+payload;
   for(int j=0;j<3;j++){
    double req=b[0][FX+j]*effective/b[0][M];
    b[0][FX+j]=clamp(req,-25.,25.);
    b[0][VX+j]+=dt*(b[0][FX+j]-req)/effective;
   }
  }
  // The supporting node may itself have hit the ware this substep.
  // Propagate its constrained velocity upwards before solving the next
  // layer, otherwise gravity gives an artificial g*dt^2 interpenetration.
  int count=0;
  for(int i=0;i<N;i++){
   Body &d=b[i];if(!d[FREE])continue;int w=d[WELD];
   if(i>=1 && i<=48 && world && lo[i]==0){stack[count++]=i;continue;}
   double vz=surf[i]>=0?b[surf[i]][VZ]:0.;
   double need=vz+(base[i]+lo[i]-d[Z])/dt;
   stop[w]=max(stop[w],min(need,vz+.75));
  }
  sort(stack,stack+count,[&](int a,int c){return b[a][Z]<b[c][Z];});
  for(int n=0;n<count;n++){
   int i=stack[n],t=surf[i],w=b[i][WELD];
   double vz=t>0?max(b[t][VZ],stop[int(b[t][WELD])]):0.;
   stop[w]=max(stop[w],vz+min((base[i]-b[i][Z])/dt,.75));
  }
  for(int i=0;i<N;i++){
   Body &d=b[i];int w=d[WELD];if(!d[FREE])continue;
   double old=d[VZ],dv=max(0.,stop[w]-old);
   if(dv>0){
    d[VZ]+=dv;d[SUPPORT]=surf[i];d[J]+=dv*d[M];d[LOAD]=dv*d[M]/dt;
    double *floor=surf[i]>=0?b[surf[i]]:nullptr;
    double vx=d[VX]-(floor?floor[VX]:0),vy=d[VY]-(floor?floor[VY]:0);
    double speed=hypot(vx,vy),fr=min(speed,(surf[i]==0?.81:.55)*dv);
    d[VX]-=fr*vx/(speed+1e-12);d[VY]-=fr*vy/(speed+1e-12);
    d[SLIP]+=fr*d[M]*speed;
    if(!d[GRIP]){d[VR]*=.58;d[VH]*=.58;}
    if(surf[i]==-3)d[PAN]+=dt;
    if(surf[i]==0)d[DECK]+=dt;
   }
   if(surf[i]==0 && !d[GRIP] && d[Z]-lo[i]<=base[i]+.014){
    // Moving vertical rim. Resolve the relative approach speed and shear work.
    for(int j=0;j<2;j++){
      double gap=(j?.111:.153)-d[RX+j],x=d[j]-b[0][j]+dt*b[0][VX+j];
      double u=d[VX+j]-b[0][VX+j],newu=clamp(u,(-gap-x)/dt,(gap-x)/dt);
      d[SLIP]+=.5*d[M]*sq(u-newu);d[VX+j]+=newu-u;
    }
   }
   for(int j=0;j<5;j++)d[j]+=dt*d[VX+j];
   d[LOWEST]=min(d[LOWEST],d[Z]-lo[i]);
  }
 }
}
// Enthalpy balance on two faces and a moist centre. q in W/kg initial.
extern "C" void heat(int n,Body*b,double (*h)[24],double *u,int ticks){
 const double dt=.05,L=2256000;
 for(int step=0;step<ticks;step++){
  double &oven=u[0],&pan=u[1],&sheet=u[2];
  double burner=u[3]*clamp(63.*(190.-pan),0.,2190.);
  oven+=dt*(u[4]?(200.-oven)/15.:(21.-oven)/245.);
  bool inside=sq(b[0][X])+sq(b[0][Y]-.32)+sq(b[0][Z]-.4475)<.0025;
  double qpan=0,qs=0;
  for(int i=1;i<=n;i++){
   Body &d=b[i];double *v=h[i];bool meat=d[KIND]==2;
   double contact=meat?d[PAN]/dt:inside?d[DECK]/dt:0;
   double cp=meat?3400:2600,cap=cp*(meat?.136:.18);
   double inner=0,evap=0;
   for(int j=0;j<2;j++){
    double &T=v[2*j],&brown=v[3+j],&wet=v[5+j];
    double frac=(1.+(j?1:-1)*cos(d[R]))*.5;
    double hot=contact*frac;
    double k=(meat?3.76:3.8)*v[16];
    double into=k*(T-v[1]);inner+=into;
    double q=meat?(1.48*(21.-T)*(1.-hot)+hot*(39.+4.*d[DOSE])*(pan-T)):
         ((contact?8.7:1.7)*((contact?oven:21.)-T)+hot*7.9*(sheet-T));
    if(meat)qpan+=d[STARTZ]*hot*(39.+4.*d[DOSE])*(pan-T);
    else qs+=d[STARTZ]*hot*7.9*(sheet-T);
    // Capillary supply from the core falls as the outer layer dries.
    double feed=min(v[7],dt*(meat?.00015:.000245)*clamp(1.-wet/(meat?.052:.087),0.,1.));
    v[7]-=feed;wet+=feed;
    double loss=min(wet,dt*max(0.,T-(meat?59.:53.))*(meat?.000021:.000012)*min(1.,wet/.009));
    wet-=loss;evap+=loss;
    T+=(dt*(q-into)-loss*L)/cap;
    double dry=clamp(1.-wet/(meat?.049:.084),0.,1.);
    brown+=(1.-brown)*dt*(meat?.00021:.000044)*max(0.,T-(meat?114.:105.))*(.18+.82*dry);
    v[10+j]+=hot*dt;
   }
   double boil=min(v[7],max(0.,inner*dt+(v[1]-99.6)*(cp-2*cap))/L);
   v[7]-=boil;evap+=boil;v[1]+=(inner*dt-boil*L)/(cp-2*cap);
   for(int j=0;j<3;j++)v[12+j]+=dt*.0025*max(0.,v[j]-48.)*(1.-v[12+j]);
   v[8]+=evap*d[STARTZ];v[9]=evap*d[STARTZ]/dt;
   v[15]+=contact*dt;d[M]=d[STARTZ]-v[8]-v[17]+v[18];
  }
  pan+=dt*(burner-2.4*(pan-21)-qpan)/(.924*613);
  sheet+=dt*(((inside?oven:21.)-sheet)*(inside?.044:.012)-qs/(.48*880));
  u[5]+=dt*burner;
 }
}
