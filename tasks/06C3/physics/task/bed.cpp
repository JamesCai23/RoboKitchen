// SI, particle mass and moisture in g. DEM in moving circular vessels.
// Orientations for long pieces are in the tangent plane. Local z is normal to base.
#include <cmath>
#include <algorithm>
using namespace std;
struct P {
 double b,x,y,z,u,v,w,r,l,a,m,kind,raw,skin,core,base,water,brown,other,soft,damage,
        wet,loss,uptake,pressure,turn,bond,dx,dy,film,impact,coat;
};
struct B {
 double x,y,z,r,h,theta,vx,vy,vz,omega,load,hit,slip,fx,fz;
};
struct T {
 double pan,pot,water,gravy,oilmass,solids,tpan,tpot,watt,boiler,lid,evap,steam,sw,sp,covered,
        hiss,bubble,heat1,heat2,waterT,sauceT,meatloss,absorbed,caramel,juice,starch,glass,rim,knob;
};
inline double sq(double a){return a*a;}
inline double sat(double a){return clamp(a,0.,1.);}
extern "C" void cook(P* p,int n,T* t,int steps,double dt){
 for(int j=0;j<steps;j++){
  double power=min(t->watt,max(0.,(t->tpan-t->pan)*145.));
  double boil=min(t->boiler,max(0.,(t->tpot-t->pot)*170.));
  t->heat1+=power*dt;t->heat2+=boil*dt;
  double qpan=power-3.3*(t->pan-21),qpot=boil-2.9*(t->pot-21);
  double qw=0,qs=0;
  if(t->water>0){qw=(t->pot-t->waterT)*145.;qpot-=qw;qw-=2.2*(t->waterT-21);}
  if(t->gravy>1){qs=(t->pan-t->sauceT)*121.;qpan-=qs;qs-=(t->lid?0.7:2.5)*(t->sauceT-21);}
  // J/K. Conduction at the annular seat, convection/condensation, and handle loss.
  double edge=t->lid?2.4*(t->pan-t->rim):0;
  double vap=t->lid?7.6*(t->sauceT-t->glass):0;
  double toGlass=1.9*(t->rim-t->glass),toKnob=.29*(t->glass-t->knob);
  qpan-=edge; qs-=vap;
  t->rim+=dt*(edge-toGlass-.27*(t->rim-21))/65.;
  t->glass+=dt*(vap+toGlass-toKnob-1.12*(t->glass-21))/295.;
  t->knob+=dt*(toKnob-.18*(t->knob-21))/32.;
  bool sw=false,sp=false,beef=false;
  t->hiss=0;t->bubble=0;
  for(int i=0;i<n;i++){
   P &a=p[i];int k=a.kind;
   bool root=a.b==1,hot=a.b==0,wet=hot&&t->gravy>1;
   double cp=max(.01,a.m*3.7),contact=exp(-max(0.,a.z-a.r)*72.);
   double bath=root&&t->water>0?t->waterT:wet?t->sauceT:21.;
   double transfer=(root&&t->water>0)||wet?1./28.:1./1450.;
   double top=(bath-a.skin)*cp*transfer,bot=(bath-a.base)*cp*transfer;
   if(root&&t->water>0){qw-=top+bot;sw|=k==4;sp|=k==5;}
   if(wet){qs-=top+bot;beef|=k==0;}
   if(hot){
    double q=(t->pan-a.base)*cp*(wet?.0012:(k==0&&t->oilmass>0?.044:.024))*contact;
    qpan-=q;bot+=q;
    if(!wet){
     // Exposed cut onion laminae exchange heat with the damp saute bed.
     if(k==2){
      double moist=min(99.,t->pan), g=cp*.0065*exp(-max(0.,a.z-a.r)*9.);
      double q1=g*(moist-a.skin),q2=g*(moist-a.base);
      top+=q1;bot+=q2;qpan-=q1+q2;
     }
     double out=min(a.water*.012, max(0.,(a.base-86.))*a.m*(k==1?.000032:.000017)*contact);
     a.water-=out*dt;a.m-=out*dt;a.loss+=out*dt;t->evap+=out*dt;
     t->hiss+=out;bot-=2257*out;
     a.brown+=(1-a.brown)*dt*max(0.,a.base-117.)*(k==0?.00114:.00085);
     a.other+=(1-a.other)*dt*max(0.,a.skin-117.)*(k==0?.00114:.00085);
     t->caramel+=out*dt*.055*a.brown;
    }else{
     double imbibe=k==1?min(max(0.,a.raw*.20-a.uptake),t->gravy)*.007*dt:0;
     double yield=k==0?min(a.water,max(0.,a.core-63)*.000026*a.m)*dt:0.;
     a.uptake+=imbibe;a.water+=imbibe-yield;a.m+=imbibe-yield;
     t->absorbed+=imbibe;t->gravy+=yield-imbibe;t->meatloss+=yield;
     qs+=(a.core-t->sauceT)*yield*3.7/dt;
     // Viscous retention on wetted cut surfaces as dissolved solids rise.
     // Film is part of the particle mass, no duplicate in the free liquid.
     double strength=sat((t->solids/t->gravy-.074)/.039);
     double area=12.56637*a.r*(a.r+a.l);
     double thickness=(k==0?.00036:k==1?.00022:.00029)*strength;
     double target=min(a.raw*.084,area*1.e6*thickness);
     double uptake=min(t->gravy*.002, max(0.,target-a.coat)*.043*dt);
     t->solids*=1.-uptake/t->gravy;t->gravy-=uptake;a.m+=uptake;a.coat+=uptake;
     a.wet+=dt*(1-a.wet)*(.15+.25*contact);
    }
   } else if(!root) a.wet*=1-dt*.002;
   // Surface and base each represent 18 percent of the heat capacity.
   double conduct=cp*(k==0?.0058:k==1?.012:k==2?.0128:.0039)*(.014/max(.008,a.r));
   double up=conduct*(a.skin-a.core),lo=conduct*(a.base-a.core);
   a.skin+=(top-up)*dt/(cp*.18);a.base+=(bot-lo)*dt/(cp*.18);
   a.core+=(lo+up)*dt/(cp*.64);
   double rate=k==0?(wet?.00046:.000002):k==4?.000128:k==5?.00019:.00052;
   a.soft+=(1-a.soft)*rate*max(0.,a.core-(k==0?68:77))*dt;
   if(k==4||k==5){
    double d=min(t->water,root?a.raw*.000027*max(0.,a.core-78.)/22*dt:0.);
    a.water+=d;a.m+=d;a.uptake+=d;t->water-=d;t->starch+=d;
   }
   if(k<=5){
    double f=cbrt(max(.38,a.m/a.raw))*(1-(k==0?.065:k==1?.08:.017)*a.soft);
    a.r=a.dx*f*(1-.055*a.damage);
    a.l=a.dy*f;
   }
  }
  t->pan+=dt*qpan/(560+t->oilmass*2);t->pot+=dt*qpot/545;
  if(t->water>0){
   t->waterT+=dt*qw/(t->water*4.18);
   double e=min(t->water,max(0.,t->waterT-100)*4.18*t->water/2257.);
   t->steam+=e;t->water-=e;t->bubble+=e/dt;t->waterT=min(t->waterT,100.);
   if(t->waterT>=98){if(sw)t->sw+=dt;if(sp)t->sp+=dt;}
  }
  if(t->gravy>1){
   t->sauceT+=dt*qs/(t->gravy*3.98);
   double e=min(t->gravy,max(0.,t->sauceT-99.8)*3.98*t->gravy/2257.);
   t->evap+=e;t->gravy-=e;t->bubble+=e/dt;t->sauceT=min(t->sauceT,99.8);
   if(t->sauceT>=95&&beef&&t->lid)t->covered+=dt;
  }
 }
}
static_assert(sizeof(P)==32*8 && sizeof(B)==15*8 && sizeof(T)==30*8);
#include "bowl.h"
extern "C" int grains(P* p,int n,B* b,int nb,double dt,int receiving,int tool,double* blade,double* ctl,Hit* hits){
 Bowl bowl(b,ctl,hits);
 int list[40][512],cnt[40]={};
 for(int i=0;i<n;i++){
  P &a=p[i];int j=a.b;
  if(a.bond>0 || j==-2)continue;
  if(j<0){
   a.w-=9.81*dt;a.x+=a.u*dt;a.y+=a.v*dt;a.z+=a.w*dt;
   B &d=b[receiving]; double h=a.z-d.z;
   if(h<=d.h+a.r && hypot(a.x-d.x,a.y-d.y)<d.r+.003){
    a.b=j=receiving;a.x-=d.x;a.y-=d.y;a.z=h;
   }else if(h<a.r) return i+1;
   else continue;
  }
  B &v=b[j];
  list[j][cnt[j]++]=i;
  double sn=sin(v.theta),cs=cos(v.theta);
  double drag=j==1?2.4:j>=2&&j<=5?1.9:1.;
  a.u+=(9.81*sn)*dt;a.w-=9.81*cs*dt;
  if(j>=2&&j<=5){
   drag+=a.damage*58+36;
   // Plastic starch immobilizes on impact. Released mass spreads over the local foot.
   if(a.damage>0 && a.z<=a.r+.00015 && abs(a.w)<.05){
    a.film=min(1.,a.film+dt*7.5);
   }
   if(a.film>=1. && a.damage>0){a.u=a.v=a.w=0;cnt[j]--;continue;}
   if(a.damage==0 && a.kind!=6)a.w-=min(0.,a.w)*dt*6.;
  }
  a.u*=1-dt*drag;a.v*=1-dt*drag;a.w*=1-dt*drag;
  if((tool==1||tool==2)&&j==int(blade[0])){
   double x=a.x-blade[1],y=a.y-blade[2],d=hypot(x,y),over=a.z+a.r-blade[3];
   if(over>0 && d<blade[4]+a.r*.6){
    double f=min(35.,over*(tool==1?235:450)*(1-.64*a.damage));
    if(tool==2){
     double pa=f/(3.14159*sq(a.r)*.4);
     a.pressure=max(a.pressure,pa);
     a.damage+=(1-a.damage)*dt*max(0.,pa-3100.)*.0011*sq(a.soft);
     a.w-=min(f*.0015/(.001*a.m),.08);
     a.u+=x*f*dt*.36;a.v+=y*f*dt*.36;
     blade[5]+=f;
    }else{
     double fx=(blade[6]-a.u)*.38,fy=(blade[7]-a.v)*.38;
     a.u+=fx;a.v+=fy;blade[5]+=hypot(fx,fy)*a.m*.001/dt;
     if(a.kind==2 || a.kind==9 || a.kind==7)a.a+=clamp((x*fy-y*fx)*.52/sq(a.r),-.073,.073);
     if(a.kind!=0)a.turn+=hypot(fx,fy)*dt*3.5/a.r;
     if(a.kind!=0&&a.turn>=3.14159){
      swap(a.base,a.skin);swap(a.brown,a.other);a.turn-=3.14159;
     }
    }
   }
  }
  a.x+=a.u*dt;a.y+=a.v*dt;a.z+=a.w*dt;
 }
 double bed[512]={},ax0[512],ay0[512];
 for(int i=0;i<n;i++){ax0[i]=cos(p[i].a);ay0[i]=sin(p[i].a);}
 for(int i=0;i<n;i++){
   P &a=p[i];
   if(a.b>=2&&a.b<=5&&a.damage==0){
    for(int z=0;z<n;z++){
      const P &m=p[z];if(m.b!=a.b||m.film<=0)continue;
      double x=a.x-m.x,y=a.y-m.y,s=.0012;
      bed[i]+=m.film*m.m*1.08e-6*exp(-.5*(x*x+y*y)/s)/(6.283185*s);
    }
   }
 }
 for(int j=0;j<nb;j++){
  B &v=b[j];
  double sn=sin(v.theta),cs=cos(v.theta);
  for(int h=0;h<((j==bowl.source||j==23)?9:4);h++)for(int ii=0;ii<cnt[j];ii++){
   P &a=p[list[j][ii]];
   if(a.b!=j)continue;
   for(int kk=0;kk<ii;kk++){
    P &c=p[list[j][kk]];
    if(c.b!=j)continue;
    if(j>=2&&j<=5&&a.damage>0&&c.damage>0)continue;
    double rr=a.r+c.r,x=a.x-c.x,y=a.y-c.y,z=a.z-c.z;
    if(abs(z)>=rr||abs(x)>rr+a.l+c.l||abs(y)>rr+a.l+c.l)continue;
    if(a.l+c.l>0){
     double ax=ax0[&a-p],ay=ay0[&a-p],bx=ax0[&c-p],by=ay0[&c-p];
     if(abs(x)>rr+abs(ax*a.l)+abs(bx*c.l)+1.e-12||abs(y)>rr+abs(ay*a.l)+abs(by*c.l)+1.e-12)continue;
     double best=1e6,xx=x,yy=y;
     for(int g=-1;g<=1;g++){
      double X=xx+ax*a.l*g,Y=yy+ay*a.l*g;
      double pr=clamp(X*bx+Y*by,-c.l,c.l);X-=pr*bx;Y-=pr*by;
      if(X*X+Y*Y<best){x=X;y=Y;best=X*X+Y*Y;}
      X=xx-bx*c.l*g;Y=yy-by*c.l*g;
      pr=clamp(X*ax+Y*ay,-a.l,a.l);X-=pr*ax;Y-=pr*ay;
      if(X*X+Y*Y<best){x=X;y=Y;best=X*X+Y*Y;}
     }
    }
    double d2=x*x+y*y+z*z;
    if(d2>=rr*rr||d2<1e-18)continue;
    double d=sqrt(d2),w=c.m/(a.m+c.m),shift=(rr-d)*.93;
    x/=d;y/=d;z/=d;
    a.x+=shift*x*w;a.y+=shift*y*w;a.z+=shift*z*w;
    c.x-=shift*x*(1-w);c.y-=shift*y*(1-w);c.z-=shift*z*(1-w);
    double du=a.u-c.u,dv=a.v-c.v,dw=a.w-c.w,imp=min(0.,du*x+dv*y+dw*z);
    double fr=min(.55,-imp*.43/(sqrt(du*du+dv*dv+dw*dw)+1e-8));
    du=imp*x*(1-fr)+du*fr;dv=imp*y*(1-fr)+dv*fr;dw=imp*z*(1-fr)+dw*fr;
    a.u-=du*w;a.v-=dv*w;a.w-=dw*w;c.u+=du*(1-w);c.v+=dv*(1-w);c.w+=dw*(1-w);
   }
   if(j==bowl.source || j==23){
    bowl.collide(list[j][ii],a,j==23,dt);
    if(j==23){
     // Leave at the actual lip with the rigid frame's twist and sliding speed.
     if(hypot(a.x,a.y)>v.r+.0001 && a.x>0 && v.theta>.36){
      double x=cs*a.x+sn*a.z,z=cs*a.z-sn*a.x;
      double u=a.u*cs+a.w*sn+v.vx+v.omega*z,w=a.w*cs-a.u*sn+v.vz-v.omega*x;
      a.x=v.x+x;a.y+=v.y;a.z=v.z+z;
      a.u=u;a.v+=v.vy;a.w=w;a.b=-1;
     }
     continue;
    }
   }
   double floor=bed[list[j][ii]];
   if(a.z<a.r+floor){
    double vn=max(0.,-a.w);
    v.load+=vn*a.m*.001;
    if(vn>.17){v.hit+=vn*a.m*.001;a.impact+=vn*a.m*.001;}
    double slip=hypot(a.u,a.v),f=min(1.,(.36+a.damage*.41)*vn/(slip+1e-9));
    v.slip+=a.m*.001*f*slip*slip;
    if(j>=2 && j<=5 && vn<.092)f=1;
    a.u*=1-f;a.v*=1-f;a.w=max(0.,a.w);a.z=a.r+floor;
   }
   if(j==bowl.source && a.z>v.h+a.r)continue;
   if(a.z<v.h+a.r || sn<.01){
    for(int s=-1;s<=1;s+=2){
     double x=a.x+s*a.l*ax0[&a-p],y=a.y+s*a.l*ay0[&a-p];
     if(sq(x)+sq(y)<sq(v.r-a.r)-1e-15)continue;
     double r=hypot(x,y);
     if(r<v.r-a.r)continue;
     x/=r;y/=r;
     double delta=r-v.r+a.r,dvn=max(0.,a.u*x+a.v*y);
     a.x-=delta*x;a.y-=delta*y;a.u-=dvn*x;a.v-=dvn*y;
     v.fx+=dvn*a.m*.001;
    }
   }else if(a.x>v.r-a.r-.004 && v.theta>1.57){
    double x=cs*a.x+sn*a.z,z=cs*a.z-sn*a.x;
    double u=a.u*cs+a.w*sn+v.vx+v.omega*z,w=a.w*cs-a.u*sn+v.vz-v.omega*x;
    a.x=v.x+x;a.y+=v.y;a.z=v.z+z;
    a.u=u;a.v+=v.vy;a.w=w;a.b=-1;
   }
  }
 }
 bowl.support(p,n);
 return 0;
}
// Project deformed material triangles to the actual centres of RTX depth rays.
// Varying attributes are perspective-correct. Depth/segmentation tests follow in Python.
extern "C" void raster(const float* v,const int* tri,int count,float* depth,float* temp,int* ids){
 for(int k=0;k<count;k++){
  auto a=v+5*tri[3*k],b=v+5*tri[3*k+1],c=v+5*tri[3*k+2];
  if((a[0]<0&&b[0]<0&&c[0]<0)||(a[0]>287&&b[0]>287&&c[0]>287)||
    (a[1]<0&&b[1]<0&&c[1]<0)||(a[1]>161&&b[1]>161&&c[1]>161))continue;
  if(min({a[2],b[2],c[2]})<=0.01)continue;
  int lo=max(0,(int)ceil(min({a[0],b[0],c[0]}))),hi=min(287,(int)floor(max({a[0],b[0],c[0]})));
  int bot=max(0,(int)ceil(min({a[1],b[1],c[1]}))),top=min(161,(int)floor(max({a[1],b[1],c[1]})));
  if(lo>hi||bot>top)continue;
  float x=b[0]-a[0],y=b[1]-a[1],r=c[0]-a[0],s=c[1]-a[1],det=x*s-y*r;
  if(abs(det)<1e-8)continue;
  for(int i=bot;i<=top;i++)for(int j=lo;j<=hi;j++){
   float l=((j-a[0])*s-(i-a[1])*r)/det,m=((i-a[1])*x-(j-a[0])*y)/det,n=1-l-m;
   if(min({l,m,n})<0)continue;
   l/=b[2];m/=c[2];n/=a[2];
   float d=1/(l+m+n);int h=i*288+j;
   if(d>=depth[h])continue;
   depth[h]=d;temp[h]=d*(a[3]*n+b[3]*l+c[3]*m);
   ids[h]=(int)(n>l&&n>m?a[4]:l>m?b[4]:c[4]);
  }
 }
}
extern "C" void normals(const float* v,const int* tri,int count,int size,float* norms){
 for(int i=0;i<count;i++){
  auto f=tri+i*3;
  auto a=v+8*f[0],b=v+8*f[1],c=v+8*f[2];
  for(int j=0;j<3;j++){
   int k=(j+1)%3,l=(j+2)%3;
   float z=(b[k]-a[k])*(c[l]-a[l])-(b[l]-a[l])*(c[k]-a[k]);
   for(int m=0;m<3;m++)norms[3*f[m]+j]+=z;
  }
 }
 for(int i=0;i<size;i++){
  auto n=norms+3*i;
  float d=sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]);
  if(d<1.e-14f)n[2]=1;else for(int j=0;j<3;j++)n[j]/=d;
 }
}

#include "surfaces.h"
