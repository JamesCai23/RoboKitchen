// Stretch-constrained wet vegetable skin. World SI relative to bowl centre.
// A new strip is released progressively. Last attached points follow their
// material. The previously seated strips contribute to the contact bed.
#include <algorithm>
#include <cmath>
using namespace std;
struct V{
 double x,y,z;
 V operator+(V a)const{return {x+a.x,y+a.y,z+a.z};}
 V operator-(V a)const{return {x-a.x,y-a.y,z-a.z};}
 V operator*(double t)const{return {x*t,y*t,z*t};}
 double norm() const{return sqrt(x*x+y*y+z*z);}
};
static inline double metal(double r){
 const double a[]={0,.0468,.07118,.0933,.1136,.1141,.1141};
 const double b[]={.0006,.0006,.011,.0259,.0687,.1043,.1116};
 for(int i=1;i<6;i++)if(r<a[i])return b[i-1]+(b[i]-b[i-1])*(r-a[i-1])/(a[i]-a[i-1]);
 return .1116;
}
static inline double bed(V p,double* map){
 double u=clamp(p.x*500+60,0.,119.99),v=clamp(p.y*500+60,0.,119.99);
 int i=int(u),j=int(v);double x=u-i,y=v-j;
 double *q=map+j*121+i;
 return max(metal(hypot(p.x,p.y)),(q[0]*(1-x)+q[1]*x)*(1-y)+(q[121]*(1-x)+q[122]*x)*y);
}
static inline void spring(V* p,int i,int j,int free,double L,double alpha){
 V d=p[i]-p[j];double l=d.norm();
 d=d*(alpha*(1.-L/max(1.e-9,l))*(j<free?.5:1.));
 p[i]=p[i]-d;
 if(j<free)p[j]=p[j]+d;
}
extern "C" void strip(V* p,V* v,double* L,double* w,double* map,int n,int free,double h,double mass,V* parent,double r,double* log){
 V prev[100],z={0,0,0};double touch[100]={};
 for(int i=0;i<free;i++){
  prev[i]=p[i];
  v[i].z-=9.81*h;
  p[i]=p[i]+v[i]*h;
 }
 for(int k=0;k<20;k++){
  for(int a=0;a<free;a++){
   int i=(k&1)?a:free-1-a; if(i+1>=n)continue;
   spring(p,i,i+1,free,L[i],.98);
   // Weakly curved natural length after shaving and associated flexural response.
   if(i+2<n)spring(p,i,i+2,free,(L[i]+L[i+1])*.998,.19);
   if(i+4<n)spring(p,i,i+4,free,(L[i]+L[i+1]+L[i+2]+L[i+3])*.985,.086);
   if(i+8<n)spring(p,i,i+8,free,(L[i]+L[i+1]+L[i+2]+L[i+3]+L[i+4]+L[i+5]+L[i+6]+L[i+7])*.943,.052);
  }
  for(int i=0;i<free;i++){
   V &u=p[i];
   double limit=.1137-w[i]-.0004,rad=hypot(u.x,u.y);
   if(u.z<.112&&rad>limit&&rad<.130){
     u.x*=limit/rad;u.y*=limit/rad;
   }
   if(parent&&i+3<free){
     V d=u-parent[i];double yz=hypot(d.y,d.z);
     if(yz<r&&yz>1.e-8){u.y+=d.y*(r/yz-1.);u.z+=d.z*(r/yz-1.);}
   }
   // Finite width probes across the strip, unilateral normal reaction.
   double f=bed(u,map)+.00042;
   if(u.z<f){
    double R=hypot(u.x,u.y),g=R>1e-7?(metal(R+.0001)-metal(R-.0001))/.0002:0;
    g=min(7.,max(0.,g));
    double dz=(f-u.z)/(1.+g*g);
    if(R>.0001){u.x-=dz*g*u.x/R;u.y-=dz*g*u.y/R;}
    u.z+=dz;touch[i]+=dz;
   }
  }
 }
 for(int i=0;i<free;i++){
  V vel=(p[i]-prev[i])*(1./h);
  if(touch[i]>.0){
   log[0]+=mass*max(0.,vel.z-v[i].z)/n;
   vel=vel*max(0.,1.-.53*touch[i]/h/max(.0001,vel.norm()));
  }
  double sp=vel.norm();
  if(sp>1.7)vel=vel*(1.7/sp);
  v[i]=vel*exp(-h*5.1);log[1]=max(log[1],v[i].norm());
  if(i+1<n)log[2]=max(log[2],fabs((p[i]-p[i+1]).norm()/L[i]-1.));
 }
}
