// SI, except mass (g). Surface quadrature and normals for the live USD buffers.
#include <cmath>
#include <algorithm>
#include <vector>
using namespace std;
struct P {
 float x,y,z;
 P operator+(P b)const{return {x+b.x,y+b.y,z+b.z};}
 P operator-(P b)const{return {x-b.x,y-b.y,z-b.z};}
 P operator*(float k)const{return {x*k,y*k,z*k};}
 float dot(P b)const{return x*b.x+y*b.y+z*b.z;}
 P cross(P b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
 float length()const{return sqrt(dot(*this));}
 P unit()const{return *this*(1/max(1.e-14f,length()));}
};
struct Tri {int a,b,c;};
struct Node {
 P coord,base,spice;
 float r,bump,signal,edgeMask,relief,starch,porosity,ratio,arc;
};
struct State {
 P pos,R[3],axis;
 float a,b,soft,wet,mass,top,press,split,bevel,floor,detail; P up,center;
 P turn(P v)const{return {R[0].dot(v),R[1].dot(v),R[2].dot(v)};}
};
struct Mesh{
 P *p,*base,*film,*paint;
 float *signal,*exposure,*h,*wt;
};
static float sat(float t){return max(0.f,min(1.f,t));}
static constexpr float rho=1030000.f;
static void spread(int n,int nf,Tri *f,P *normal,float mass,Mesh s,float *report,bool leaf){
 float *wt=s.wt;
 fill(wt,wt+n,0.f);
 double area=0;
 for(int k=0;k<nf;++k){
  auto [a,b,c]=f[k];
  P d=(s.p[b]-s.p[a]).cross(s.p[c]-s.p[a]);
  float da=abs(d.dot(normal[a]+normal[b]+normal[c]))/18;
  wt[a]+=da; wt[b]+=da; wt[c]+=da;area+=3*da;
 }
 float peak=max(leaf?.00145f:.00185f,float(1.13*mass/(rho*max(area,1e-16))));
 // Monotonic piecewise affine mass equation with safeguarded Newton steps.
 auto bounds=minmax_element(s.signal,s.signal+n);
 float lo=*bounds.first-1,hi=*bounds.second,shift=0;
 double volume=0;
 for(int k=0;k<22;++k){
  double slope=0;volume=0;
  for(int i=0;i<n;++i){
   float v=(s.signal[i]-shift)*1.35f;
   slope+=(v>0&&v<1)?wt[i]:0;
   volume+=wt[i]*sat(v);
  }
  double err=volume-mass/(rho*peak);
  if(abs(err)<1.e-7*area)break;
  if(err<0)hi=shift;else lo=shift;
  double next=shift+err/(1.35*max(slope,1e-18));
  shift=next>lo&&next<hi?next:(lo+hi)*.5;
 }
 volume=0;
 for(int i=0;i<n;++i){
  float h=peak*sat((s.signal[i]-shift)*1.35f);
  if(!leaf&&h<.000035f&&mass>.12f)h=0;
  s.h[i]=h;volume+=wt[i]*h;
 }
 float scale=mass/max(1.e-19,volume*rho);
 float maxh=0; double grams=0,bare=0;
 for(int i=0;i<n;++i){
  float h=s.h[i]*scale;
  s.film[i]=s.p[i]+normal[i]*h;
  s.paint[i]=s.paint[i]+(s.base[i]-s.paint[i])*expf(-h/(leaf?.00087f:.00052f));
  if(h==0)bare+=wt[i];maxh=max(maxh,h);
  wt[i]*=h*rho;grams+=wt[i];s.h[i]=h;
 }
 report[0]=grams;report[1]=maxh*1000;report[2]=bare/max(area,1e-16);
}
extern "C" void roots(int count,int n,int nf,int *ids,State *st,Node *data,Tri *f,
 P *p,P *base,P *film,P *paint,float *weight,float *dry,float *report){
 #pragma omp parallel for num_threads(4) if(count*n>60000) schedule(static)
 for(int j=0;j<count;++j){
  int off=n*j; State s=st[j]; Node *v=data+n*ids[j];
  vector<float> sig(n),height(n); vector<P> norms(n);
  Mesh m={p+off,base+off,film+off,paint+off,sig.data(),dry+off,height.data(),weight+off};
  for(int k=0;k<n;++k){
   auto q=v[k];P u=q.coord;
   float b=min(.245f*q.r,s.bevel);
   P inner={clamp(u.x,s.a+b,s.b-b),max(b,u.y),max(b,u.z)};
   float t=min(1.f,(q.r-b)/(sqrt(inner.y*inner.y+inner.z*inner.z)+1.e-10f));
   inner.y*=t;inner.z*=t;
   P d=u-inner;
   float D=d.length();P N=d*(1.f/max(D,1.e-8f));
   float edge=sat((D/b-1)*3.85f);
   float strength=s.soft*(.49f+.51f*edge);
   float offset=s.detail*clamp(strength*q.relief,-.00046f,.00026f);
   P world=s.pos+s.up*q.arc+s.turn(inner+N*(b+s.soft*q.bump+offset));
   world.z=max(world.z,s.floor);
   float opened=0;
   if(s.press>0||s.split>0){
    float lateral=(world-s.center).dot(s.axis);
    float crown=sat((world.z-s.center.z+.003f)/.013f);
    float seam=expf(-lateral*lateral/0.000008f);
    opened=s.split*seam*crown;
    world=world+s.axis*(crown*s.split*.003f*tanhf(lateral*520));
    world.z-=crown*(s.press*.42f+.001f*s.split)+.009f*opened;
   }
   m.p[k]=world;norms[k]=s.turn(N);
   P color=q.base*(1-.065f*s.wet)+P{.095f,.207f,.066f}*(strength*q.starch);
   m.base[k]=color+(P{1.f,.54f,.12f}-color)*opened;
   float signal=q.signal+.22f*norms[k].z;
   sig[k]=.31f*signal-.32f*edge*q.edgeMask+.054f*norms[k].z+(q.porosity-.71f*offset)/.0024975f-.84f*opened;
   m.paint[k]=q.spice;
   m.exposure[k]=min(1.f,q.ratio+.52f*opened);
  }
  if(s.mass>.0001f)spread(n,nf,f,norms.data(),s.mass,m,report+j*3,false);
 }
}
extern "C" void normals(int n,int nf,P*p,Tri*f,P*out){
 fill(out,out+n,P{});
 for(int k=0;k<nf;++k){
  auto [a,b,c]=f[k];
  P d=(p[b]-p[a]).cross(p[c]-p[a]);
  out[a]=out[a]+d;out[b]=out[b]+d;out[c]=out[c]+d;
 }
 for(int i=0;i<n;++i)out[i]=out[i].unit();
}
extern "C" void leaves(int count,int n,int nf,Tri*f,float* mass,P*p,P*base,P*film,P*paint,
 float*wt,float*sig,float*report){
 vector<P> normals(n,{0,0,1}); vector<float> h(n);
 for(int i=0;i<count;i++){
  int a=i*n;
  Mesh m={p+a,base+a,film+a,paint+a,sig+a,nullptr,h.data(),wt+a};
  spread(n,nf,f,normals.data(),mass[i],m,report+3*i,true);
 }
}
extern "C" void active(int n,Tri *f,float *wt,bool *out){
 for(int k=0;k<n;k++){
  auto [a,b,c]=f[k];out[k]=wt[a]>0||wt[b]>0||wt[c]>0;
 }
}
extern "C" void conform(int n,P* p,double x,double y,double z0,double angle,double opening,int leaf,double *record){
 double c=cos(angle),s=sin(angle);
 auto floor=[](double r){double u=r/.048;return .036*u*u*u*u*u;};
 double raw=0,highest=0,gap=10;
 for(int j=0;j<n;++j){
  double X=p[j].x-x,Y=p[j].y-y,Z=p[j].z-z0;
  double a=c*X-s*Z,z=s*X+c*Z;
  double r=sqrt(a*a+Y*Y);raw=max(raw,r);
  double free=clamp((.026-z)/.017,0.,1.)*clamp((opening-.039)/.005,0.,1.);
  double edge=(opening>.043?min(.04545,opening-.0007):.04545)+free*.025;
  double heel=exp(-a*a/.000081);
  edge-=.0053*heel*clamp((-Y-.026)/.009,0.,1.)*clamp((z-.023)/.010,0.,1.);
  double span=leaf?.005:.002;
  double bend=max(0.,r-edge+span);
  double folded=bend-span*tanh(bend/span);
  double rad=r-folded;
  if(leaf){z+=.83*folded;rad-=.0023*(1-exp(-max(0.,folded-.002)/.004));}
  if(rad>=max(0.,opening-.0005)&&!free){
   double pen=max(0.,floor(rad)+.00072-z),q=rad/.048;
   double slope=3.75*q*q*q*q;
   rad-=min(.35*rad,pen*slope/(1+slope*slope));
   z=max(z+pen/(1+slope*slope),floor(rad)+.00072);
  }
  a*=rad/max(r,1.e-12);Y*=rad/max(r,1.e-12);
  Y=max(Y,-.046+.0057*exp(-a*a/.000081)-.024*clamp((.036-z)/.007,0.,1.));
  rad=sqrt(a*a+Y*Y);highest=max(highest,rad);
  if(rad>=opening&&!free)gap=min(gap,z-floor(rad));
  p[j]={float(c*a+s*z+x),float(Y+y),float(-s*a+c*z+z0)};
 }
 record[0]=raw;record[1]=highest;record[2]=gap;
}
extern "C" void bed(int n,P *p,float*wt,double *grid,double x,double y,double z,int width){
 double scale=(width-1)/.18;
 for(int i=0;i<n;++i){
  int a=clamp((int)round((p[i].x-x)*scale)+width/2,0,width-1);
  int b=clamp((int)round((p[i].y-y)*scale)+width/2,0,width-1);
  auto &v=grid[width*b+a];
  if(wt)v+=wt[i];else v=max(v,p[i].z-z);
 }
}
extern "C" double level(int n,double*high,double*cap,double*cov,double*ripple,double*base,double*surface,double target){
 double lo=-.032,hi=.056,L=.03;
 for(int k=0;k<20;++k){
  double volume=0,slope=0;
  for(int j=0;j<n;++j){
   double u=(high[j]-.002-L)*cov[j];
   double h=L+clamp(u,0.,cap[j])+ripple[j];
   surface[j]=h;
   if(h>base[j]){
    volume+=h-base[j];
    slope+=(u>0&&u<cap[j])?1-cov[j]:1;
   }
  }
  double err=target-volume;
  if(abs(err)<.00001||k==19)break;
  if(err>0)lo=L;else hi=L;
  double next=L+err/max(1.e-10,slope);
  L=next>lo&&next<hi?next:(lo+hi)*.5;
 }
 return L;
}

// Evaluate the blade, central vein and six secondary veins in a single pass.
// Double precision up to the existing float USD / film boundary. Independent
// per-leaf state includes current shrinkage, world pose, floor and temperature.
struct Blade {
 double i,wilt,ang,tilt,length,width,x,y,z,floor,T,base[3],coat,inBowl;
};
static inline double fleck(double x,double y,double z) {
 return .49*sin(x*712+sin(231*y)+37*z)+.31*sin(1900*y-751*z+69*x)+.2*cos(x*1663+1204*y+2732*z);
}
extern "C" void blades(int n,Blade* state,double *coords,double *xyz,
                        float *colors,float *temp,float *paint,float *signal){
 #pragma omp parallel for num_threads(4) if(n>=24) schedule(static)
 for(int j=0;j<n;++j){
  auto a=state[j];
  double i=a.i, w=a.wilt, S=sin(a.ang), C=cos(a.ang), U=sin(a.tilt), V=cos(a.tilt);
  double vein=1.1+.38*sin(i), pigment=.21*sin(3.5*i), wave=7+sin(i);
  for(int k=0;k<393;++k){
   double *q=coords+k*6;
   double x=q[0],y=q[1],W=a.width*q[2]*(1+.12*sin(6*x+i)+.07*sin(y*8+x*11+i));
   double r=x*a.length+q[3]+.0025*w*y*sin(y*4+x*6+i);
   double fold=w*vein*(.74+.26*sin(x*5+i));
   double h=(W*y+.003*sin(x*2+i))*(1-.31*fold*y*y)+.0019*w*sin(7*x+i);
   double z=.004*(1-x*x)+W*.21*y*y+.0014*y*sin(x*14+i)
      + w*(-.0053*x*x-.0034-fold*W*y*y*.41+.0024*sin(wave*x+i)
        +.0023*cos(6*y+i)*cos(9*x)+.0012*sin(x*13+y*4+i));
   double X=r*V+z*U;
   double *p=xyz+3*(393*j+k);
   p[0]=X*C-h*S+a.x;p[1]=X*S+h*C+a.y;p[2]=max(z*V-r*U+a.z,a.floor+.001);
   if(k>=345)continue;
   int t=345*j+k;
   double stain=1+.24*fleck(p[0],p[1],p[2])+pigment+q[4];
   for(int c=0;c<3;++c)colors[t*3+c]=a.base[c]*stain;
   temp[t]=a.T+q[5]*(a.T-21);
   if(!a.coat)continue;
   x*=a.length;y*=a.width;z=p[2]-a.z;
   double f=fleck(x,y,z),edge=y/.011;
   double v=.49*sin(211*x+96*z+i+.86*sin(175*y))+.38*cos(207*y-91*x+1.73*i)
      +.22*sin(386*z+81*y+2.9*i)+.1*f+.22-.29*edge*edge*edge*edge;
   signal[t]=a.inBowl?v*.62+.09+.045*fleck(x*1.82+i,y*1.82+i,z*1.82+i):v;
   double tone=.98+.102*f+.035*sin(450*x+263*y+i);
   double oil=max(0.,fleck(x*2.31,y*2.31,z*2.31)-.58);
   double spice=1-.23*clamp((fleck(x*1.63-i,y*1.63-i,z*1.63-i)-.57)*3,0.,1.);
   paint[3*t]=(.883*tone+.21*oil)*spice;
   paint[3*t+1]=(.318*tone+.20*oil)*spice;
   paint[3*t+2]=(.059*tone+.13*oil)*spice;
  }
 }
}

// Transport the material chart with the centre of each solved parcel.
// For a thin draining film, the normal thickness and its lumped mass
// have the same multiplicative change on the undeformed substrate.
extern "C" void advect(int n,const P* src,const int* owner,const P* motion,
 const P* thickness,const float* ratio,const float* wt,P* dst,float* current){
 for(int k=0;k<n;k++){
  const int i=owner[k];
  P p=src[k]+motion[i];
  if(thickness){
   p=p+thickness[k]*(ratio[i]-1.f);
   current[k]=wt[k]*ratio[i];
  }
  dst[k]=p;
 }
}
