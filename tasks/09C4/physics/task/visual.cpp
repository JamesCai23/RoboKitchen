// Render-side SI geometry only. The solver builds contact.cpp separately
// without any floating point reassociation.
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstring>
using namespace std;
struct P {float x,y,z;};
struct Vtx {P p,c;float T,id;};
struct D {double x,y,z;};
inline P operator-(P a,P b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
inline double sat(double x){return min(1.,max(0.,x));}
inline double sq(double x){return x*x;}
// Expand only the current parcel set directly into the packed vertex buffer.
extern "C" void fragments(int n,int nv,const int* ids,const D* v,const D* radii,
 const D* centers,const double* color,const double* rough,const double* tint,Vtx* out){
 for(int i=0;i<n;i++,color+=5){
  for(int j=0;j<6;j++){
   const D r=radii[6*i+j],p=centers[6*i+j];
   for(int a=0;a<nv;a++){
    const double h=rough[(6*ids[i]+j)*nv+a],c=tint[(6*i+j)*nv+a];
    *out++={{float(v[a].x*r.x*h+p.x),float(v[a].y*r.y*h+p.y),float(v[a].z*r.z*h+p.z)},
            {float(color[0]*c),float(color[1]*c),float(color[2]*c)},float(color[3]),float(color[4])};
   }
  }
 }
}
extern "C" void tissues(int count,const double* q,const int* start,const Vtx* base,
                        const double* fold,const double* cooked,Vtx* out,float* coat){
 for(int i=0;i<count;i++,q+=33){
  int k=int(q[7]);double g=q[14],sc=1-q[25]/q[20]*.33-.06*q[16],r=sc*q[8],h=sc*q[9];
  double yaw=cos(q[11]),roll=sin(q[11]),c=cos(q[30]),s=sin(q[30]);
  bool fish=k>=3&&k<=5;
  double wet=1-.105*q[17]*(q[6]<=5&&(q[6]>=0||fish));
  for(int j=start[i];j<start[i+1];j++){
   P a=base[j].p;
   double x=a.x*r,y=a.y*r,z=a.z*h;
   if(k==6)x+=.23*q[16]*y;
   if(fish)z*=1-.048*g*fold[j];
   if(k==1)z+=q[9]*g*(.18*sin(a.x*4)+.14*fold[j]);
   double u=x*yaw-y*roll, v=x*roll+y*yaw;
   double mix=sat(.52+.45*a.z),temp=q[12]*mix+q[23]*(1-mix);
   double done=sat(g+.002*(temp-q[13])*g);
   auto channel=[&](double raw,int n){return float(sat((raw+(cooked[3*j+n]-raw)*done)*wet));};
   out[j]={{float(q[0]+u*c+z*s),float(q[1]+v),float(q[2]+z*c-u*s)},
           {channel(base[j].c.x,0),channel(base[j].c.y,1),channel(base[j].c.z,2)},float(temp),base[j].id};
   coat[j]=float(.07+.69*q[17]);
  }
 }
}
extern "C" void split(int n,const Vtx* v,P* pt,P* col,P* box){
 P lo={1e5f,1e5f,1e5f},hi={-1e5f,-1e5f,-1e5f};
 for(int i=0;i<n;i++){
  P p=pt[i]=v[i].p;col[i]=v[i].c;
  lo={min(lo.x,p.x),min(lo.y,p.y),min(lo.z,p.z)};
  hi={max(hi.x,p.x),max(hi.y,p.y),max(hi.z,p.z)};
 }
 box[0]=lo;box[1]=hi;
}
extern "C" void normals(int n,int f,const P* pt,const int* idx,P* out){
 memset(out,0,n*sizeof(P));
 thread_local vector<P> face;
 face.resize(f);
 for(int j=0;j<f;j++){
  P a=pt[idx[3*j]],b=pt[idx[3*j+1]]-a,c=pt[idx[3*j+2]]-a;
  face[j]={b.y*c.z-b.z*c.y,b.z*c.x-b.x*c.z,b.x*c.y-b.y*c.x};
 }
 for(int k=0;k<3;k++)for(int i=0;i<f;i++){
  P &u=out[idx[i*3+k]],v=face[i];u.x+=v.x;u.y+=v.y;u.z+=v.z;
 }
 for(int i=0;i<n;i++){
  P u=out[i];float len=sqrt(u.x*u.x+u.y*u.y+u.z*u.z);
  out[i]=len<1.e-13f?P{0,0,1}:P{u.x/len,u.y/len,u.z/len};
 }
}
// Same polar samples, capillary rise, wake and impact sums as flow.py.
// Keep coordinates and radii in double. No truncation of wave contributions.
extern "C" void disturbance(int n,int count,int impacts,int tools,const double* x,const double* y,
 const double* pieces,const double* hit,const double* tool,double* dz,double* foam){
 for(int j=0;j<impacts;j++,hit+=6){
  for(int k=0;k<n;k++){
   double d=sqrt(sq(x[k]-hit[0])+sq(y[k]-hit[1])),front=d-hit[2],amp=hit[3];
   dz[k]+=amp*(.0017*cos(front*210)*exp(-sq(front/.024))-.0018*exp(-sq(d/.013)));
   foam[k]+=amp*exp(-sq(d/hit[4]));
  }
 }
 for(int j=0;j<count;j++,pieces+=5){
  double a=pieces[0],b=pieces[1],r=pieces[2],vx=pieces[3],vy=pieces[4];
  for(int k=0;k<n;k++){
   double rx=x[k]-a,ry=y[k]-b,d=sqrt(sq(rx)+sq(ry))-r;
   dz[k]+=.00058*exp(-sq(d/.0032))+clamp((rx*vx+ry*vy)*.67,-.002,.002)*exp(-sq(d/.009));
  }
 }
 for(int j=0;j<tools;j++,tool+=6){
  for(int k=0;k<n;k++){
   double rx=x[k]-tool[0],ry=y[k]-tool[1],d=sqrt(sq(rx)+sq(ry))-tool[2];
   dz[k]+=clamp(.0012-tool[5]*.021+rx*tool[3]+ry*tool[4],-.004,.004)*exp(-sq(d/.011));
  }
 }
}
extern "C" void film(int n,int width,const double* x,const double* y,const double* rr,const double* field,
 const double* col,double turn,double swash,double lipid,double dairy,double wet,double* tint,double* dz){
 auto sample=[&](double x,double y){
  int i=int(floor(x)),j=int(floor(y));
  double a=x-i,b=y-j;a=a*a*(3-2*a);b=b*b*(3-2*b);
  auto row=[&](int y){const double* p=field+256*(y&255);return (1-a)*p[i&255]+a*p[(i+1)&255];};
  return (1-b)*row(j)+b*row(j+1);
 };
 const double cream[]={1.,.866,.676},fat[]={.765,.347,.047};
 double c=cos(turn),s=sin(turn);
 for(int k=0;k<n;k++){
  double a=x[k]*c+y[k]*s-swash*.71,b=y[k]*c-x[k]*s;
  double coarse=sample(a*72,b*72);
  a+=.005*sample(b*82,a*92);b+=.005*coarse;
  double fine=sample(195*a,195*b),skin=sample(467*a,467*b);
  double oil=lipid*pow(sat(.63*coarse+.47*fine+.56*skin+.19),1.55);
  double scatter=sat(.38-.61*coarse+.23*skin-.32*fine);
  for(int l=0;l<3;l++){
   double base=col[l]+(cream[l]-col[l])*(.57*scatter*dairy);
   tint[3*k+l]=base+(fat[l]-base)*oil*.73;
  }
  dz[k]=wet*(.00016*coarse+.000134*fine+.000093*skin+.00011*oil)*(1-pow(rr[k/width],14));
 }
}
// Preproject shared vertices, then evaluate the same perspective-correct
// first-hit test as contact.cpp on the centres of the registered RTX rays.
extern "C" void projected(int n,int count,const Vtx* p,const int* idx,const double* cam,float* out){
 thread_local vector<D> proj;
 proj.resize(n);
 for(int i=0;i<n;i++){
  double x=p[i].p.x-cam[0],y=p[i].p.y-cam[1],z=p[i].p.z-cam[2];
  auto dot=[&](int a){return cam[a]*x+cam[a+1]*y+cam[a+2]*z;};
  double t=dot(9);
  proj[i]=t<.008?D{0,0,0}:D{(573.5+cam[12]*dot(3)/t)*.25,(321.5-cam[12]*dot(6)/t)*.25,1./t};
 }
 for(int k=0;k<count;k++,idx+=3){
  auto a=proj[idx[0]],b=proj[idx[1]],c=proj[idx[2]];
  if(a.z==0||b.z==0||c.z==0)continue;
  int x1=max(0,(int)ceil(min({a.x,b.x,c.x}))),x2=min(287,(int)floor(max({a.x,b.x,c.x})));
  if(x1>x2)continue;
  int y1=max(0,(int)ceil(min({a.y,b.y,c.y}))),y2=min(161,(int)floor(max({a.y,b.y,c.y})));
  if(y1>y2)continue;
  double den=(b.y-c.y)*(a.x-c.x)+(c.x-b.x)*(a.y-c.y);
  if(abs(den)<1.e-11)continue;
  for(int j=y1;j<=y2;j++)for(int i=x1;i<=x2;i++){
   double x=((b.y-c.y)*(i-c.x)+(c.x-b.x)*(j-c.y))/den;
   double y=((c.y-a.y)*(i-c.x)+(a.x-c.x)*(j-c.y))/den;
   double w=1.-x-y;if(min({x,y,w})<-.00001)continue;
   float* dst=out+3*(288*j+i);double depth=1/(x*a.z+y*b.z+w*c.z);
   if(dst[0]!=0 && dst[0]<depth)continue;
   dst[0]=depth;dst[1]=(x*a.z*p[idx[0]].T+y*b.z*p[idx[1]].T+w*c.z*p[idx[2]].T)*depth;
   dst[2]=p[idx[(x>y&&x>w)?0:(y>w?1:2)]].id;
  }
 }
}
