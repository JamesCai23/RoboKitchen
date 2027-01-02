// Same pair ordering as the NumPy contact and cohesive-load reductions.
// All scene dynamics and collision detection remain live PhysX.
#include <algorithm>
#include <cmath>
#include <cstdint>
using namespace std;
struct V {
 double x,y,z;
 V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
 V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
 V operator*(double k)const{return {x*k,y*k,z*k};}
 double dot(V b)const{return x*b.x+y*b.y+z*b.z;}
 double norm()const{return sqrt(dot(*this));}
 V cross(V b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
};
struct Mat{V row[3];V at(V b)const{return {row[0].dot(b),row[1].dot(b),row[2].dot(b)};}};
struct Source{V p,f,m;};
extern "C" void seam(const V *x,const Mat *A,const V *v,const V *w,
 const V *local,const double *damage,double *link,const intptr_t *order,
 V *F,V *M,Source *log,double *work,uint8_t *valid,double dt){
 for(int j=0;j<11;j++){
  if(damage[j]>=.999999)continue;
  V a=A[j].at(local[2*j]),b=A[j+1].at(local[2*j+1]);
  V gap=x[j+1]+b-x[j]-a;
  V rel=v[j+1]+w[j+1].cross(b)-v[j]-w[j].cross(a);
  V f=(gap*390.+rel*1.84)*(1.-damage[j]);
  f=f*min(1.,2.63/max(1.e-20,f.norm()));
  link[j]=max(link[j],f.norm());
  for(int k=0;k!=2;k++){
   int i=j+k,ix=order[i],p=2*j+k;
   V load=k?f*(-1.):f, torque=(k?b:a).cross(load);
   F[ix]=F[ix]+load;M[ix]=M[ix]+torque;
   log[p]={x[i],load,torque};work[p]=(load.dot(v[i])+torque.dot(w[i]))*dt;valid[p]=1;
  }
 }
}
struct P{float x,y,z;V get()const{return {x,y,z};}};
struct S{double length,vertical,separation;V moment;};
extern "C" double patch(const float *forces,const P *points,const P *normals,const float *gaps,
 const uint32_t *count,const uint32_t *first,const P *net,const intptr_t *pair,const uint8_t *keep,
 const V *origin,S *sums,intptr_t *onset,int width,int limit,int web,int sub){
 int total=0;
 // Reject missing loads before changing any onset or accumulated value.
 for(int i=0;i<18;i++){
  V u{};
  for(int j=0;j<width;j++){
   int c=i*width+j;
   if(!count[c])continue;
   if(count[c]>unsigned(limit)||first[c]>unsigned(limit)-count[c])return -1.;
   total+=count[c];if(total>=limit)return -1.;
   for(uint32_t k=first[c];k<first[c]+count[c];k++)u=u+normals[k].get()*forces[k];
  }
  auto ok=[](double a,double b){return abs(a-b)<=2.e-8+2.e-5*abs(b);};
  if(!(ok(net[i].x,u.x)&&ok(net[i].y,u.y)&&ok(net[i].z,u.z)))return -2.;
 }
 double support=0;
 for(int c=0;c<18*width;c++){
  if(!keep[c]||!count[c])continue;
  int ix=pair[c];auto& row=sums[ix];
  for(uint32_t k=first[c];k<first[c]+count[c];k++){
   V f=normals[k].get()*forces[k];double length=f.norm();
   if(length>0)onset[ix]=min(onset[ix],intptr_t(sub));
   row.length+=length;row.vertical+=abs(f.z);
   row.separation=min(row.separation,double(gaps[k]));
   row.moment=row.moment+(points[k].get()-*origin)*length;
   if(ix==web)support+=abs(f.z);
  }
 }
 return support;
}
