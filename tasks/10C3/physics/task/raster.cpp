// Perspective-correct intersection on the calibrated sparse pixel lattice.
// Optical ray through native pixel (4*i+2,4*j+2). Native depth gates visibility.
#include <cmath>
#include <algorithm>
#include <vector>
struct Ray {float u,v,d;};
extern "C" void project(int n,int nf,const float* p,const int* f,
 const float* M,float* z,int* nodes,float* weights) {
 thread_local std::vector<Ray> pts;
 pts.resize(n);
 unsigned reject=31;
 for(int i=0;i<n;i++) {
  auto dot=[&](int k){return M[k]*p[3*i]+M[k+1]*p[3*i+1]+M[k+2]*p[3*i+2]+M[k+3];};
  float d=dot(8);
  pts[i]={(dot(0)/d+576.f-2.5f)*.25f,(dot(4)/d+324.f-2.5f)*.25f,1.f/d};
  auto r=pts[i];
  reject &= d<=0 ? 16u : unsigned((r.u<0) | ((r.u>287)<<1) | ((r.v<0)<<2) | ((r.v>161)<<3));
 }
 if(reject)return;
 for(int i=0;i<nf;i++,f+=3){
  Ray a=pts[f[0]],b=pts[f[1]],c=pts[f[2]];
  if(a.d<=0||b.d<=0||c.d<=0)continue;
  int x0=std::max(0,(int)ceilf(std::min({a.u,b.u,c.u}))),x1=std::min(287,(int)floorf(std::max({a.u,b.u,c.u})));
  int y0=std::max(0,(int)ceilf(std::min({a.v,b.v,c.v}))),y1=std::min(161,(int)floorf(std::max({a.v,b.v,c.v})));
  if(x1<x0||y1<y0)continue;
  float ux=b.u-a.u,uy=b.v-a.v,vx=c.u-a.u,vy=c.v-a.v;
  float det=ux*vy-uy*vx;
  if(fabsf(det)<1e-10f)continue;
  for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++) {
   float u=((x-a.u)*vy-(y-a.v)*vx)/det,v=(ux*(y-a.v)-uy*(x-a.u))/det,w=1-u-v;
   if(u<0||v<0||w<0)continue;
   int k=y*288+x;
   float d=1.f/(a.d*w+b.d*u+c.d*v);
   if(d>=z[k])continue;
   z[k]=d;
   for(int j=0;j<3;j++)nodes[3*k+j]=f[j];
   weights[3*k]=d*a.d*w;weights[3*k+1]=d*b.d*u;weights[3*k+2]=d*c.d*v;
  }
 }
}
