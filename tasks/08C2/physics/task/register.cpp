// Camera-space perspective raster. Resolve the first triangle at native depth sample centres.
#include <cmath>
#include <algorithm>
extern "C" void raster(int nf,const int *f,const float *q,const float *temp,const int *id,
                      float *z,float *t,int *label) {
 constexpr int W=288,H=162;
 for (int k=0;k<3*nf;k+=3){
  int i=f[k],j=f[k+1],l=f[k+2]; const float *a=q+3*i,*b=q+3*j,*c=q+3*l;
  if (std::min({a[2],b[2],c[2]})<.008f)continue;
  int xmin=std::max(0,(int)ceilf(std::min({a[0],b[0],c[0]})));
  int xmax=std::min(W-1,(int)floorf(std::max({a[0],b[0],c[0]})));
  int ymin=std::max(0,(int)ceilf(std::min({a[1],b[1],c[1]})));
  int ymax=std::min(H-1,(int)floorf(std::max({a[1],b[1],c[1]})));
  if (xmax<xmin||ymax<ymin)continue;
  float det=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1]);
  if(fabsf(det)<1e-9)continue;
  for(int y=ymin;y<=ymax;y++)for(int x=xmin;x<=xmax;x++){
   float u=((b[1]-c[1])*(x-c[0])+(c[0]-b[0])*(y-c[1]))/det;
   float v=((c[1]-a[1])*(x-c[0])+(a[0]-c[0])*(y-c[1]))/det;
   float w=1-u-v;if(u<0||v<0||w<0)continue;
   u/=a[2];v/=b[2];w/=c[2];float d=1.f/(u+v+w);int n=y*W+x;
   if (d<z[n]){
    z[n]=d;t[n]=d*(u*temp[i]+v*temp[j]+w*temp[l]);
    label[n]=id[u>v?(u>w?i:l):(v>w?j:l)];
   }
  }
 }
}

extern "C" void project(int nv, int nf,const float *p,const int *f,const float *temp,const int *id,
                        const double *M,double focal,float *q,float *z,float *t,int *label) {
 for(int i=0;i<nv*3;i+=3){
  double x=p[i]-M[12],y=p[i+1]-M[13],v=p[i+2]-M[14];
  float d=-(x*M[8]+y*M[9]+v*M[10]);
  double k=8*focal/std::max(.008f,d);
  q[i]=(x*M[0]+y*M[1]+v*M[2])*k+143.375;
  q[i+1]=80.375-(x*M[4]+y*M[5]+v*M[6])*k;
  q[i+2]=d;
 }
 raster(nf,f,q,temp,id,z,t,label);
}
