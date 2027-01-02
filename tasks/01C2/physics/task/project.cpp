// Mesh to AOV alignment. Pixel centers in image coordinates, perspective-correct
// barycentrics for interpolated surface temperature. Z is axial depth in metres.
#include <cmath>
#include <algorithm>
extern "C" void visible(int n, const float *uvzt, const int *face, const int *part,
                        float *depth, float *field, int *owner){
 for(int i=0;i<n;i++,face+=3){
  const float *a=uvzt+4*face[0],*b=uvzt+4*face[1],*c=uvzt+4*face[2];
  if(std::min({a[2],b[2],c[2]})<.012)continue;
  float x= b[0]-a[0],y=b[1]-a[1],u=c[0]-a[0],v=c[1]-a[1],det=x*v-y*u;
  if(std::abs(det)<1.e-9)continue;
  int l=std::max(0,(int)ceilf(std::min({a[0],b[0],c[0]})));
  int r=std::min(287,(int)floorf(std::max({a[0],b[0],c[0]})));
  int t=std::max(0,(int)ceilf(std::min({a[1],b[1],c[1]})));
  int f=std::min(161,(int)floorf(std::max({a[1],b[1],c[1]})));
  if(r<l||f<t)continue;
  for(int j=t;j<=f;j++) for(int k=l;k<=r;k++){
    int p=288*j+k;
    float s=((k-a[0])*v-(j-a[1])*u)/det,w=(x*(j-a[1])-y*(k-a[0]))/det;
    if(s<0||w<0||s+w>1)continue;
    float A=(1-s-w)/a[2],B=s/b[2],C=w/c[2],z=1/(A+B+C);
    if(z>=depth[p])continue;
    depth[p]=z;field[p]=(A*a[3]+B*b[3]+C*c[3])*z;owner[p]=part[face[0]];
  }
 }
}
#include <cstring>
extern "C" bool identical(size_t bytes,const void *x,const void *y){
 return std::memcmp(x,y,bytes)==0;
}
extern "C" void normals(int count,int nv,const float *__restrict xyz,const int *__restrict face,float *__restrict dst){
 for(int i=0;i<count;i++,face+=3){
  const float *a=xyz+3*face[0],*b=xyz+3*face[1],*c=xyz+3*face[2];
  float x=b[0]-a[0],y=b[1]-a[1],z=b[2]-a[2];
  float u=c[0]-a[0],v=c[1]-a[1],w=c[2]-a[2];
  float nx=y*w-z*v,ny=z*u-x*w,nz=x*v-y*u;
  for(int m=0;m<3;m++){
    float *r=dst+3*face[m];
    r[0]+=nx;r[1]+=ny;r[2]+=nz;
  }
 }
 for(int i=0;i<nv;i++,dst+=3){
  float z=1/std::sqrt(std::max(1.e-26f,dst[0]*dst[0]+dst[1]*dst[1]+dst[2]*dst[2]));
  for(int j=0;j<3;j++)dst[j]*=z;
 }
}

// Transform once per sample, without allocating float64 camera-space meshes.
extern "C" void rays(int nv,const float *p,const float *T,const double *V,double f,float *q,int stride){
 for(int i=0;i<nv;i++,p+=3,q+=4){
   double x=V[12]+p[0]*V[0]+p[1]*V[4]+p[2]*V[8];
   double y=V[13]+p[0]*V[1]+p[1]*V[5]+p[2]*V[9];
   double z=-(V[14]+p[0]*V[2]+p[1]*V[6]+p[2]*V[10]);
   double k=f/std::max(z,.00001);
   q[0]=(573.5+x*k)*.25;q[1]=(321.5-y*k)*.25;q[2]=z;q[3]=T[i*stride];
 }
}
extern "C" void bounds(int nv,const float *__restrict p,float *__restrict out){
 std::copy(p,p+3,out);std::copy(p,p+3,out+3);
 for(int i=1;i<nv;i++){
   p+=3;
   for(int j=0;j<3;j++){out[j]=std::min(out[j],p[j]);out[j+3]=std::max(out[j+3],p[j]);}
 }
}

// Five bearing lobes per solid. Keep each iteration Jacobi: calculate
// all pair impulses before applying either side, in ascending body order.
#include <vector>
struct Correction { int a,b; double dq[3],dv[3],w[2]; };
extern "C" void separate5(int n,int steps,double *q,double *v,const double *lobes,
                          const double *r,const double *mass,double *dx,double *dv) {
 std::vector<double> p(n*15);
 std::vector<Correction> hits;
 hits.reserve(n*3);
 while(steps-->0) {
   for(int i=0;i<15*n;i++)p[i]=q[(i/15)*3+i%3]+lobes[i];
   hits.clear();
   for(int a=0;a<n;a++)for(int b=a+1;b<n;b++) {
     double g=0,normal[3]={};
     for(int i=5*a;i<5*a+5;i++)for(int j=5*b;j<5*b+5;j++) {
       const double x=p[i*3]-p[j*3],y=p[i*3+1]-p[j*3+1],z=p[i*3+2]-p[j*3+2];
       const double rr=r[i]+r[j],d2=(x*x+z*z)+y*y;
       if(d2>=rr*rr)continue;
       double d=std::sqrt(std::max(1.e-18,d2));
       if(rr-d>g) {g=rr-d;normal[0]=x/d;normal[1]=y/d;normal[2]=z/d;}
     }
     if(g<=0)continue;
     double rel[3],approach=0;
     for(int k=0;k<3;k++){
       rel[k]=v[a*3+k]-v[b*3+k];approach+=rel[k]*normal[k];
     }
     approach=std::min(0.,approach);
     double inv=1./(mass[a]+mass[b]);
     Correction h{a,b,{},{},{mass[b]*inv,-mass[a]*inv}};
     for(int k=0;k<3;k++) {
       h.dq[k]=std::min(.0015,.63*g)*normal[k];
       h.dv[k]=-.72*approach*normal[k]-.07*(rel[k]-approach*normal[k]);
     }
     hits.push_back(h);
   }
   if(hits.empty())break;
   for(int side=0;side<2;side++)for(const auto &h:hits)for(int k=0;k<3;k++){
     int i=(side?h.b:h.a)*3+k;
     double dp=h.dq[k]*h.w[side],du=h.dv[k]*h.w[side];
     q[i]+=dp;dx[i]+=dp;v[i]+=du;dv[i]+=du;
   }
 }
}

// Same three disks per moving piece, same layer masks and summation
// order as the broadcasted (3*n,3*n,2) displacement array. No pair list.
extern "C" double pan_disks(int n,const double *p,const double *radius,double *out){
 double peak=0.;
 for (int i=0;i<3*n;i++) {
   double x=0,y=0;
   for (int j=0;j<3*n;j++){
     if (i%n==j%n) continue;
     const double a=p[2*i]-p[2*j],b=p[2*i+1]-p[2*j+1];
     const double d=std::sqrt(a*a+b*b)+.000001;
     const double gap=radius[i%n]+radius[j%n]-d;
     if(gap>0) {
       const double s=gap/d;
       x+=a*s;y+=b*s;peak=std::max(peak,gap);
     }
   }
   out[2*i]=x;out[2*i+1]=y;
 }
 return peak;
}

// The USD scene always includes every surface (including indirect lighting).
// Only thermal rasterisation can reject geometry outside this exposure.
// For an axial pinhole projection a half-space separating all eight corners
// separates the complete box. Retain a two-pixel guard around the sensor.
extern "C" int raster(int nv,int nt,const float *p,const int *tri,const float *t,
                      int stride,const int *ids,const double *V,double f,
                      float *z,float *temperature,int *part) {
 float box[6];
 bounds(nv,p,box);
 int common=31;
 for(int i=0;i<8 && common;i++){
   const double u=box[(i&1)?3:0],v=box[(i&2)?4:1],w=box[(i&4)?5:2];
   double X=f*(V[12]+u*V[0]+v*V[4]+w*V[8]);
   double Y=f*(V[13]+u*V[1]+v*V[5]+w*V[9]);
   double D=-(V[14]+u*V[2]+v*V[6]+w*V[10]);
   common &= (D<.011) | ((X< -578*D)<<1) | ((X>578*D)<<2) |
             ((Y< -326*D)<<3) | ((Y>326*D)<<4);
 }
 if(common)return 0;
 thread_local std::vector<float> scratch;
 if (scratch.size()<4ul*nv)scratch.resize(4ul*nv);
 rays(nv,p,t,V,f,scratch.data(),stride);
 visible(nt,scratch.data(),tri,ids,z,temperature,part);
 return nt;
}

// Evaluate vegetable tissue from its own morphology, glaze and temperature.
// Tiny seed ellipsoids rotate about their attachment with fixed orientation.
extern "C" void plant_surface(int count,const double *basis,const int *pieces,
    const double *state,double soft,float *points,float *colour,float *temp,int *part){
 int off=0;
 for(int piece=0;piece<count;piece++,pieces+=4){
   int n=pieces[0],j=pieces[1],kind=pieces[2];
   const double *d=state+20*j;
   const double *R=d+2,*p=d+11,*P=d+14;
   double centre[3]={0,0,0};
   if (kind) {
     for(int i=0;i<n;i++) for(int a=0;a<3;a++){
       const double *v=basis+(i+off)*15;
       centre[a]+=v[a]+soft*v[3+a];
     }
     for(double &x:centre)x/=n;
   }
   for (int i=0;i<n;i++,off++){
     const double *v=basis+off*15;
     double x[3],u[3],y[3];
     for(int a=0;a<3;a++){
       x[a]=v[a]+soft*v[3+a];
       colour[off*3+a]=std::clamp(v[6+a]+soft*v[9+a]+d[17]*v[12+a],.002,1.);
     }
     const double *r=kind?centre:x;
     u[0]=d[0]*r[0]-d[1]*r[1];u[1]=d[1]*r[0]+d[0]*r[1];u[2]=r[2];
     for(int a=0;a<3;a++){
       if(kind)u[a]=x[a]+(u[a]-centre[a]);
       if(a==2)u[a]-=d[19];
       u[a]+=p[a];
     }
     for(int a=0;a<3;a++)y[a]=R[3*a]*u[0]+R[3*a+1]*u[1]+R[3*a+2]*u[2]+P[a];
     points[off*3]=-1.421-y[1];points[off*3+1]=-1.007+y[0];points[off*3+2]=.976+y[2];
     temp[off]=d[18];part[off]=pieces[3];
   }
 }
}
