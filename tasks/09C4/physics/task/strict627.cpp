// Mechanical surface arithmetic. Always compiled separately from visual.cpp.
// Retain NumPy hypot, exp and power, plus its original interleaved sum.
#include <cmath>
#include <algorithm>
using namespace std;
extern "C" void emulsion_basis(int n, const double *x, const double *y,
 const double *field, double c, double s, double shift, double *base, double *oil){
 auto sample=[&](double u,double v){
  int i=int(floor(u)),j=int(floor(v));
  double a=u-i,b=v-j;
  a=a*a*(3-2*a); b=b*b*(3-2*b);
  auto row=[&](int r){const double *p=field+256*(r&255);return (1-a)*p[i&255]+a*p[(i+1)&255];};
  return (1-b)*row(j)+b*row(j+1);
 };
 for(int k=0;k<n;k++){
  double a=x[k]*c+y[k]*s-shift*.71,b=y[k]*c-x[k]*s;
  double coarse=sample(a*72,b*72);
  a=a+.005*sample(b*82,a*92);
  b=b+.005*coarse;
  double fine=sample(195*a,195*b),skin=sample(467*a,467*b);
  oil[k]=clamp(.63*coarse+.47*fine+.56*skin+.19,0.,1.);
  base[k]=.00016*coarse+.000134*fine+.000093*skin;
 }
}
extern "C" void relative(int width,int count,const double* x,const double* y,
  const double *u,const double *q,double *rx,double *ry){
 for(int i=0;i<count;i++,q+=33,rx+=width,ry+=width){
  for(int j=0;j<width;j++){
   rx[j]=(x[j]-q[0])+u[0]; ry[j]=(y[j]-q[1])+u[1];
  }
 }
}
extern "C" void coeff(int width,int count,const double *rx,const double *ry,
 const double *u,const double *q,const double *rad, double *dist,double *coef,double *exponents){
 for(int i=0;i<count;i++,q+=33,dist+=width,rx+=width,ry+=width,coef+=width,exponents+=2*width){
  double vx=q[3]-u[4],vy=q[4]-u[5],r=rad[i];
  for(int j=0;j<width;j++){
   double delta=dist[j]-r;
   double cap=delta/.0032,wake=delta/.009;
   exponents[j]=-(cap*cap);exponents[j+width]=-(wake*wake);
   coef[j]=clamp((rx[j]*vx+ry[j]*vy)*.67,-.002,.002);
  }
 }
}
extern "C" void ordered(int width,int count,const double *coef,const double *exponents,double *dz){
 for(int i=0;i<count;i++,coef+=width,exponents+=2*width){
  for(int j=0;j<width;j++){
   dz[j]+=.00058*exponents[j];
   dz[j]+=coef[j]*exponents[width+j];
  }
 }
}

// Pack already evaluated geometry and optical fields directly into the selected
// Vtx layout. Use doubles through the last cast, just like anatomy.pack.
extern "C" void bowl_vertices(int n,int i,const double* x,const double* y,const double* z,
 const double* u,const double* tint,const double* diffuse,const double* foam,const double* temp,
 double c,double s,float* out){
 const double cream[3]={.982,.908,.761};
 for(int k=0;k<n;k++,out+=8){
  out[0]=float((x[k]*c+z[k]*s)+u[0]);
  out[1]=float(y[k]+u[1]);
  out[2]=float((z[k]*c-x[k]*s)+u[2]);
  for(int j=0;j<3;j++){
   double base=diffuse[k]*tint[3*k+j];
   if(u[36]>.00001)base+=(cream[j]-base)*(.76*foam[k]);
   out[3+j]=float(base);
  }
  out[6]=float(temp[k]);out[7]=float(500+i);
 }
}
extern "C" void lens_vertices(int n,int nverts,int i,const float* origin,const double* v,
                            const double* shape,const double* color,float* out){
 for(int k=0;k<n;k++,origin+=8,shape+=3,color+=3){
  for(int j=0;j<nverts;j++,out+=8){
   for(int a=0;a<3;a++){
    out[a]=float(origin[a]+v[3*j+a]*shape[a]);
    out[3+a]=float(color[a]);
   }
   out[6]=origin[6];out[7]=float(600+i);
  }
 }
}
