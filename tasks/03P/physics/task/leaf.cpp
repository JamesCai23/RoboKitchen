// Actual 03P leaf material grid. Both triangle areas normalize thickness.
// Evaluate vertices, outward field normals and AABBs for USD from one grid.
#include <cmath>
#include <algorithm>
extern "C" void surfaces(int R, int C, const double *X, const double *Y,
 const double *arch, const double *relief, const double *shape, const double *cup,
 const double *origin, const double *state, double *Y1, double *height,
 double *thick, double *V, double *N, float *bounds) {
 const int L=R*C;
 #pragma omp parallel for num_threads(3) schedule(static)
 for(int i=0;i<16;i++){
  const double *x=X+i*L,*y=Y+i*L,*z=arch+i*L,*wave=relief+i*L,*profile=shape+i*L;
  double *curved=Y1+i*L,*h=height+i*L,*th=thick+i*L;
  const double *a=state+6*i;
  double fold=a[0],si=std::sin(.76*fold),co=std::cos(.76*fold);
  double taper=std::clamp((fold-.4)/.62,0.,1.);
  double ct=std::cos(a[1]),st=std::sin(a[1]);
  for(int j=0;j<L;j++) {
   double yy=y[j];
   if(taper!=0.0){
    double f=yy/(.39*(.014+x[j]*co)),ff=f*f;
    yy+=taper*(yy/std::pow(1+ff*ff*ff,1./6.)-yy);
   }
   curved[j]=yy;h[j]=z[j]+wave[j]*(1.-.011*a[2])+taper*cup[i*L+j];
  }
  auto tri=[&](int p,int q,int s){
   return ((x[q]-x[p])*(curved[s]-curved[p])-(x[s]-x[p])*(curved[q]-curved[p]))*
       (profile[p]+profile[q]+profile[s]);
  };
  double t1=0,t2=0;
  for(int k=0;k<R-1;k++)for(int b=0;b<C-1;b++){
   int p=k*C+b;t1+=tri(p,p+C,p+C+1);t2+=tri(p,p+C+1,p+1);
  }
  double scale=a[4]/(t1/6.+t2/6.),base=h[C/2],foot=.001+.0005*a[3];
  float* box=bounds+i*6;
  for(int e=0;e<3;e++){box[e]=1.e9;box[e+3]=-1.e9;}
  for(int j=0;j<L;j++){
   th[j]=scale*profile[j];double low=std::max(h[j]-base,-x[j]*si/co);
   for(int side=0;side<=1;side++){
    double u=low+(side?0.:th[j]);
    double reach=x[j]*co-u*si;
    double *out=V+((side*16+i)*L+j)*3;
    out[0]=reach*ct-curved[j]*st+origin[3*i];
    out[1]=reach*st+curved[j]*ct+origin[3*i+1];
    out[2]=x[j]*si+u*co-foot+origin[3*i+2];
    for(int e=0;e<3;e++){box[e]=std::min(box[e],float(out[e]));box[e+3]=std::max(box[e+3],float(out[e]));}
   }
  }
  for(int side=0;side<2;side++)for(int j=0;j<L;j++){
   int r=j/C,c=j%C;
   double* p=V+((side*16+i)*L+j)*3;
   double* out=N+((side*16+i)*L+j)*3;
   double dr[3],dc[3];
   for(int k=0;k<3;k++){
    dr[k]=(p[k+(r+1==R?0:3*C)]-p[k-(r?3*C:0)])*(r&&r+1<R?.5:1.);
    dc[k]=(p[k+(c+1==C?0:3)]-p[k-(c?3:0)])*(c&&c+1<C?.5:1.);
   }
   double len=0;
   for(int k=0;k<3;k++){
    int u=(k+1)%3,v=(k+2)%3;out[k]=dr[u]*dc[v]-dr[v]*dc[u];len+=out[k]*out[k];
   }
   double inv=(side?-1.:1.)/std::max(1.e-12,std::sqrt(len));
   for(int k=0;k<3;k++)out[k]*=inv;
  }
 }
}
