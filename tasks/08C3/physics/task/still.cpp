// CPU-only mesh inspection, no sensor emulation. Orthographic z buffer.
#include <cmath>
#include <algorithm>
using namespace std;
struct Vert {double x,y,z,r,g,b,a;};
extern "C" void view(int width,int height,double *out,int n,const Vert *p,const int *indices) {
 for(int i=0;i<n;i++,indices+=3){
  auto a=p[indices[0]],b=p[indices[1]],c=p[indices[2]];
  double x1=b.x-a.x,x2=c.x-a.x,y1=b.y-a.y,y2=c.y-a.y,z1=b.z-a.z,z2=c.z-a.z;
  double x=y1*z2-z1*y2,y=z1*x2-z2*x1,z=x1*y2-x2*y1;
  if(abs(z)<1e-8)continue;
  double l=(z<0?-1:1)/sqrt(x*x+y*y+z*z);
  double shade=.43+.54*max(0.,l*(.82*z-.34*x-.46*y));
  double gloss=.12*pow(max(0.,l*(.958*z-.18*x-.22*y)),22);
  int left=max(0,(int)ceil(min({a.x,b.x,c.x}))),right=min(width-1,(int)floor(max({a.x,b.x,c.x})));
  int top=max(0,(int)ceil(min({a.y,b.y,c.y}))),bottom=min(height-1,(int)floor(max({a.y,b.y,c.y})));
  for(int u=top;u<=bottom;u++)for(int v=left;v<=right;v++){
   double h=((v-a.x)*y2-(u-a.y)*x2)/z,k=((u-a.y)*x1-(v-a.x)*y1)/z,f=1-h-k;
   if(h<0||k<0||f<0)continue;
   double *q=out+(u*width+v)*4,d=a.z+h*z1+k*z2;
   if(d<=q[3])continue;
   double alpha=f*a.a+h*b.a+k*c.a;
   q[0]+=(shade*(f*a.r+h*b.r+k*c.r)+gloss-q[0])*alpha;
   q[1]+=(shade*(f*a.g+h*b.g+k*c.g)+gloss-q[1])*alpha;
   q[2]+=(shade*(f*a.b+h*b.b+k*c.b)+gloss-q[2])*alpha;
   q[3]=d;
  }
 }
}
