#include <vector>
// All vertices of every bonded section remain present. Work per slice
// with its measured shrinkage, roll, yaw and centre. SI units throughout.
#include <algorithm>
#include <cmath>
#include <array>
using namespace std;
using V=array<double,3>;
using F=array<float,3>;
template<typename Point> static void transform_points(const int *start,const F *pt,const V *ridge,
                     const double *a,const V *origin,double bind,Point *out,int mode,const V *centre){
 for(int k=0;k<60;k++){
  auto w=a+7*k;
  for(int j=start[k];j<start[k+1];j++){
   double x=pt[j][0]*w[0],y=pt[j][1]*w[1],z=pt[j][2]*w[2]+bind*ridge[j][0]*ridge[j][1]*ridge[j][2];
   double b=y*w[4]-z*w[3];
   V p={x*w[6]-b*w[5],b*w[6]+x*w[5],y*w[3]+z*w[4]};
   for(int c=0;c<3;c++){
    double u=p[c]+origin[k][c];
    if(mode==1)u-=c==2?origin[k][c]:(*centre)[c];
    if(mode==2)u-=origin[k][c];
    out[j][c]=u;
   }
  }
 }
}
extern "C" void pose(const int *start,const F *pt,const V *ridge,
 const double *a,const V *origin,double bind,V *out,int mode,const V *centre){
 transform_points(start,pt,ridge,a,origin,bind,out,mode,centre);
}
// The visible mesh needs only the final float32 vertices. Keep the knife
// deformation and both physical solvers on their original double path.
extern "C" void display_pose(const int *start,const F *pt,const V *ridge,
 const double *a,const V *origin,double bind,F *out){
 transform_points(start,pt,ridge,a,origin,bind,out,0,nullptr);
}
extern "C" void appearance(const int *start,const F *points,const F *c,const int *id,
        const double *par,const double *uv,double bind,double wet,double metal,F *col,float *T,array<double,5> *terms,int rebuild){
 #pragma omp parallel for num_threads(4) schedule(static)
 for(int i=0;i<60;i++){
  const auto w=par+8*i;
  for(int j=start[i];j<start[i+1];j++){
   int kind=id[j]%10,k=i/5;
   double x=points[j][0]*w[0],z=points[j][2]*w[1],y=uv[3*j];
   double cooked=w[2]*(1-.15*(kind==4));
   double edge,layer,rib=uv[3*j+2];
   if(rebuild){
   edge=.5+.5*sin(x*534+i)*cos(z*338+i);
   terms[j]={edge,z,0.,0.,0.};
   if(bind>0){
    double veil=.5+.5*cos(uv[3*j+1]+241*z);
    double pore=.5+.5*cos(x*665+y*412)*sin(z*881+k);
    double cream=.085+.101*edge+.054*pore;
    if(kind==2)cream=(.035+.28*veil*veil)*(.53+.76*rib);
    if(kind==1)cream*=.65;
    double flow=.5+.5*cos(380*y+sin(260*z)+k*1.74);
    terms[j]={edge,z,cream,.105+.39*veil*veil+.17*pore*pore*pore,.65+.35*flow};
   }
   }
   const auto &u=terms[j];
   edge=u[0];z=u[1];
   layer=min(.86,bind*u[2]+wet*u[3]*u[4]);
   constexpr V brown={.43,.68,.83},light={1.,.68,.31},ivory={.99,.799,.524};
   for(int h=0;h<3;h++){
    double f=c[j][h]*(1-cooked*brown[h])*w[3];
    f=f*(1+.084*(edge-.45))+bind*(.03+.081*edge)*light[h];
    if(kind==2)f*=.61;
    f=(1-layer)*f+layer*ivory[h];
    if(kind==2)f*=1+bind*(rib-.5)*.64;
    col[j][h]=float(clamp(f,.001,.999));
   }
   double t=w[4]+(w[5]-w[4])*(kind==1?.34:.07);
   t+=(metal-t)*w[6]*clamp(-z*12,-.16,.2);
   T[j]=float(isnan(w[7])?t:w[7]+t-w[4]);
  }
 }
}
extern "C" void extent(int n,const F *p,F *b){
 b[0]=b[1]=p[0];
 for(int j=1;j<n;j++)for(int h=0;h<3;h++){
  b[0][h]=min(b[0][h],p[j][h]);b[1][h]=max(b[1][h],p[j][h]);
 }
}
extern "C" void normals(int count,const F *xyz,F *out){
 for(int i=0;i<count;i++)for(int j=0;j<65;j++)for(int k=0;k<13;k++){
  int base=(i*65+j)*13;
  F u,v;
  for(int h=0;h<3;h++){
   u[h]=xyz[base+(k+1)%13][h]-xyz[base+(k+12)%13][h];
   v[h]=xyz[base+k+(j<64?13:0)][h]-xyz[base+k-(j?13:0)][h];
  }
  F w={u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]};
  float len=max(1e-12f,sqrt(w[0]*w[0]+w[1]*w[1]+w[2]*w[2]));
  for(int h=0;h<3;h++)out[base+k][h]=w[h]/len;
 }
}
extern "C" double clearance(int n,const V *p,const V *r,int *count){
 double gap=1.;
 *count=0;
 for(int i=0;i<n;i++)for(int j=i+1;j<n;j++){
  double d=abs(p[i][0]-p[j][0])-r[i][0]-r[j][0];
  if(d>=max(0.,gap))continue;
  for(int k=1;k<3;k++)d=max(d,abs(p[i][k]-p[j][k])-r[i][k]-r[j][k]);
  gap=min(gap,d);*count+=d<0.;
 }
 return gap;
}
// Cross-section transport, double precision including all 13 wet margins.
V unit(V a){
 double n=max(1.e-12,sqrt(a[0]*a[0]+a[1]*a[1]+a[2]*a[2]));
 return {a[0]/n,a[1]/n,a[2]/n};
}
V cross(V a,V b){
 return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}
extern "C" void stripframe(V *q,V *t,V *n,V *v,V *points,double *co,double *sn,
                           double *width,double *film){
 for(int i=0;i<96;i++){
  V a{};
  for(int j=0;j<65;j++){
   int f=i*65+j;
   if(!j)a=unit(cross(t[f],{0,0,1}));
   else{
    double dot=t[f][0]*a[0]+t[f][1]*a[1]+t[f][2]*a[2];
    for(int k=0;k<3;k++)a[k]-=t[f][k]*dot;
    a=unit(a);
   }
   V b=unit(cross(a,t[f]));
   for(int k=0;k<3;k++){
    n[f][k]=a[k]*co[f]+b[k]*sn[f];
    v[f][k]=b[k]*co[f]-a[k]*sn[f];
   }
   for(int h=f*13;h<f*13+13;h++)
    for(int k=0;k<3;k++)points[h][k]=q[f][k]+width[h]*n[f][k]+film[h]*v[f][k];
  }
 }
}
// Exact closest point among all sampled wet margins. The section AABB
// rejects only margins farther than a point already found for this die.
extern "C" void nearest(int n,const V *surface,int m,const V *die,long long *hit){
 struct Span { V lo,hi; };
 vector<Span> box(n);
 for(int i=0;i<n;i++){
  auto &b=box[i]; b.lo=b.hi=surface[i*13];
  for(int j=i*13+1;j<(i+1)*13;j++)for(int k=0;k<3;k++){
   b.lo[k]=min(b.lo[k],surface[j][k]); b.hi[k]=max(b.hi[k],surface[j][k]);
  }
 }
 #pragma omp parallel for num_threads(4) if(m>32) schedule(static)
 for(int a=0;a<m;a++){
  double best=1.e20;
  for(int i=0;i<n;i++){
   const Span &b=box[i];
   double d2=0;
   for(int k=0;k<3;k++){
    double gap=max({0.,b.lo[k]-die[a][k],die[a][k]-b.hi[k]});
    d2+=gap*gap;
   }
   if(d2>best)continue;
   for(int j=i*13;j<(i+1)*13;j++){
    double t=0;
    for(int k=0;k<3;k++){
     double x=die[a][k]-surface[j][k];t+=x*x;
    }
    if(t<best){best=t;hit[a]=j;}
   }
  }
 }
}

// Same 13 physical margin samples as the visual strip, with the measured
// offset for the flat onion faces. Never gather a second copy per die.
extern "C" void support_heights(int count,const V *sections,const long long *site,
 const V *r,const long long *lot,const V *p,const V *old,double *height){
 for(int i=0;i<count;i++){
  auto node=site[i];
  const V *row=sections+node*13;
  const auto &radius=r[i];
  double result=.0008,top=-1;
  const bool flat=lot[i]==122;
  double ox=p[i][0]-old[node][0],oy=p[i][1]-old[node][1];
  for(int j=0;j<13;j++){
   const auto &d=row[j];
   double a=d[0]/radius[0],b=d[1]/radius[1],rho=a*a+b*b;
   if(rho<=1)result=max(result,d[2]+radius[2]*sqrt(max(0.,1-rho)));
   if(flat && abs(d[0]-ox)<=.84*radius[0] && abs(d[1]-oy)<=.84*radius[1])
    top=max(top,d[2]);
  }
  height[i]=top>=0?top+radius[2]:result;
 }
}

// Evaluate the changing film in material coordinates. Round once on
// output to the display primvar. Retain the order of the original products.
extern "C" void pigment(const double *opacity,const double *contrast,const double *texture,
 const double *tint,const double *edge,const V *wheat,double coat,F *out){
 constexpr V ivory={.999,.813,.551};
 for(int i=0;i<96*65*13;i++){
  double f=min(1.,coat*opacity[i]);
  double grain=1.+.065*coat*contrast[i]+.028*coat*texture[i];
  for(int h=0;h<3;h++){
   double a=(*wheat)[h],c=a+(ivory[h]-a)*f;
   out[i][h]=float(tint[i/13]*c*edge[i%13]*grain);
  }
 }
}
// Group the 705 deposits in their existing portion order. No resort of
// faces or vertices. Position and temperature use the input's own section.
extern "C" void deposits(int count,const int *nodes,const int *edges,const V *shape,
 const V *size,const V *pts,const V *tangent,const V *n,const V *v,F *out){
 for(int i=0;i<count;i++){
  int f=nodes[i];
  auto &p=pts[13*f+edges[i]];
  for(int j=i*40;j<i*40+40;j++){
   auto &a=shape[j];auto &b=size[i];
   for(int k=0;k<3;k++)
    out[j][k]=float(p[k]+tangent[f][k]*(a[0]*b[0])+n[f][k]*(a[1]*b[1])+v[f][k]*(a[2]*b[2]));
  }
 }
}
// Local geometry, texture and two bevel caps for each softened onion die.
// The contact radii are sampled in double precision before conversion.
extern "C" void bevels(int count,const V *p,const V *rad,const V *offset,
 const V *tint,const double *grain,F *points,F *colors){
 for(int i=0;i<count;++i)for(int j=0;j<48;++j){
  int index=i*48+j,wall=count*32+index;
  for(int k=0;k<3;k++){
   double x=p[i][k]+offset[index][k]*rad[i][k];
   double c=tint[i][k];
   points[wall][k]=float(x);colors[wall][k]=float(c);
   if(j>=8 && j<40)continue;
   bool top=j>=40;
   int rim=(top?count*16:0)+16*i+j%8;
   double mid=p[i][k]+(k==2?(top?1.:-1.)*rad[i][2]:0.);
   points[rim][k]=float(x);points[rim+8][k]=float(mid+.0001*(x-p[i][k]));
   colors[rim][k]=float(grain?c*(.86+.21*grain[index]):c);
   colors[rim+8][k]=float(grain?c*1.04:c);
  }
 }
}
