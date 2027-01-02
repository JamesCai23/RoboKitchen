// Rasterize the exact current USD task triangles at the native sample centres.
// xyz in camera frame (+Z forward, +Y down). depth check follows occlusion.
#include <cmath>
#include <algorithm>
#include <vector>
#include <cstdint>
struct P {float x,y,z;};
// Intersect current optical depths and renderer instance IDs before
// converting visible temperatures. No scatter buffers or host mask copies.
extern "C" int register_rays(int n,int count,const uint32_t *paths,
 const uint32_t *instances,const float *z,const float *depth,const float *temp,
 const int *part,uint16_t *ck,uint16_t *out,float *dz,int *support,int *geom){
 int valid=0,geometry=0;
 for(int j=0;j<n;++j){
  ck[j]=out[j]=0;
  if(part[j]<=0)continue;
  ++geometry;
  const float err=std::abs(z[j]-depth[j]);
  if(!(err<.0015f))continue;
  if(std::find(paths,paths+count,instances[j])==paths+count)continue;
  const float t=std::nearbyint((temp[j]+273.15f)*100.f);
  if(!(t>0 && t<=65535) || part[j]>=65536)return -1;
  ck[j]=static_cast<uint16_t>(t);
  out[j]=static_cast<uint16_t>(part[j]);
  ++support[part[j]];
  dz[valid++]=err;
 }
 *geom=geometry;
 return valid;
}
#if defined(__x86_64__)
#include <immintrin.h>
// Only the optical rasterizer uses AVX2 on the assigned tyu host.
extern "C" __attribute__((target("avx2")))
#else
extern "C"
#endif
void cast_world(int n,int nf,const P* v,const int*tri,const float*T,const int*id,
 const double*eye,const double*R,float f,float*D,float*C,int*I){
 // Same double world-to-camera transform and float optical coordinates.
 // Reuse only scratch space. Every point and every ray is initialized anew.
 thread_local std::vector<P>a;
 a.resize(n);
 bool left=true,right=true,above=true,below=true;
 for(int i=0;i<n;i++) {
   double x=v[i].x-eye[0],y=v[i].y-eye[1],z=v[i].z-eye[2];
   auto dot=[&](int j){return float(x*R[j]+y*R[j+1]+z*R[j+2]);};
   float depth=dot(6);
   if(depth<.008f){a[i]={};continue;}
   float inv=1.f/depth;
   const float u=(f*dot(0)*inv+576.f-2.5f)*.25f, w=(f*dot(3)*inv+324.f-2.5f)*.25f;
   a[i]={u,w,inv};
   left&=u<0;right&=u>287;above&=w<0;below&=w>161;
 }
 if(left||right||above||below)return;
 for(int i=0;i<3*nf;i+=3){
  const int A=tri[i],B=tri[i+1],E=tri[i+2];
  const P u=a[A],b=a[B],c=a[E];
  if(!u.z||!b.z||!c.z)continue;
  int L=std::max(0,(int)ceilf(std::min({u.x,b.x,c.x}))),R=std::min(287,(int)floorf(std::max({u.x,b.x,c.x})));
  if(L>R)continue;
  int lo=std::max(0,(int)ceilf(std::min({u.y,b.y,c.y}))),hi=std::min(161,(int)floorf(std::max({u.y,b.y,c.y})));
  if(lo>hi)continue;
  float det=(b.x-u.x)*(c.y-u.y)-(b.y-u.y)*(c.x-u.x);
  if(fabsf(det)<1.e-10f)continue;
  for(int y=lo;y<=hi;y++){
   int x=L;
#if defined(__x86_64__)
   // Long, thin cookware triangles have many exterior sample centres.
   // Test eight adjacent rays per iteration, preserving the exact float
   // divides, triangle order and strict depth comparison. No cached rays.
   for(;x+7<=R;x+=8){
    const __m256 dx=_mm256_setr_ps(0,1,2,3,4,5,6,7)+float(x)-u.x;
    const float dy=y-u.y;
    const __m256 j=(dx*(c.y-u.y)-dy*(c.x-u.x))/det;
    const __m256 k=(dy*(b.x-u.x)-dx*(b.y-u.y))/det;
    const __m256 l=1.f-j-k;
    const auto inside=(j>=0.f)&(k>=0.f)&(l>=0.f);
    if(!_mm256_movemask_ps((__m256)inside))continue;
    const int s=y*288+x;
    const __m256 denom=j*b.z+k*c.z+l*u.z;
    const __m256 depth=1.f/_mm256_blendv_ps(_mm256_set1_ps(1.f),denom,(__m256)inside);
    const __m256i mask=(__m256i)(inside & (depth<_mm256_loadu_ps(D+s)));
    const __m256 temp=depth*(l*u.z*T[A]+j*b.z*T[B]+k*c.z*T[E]);
    _mm256_maskstore_ps(D+s,mask,depth);
    _mm256_maskstore_ps(C+s,mask,temp);
    _mm256_maskstore_epi32(I+s,mask,_mm256_set1_epi32(id[A]));
   }
#endif
   for(;x<=R;x++){
   float j=((x-u.x)*(c.y-u.y)-(y-u.y)*(c.x-u.x))/det,k=((y-u.y)*(b.x-u.x)-(x-u.x)*(b.y-u.y))/det,l=1-j-k;
   if(j<0||k<0||l<0)continue;
   float depth=1.f/(j*b.z+k*c.z+l*u.z);
   int s=y*288+x;
   if(depth<D[s]){
    D[s]=depth;C[s]=depth*(l*u.z*T[A]+j*b.z*T[B]+k*c.z*T[E]);I[s]=id[A];
   }
   }
  }
 }
}


// The submitted vertex coordinates also define the area-weighted normals.
extern "C" void normals(int n,int nf,const P*v,const int*idx,P*no,P*ext){
 P lo=v[0],hi=lo;
 for(int i=0;i<n;i++){
  const P p=v[i];
  lo={std::min(lo.x,p.x),std::min(lo.y,p.y),std::min(lo.z,p.z)};
  hi={std::max(hi.x,p.x),std::max(hi.y,p.y),std::max(hi.z,p.z)};
  no[i]={0,0,0};
 }
 ext[0]=lo;ext[1]=hi;
 for(int i=0;i<3*nf;i+=3){
  P a=v[idx[i]],b=v[idx[i+1]],c=v[idx[i+2]];
  b={b.x-a.x,b.y-a.y,b.z-a.z}; c={c.x-a.x,c.y-a.y,c.z-a.z};
  P d={b.y*c.z-b.z*c.y,b.z*c.x-b.x*c.z,b.x*c.y-b.y*c.x};
  for(int j=i;j<i+3;j++){
   P &t=no[idx[j]];t.x+=d.x;t.y+=d.y;t.z+=d.z;
  }
 }
 for(int i=0;i<n;i++){
  P &p=no[i];float m=1/std::max(1.e-12f,sqrtf(p.x*p.x+p.y*p.y+p.z*p.z));
  p.x*=m;p.y*=m;p.z*=m;
 }
}
inline double sat(double x){return std::clamp(x,0.,1.);}
inline double mix(double a,double b,double x){return a+(b-a)*x;}
static inline double noise(const double*table,double x,double y,double z,double k,double d){
 auto coord=[&](double t,int stride,double&u,int&diff){
  t=t*k+d;int m=(int)floor(t);u=t-m;m=(m%53+53)%53;
  diff=(m==52?-52:1)*stride;return m*stride;
 };
 int dx,dy,dz;double u,v,w;
 int a=coord(x,2809,u,dx)+coord(y,53,v,dy)+coord(z,1,w,dz);
 auto col=[&](int offset){return mix(table[offset],table[offset+dz],w);};
 return mix(mix(col(a),col(a+dy),v),mix(col(a+dx),col(a+dx+dy),v),u);
}
// Immutable tissue coordinates only. Apply current displacement, temperature,
// searing and retained slurry at every vertex at the time of each exposure.
extern "C" void meat(int n,int cap,const double*field,const double*state,
                    const double*noise_table,P*v,P*c,float*T){
 const double *p=state;
 const double cs=cos(p[3]),sn=sin(p[3]),scale=p[4],cook=p[5],sear=p[6];
 const double raw[3]={cap?.58:.61,cap?.146:.196,cap?.135:.141};
 const double done[3]={.685,.418,.246},fat[3]={.92,.733,.518},crust[3]={.208,.037,.006},wet[3]={.525,.018,.004};
 for(int i=0;i<n;i++,field+=7){
  double x=field[0],y=field[1],z=field[2]*scale;
  double X=x*cs-y*sn,Y=(x*sn+y*cs)*(cap?1:p[13]);
  double temp=cap?mix(p[7],p[8],field[6]):mix(p[8],p[9],field[6]);
  double coat=0.,bright=0.;
  if(p[10]>0.){
   double gap=z+p[2]-p[11];
   double a=noise(noise_table,x,y,z,345,3.77*p[14]),b=noise(noise_table,x,y,z,127,2.67*p[14]+13);
   double film=p[10]*std::clamp(1.22+.54*b+.36*a-gap*35,.06,2.4);
   coat=1-exp(-film/.000135);z+=film*sat(gap*440);
   bright=std::clamp(.95+.34*b+.25*a,.37,1.36);temp=mix(temp,p[12],coat);
  }
  v[i]={float(X+p[0]),float(Y+p[1]),float(z+p[2])};T[i]=temp;
  double brown=sat(sear*field[5]);float col[3];
  for(int j=0;j<3;j++){
   double natural=mix(mix(raw[j],done[j],cook),fat[j],field[3])*field[4];
   col[j]=mix(mix(natural,crust[j],brown),bright*wet[j],coat);
  }
  c[i]={col[0],col[1],col[2]};
 }
}
extern "C" void capfield(int n,const double*f,const double*p,double*vs,P*c,float*t){
 const double pale[]={.92,.751,.46},gold[]={.68,.206,.021},dark[]={.266,.048,.008},red[]={.39,.016,.004};
 for(int j=0;j<n;j++,f+=11,vs+=3){
  double q=std::clamp(f[3]+f[4]*p[0],.79,1.21);
  for(int k=0;k<3;k++)vs[k]=f[k]*q*p[1];
  vs[0]+=p[2]*sat(vs[2]/p[1]);
  t[j]=p[3]+f[5]*(p[4]-p[3])+f[6]*(p[5]-p[3]);
  double b=sat(p[6]*f[7]),ch=std::clamp(p[7]*f[8],0.,.85);
  double wet=p[8]?std::clamp((p[8]/p[1]-1-f[2])*7+f[10],0.,.95):0;
  float color[3];
  for(int k=0;k<3;k++)color[k]=mix(mix(mix(pale[k],gold[k],b),dark[k],ch)*f[9],red[k],wet);
  c[j]={color[0],color[1],color[2]};
 }
}

// Same flared enamel wall, 80 um muscle columns, spherical caps and
// Kelvin-Voigt support. No contact state is carried by the library.
// Column layout [16][2][1001] = volume, section. Body rows are SI.
extern "C" double support(int count, double dt, double soup_ml,
 const double *wall, const double *column, const double *shape, const double *raw,
 const double *mass, const double *film, double *bed, double *body){
 constexpr double pi=3.14159265358979323846, g=9.81;
 double z=bed[0], scale[16], residual=0;
 double *coating=bed+3, *muscle=coating+16;
 double film8[8];
 for(int j=0;j<16;j++){
  const double *s=shape+j*3;
  scale[j]=mass[j]/raw[j];
  double exposed=s[0]+s[1]*mass[j]/raw[j]-z;
  coating[j]=film[j]*1e6*sat(exposed/.012)*s[2];
  if(j<8)film8[j]=coating[j];else film8[j-8]+=coating[j];
 }
 auto sum8=[](double *x){return ((x[0]+x[1])+(x[2]+x[3]))+((x[4]+x[5])+(x[6]+x[7]));};
 soup_ml-=sum8(film8);
 for(int iteration=0;iteration<12;iteration++){
  double capacity=0,R=wall[0];
  for(int k=0;k<10;k+=2){
   double r=wall[k],a=wall[k+1],s=wall[k+2],b=wall[k+3];
   double dz=std::min(z,b)-a;
   if(dz<=0)break;
   R=r+(s-r)*dz/(b-a);
   capacity+=pi*dz*(r*r+r*R+R*R)/3;
   if(z<=b)break;
   if(k==8){capacity+=pi*s*s*(z-b);R=s;}
  }
  double area=pi*R*R, solid=0.;
  for(int j=0;j<16;j++){
   double u=std::clamp((z-shape[j*3])/(scale[j]*.00008),0.,999.);
   int n=int(u);
   const double *v=column+j*2002;
   double dv=scale[j]*(v[n]+(u-n)*(v[n+1]-v[n]));
   muscle[j]=dv*1e6; area-=v[n+1001];solid+=dv;
  }
  double cap[8]={}, cross[8]={}, caps=0.,sections=0.;
  for(int i=0;i<count;i++){
   double *a=body+12*i;
   double r=a[0],d=a[5]=std::clamp(z-(a[1]-r),0.,2*r);
   cap[i]=pi*(d*d)*(r-d/3);cross[i]=pi*d*(2*r-d);
   a[6]=cap[i]*1e6;a[7]=cap[i]*1060*g;
   caps+=cap[i];sections+=cross[i];
  }
  if(count==8){caps=sum8(cap);sections=sum8(cross);}
  residual=capacity-solid-caps-soup_ml*1e-6;
  if(std::abs(residual)<1.e-12 || iteration==11)break;
  z=std::max(.008,z-residual/std::max(.01,area-sections));
 }
 bed[0]=z;bed[1]=residual*1e6;bed[2]=soup_ml;
 double correction=0.;
 for(int i=0;i<count;i++){
  double *a=body+12*i;
  double gap=a[8]=a[1]-a[3];
  a[9]=gap<=0?std::max(0.,-510*gap-4.1*a[2]):0.;
  a[10]=-std::min(1.,a[5]/.008)*3.7*a[2];
  double normal=a[11]=a[9]+a[7]+a[10];
  correction+=normal-a[4]*g;
  if(dt){a[2]+=dt*(normal/a[4]-g);a[1]+=dt*a[2];}
 }
 return correction;
}

// All droplets advance in source order. The first contact still transfers
// enthalpy, impulse and mass in that order in the coupled solver.
extern "C" void ballistic(int n,double dt,double *x){
 for(int j=0;j<n;j++,x+=6){
  x[5]-=dt*9.81;
  for(int k=0;k<3;k++)x[k]+=dt*x[k+3];
 }
}

// Broadcast each displaced cluster directly into its final float32
// vertex/colour/temperature and int32 triangle buffers.
extern "C" void cloud(int m,int n,int nf,double noise,const double*unit,
 const int*tri,const double*state,P*v,int*f,P*c,float*T){
 for(int i=0;i<m;i++,state+=12){
  for(int j=0;j<n;j++){
   double x=unit[j*3]*state[3],y=unit[j*3+1]*state[4],z=unit[j*3+2]*state[5];
   if(noise){
    double d=1+noise*std::sin(5*x*230+i+j*2.58);
    x*=d;y*=d;z*=d;
   }
   int k=n*i+j;
   v[k]={float(x*state[6]-y*state[7]+state[0]),float(x*state[7]+y*state[6]+state[1]),float(z+state[2])};
   c[k]={float(state[8]),float(state[9]),float(state[10])};
   T[k]=state[11];
  }
  for(int j=0;j<nf*3;j++)*f++=tri[j]+i*n;
 }
}

// Physical onion ribbons. Preserve scipy query_pairs' iteration order on
// both sides of np.add.at, including repeated contacts on a single layer.
extern "C" void ribbon_impulses(int n, int stride, int count, const int64_t* pairs,
        const double* xy, const double* mass, double* v) {
 struct Reaction {int layer; double x,y;};
 thread_local std::vector<Reaction> opposite;
 thread_local std::vector<double> dp;
 opposite.clear(); dp.assign(2*n,0.);
 for(int k=0;k<count;k++){
  int i=pairs[2*k],j=pairs[2*k+1],a=i/stride,b=j/stride;
  if(a==b)continue;
  double x=xy[2*i]-xy[2*j], y=xy[2*i+1]-xy[2*j+1];
  double r=std::max(1.e-6,std::sqrt(x*x+y*y));
  double reduced=1./(1./mass[a]+1./mass[b]);
  double impulse=(.0052/r-1.)*reduced*2.2;
  x*=impulse; y*=impulse;
  dp[2*a]+=x; dp[2*a+1]+=y;
  opposite.push_back({b,x,y});
 }
 for(auto q:opposite){dp[2*q.layer]-=q.x;dp[2*q.layer+1]-=q.y;}
 for(int i=0;i<n;i++){
  v[3*i]+=dp[2*i]/mass[i];v[3*i+1]+=dp[2*i+1]/mass[i];
 }
}

// Contact points on the current rolled shell. An exact tie uses the first
// sample along the arc, as in argmin. No proxy disk or change of pitch.
extern "C" void ribbon_arcs(int n,int stride,const double *rest,const double *pos,
        const double *roll,const double *c,const double *sn,double *xy,
        const double *spoon,double *d){
 for(int i=0;i<n;i++){
  double best=INFINITY;
  for(int j=0;j<stride;j++,rest+=3,xy+=2){
   double x=rest[2]*(roll[i]>0?1.:-1.),y=rest[1];
   xy[0]=pos[3*i]+(x*c[i]-y*sn[i]);xy[1]=pos[3*i+1]+(x*sn[i]+y*c[i]);
   if(spoon){
    double dx=xy[0]-spoon[0],dy=xy[1]-spoon[1],r=dx*dx+dy*dy;
    if(r<best){best=r;d[3*i]=dx;d[3*i+1]=dy;}
   }
  }
 }
}

// Directional support is determined only after real fracture and impact.
// Evaluate every vertex for each of the original 101 angles in one pass.
extern "C" void ribbon_feet(int n,int stride,int angles,const double* rest,
        const double* cs,double* out){
 for(int i=0;i<n;i++,rest+=3*stride){
  for(int a=0;a<angles;a++){
   double bound=-INFINITY;
   for(int j=0;j<stride;j++)
    bound=std::max(bound,rest[3*j]*cs[2*a]-rest[3*j+2]*cs[2*a+1]);
   out[a*n+i]=bound;
  }
 }
}

// Resolve gravity, interpolated cut-shell support, oil drag and rim contact.
// Keep the original packed contact order for the caller's dot product.
extern "C" int ribbon_floor(int n,double dt,const double *roll,const double *feet,
        const double *bound,const double *mass,double *p,double *v,double *m,double *vz){
 int count=0;
 for(int j=0;j<n;j++,p+=3,v+=3){
  v[2]-=dt*9.81;
  for(int k=0;k<3;k++)p[k]+=dt*v[k];
  double a=(roll[j]+M_PI/2)*(100/M_PI);
  int i=std::min(int(a),99);
  double floor=.008+feet[i*n+j]*(1-(a-i))+feet[(i+1)*n+j]*(a-i);
  bool hit=p[2]<floor;
  if(hit){m[count]=-mass[j];vz[count++]=v[2];p[2]=floor;v[2]=0.;}
  const double drag=hit?1.-dt*7.:1.-dt*.5;
  v[0]*=drag;v[1]*=drag;
  double r=std::max(1.e-8,std::sqrt(p[0]*p[0]+p[1]*p[1]));
  double penetration=r+bound[j]-.144;
  if(penetration>0){
   double x=p[0]/r,y=p[1]/r;
   p[0]-=penetration*x;p[1]-=penetration*y;
   double speed=1.18*std::max(0.,v[0]*x+v[1]*y);
   v[0]-=speed*x;v[1]-=speed*y;
  }
 }
 return count;
}

// Keep both reductions in NumPy, with the same 2 N cap and shear work.
extern "C" void ribbon_force(int n,const double *d,const double *spoon,
        const double *v,const double *mass,double *force,double *length){
 for(int i=0;i<n;i++,d+=3,v+=3,force+=2){
  const double x=d[0]/.016,y=d[1]/.028,z=(d[2]-.023)/.036;
  double hit=std::clamp(1.-(x*x+y*y+z*z),0.,1.);
  for(int j=0;j<2;j++)force[j]=(spoon[j]-v[j])*hit*mass[i]*36;
  length[i]=std::sqrt(force[0]*force[0]+force[1]*force[1]);
 }
}
extern "C" void ribbon_push(int n,double dt,double scale,const double *d,
        const double *mass,double *v,double *spin,double *force,double *length){
 for(int i=0;i<n;i++,v+=3,d+=3,force+=2){
  for(int j=0;j<2;j++){
   force[j]*=scale;
   v[j]+=dt*force[j]/mass[i];
  }
  spin[i]+=dt*(d[0]*force[1]-d[1]*force[0])/(mass[i]*.00048);
  length[i]=std::sqrt(force[0]*force[0]+force[1]*force[1]);
 }
}
