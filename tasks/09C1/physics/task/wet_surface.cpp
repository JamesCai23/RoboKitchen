// Numerical rendering helpers. All spacing, kernels and wet supports are
// taken from the live solver. The physical integrator is left unchanged.
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
#include <immintrin.h>
extern "C" int identical(const void *a,const void *b,size_t size){
 return std::memcmp(a,b,size)==0;
}
extern "C" void sample_height(const double* src,const double* x,const double* y,
                               int n,double spacing,double* z){
 for(int a=0;a<n;a++){
  const double ax=std::clamp(x[a]/spacing+10.,0.,19.9999);
  const double ay=std::clamp(y[a]/spacing+10.,0.,19.9999);
  const int i=int(ax), j=int(ay), k=j*21+i;
  const double u=ax-i, v=ay-j;
  z[a]=(1-v)*((1-u)*src[k]+u*src[k+1])+v*((1-u)*src[k+21]+u*src[k+22]);
 }
}
extern "C" void wet_union(double* out,int n,double step,const double* coords,
                           int grains,int reach){
 // Determine the upper envelope in log space. Evaluate the original
 // exp and multiply once per winner. In a rounding tie evaluate both.
 thread_local std::vector<double> tmp;
 tmp.resize(3*n*n);
 double *score=tmp.data(),*power=score+n*n,*weight=power+n*n;
 std::fill_n(score,n*n,-1.e9);
 auto resolve=[&](int k,double val,double exponent,double amplitude){
  if(std::abs(val-score[k])<1.e-10){
   if(amplitude*std::exp(exponent)<=weight[k]*std::exp(power[k]))return;
  }else if(val<score[k])return;
  score[k]=val;power[k]=exponent;weight[k]=amplitude;
 };
 for(int i=0;i<grains;i++){
  const double* c=coords+i*7;
  int a=int(std::nearbyint(c[0]/step))+n/2,b=int(std::nearbyint(c[1]/step))+n/2;
  int lo=std::max(0,a-reach),hi=std::min(n-1,a+reach);
  const double offset=std::log(c[6]);
  const auto full=_mm256_set1_pd;
  for(int j=std::max(b-reach,0);j<=std::min(n-1,b+reach);j++){
   double dy=(j-n/2)*step-c[1];
   int k=lo;
   for(;k+3<=hi;k+=4){
    int base=n*j+k;
    auto idx=_mm256_add_pd(full(k-n/2),_mm256_setr_pd(0,1,2,3));
    auto x=_mm256_sub_pd(_mm256_mul_pd(idx,full(step)),full(c[0]));
    auto u=_mm256_div_pd(_mm256_add_pd(_mm256_mul_pd(x,full(c[2])),full(dy*c[3])),full(c[4]));
    auto w=_mm256_div_pd(_mm256_sub_pd(full(dy*c[2]),_mm256_mul_pd(x,full(c[3]))),full(c[5]));
    auto e=_mm256_mul_pd(full(-1.24),_mm256_add_pd(_mm256_mul_pd(u,u),_mm256_mul_pd(w,w)));
    auto val=_mm256_add_pd(e,full(offset)),old=_mm256_loadu_pd(score+base);
    auto diff=_mm256_sub_pd(val,old);
    if(_mm256_movemask_pd(_mm256_cmp_pd(_mm256_max_pd(diff,_mm256_sub_pd(full(0),diff)),full(1.e-10),_CMP_LT_OQ))){
     for(int h=0;h<4;++h)resolve(base+h,val[h],e[h],c[6]);
     continue;
    }
    auto take=_mm256_cmp_pd(val,old,_CMP_GT_OQ);
    _mm256_storeu_pd(score+base,_mm256_max_pd(old,val));
    _mm256_storeu_pd(power+base,_mm256_blendv_pd(_mm256_loadu_pd(power+base),e,take));
    _mm256_storeu_pd(weight+base,_mm256_blendv_pd(_mm256_loadu_pd(weight+base),full(c[6]),take));
   }
   for(;k<=hi;k++){
    double dx=(k-n/2)*step-c[0];
    double u=(dx*c[2]+dy*c[3])/c[4],w=(dy*c[2]-dx*c[3])/c[5];
    double e=-1.24*(u*u+w*w);
    resolve(n*j+k,offset+e,e,c[6]);
   }
  }
 }
 for(int k=0;k<n*n;k++)if(score[k]>-1.e9)out[k]=weight[k]*std::exp(power[k]);
}
extern "C" int wet_triangles(const double *h,const int* f,int n,double limit,int *out){
 int count=0;
 for(int i=0;i<n;++i,f+=3){
  if(std::max({h[f[0]],h[f[1]],h[f[2]]})<=limit)continue;
  *out++=f[0];*out++=f[1];*out++=f[2];++count;
 }
 return count;
}
extern "C" void bounds(const float* p, int n,float* b) {
 for(int j=0;j<3;j++){b[j]=b[3+j]=p[j];}
 for(int i=1;i<n;i++) for (int j=0;j<3;j++){
  b[j]=std::min(b[j],p[3*i+j]);b[3+j]=std::max(b[3+j],p[3*i+j]);
 }
}
// Cache miss only. Build immutable local shape coefficients, one tracer
// at a time. Size, coating, pose and temperature still come from this edge.
extern "C" void grain_shapes(int kind,int count,int nv,const double* phases,
                             const double* q,double* out){
 for(int i=0;i<count;++i){
  double phase=phases[i]*6.28;
  const double bend=.14+.14*std::sin(phase),cs=std::cos(phase);
  for(int j=0;j<nv;++j,out+=5){
   double x=q[3*j],y=q[3*j+1],z=q[3*j+2];
   if(kind==2){
    double d=y-.14*std::sin(phase+x*2.6),seam=std::exp(-18*(d*d));
    z-=.079*seam*std::max(z,0.);
    y*=1+.17*x*x-.072*x+.048*std::cos(phase+x*4.7);
    y+=bend*(x*x-.2);
    double h=z*(1+.15*x*x-.078*x)+.13*cs*x-.09*x*x;
    x+=.055*y*y+.041*std::sin(phase+h*3);
    out[4]=std::clamp(.105+.57*(1-h)+.21*x*x+.19*seam
        +.11*std::sin(phase*3+x*4)+.09*std::cos(phase-4*y),0.,1.);
    out[3]=1+.072*std::sin(phase+4*x+y*3)+.071*std::cos(phase+3*h);
   }else{
    double shade=1+.08*z+.07*std::sin(phase+x*4+y*3);
    x+=.07*y*y-.055*z*z;y*=1-.19*x;z*=1-.12*x;z-=.12*(x*x-.34);
    z-=.12*std::exp(-y*y*28)*(z>.2);x+=.059*std::sin(phase+4*z);
    shade+=.10*std::exp(-4*x*x-3*y*y)-.085*std::abs(x);
    if(kind==1){z*=.94+.08*cs;shade*=.94+.12*z;}
    out[3]=shade;out[4]=0.;
   }
   out[0]=x;out[1]=y;out[2]=z;
  }
 }
}
extern "C" void kernels(int n,int k,const int* which,const double* src,
                        const double* xform,const double* o,const double* rot,float* points,
                        float* colours){
 // Each immutable shape includes the original shape and two mantle terms
 // (shade and the amount of red sauce). Only the transform, location and
 // composition are supplied by each exposure.
 const double coat[3]={.677,.097,.015};
 for(int i=0;i<n;i++){
  const double *entry=xform+i*13;
  const double *v=src+size_t(which[i])*k*5;
  for(int j=0;j<k;j++,v+=5,points+=3,colours+=3){
   const double x=v[0]*entry[3],y=v[1]*entry[4],z=v[2]*entry[5];
   const double rx=x*entry[6]-y*entry[7],ry=x*entry[7]+y*entry[6];
   const double u=rx+entry[0],v0=ry+entry[1],h=(z+(rx*entry[11]+ry*entry[12]))+entry[2];
   if(rot){
    for(int d=0;d<3;d++)points[d]=(rot[d*3]*u+rot[d*3+1]*v0+rot[d*3+2]*h)+o[d];
   }else{
    points[0]=u+o[0];points[1]=v0+o[1];points[2]=h+o[2];
   }
   for (int d=0;d<3;d++) colours[d]=(v[3]*entry[8+d])*(1.-v[4])+coat[d]*v[4];
  }
 }
}

// The tilted spoon's visible volume solve. Keep all quadrature points
// and bisection steps, and avoid 23 full grids of NumPy temporaries.
extern "C" double level(int n,const double* x,const double* bottom,const double* texture,
                         const double* weight,double r,double z,double tangent,double target){
 double lo=-tangent*r,hi=z+tangent*r,plane=0;
 for(int it=0;it<23;it++){
  plane=(hi+lo)*.5;
  double volume=0.;
  for(int i=0;i<n;i++){
   double h=std::min(z,plane+tangent*x[i]);
   volume+=std::max(0.,h+texture[i]*std::clamp((h-bottom[i])/.002,0.,1.)-bottom[i])*weight[i];
  }
  if(volume<target)lo=plane;else hi=plane;
 }
 return plane;
}

// Same grid, same wet/dry threshold, same ordering as the input surface.
// Work in doubles until the final USD and radiometer vertex stream.
#include <vector>
static inline double sample(const double* a,double x,double y,double dx){
 const double ax=std::clamp(x/dx+10.,0.,19.9999),ay=std::clamp(y/dx+10.,0.,19.9999);
 const int i=int(ax),j=int(ay),k=21*j+i;
 const double u=ax-i,v=ay-j;
 return (1-v)*((1-u)*a[k]+u*a[k+1])+v*((1-u)*a[k+21]+u*a[k+22]);
}
extern "C" void dish_depth(int n,double dx,double rich,const double* basis,
                            const double* z0,double* caps,double* raw){
 const double edge=.949*(dx*10);
 for(int i=0;i<n;++i,basis+=10){
  const double depth=sample(z0,basis[2],basis[3],dx)/basis[4]+basis[5];
  const double column=std::max(0.,depth-basis[1]);
  const double reach=dx*10+.002+rich*.0038*basis[7];
  const double turn=std::clamp((basis[0]-edge)/std::max(.001,reach-edge),0.,1.);
  const double film=1.-turn*turn*(3.-2.*turn);
  const double wave=std::min(column*.18,.00077)*basis[6]+rich*std::min(column*.22,.00235)*basis[7];
  const double h=(column+wave)*film;
  caps[i]*=std::clamp(h/.002,0.,1.);
  raw[i]=h+caps[i];
 }
}
// Pan coordinates and wave coefficients are fixed by the vessel.
// Use the actual wood tip, stirring phase and pressure at each input.
extern "C" void pan_depth(int n,double dx,double rich,double phase,
     double sx,double sy,double shear,const double *grid,const double *fixed,
     double *basis,const double* z0,double* raw){
 const double c=std::cos(phase),s=std::sin(phase);
 for(int i=0;i<n;i++,grid+=3,fixed+=12,basis+=10){
  const double x=grid[0],y=grid[1];
  double h=sample(z0,basis[2],basis[3],dx)/basis[4];
  double wave=fixed[0]*c+fixed[1]*s;
  double patches=fixed[2]*c+fixed[3]*s+.31*std::cos(fixed[4]+1.64*(fixed[5]*c+fixed[6]*s));
  basis[7]=patches;
  basis[8]=fixed[7]+fixed[8]*c+fixed[9]*s;
  basis[9]=.121*patches+fixed[10];
  double relief=1.;
  if(shear){
   double d=std::hypot(x-sx,y-sy),r=(d-.023)/.009,u=d/.013;
   relief+=shear*(.28*std::exp(-r*r)-.84*std::exp(-u*u));
  }
  double ripple=std::min(.18*h,.00077)*wave+rich*std::min(.22*h,.00235)*patches;
  double depth=std::max(0.,(h+ripple)*relief-basis[1])*fixed[11];
  raw[i]=depth;
 }
}
// Join capillary union with the current pressure surface in original order.
extern "C" void add_caps(int n,double *raw,double *caps){
 for(int i=0;i<n;i++){
  caps[i]*=std::clamp(raw[i]/.002,0.,1.);
  raw[i]+=caps[i];
 }
}
extern "C" int dish_vertices(int n,int rows,int nf,double dx,double rich,double scale,
     const double* grid,const double* basis,const double* raw,const double* caps,
     const double* cells,const double* origin,int* faces,float* xyz,float* rgb,float* heat){
 const int count=n*rows;
 thread_local std::vector<int> index,donor;
 index.resize(count);donor.resize(count);
 std::fill_n(donor.data(),count,-1);
 const bool compact=rich>.03 && nf<1.35*count;
 if(compact){
  std::fill_n(index.data(),count,-1);
  for(int k=0;k<3*nf;k++)index[faces[k]]=0;
 }
 bool dry=false;
 for(int i=0;i<count;i++){
  auto b=basis+10*i;
  if(sample(cells,b[2],b[3],dx)>=1.e-7)donor[i]=i;else dry=true;
 }
 // The original two ordered passes over the four neighbours of each
 // dry vertex. Changes within a single direction take effect together.
 std::vector<int> add;
 if(dry)for(int pass=0;pass<2;pass++)for(int d:{-n,n,1,-1}){
  add.clear();
  for(int i=0;i<count;++i)if(donor[i]<0){
   int k=i+d;
   if(d==1 && k%n==0)k-=n;
   if(d==-1 && i%n==0)k+=n;
   if(k<0)k+=count;
   if(k>=count)k-=count;
   if(donor[k]>=0)add.push_back(i);
  }
  for(int i:add){
   int k=i+d;
   if(d==1 && k%n==0)k-=n;
   if(d==-1 && i%n==0)k+=n;
   donor[i]=donor[(k+count)%count];
  }
 }
 int size=0;
 for(int i=0;i<count;++i){
  if(compact && index[i]<0)continue;
  index[i]=size;
  const int j=donor[i]<0?i:donor[i];
  const double* b=basis+10*j;
  const double x=b[2],y=b[3];
  // Interpolate all six channels with one identical bilinear stencil.
  const double ax=std::clamp(x/dx+10.,0.,19.9999),ay=std::clamp(y/dx+10.,0.,19.9999);
  int k=int(ay)*21+int(ax);
  const double u=ax-int(ax),v=ay-int(ay);
  auto get=[&](int c){
   auto a=cells+441*c+k;
   return (1-v)*((1-u)*a[0]+u*a[1])+v*((1-u)*a[21]+u*a[22]);
  };
  const double mass=std::max(1.e-10,get(0));
  const double spec=basis[10*i+8]+rich*basis[10*i+9];
  const double scaleRGB[]={.037,-.372,-.455},rim[]={113.,112.,29.};
  for(int c=0;c<3;c++){
   double colour=get(c+1)/mass;
   colour=colour*(1.+rich*scaleRGB[c])+caps[j]*rim[c];
   if(c==1)colour*=1.+rich*.195*b[7];
   rgb[3*size+c]=spec*colour;
  }
  heat[size]=get(4)/std::max(1.e-10,get(5));
  xyz[3*size]=grid[3*i]+origin[0];xyz[3*size+1]=grid[3*i+1]+origin[1];
  xyz[3*size+2]=basis[10*i+1]+scale*raw[i]-std::max(0.,.00013-raw[i])+origin[2];
  ++size;
 }
 if(compact)for(int k=0;k<3*nf;k++)faces[k]=index[faces[k]];
 return size;
}

// Preserve all channels used by the sensor. RGB copies exclude the renderer's
// alpha byte. Make one pass over strided RGBA, including the freshness test.
extern "C" int scanlines(const uint8_t *src,const uint8_t *prev,int step,int prev_step,
                         uint8_t *dst){
 unsigned nonzero=0,different=prev?0:1;
 for(int y=0;y<648;++y){
  *dst++=0;
  for(int x=0;x<1152;++x){
   nonzero|=src[0]|src[1]|src[2];
   if(prev){
    different|=(src[0]^prev[0])|(src[1]^prev[1])|(src[2]^prev[2]);
    prev+=prev_step;
   }
   *dst++=src[0];*dst++=src[1];*dst++=src[2];src+=step;
  }
 }
 return nonzero && different;
}

// Resolve the nearest mesh against the actual RTX image plane. Use the
// original float32 tolerance, double precision worktop rays and cK rounding.
extern "C" int register_depth(const float *z,const double *eye,const double *ray,
 const float *model,const float *tc,const int *tag,uint16_t *ck,uint16_t *part,
 float *estimated,float *errors,int *counts){
 int n=0;
 for(int y=0;y<162;++y)for(int x=0;x<288;++x,ray+=3){
  const int i=288*y+x;
  float d=z[1152*(4*y+2)+4*x+2],delta=std::abs(model[i]-d),t=tc[i];
  bool valid=std::isfinite(d);
  int k=0;
  estimated[i]=0.f;
  if(tag[i]>0 && valid && delta<.002f+.001f*d){
   k=tag[i];estimated[i]=model[i];errors[n++]=delta;
  }else if(valid && model[i]>d-.001f && std::abs(eye[2]+ray[2]*d)<.00085 &&
           std::abs(eye[0]+ray[0]*d-.1875)<.525 && std::abs(eye[1]+ray[1]*d-.0045)<.414){
   t=22.f;k=11;
  }
  if(k<0 || k>=256)return -1;
  ++counts[k];part[i]=k;
  ck[i]=k?std::nearbyint((t+273.15f)*100.f):0;
 }
 return n;
}

// Sample the live surface directly at each moving tracer and slope probe.
// Keep the same wall profile, wave terms, pressure relief and wet footprint
// as the continuous surface. This path does not interpolate a prior frame.
static inline double bottom_at(double r,bool bowl){
 if(bowl){
  if(r<=.087)return 0.;
  if(r<.095)return (r-.087)*(.003/(.095-.087));
  if(r<.106)return .003+(r-.095)*(.009/(.106-.095));
  if(r<.117)return .012+(r-.106)*(.012/(.117-.106));
  if(r<.123)return .024+(r-.117)*(.010/(.123-.117));
  return .034;
 }
 if(r<=.112)return 0.;
 if(r<.118)return (r-.112)*(.003/(.118-.112));
 if(r<.123)return .003+(r-.118)*(.007/(.123-.118));
 if(r<.125)return .010+(r-.123)*(.007/(.125-.123));
 return .017;
}
extern "C" void marker_height(int n,int bowl,double dx,double rich,double phase,
   double shear,double scale,const double* wood,const double* origin,
   const double* inside,const double* z0,const double* xx,const double* yy,double* out){
 const double rad=dx*10,edge=rad*(bowl?.949:.905);
 for(int i=0;i<n;++i){
  double x=xx[i],y=yy[i],r=std::hypot(x,y),b=bottom_at(r,bowl);
  double f=std::min(1.,(bowl?.949:.904)*rad/std::max(r,1.e-8)),u=x*f,v=y*f;
  double h=sample(z0,u,v,dx)/std::max(.1,sample(inside,u,v,dx));
  if(bowl)h=std::max(0.,h+bottom_at(std::hypot(u,v),true)-b);
  double patch=.55*std::sin(108*x+phase+.91*std::cos(176*y))*std::cos(139*y-33*x)
        +.31*std::cos(262*y+159*x+1.64*std::sin(83*x+phase))
        +.22*std::sin(303*x+phase-199*y+.78*std::cos(344*y));
  double reach=bowl?rad+.002+rich*.0038*patch:.122;
  double turn=std::clamp((r-edge)/std::max(.001,reach-edge),0.,1.);
  double film=1.-turn*turn*(3.-2.*turn);
  double p=std::sin(295*x+1.4*std::sin(162*y)+phase)*std::sin(417*y-61*x);
  double q=std::sin(776*y+405*x+.74*std::cos(342*x))*std::sin(394*x-228*y+phase);
  double w=std::cos(99*x-156*y+1.7*std::sin(117*x)+phase);
  double wave=std::min(.18*h,.00077)*(.81*p+.54*q+.63*w)+rich*std::min(.22*h,.00235)*patch;
  double relief=1.;
  if(!bowl && shear){
   double d=std::hypot(x-wood[0]+origin[0],y-wood[1]+origin[1]);
   double l=(d-.023)/.009,k=d/.013;
   relief+=shear*(.28*std::exp(-l*l)-.84*std::exp(-k*k));
  }
  double column=bowl?h+wave:std::max(0.,(h+wave)*relief-b);
  out[i]=b+scale*(column*film);
 }
}

// Keep the original float32 matrix product (three ordered FMAs) and the
// same pixel centres. The native USD lens supplies a Python float focal.
extern "C" void project_vertices(int n,const float* __restrict__ p,
   const float* __restrict__ e,const float* __restrict__ b,float f,
   float* __restrict__ out){
 for(int i=0;i<n;i++){
  float x=p[3*i]-e[0],y=p[3*i+1]-e[1],z=p[3*i+2]-e[2];
  auto axis=[&](int k){
   return std::fma(z,b[k+2],std::fma(y,b[k+1],x*b[k]));
  };
  float d=-axis(6),den=std::max(d,.0001f);
  out[3*i]=(f*axis(0)/den+576.f-2.5f)*.25f;
  out[3*i+1]=(-f*axis(3)/den+324.f-2.5f)*.25f;
  out[3*i+2]=d;
 }
}

// Compute visibility and the complete transform of every advected tracer
// in one traversal. The rows stay in source order within each material.
// unit() noise and phases use the same NumPy doubles as the surface code.
extern "C" void marker_rows(int count,int bowl,double dx,double rich,double phase,
 double shear,double scale,const double *wood,const double *origin,
 const double *inside,const double *z0,const double *markers,const double *noise,
 const double *bed,const double *state,const double *rho,const double *tc,double *out){
 enum {O,I,S,G,R,T,V,P,M,B,X,W,C,A,J,D,E,F,L,Q,H,Y,Z};
 const double radius=bowl?.111:.1223;
 for(int i=0;i<count;i++,markers+=6,noise+=12,out+=15){
  const int k=markers[3],cell=markers[5];
  const auto a=bed+23*cell;
  const double x=markers[0]*dx,y=markers[1]*dx,r=std::hypot(x,y);
  const double inset=k==T?.0125:k==B?.008:k==M?.008:.003;
  out[0]=-1.;
  if(a[k]<=1.e-8 || r>=radius-inset)continue;
  double h;
  marker_height(1,bowl,dx,rich,phase,shear,scale,wood,origin,inside,z0,&x,&y,&h);
  double base=bottom_at(r,bowl);
  if(h-base<=(k==T?.0048:k==B?.0018:k==M?.002:k==X?.00055:.001))continue;
  auto ratio=[](double n,double d){return std::clamp(n/std::max(1.e-7,d),0.,1.);};
  auto width=[&](double u,double v){return u+(v-u)*noise[1];};
  auto size=[&](double w,double u,double v,double z){out[4]=w*u;out[5]=w*v;out[6]=w*z;};
  auto color=[&](double w,double u,double v,double z){out[8]=w*u;out[9]=w*v;out[10]=w*z;};
  out[0]=k;out[1]=x;out[2]=y;out[7]=markers[2];out[11]=tc[cell];out[12]=markers[4];
  if(k==R){
   const double swelling=ratio(a[W],2.38*a[R]),gel=ratio(a[J],a[R]),coat=ratio(a[A],a[R]);
   const double tint=ratio(3.8*a[T],rho[cell])*(.55+.37*gel),milk=ratio(16*a[E],rho[cell]);
   const double light[3]={.88,.74,.51},cream[3]={.824+.073*milk,.196+.082*milk,.031+.034*milk};
   for(int d=0;d<3;d++)out[8+d]=width(.79,1.13)*(light[d]*(1-.13*coat)*(1-tint)+cream[d]*tint);
   out[9]*=1+rich*(noise[11]-.5)*.36;
   out[4]=(.00267+swelling*.00160)*(.765+.44*noise[2]);
   out[5]=(.00122+swelling*.00103)*(.765+.44*noise[3]);
   out[6]=(.00101+swelling*.00094)*(.765+.44*noise[4]);
   const double free=ratio(state[cell*6+5],rho[cell]);
   double cover=.03+.99*noise[6]+std::clamp(4.75*(free-.122),0.,1.42);
   const double fold=.55*std::sin(108*x+phase+.91*std::cos(176*y))*std::cos(139*y-33*x)
         +.31*std::cos(262*y+159*x+1.64*std::sin(83*x+phase))
         +.22*std::sin(303*x+phase-199*y+.78*std::cos(344*y));
   cover+=rich*(-.105+.38*fold+.24*(noise[7]-.5));
   h=std::max(base+.00006,h-out[6]*std::max(-.16,cover));
   out[13]=(coat>.24 || gel>.04);
  }else if(k==I || k==G){
   double cook=ratio(a[k==I?Y:Z],a[k]),w=width(.78,1.24);
   if(k==I)size(w,.0035,.0027,.00181);else size(w,.0018,.0014,.0011);
   for(int j=4;j<=6;++j)out[j]*=1-.19*cook;
   color(width(.84,1.10),(k==I?.91:.89)*(1-cook)+.68*cook,
       (k==I?.84:.72)*(1-cook)+.439*cook,(k==I?.57:.33)*(1-cook)+.122*cook);
   h-=.00028;
  }else if(k==T){
   double split=ratio(a[L],a[T]),soft=ratio(a[F],a[T]);
   size(width(.82,1.20),.0116,.0102,.0108);
   out[5]*=.84+.32*noise[3];out[6]*=1-.27*soft-.19*split;
   h=std::max(base+out[6]*.65,h-out[6]*(.09+.75*noise[4]));
   color(width(.78,1.09),.555,.010,.0048);
   out[13]=split;
  }else if(k==B){
   size(width(.69,1.23),.0094,.00565,.00185);
   out[5]*=.79+.39*noise[3];
   h+=.00004+.00027*noise[4];
   color(width(.7,1.19),.117,.266,.013);out[8]*=.54+.78*noise[6];
  }else if(k==P || k==M){
   double w=width(.74,1.14);
   if(k==P){size(w,.0042,.00076,.00073);color(1.,.97,.8,.45);}
   else{size(w,.0076,.0068,.0051);color(1.,.95,.89,.69);}
   h+=.00018;
  }else if(k==X){
   h+=.00012;
   size(width(.78,1.22),.00062,.00048,.0003);color(1.,.042,.017,.008);
  }
  out[3]=h;
 }
}

// Single traversal for moving skins, seed beds, dice and cheese shavings.
// Same local template, vent split, corrugation, shade and float32 boundary.
extern "C" void produce(int mode,int count,int n,const double *q,const double *o,
                       const double *xf,float *pos,float *rgb,float *temp){
 for(int i=0;i<count;i++,xf+=14){
  const double u=xf[11],phase=u*6.28,cut=xf[12];
  for(int j=0;j<n;j++,pos+=3,rgb+=3,temp++){
   double x=q[3*j],y=q[3*j+1],z=q[3*j+2];
   double shade=1+.08*z+.07*std::sin(phase+x*4+y*3);
   if(mode==0){
    y+=.20*x*x;x+=.14*z;z+=.22*std::sin(phase+x*2);
    shade+=.105*std::cos(y*8+u);
   }else{
    const double th=std::atan2(y,x);
    z-=.23*std::exp(-10*(x*x+y*y))*(z>0);
    z+=.072*std::sin(3*th+phase)*(1-z*z)+.077*x;
    double w=1+.06*std::cos(4*th+phase)+.056*std::sin(phase+4*z)+.034*std::sin(7*x+3*y+phase);
    if(mode==2)w+=.12*std::sin(6*th+phase);
    if(mode==1){
     double d=x+.15*std::sin(3*y+phase);
     double groove=std::exp(-32*(d*d)-1.1*y*y)*std::max(z,0.);
     z-=cut*(.48*groove+.14*x+.12*std::cos(phase+2*y));
     w+=cut*(.057*std::sin(th*5+3*z+phase)+.09*std::sin(phase+y*4));
     x+=.18*cut*z*y;shade-=.31*cut*groove;
    }
    x*=w;y*=w;
    shade+=.13*std::sin(phase+9*x+4*z)+.045*std::sin(19*y-11*z);
   }
   x*=xf[3];y*=xf[4];z*=xf[5];
   pos[0]=(x*xf[6]-y*xf[7]+xf[0])+o[0];
   pos[1]=(x*xf[7]+y*xf[6]+xf[1])+o[1];
   pos[2]=(z+xf[2])+o[2];
   for(int c=0;c<3;++c)rgb[c]=shade*xf[8+c];
   *temp=xf[13];
  }
 }
}

extern "C" void leaf_surface(int m,int nv,int bowl,double dx,double rich,double phase,
 double shear,double scale,const double* wood,const double* origin,
 const double* inside,const double* z0,const double* row,const double* shape,
 const double* shade,float* xyz,float* rgb,float* temp){
 thread_local std::vector<double> scratch;
 scratch.resize(nv*3);
 auto x=scratch.data(),y=x+nv,h=y+nv;
 for(int i=0;i<m;++i,row+=15,shape+=3*nv,shade+=nv){
  double cs=std::cos(row[7]),sn=std::sin(row[7]),centre;
  for(int v=0;v<nv;v++){
   double u=shape[3*v]*row[4],w=shape[3*v+1]*row[5];
   x[v]=u*cs-w*sn+row[1];y[v]=u*sn+w*cs+row[2];
  }
  marker_height(nv,bowl,dx,rich,phase,shear,scale,wood,origin,inside,z0,x,y,h);
  marker_height(1,bowl,dx,rich,phase,shear,scale,wood,origin,inside,z0,row+1,row+2,&centre);
  for(int v=0;v<nv;v++,xyz+=3,rgb+=3,temp++){
   xyz[0]=x[v]+origin[0];xyz[1]=y[v]+origin[1];
   xyz[2]=(shape[3*v+2]*row[6]+row[3])+.78*(h[v]-centre)+origin[2];
   for(int c=0;c<3;c++)rgb[c]=shade[v]*row[8+c];
   *temp=row[11];
  }
 }
}
