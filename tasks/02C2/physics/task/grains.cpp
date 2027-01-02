// Quasi-static wet grains under gravity. Top intersections are measured on
// the food quads (split on 0--2) and lower grains in the same bowl frame.
#include <cmath>
#include <cstdint>
#include <vector>
#include <array>
#include <algorithm>
using namespace std;
struct V {double x,y,z;};
#include "supports.h"
extern "C" void* begin_bowl(double z,V* q,int n,int count){
 thread_local Surface grid;
 grid.reset(z,q,n,count);
 return &grid;
}
extern "C" void end_bowl(Surface *s){}
extern "C" void add_pose(Surface *s,float *v,int count,int *f,int nf,int owner,double *R,double *pos,double *origin){
 s->vertices.resize(s->vertices.size()+count);
 V *points=s->vertices.data()+s->vertices.size()-count;
 for(int i=0;i<count;i++){
   double x=v[3*i],y=v[3*i+1],z=v[3*i+2];
   points[i]={R[0]*x+R[1]*y+R[2]*z+pos[0]-origin[0],
              R[3]*x+R[4]*y+R[5]*z+pos[1]-origin[1],
              R[6]*x+R[7]*y+R[8]*z+pos[2]-origin[2]};
 }
 s->quads(nullptr,count,f,nf,owner);
}
// No intermediate world arrays cross the Python boundary. The meshes
// and poses are owned by the caller for this single synchronous call.
struct Mesh { float* v; int *f; int n,nf,owner; double R[9],pos[3]; };
extern "C" void add_batch(Surface *s,Mesh *meshes,int count,double *origin){
 for(int i=0;i<count;i++){
  Mesh &m=meshes[i];
  add_pose(s,m.v,m.n,m.f,m.nf,m.owner,m.R,m.pos,origin);
 }
}
extern "C" void settle(Surface *s,V *v,int *f,int n,int nf,int m,double *info) {
 for(int j=0;j<m;j++,v+=n,info+=6){
  struct Hit {double z,x,y;int owner,hit;};
  int low=0;
  for(int i=1;i<n;i++)if(v[i].z<v[low].z)low=i;
  auto contact=[&](double dx,double dy,double ceiling){
   Hit h{info[0],dx,dy,-1,-1};
   // Reject infeasible translations before querying support. The
   // footprint limit is identical to the per-vertex test below.
   if((dx || dy) && low>=0){
    V p=v[low];
    if((p.x+dx)*(p.x+dx)+(p.y+dy)*(p.y+dy)>.0805*.0805){h.z=1.;return h;}
   }
   for(int pass=0;pass<n;pass++){
    int i=pass==0?low:pass<=low?pass-1:pass;
    V p=v[i];p.x+=dx;p.y+=dy;
    // Keep the submerged end within the bevel after lateral relaxation.
    if((dx || dy) && p.x*p.x+p.y*p.y>.0805*.0805){h.z=1.;return h;}
    int fx=fine(p.x),fy=fine(p.y);
    const auto& bucket=s->grid[pitch*(fy>>3)+(fx>>3)];
    if(bucket.top<p.z+h.z)continue;
    uint64_t bit=1ULL<<((fy&7)*8+(fx&7));
    for(int page=bucket.first;page>=0;page=s->pages[page].next){
     const auto &block=s->pages[page];
     if(block.top<p.z+h.z)continue;
     for(int index=0;index<block.count;index++){
      auto e=block.entries[index];
      if(!(bit&e.mask) || e.high<p.z+h.z)continue;
      const auto &q=s->faces[e.id];
      auto test=[&](V a,V b,V c){
       V u=sub(b,a),w=sub(c,a);
       double det=u.x*w.y-u.y*w.x;if(abs(det)<1e-15)return;
       double x=p.x-a.x,y=p.y-a.y,r=1./det;
       double l=(x*w.y-y*w.x)*r,t=(y*u.x-x*u.y)*r;
       if(l<0 || t<0 || l+t>1.)return;
       double dz=a.z+l*u.z+t*w.z-p.z;
       if(dz>h.z || (dz==h.z && h.hit>i)){h.z=dz;h.owner=q.owner;h.hit=i;}
      };
      const auto& vs=s->vertices;
      test(vs[q.i[0]],vs[q.i[1]],vs[q.i[2]]);
      test(vs[q.i[2]],vs[q.i[3]],vs[q.i[0]]);
      if(h.z>=ceiling)return h;
     }
    }
   }
   return h;
  };
  Hit h=contact(0.,0.,1.);
  // Wet fragments can roll off each other. Gravity must pay the
  // Coulomb friction work mu*m*g*distance for each tangential step.
  for(int step=0;step<3 && h.owner>=10000;step++){
   Hit best=h;
   double move=.0043;
   for(int d=0;d<10;d++){
    double a=(d+.5*step)*.6283185307179586;
    // A trial unable to pay the frictional work cannot be chosen.
    Hit test=contact(h.x+move*cos(a),h.y+move*sin(a),min(best.z,h.z-.31*move+1e-12));
    if(test.z<best.z && h.z-test.z>=.31*move)best=test;
   }
   if(h.z-best.z<.31*move)break;
   h=best;
  }
  for(int i=0;i<n;i++){v[i].z+=h.z;v[i].x+=h.x;v[i].y+=h.y;}
  info[1]=h.z;info[2]=h.owner;info[3]=h.hit;info[4]=h.x;info[5]=h.y;
  s->quads(v,n,f,nf,10000+j);
 }
}

// Same area weighted quad normals as forms.smooth_normals. Accumulate the
// four corners separately, retaining the float32 rounds between passes.
struct F { float x,y,z; };
inline F dif(F a,F b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
inline F crossf(F a,F b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
extern "C" void mesh_normals(F *p,int *f,int n,int m,F *out) {
 thread_local vector<F> chart;thread_local vector<V> tmp;
 chart.resize(m);tmp.resize(n);
 for(int i=0;i<m;i++) {
  int *a=f+4*i;
  chart[i]=crossf(dif(p[a[2]],p[a[0]]),dif(p[a[3]],p[a[1]]));
 }
 // Preserve all four float roundings and the order of the double
 // corner sums. Clear scratch at the point of consumption while hot.
 fill(tmp.begin(),tmp.end(),V{0,0,0});
 for(int j=0;j<4;j++) {
  for(int i=0;i<m;i++){
   V& q=tmp[f[4*i+j]];F v=chart[i];
   q.x+=v.x;q.y+=v.y;q.z+=v.z;
  }
  for(int i=0;i<n;i++){
   F& q=out[i];q.x+=tmp[i].x;q.y+=tmp[i].y;q.z+=tmp[i].z;
   if(j!=3)tmp[i]={0,0,0};
   else{
    float length=sqrtf(q.x*q.x+q.y*q.y+q.z*q.z);
    if(length<1.e-14f)q={0,0,1};
    else{q.x/=length;q.y/=length;q.z/=length;}
   }
  }
 }
}

// The original hydrated cross sections transported along the same bends.
extern "C" void section(F *p,F *centre,F *axis,F *q,float *den,float *gain,F *out,int n) {
 for(int i=0;i<n;i++) {
  F a=axis[i/8]; F off=dif(p[i],centre[i]); F cross=crossf(a,off); F v=crossf(a,cross);
  F c=q[i/8];float k=gain[i/(65*8)],d=den[i/8];
  out[i]={c.x+(off.x+cross.x+v.x/d)*k,c.y+(off.y+cross.y+v.y/d)*k,c.z+(off.z+cross.z+v.z/d)*k};
 }
}

// Intersect a radial ray with the same 96 fluted segments as plating.wall_gap.
// Per-segment sine/cosine factors are invariant in the upright bowl frame.
struct Rim {
 double x[97],y[97];
 Rim() {
  double arc=2*acos(-1.)/96.;
  for(int i=0;i<=96;i++){
   double a=i*arc,r=1.+.017*cos(15*a);
   x[i]=r*cos(a);y[i]=r*sin(a);
  }
 }
};
inline double rim_radius(double z,double a,double b,double base,double top){
 return z<base+.001?a-.001+2.*max(0.,z-base):
                    a+.001+(b-a-.001)*(z-base-.001)/(top-base-.001);
}
inline double ray_gap(double x,double y,double r,double radius){
 static const Rim rim;const double step=96./(2*acos(-1.));
 if(r<1e-18)return radius*1.017;
 int j=int(floor(atan2(y,x)*step));if(j<0)j+=96;
 double u=rim.x[j],w=rim.y[j],s=rim.x[j+1],t=rim.y[j+1];
 return r*(radius*(u*t-w*s)/((t-w)*x-(s-u)*y)-1.);
}
extern "C" void clearance(V *v,double *out,int n,double a,double b,double base,double top){
 for(int i=0;i<n;i++){
  V p=v[i];
  out[i]=p.z>top?INFINITY:ray_gap(p.x,p.y,sqrt(p.x*p.x+p.y*p.y),rim_radius(p.z,a,b,base,top));
 }
}
// For every segment, the projection on its middle ray is at least
// .983*cos(pi/96) > .98 of the unfluted radius. The bound is only used
// to reject samples that cannot lower the minimum, never as a contact.
inline double nearest(V *v,int n,double a,double b,double base,double top){
 double edge=INFINITY;
 for(int i=0;i<n;i++){
  V p=v[i];if(p.z>top)continue;
  double radius=rim_radius(p.z,a,b,base,top),r=sqrt(p.x*p.x+p.y*p.y);
  if(.98*radius-r<edge)edge=min(edge,ray_gap(p.x,p.y,r,radius));
 }
 return edge;
}
extern "C" void slide_wall(V *q,int m,double z,double a,double b,double base,double top){
 if(z>top)return;
 double radius=rim_radius(z,a,b,base,top);
 for(int j=0;j<m;j++,q+=170){
  for(int step=0;step<3;step++){
   double gap=.00025;
   for(int i=0;i<170;i++){
    double x=q[i].x,y=q[i].y,r=sqrt(x*x+y*y);
    if(.98*radius-r<gap)gap=min(gap,ray_gap(x,y,r,radius));
   }
   if(gap>=.00025)break;
   double x=0.,y=0.;
   for(int i=0;i<170;i++){x+=q[i].x;y+=q[i].y;}
   x/=170.;y/=170.;
   double shift=(.00025-gap)/max(.001,sqrt(x*x+y*y));
   for(int i=0;i<170;i++){q[i].x-=x*shift;q[i].y-=y*shift;}
  }
 }
}

// Same seat law as plating.seat. Accept the current world-space samples
// and evaluate every pressed section in this contiguous working copy.
extern "C" void press_surface(V *q,int n,double a,double b,double base,double top,double *out) {
 double low=INFINITY;
 for(int i=0;i<n;++i)low=min(low,q[i].z);
 double dz=max(0.,base+.00001-low);
 if(dz>0){
  double depth=max(.006,3.5*dz);
  for(int i=0;i<n;++i){ double t=max(0.,1.-(q[i].z-low)/depth);q[i].z+=dz*(t*t); }
 }
 double edge=nearest(q,n,a,b,base,top),dr=max(0.,.00008-edge);
 if(dr>0){
  const double depth=max(.008,3.5*dr);
  for(int i=0;i<n;++i){
   V p=q[i];if(p.z>top)continue;
   double radius=rim_radius(p.z,a,b,base,top),dist=sqrt(p.x*p.x+p.y*p.y);
   if(.98*radius-dist>edge+depth)continue;
   double gap=ray_gap(p.x,p.y,dist,radius);
   double t=max(0.,1.-(gap-edge)/depth);
   if(t==0.)continue;
   const double r=max(.001,sqrt(q[i].x*q[i].x+q[i].y*q[i].y)),s=1.-dr*(t*t)/r;
   q[i].x*=s;q[i].y*=s;
  }
 }
 out[0]=dz;out[1]=dr;out[2]=edge;
}

// Batch the exact affine transform and wall seating in the solver's
// double frame. Keep the float32 round-trip only at the original boundary.
inline V fwd(F p,const double *R,const double *d){
  return {p.x*R[0]+p.y*R[1]+p.z*R[2]+d[0],
          p.x*R[3]+p.y*R[4]+p.z*R[5]+d[1],
          p.x*R[6]+p.y*R[7]+p.z*R[8]+d[2]};
}
extern "C" void project(F *v,const double *R,const double *d,int n,double a,double b,double base,double top,
                        F *out,double *z,double *measures) {
 thread_local vector<V> temp;
 temp.resize(n);
 for(int i=0;i<n;i++)temp[i]=fwd(v[i],R,d);
 press_surface(temp.data(),n,a,b,base,top,measures);
 if(measures[0]||measures[1]){
   for(int i=0;i<n;i++){
     V t=temp[i];double x=t.x-d[0],y=t.y-d[1],w=t.z-d[2];
     out[i]={float(x*R[0]+y*R[3]+w*R[6]),float(x*R[1]+y*R[4]+w*R[7]),float(x*R[2]+y*R[5]+w*R[8])};
     temp[i]=fwd(out[i],R,d);
   }
   if(measures[1]){
     measures[2]=nearest(temp.data(),n,a,b,base,top);
   }
 }
 double lo=INFINITY,hi=-INFINITY;
 for(int i=0;i<n;i++){
   double h=temp[i].z;
   z[i]=h;
   lo=min(lo,h);hi=max(hi,h);
 }
 measures[3]=lo;measures[4]=hi;
}

// Evaluate the same transmittance, scattering and noodle wet film at all
// observed vertices. No approximation of the water line or visibility.
extern "C" void tint(int n,const double* z,const double* rgb,double level,const double *k,
                     const double *body,int noodles,float* color,double *stats) {
  int above=0;double lo=INFINITY,hi=-INFINITY;
  const double film[3]={.016,.102,.26};
  for(int i=0;i<n;++i){
    const double dz=z[i]-level;
    above+=dz>0;lo=min(lo,dz);hi=max(hi,dz);
    // Above the liquid exp(min(0,dz)*k) is exactly one. No film
    // for non-noodle material. Keep every vertex and depth statistic.
    if(!noodles && dz>=0.){
      for(int j=0;j<3;j++)color[i*3+j]=float(clamp(rgb[i*3+j],.002,1.));
      continue;
    }
    const double wet=noodles?exp(-abs(dz)/.0036):0;
    for(int j=0;j<3;j++){
      const double t=exp(min(0.,dz)*k[j]);
      const double v=rgb[i*3+j]*t+(1.-t)*body[j];
      color[i*3+j]=float(clamp(v*(1.-wet*film[j]),.002,1.));
    }
  }
  stats[0]=double(above)/n;stats[1]=lo;stats[2]=hi;
}

// Each noodle has 65 centre stations. Four simultaneous second
// differences per strand, followed by the measured unit tangents.
template<class T> void relax(F* q,T alpha){
 for(int step=0;step<4;step++){
  F prev=q[0];
  for(int i=1;i<64;i++){
   F v=q[i],w=q[i+1];
   q[i]={float(v.x+alpha*(w.x+prev.x-2.f*v.x)),
         float(v.y+alpha*(w.y+prev.y-2.f*v.y)),
         float(v.z+alpha*(w.z+prev.z-2.f*v.z))};
   prev=v;
  }
 }
}
extern "C" void bend(F* q,F* axis,float* den,F* a,int strands,double alpha,int wide){
 for(int j=0;j<strands;j++,q+=65,axis+=65,den+=65,a+=65){
  if(wide)relax(q,alpha);else relax(q,float(alpha));
  for(int i=0;i<65;i++){
   F d=dif(q[min(i+1,64)],q[max(i-1,0)]);
   float scale=(i==0||i==64)?1.f:.5f;
   d={d.x*scale,d.y*scale,d.z*scale};
   float m=max(1.e-9f,sqrtf(d.x*d.x+d.y*d.y+d.z*d.z));
   F b={d.x/m,d.y/m,d.z/m};
   axis[i]=crossf(a[i],b);
   den[i]=max(.001f,1.f+(a[i].x*b.x+a[i].y*b.y+a[i].z*b.z));
  }
 }
}

// One material-coordinate pass, retaining the recipe's two precisions.
// Native soaked portions have float64 uptake. A still-dry portion may
// have a Python float scalar and a float32 NumPy product.
extern "C" void noodle_color(int n,const F* raw,double soft,int wide,
                              const double* z,double level,const double* k,
                              const double* body,F* dst,double* stats) {
 const double tone[3]={.175,.23,.26},film[3]={.016,.102,.26};
 const double factor=1.-.12*soft;
 int above=0;double lo=INFINITY,hi=-INFINITY;
 for(int i=0;i<n;i++){
   double dz=0.,wet=0.;
   if(z){
     dz=z[i]-level;above+=dz>0;lo=min(lo,dz);hi=max(hi,dz);
     wet=exp(-abs(dz)/.0036);
   }
   float c[3]={raw[i].x,raw[i].y,raw[i].z},out[3];
   for(int j=0;j<3;j++){
     double value=(wide?c[j]*factor:double(c[j]*float(factor)))+tone[j]*soft;
     if(z){
       double t=dz>=0?1.:exp(dz*k[j]);
       value=(value*t+(1.-t)*body[j])*(1.-wet*film[j]);
     }
     out[j]=float(clamp(value,.002,1.));
   }
   dst[i]={out[0],out[1],out[2]};
 }
 stats[0]=double(above)/n;stats[1]=lo;stats[2]=hi;
}

// Six independent 19 by 19 charts. The adjacent faces have the same
// edge falloff as the Python model. No surface state is cached here.
extern "C" void crust(const F* c,const double* brown,double coat,int wide,const double* edge,
                      const double* rough,const int* adj,const double* weights,double* dst){
 const double d[3]={.51,2.13,4.9};
 double soak=.69+.31*min(1.,coat/.25);
 for(int i=0;i<2166;i++){
   int j=i%361;
   double local=brown[i/361]*edge[j];
   local+=brown[adj[i]]*weights[j]*.84;
   local+=brown[adj[i+2166]]*weights[j+361]*.84;
   double dose=local*rough[i]*soak;
   float rgb[3]={c[i].x,c[i].y,c[i].z};
   for(int q=0;q<3;q++)dst[i*3+q]=(wide?rgb[q]+.06*coat:double(rgb[q]+float(.06*coat)))*exp(-dose*d[q]);
 }
}

// Exact per-pixel evaluation on registered camera rays. Only evaluate a
// fluted rim in the annulus between its minimum and maximum possible radii.
extern "C" void liquid_pixels(const float *depth,const V *rays,int n,const double *mat,
                                const double *eye,const double *bowl,int sides,
                                uint16_t *T,uint8_t *mask){
 for(int i=0;i<n;i++){
   if(!(depth[i]>0.f) || !isfinite(depth[i]))continue;
   V r=rays[i];
   double rx=r.x*mat[0]+r.y*mat[4]+r.z*mat[8];
   double ry=r.x*mat[1]+r.y*mat[5]+r.z*mat[9];
   double rz=min(-1.e-7,r.x*mat[2]+r.y*mat[6]+r.z*mat[10]);
   for(int j=0;j<sides;j++){
     const double *b=bowl+6*j;
     double hit=b[2]/rz;
     if(hit<=0. || hit>depth[i]+.00009f)continue;
     double x=(eye[0]-b[0])+hit*rx,y=(eye[1]-b[1])+hit*ry;
     double r2=x*x+y*y;
     if(r2>=1.035*b[3]*b[3])continue;
     if(r2>.966*b[3]*b[3]){
       double rim=b[3]*(1.+.017*cos(15.*atan2(y,x)));
       if(r2>=rim*rim)continue;
     }
     mask[i]=uint8_t(b[4]);T[i]=uint16_t(b[5]);
   }
 }
}

extern "C" double lowest(const F* v,const double* M,const double* delta,int n) {
    double z=INFINITY;
    for(int i=0;i<n;i++)z=min(z,v[i].x*M[6]+v[i].y*M[7]+v[i].z*M[8]+delta[2]);
    return z;
}

extern "C" void bed(double minimum, Mesh *meshes,int count,double *origin,
                    V *q,int *f,int n,int nf,int m,double *info){
  Surface *s=static_cast<Surface*>(begin_bowl(minimum,q,n,m));
  add_batch(s,meshes,count,origin);
  settle(s,q,f,n,nf,m,info);
  end_bowl(s);
}
// Integrate all submerged solids in the original bowl and fragment order.
// The solver uses the same three segment parameters and fixed point stop.
struct Immersion { double base,span,volume; };
extern "C" void wet_volume(Immersion *q,int n,double liquid,double displaced,
             double a,double slope,double z0,double z1,double a3,double area,double *terms,double *out){
  auto height=[&](double ml){return min(z1,z0+(pow(a3+3.e-6*max(ml,0.)*slope/area,1./3.)-a)/slope);};
  auto immerse=[&](double z,bool save){
    double sum=0.;
    for(int i=0;i<n;i++){
      auto t=q[i];
      double piece=t.volume*min(1.,max(0.,(z-t.base)/t.span));
      sum+=piece;
      if(save)terms[i]=piece;
    }
    return sum;
  };
  for(int j=0;j<20;j++){
    double prior=displaced;
    displaced=immerse(height(liquid+prior),false);
    if(abs(displaced-prior)<1e-7)break;
  }
  out[0]=displaced;out[1]=height(liquid+displaced);
  immerse(out[1],true);
}

// Each surface gets exactly the same float32 normals and wet film. The
// descriptor array only spans this synchronous native calculation.
struct PlateLayer {
    const double *z,*rgb;
    float *colour;
    double *stats;
    F *points;
    int *faces;
    F *normals;
    int n,m;
};
extern "C" void plate_layers(PlateLayer *items,int count,double height,const double *k,const double *body){
    for(int i=0;i<count;i++){
        auto &u=items[i];
        if(u.normals)mesh_normals(u.points,u.faces,u.n,u.m,u.normals);
        tint(u.n,u.z,u.rgb,height,k,body,0,u.colour,u.stats);
    }
}
